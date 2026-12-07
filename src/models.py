"""Forecasting models (v3).

Every model has the same interface, so the comparison is fair:

    tune(df, horizons)  choose orders / hyper-parameters using ONLY df, the data
                        up to a tuning origin (re-run once a year by evaluate)
    forecast(df, h)     re-estimate on all data up to the forecast origin t
                        (the last row of df) and return the forecast of
                        year-on-year CPI inflation in month t+h
    predict(df, h)      optional: point forecast plus 80% / 95% intervals

Benchmarks:   Random walk, Seasonal (base-effect) benchmark, AR (direct, on changes),
              Atkeson-Ohanian, UCSV
Statistical:  ARIMA, SARIMA, MoM-SARIMA, SARIMAX, VAR
ML:           Ridge, LASSO, Random Forest, XGBoost, LSTM
              (base-effect features, target = change in inflation)
Hybrid:       SARIMA + XGBoost trained on SARIMA's real out-of-sample errors
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso as _Lasso
from sklearn.linear_model import Ridge as _Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.api import VAR
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from xgboost import XGBRegressor

import config
from src.prepare import base_effect_parts, make_supervised, predictors, seasonal_means

warnings.filterwarnings("ignore")  # statsmodels convergence chatter

Y, MOM = config.TARGET, config.MOM
Z80, Z95 = stats.norm.ppf(0.90), stats.norm.ppf(0.975)


def _empirical_interval(errors, point):
    """Intervals from the empirical quantiles of past forecast errors."""
    e = np.asarray(errors)
    out = {"mean": point}
    for lev in config.INTERVAL_LEVELS:
        a = (1 - lev) / 2
        out[f"lo{int(lev * 100)}"] = point + np.quantile(e, a)
        out[f"hi{int(lev * 100)}"] = point + np.quantile(e, 1 - a)
    return out


# =============================================================================
# Benchmarks
# =============================================================================
class _ParameterFree:
    """Benchmarks without parameters. Their past errors at every origin can be
    computed from data available at the time, so their intervals are the
    empirical quantiles of all h-step errors observed up to the origin."""
    family = "Benchmark"

    def tune(self, df, horizons=None):
        pass

    def _path(self, df, h):
        raise NotImplementedError

    def forecast(self, df, h):
        return float(self._path(df, h).iloc[-1])

    def predict(self, df, h):
        path = self._path(df, h)
        err = (df[Y].shift(-h) - path).dropna()       # errors of targets <= t
        return _empirical_interval(err.values, float(path.iloc[-1]))

    def describe(self):
        return ""


class Naive(_ParameterFree):
    """Random walk: inflation h months ahead = inflation today."""
    name = "Random walk"

    def _path(self, df, h):
        return df[Y]


class SeasonalBenchmark(_ParameterFree):
    """Base-effect benchmark. Year-on-year inflation in t+h is the sum of the
    12 month-on-month rates t+h-11..t+h. Those up to t are known; each of the
    h future ones is set to the average of the same calendar month in all
    past years. Nothing is estimated."""
    name = "Seasonal benchmark"

    def _path(self, df, h):
        known, _, season = base_effect_parts(df, h)
        return 100 * (np.exp((known + season) / 100) - 1)


# =============================================================================
# Statistical models
# =============================================================================
class ARDirect:
    """Direct autoregression on changes, which nests the random walk:
        y(t+h) - y(t) = c + sum_{i<p} b_i * (y(t-i) - y(t-i-1)) + e,
    estimated by OLS for each horizon; p in 1..12 chosen by BIC at each tuning
    date on a common sample."""
    name, family = "AR (direct)", "Benchmark"

    def __init__(self):
        self.p = {h: 1 for h in config.HORIZONS}

    @staticmethod
    def _xy(df, h, p):
        y = df[Y]
        d = y.diff()
        X = pd.concat([d.shift(i) for i in range(p)], axis=1)
        X.insert(0, "c", 1.0)
        return X, y.shift(-h) - y

    def _ols(self, df, h, p):
        X, target = self._xy(df, h, p)
        ok = X.notna().all(axis=1) & target.notna()
        b, *_ = np.linalg.lstsq(X[ok].values, target[ok].values, rcond=None)
        return b, X, target, ok

    def tune(self, df, horizons=None):
        for h in horizons or config.HORIZONS:
            best = (np.inf, 1)
            n_common = len(df) - 13 - h          # same rows for every p
            for p in range(1, 13):
                b, X, target, ok = self._ols(df, h, p)
                e = (target[ok] - X[ok].values @ b).values[-n_common:]
                bic = n_common * np.log(np.mean(e ** 2)) + (p + 1) * np.log(n_common)
                best = min(best, (bic, p), key=lambda t: t[0])
            self.p[h] = best[1]

    def forecast(self, df, h):
        b, X, _, _ = self._ols(df, h, self.p[h])
        return float(df[Y].iloc[-1] + X.iloc[-1].values @ b)

    def describe(self):
        return "; ".join(f"h={h}: p={p}" for h, p in self.p.items())


class AtkesonOhanian(_ParameterFree):
    """Atkeson & Ohanian (2001): forecast = average inflation over the last 12
    months, at every horizon."""
    name = "Atkeson-Ohanian"

    def _path(self, df, h):
        return df[Y].rolling(12).mean()

    predict = None


class UCSV:
    """Unobserved components with stochastic volatility (Stock & Watson 2007):
        y_t = tau_t + eta_t,  tau_t = tau_{t-1} + eps_t,
        log var(eta_t) and log var(eps_t) follow random walks with sd gamma = 0.2.
    Filtered with a bootstrap particle filter on data up to the origin; the
    forecast for every horizon is the filtered trend tau_t. Stock and Watson
    use quarterly inflation; it is applied here to monthly YoY inflation with
    the same gamma."""
    name, family = "UCSV", "Benchmark"
    gamma, n_particles = 0.2, 2000

    def tune(self, df, horizons=None):
        pass

    def forecast(self, df, h):
        y = df[Y].values
        rng = np.random.default_rng(config.SEED)
        N = self.n_particles
        v0 = np.log(np.var(np.diff(y[:13])) + 1e-6)
        tau = np.full(N, y[0])
        ln_eta = np.full(N, v0) + rng.normal(0, 0.5, N)
        ln_eps = np.full(N, v0) + rng.normal(0, 0.5, N)
        for yt in y[1:]:
            ln_eta = ln_eta + self.gamma * rng.normal(size=N)
            ln_eps = ln_eps + self.gamma * rng.normal(size=N)
            tau = tau + np.exp(ln_eps / 2) * rng.normal(size=N)
            sd = np.exp(ln_eta / 2)
            logw = -0.5 * ((yt - tau) / sd) ** 2 - np.log(sd)
            w = np.exp(logw - logw.max())
            w /= w.sum()
            pos = (rng.random() + np.arange(N)) / N          # systematic resampling
            idx = np.minimum(np.searchsorted(np.cumsum(w), pos), N - 1)
            tau, ln_eta, ln_eps = tau[idx], ln_eta[idx], ln_eps[idx]
        return float(tau.mean())

    def describe(self):
        return f"gamma={self.gamma}, particles={self.n_particles}"


class ARIMA:
    """ARIMA(p,1,q) on year-on-year inflation; (p,q) in 0..3 chosen by AIC."""
    name, family = "ARIMA", "Statistical"

    def __init__(self):
        self.order = (1, 1, 1)
        self.seasonal_order = (0, 0, 0, 0)

    @staticmethod
    def _fit(y, order, seasonal_order, exog=None, trend=None):
        # Stationarity / invertibility constraints keep forecasts finite.
        return SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order, trend=trend,
                       enforce_stationarity=True, enforce_invertibility=True).fit(disp=False)

    def _select_order(self, y):
        best = (np.inf, (1, 1, 1))
        for p, q in itertools.product(range(4), range(4)):
            try:
                best = min(best, (self._fit(y, (p, 1, q), (0, 0, 0, 0)).aic, (p, 1, q)))
            except Exception:
                continue
        return best[1]

    def tune(self, df, horizons=None):
        self.order = self._select_order(df[Y].values)

    def _res(self, df):
        return self._fit(df[Y].values, self.order, self.seasonal_order)

    def forecast(self, df, h):
        return float(self._res(df).forecast(h)[-1])

    def predict(self, df, h):
        f = self._res(df).get_forecast(h)
        m, se = float(f.predicted_mean[-1]), float(np.sqrt(f.var_pred_mean[-1]))
        return {"mean": m, "lo80": m - Z80 * se, "hi80": m + Z80 * se,
                "lo95": m - Z95 * se, "hi95": m + Z95 * se}

    def describe(self):
        return f"order={self.order}"


class SARIMA(ARIMA):
    """ARIMA order plus a seasonal (P,0,Q)_12 part, chosen jointly by AIC."""
    name = "SARIMA"

    def tune(self, df, horizons=None):
        y = df[Y].values
        best = (np.inf, (1, 1, 1), (1, 0, 0, 12))
        for p, q in itertools.product(range(3), range(3)):
            for P, Q in [(1, 0), (0, 1), (1, 1)]:
                try:
                    aic = self._fit(y, (p, 1, q), (P, 0, Q, 12)).aic
                    best = min(best, (aic, (p, 1, q), (P, 0, Q, 12)), key=lambda b: b[0])
                except Exception:
                    continue
        self.order, self.seasonal_order = best[1], best[2]

    def describe(self):
        return f"order={self.order}, seasonal={self.seasonal_order}"


class MoMSARIMA:
    """Seasonal ARMA with a constant on MONTH-ON-MONTH inflation, (p,0,q)(P,0,Q)_12
    chosen by AIC. The h future monthly rates are forecast and combined with
    the known ones into year-on-year inflation. Intervals by simulating 1,000
    future paths from the fitted model."""
    name, family = "MoM-SARIMA", "Statistical"
    n_sims = 1000

    def __init__(self):
        self.order, self.seasonal_order = (1, 0, 0), (1, 0, 0, 12)

    def tune(self, df, horizons=None):
        y = df[MOM].values
        best = (np.inf, self.order, self.seasonal_order)
        for p, q in itertools.product(range(3), range(2)):
            for P, Q in [(1, 0), (0, 1), (1, 1)]:
                try:
                    aic = ARIMA._fit(y, (p, 0, q), (P, 0, Q, 12), trend="c").aic
                    best = min(best, (aic, (p, 0, q), (P, 0, Q, 12)), key=lambda b: b[0])
                except Exception:
                    continue
        self.order, self.seasonal_order = best[1], best[2]

    def _res(self, df):
        return ARIMA._fit(df[MOM].values, self.order, self.seasonal_order, trend="c")

    @staticmethod
    def _to_yoy(df, h, future_sum):
        known = df[MOM].iloc[len(df) - (12 - h):].sum() if h < 12 else 0.0
        return 100 * (np.exp((known + future_sum) / 100) - 1)

    def forecast(self, df, h):
        return float(self._to_yoy(df, h, self._res(df).forecast(h).sum()))

    def predict(self, df, h):
        res = self._res(df)
        np.random.seed(config.SEED)
        sims = res.simulate(nsimulations=h, repetitions=self.n_sims, anchor="end")
        sims = np.asarray(sims).reshape(h, -1)        # (h, reps)
        draws = self._to_yoy(df, h, sims.sum(0))
        out = {"mean": float(self._to_yoy(df, h, res.forecast(h).sum()))}
        for lev in config.INTERVAL_LEVELS:
            a = (1 - lev) / 2
            out[f"lo{int(lev * 100)}"], out[f"hi{int(lev * 100)}"] = np.quantile(draws, [a, 1 - a])
        return out

    def describe(self):
        return f"order={self.order}, seasonal={self.seasonal_order}, constant"


class SARIMAXModel(SARIMA):
    """SARIMA (same orders) plus the five predictors as regressors, lagged h
    months so that no future predictor values are needed."""
    name = "SARIMAX"

    def forecast(self, df, h):
        cols = predictors(df)
        X = df[cols].shift(h)
        ok = X.notna().all(axis=1)
        res = self._fit(df.loc[ok, Y].values, self.order, self.seasonal_order, exog=X[ok].values)
        future = df[cols].iloc[len(df) - h:].values   # predictors at t-h+1 .. t
        return float(res.forecast(h, exog=future)[-1])

    predict = None

    def describe(self):
        return super().describe() + ", regressors lagged h months"


class VARModel:
    """VAR on inflation and the five predictors. Variables the ADF test finds
    non-stationary at the tuning date enter in first differences; lag order by
    BIC (max 4)."""
    name, family = "VAR", "Statistical"

    def __init__(self):
        self.lags, self.diffed = 1, []

    def _vars(self, df):
        return [Y] + predictors(df)

    def _transform(self, df):
        out = df[self._vars(df)].copy()
        for c in self.diffed:
            out[c] = out[c].diff()
        return out.dropna()

    def tune(self, df, horizons=None):
        self.diffed = [c for c in self._vars(df)
                       if adfuller(df[c], autolag="AIC", result_object=False)[1] >= 0.05]
        sel = VAR(self._transform(df)).select_order(maxlags=4)
        self.lags = max(1, int(sel.bic))

    def forecast(self, df, h):
        data = self._transform(df)
        res = VAR(data).fit(self.lags)
        path = res.forecast(data.values[-self.lags:], steps=h)[:, data.columns.get_loc(Y)]
        if Y in self.diffed:
            return float(df[Y].iloc[-1] + path.sum())
        return float(path[-1])

    def describe(self):
        return f"lags={self.lags}, differenced={self.diffed}"


# =============================================================================
# Machine-learning models (direct multi-step: one model per horizon)
# =============================================================================
class _MLModel:
    """Common code for the scikit-learn / XGBoost models.

    base=True, target='change' is the v3 design: the model sees recent
    month-on-month inflation and the base-effect features, and predicts the
    change in inflation over the next h months. The other settings are kept
    for the ablation study (base=False, target='level' is the v2 design)."""
    family = "ML"
    grid: dict = {}
    base, target = True, "change"
    n_splits = 4

    def __init__(self, base=None, target=None, suffix=""):
        self.params = {}
        if base is not None:
            self.base = base
        if target is not None:
            self.target = target
        self.name = self.name + suffix

    def _make(self, **params):
        raise NotImplementedError

    def _rows(self, df, h):
        X, y = make_supervised(df, h, base=self.base, target=self.target)
        ok = X.notna().all(axis=1)
        return X[ok & y.notna()], y[ok & y.notna()], X[ok].iloc[[-1]]

    def tune(self, df, horizons=None):
        for h in horizons or config.HORIZONS:
            X, y, _ = self._rows(df, h)
            cv = TimeSeriesSplit(n_splits=self.n_splits)
            best = (np.inf, None)
            for values in itertools.product(*self.grid.values()):
                params = dict(zip(self.grid, values))
                errs = [mean_squared_error(y.iloc[va], self._make(**params).fit(X.iloc[tr], y.iloc[tr])
                                           .predict(X.iloc[va])) for tr, va in cv.split(X)]
                best = min(best, (np.mean(errs), params), key=lambda b: b[0])
            self.params[h] = best[1]

    def fit_full(self, df, h):
        X, y, _ = self._rows(df, h)
        return self._make(**self.params[h]).fit(X, y), X, y

    def forecast(self, df, h):
        X, y, x_now = self._rows(df, h)
        pred = float(self._make(**self.params[h]).fit(X, y).predict(x_now)[0])
        return pred + (float(df[Y].iloc[-1]) if self.target == "change" else 0.0)

    def describe(self):
        return "; ".join(f"h={h}: {p}" for h, p in self.params.items())


class RidgeModel(_MLModel):
    name = "Ridge"
    grid = {"alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]}

    def _make(self, **p):
        return make_pipeline(StandardScaler(), _Ridge(**p))


class LASSOModel(_MLModel):
    name = "LASSO"
    grid = {"alpha": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]}

    def _make(self, **p):
        return make_pipeline(StandardScaler(), _Lasso(max_iter=50000, **p))


class RandomForest(_MLModel):
    name = "Random Forest"
    grid = {"max_depth": [3, 6, None], "min_samples_leaf": [2, 5], "max_features": [0.33, 1.0]}

    def _make(self, **p):
        return RandomForestRegressor(n_estimators=300, random_state=config.SEED, n_jobs=-1, **p)


class XGBoost(_MLModel):
    name = "XGBoost"
    grid = {"max_depth": [1, 2, 3], "learning_rate": [0.03, 0.1], "n_estimators": [100, 300]}

    def _make(self, **p):
        return XGBRegressor(subsample=0.8, colsample_bytree=0.8, min_child_weight=3, reg_lambda=1.0,
                            random_state=config.SEED, n_jobs=2, verbosity=0, **p)


class LSTM:
    """Small LSTM. Reads the last `window` months of inflation, month-on-month
    inflation and the predictors (so the months that will leave the 12-month
    window are in its input) and predicts the change in inflation h months
    ahead. Inputs are standardised with training statistics only; 3 seeds
    averaged; early stopping on the last 15% of windows. Hidden size and
    window are tuned once per horizon on data before the first origin."""
    name, family = "LSTM", "ML"
    seeds = (0, 1, 2)
    grid = {"hidden": [16, 32], "window": [6, 12]}
    max_epochs, patience, lr = 300, 30, 1e-2
    tuned_once = True

    def __init__(self):
        self.cfg = {h: {"hidden": 16, "window": config.LSTM_WINDOW} for h in config.HORIZONS}
        self._tuned = set()

    @staticmethod
    def _arrays(df, h):
        cols = [Y, MOM] + predictors(df)
        A = df[cols].values.astype(np.float64)
        dy = (df[Y].shift(-h) - df[Y]).values
        return A, dy

    @staticmethod
    def _windows(A, dy, w):
        X, t = [], []
        for i in range(w - 1, len(A)):
            X.append(A[i - w + 1:i + 1])
            t.append(dy[i])
        return np.array(X), np.array(t)

    def _prepare(self, df, h, w):
        A, dy = self._arrays(df, h)
        X, t = self._windows(A, dy, w)
        train = ~np.isnan(t)
        mu = X[train].reshape(-1, X.shape[2]).mean(0)
        sd = X[train].reshape(-1, X.shape[2]).std(0) + 1e-8
        tm, ts = t[train].mean(), t[train].std() + 1e-8
        Xs = ((X - mu) / sd).astype(np.float32)
        return Xs[train], ((t[train] - tm) / ts).astype(np.float32), Xs[[-1]], tm, ts

    def tune(self, df, horizons=None):
        for h in horizons or config.HORIZONS:
            if h in self._tuned:
                continue                       # tuned once (computational cost)
            best = (np.inf, None)
            for hidden, window in itertools.product(self.grid["hidden"], self.grid["window"]):
                X, t, _, _, _ = self._prepare(df, h, window)
                pred = self._train_predict(X[:-12], t[:-12], X[-12:], hidden)
                best = min(best, (np.mean((pred - t[-12:]) ** 2), {"hidden": hidden, "window": window}),
                           key=lambda b: b[0])
            self.cfg[h] = best[1]
            self._tuned.add(h)

    def forecast(self, df, h):
        w, hidden = self.cfg[h]["window"], self.cfg[h]["hidden"]
        X, t, x_now, tm, ts = self._prepare(df, h, w)
        return float(df[Y].iloc[-1] + self._train_predict(X, t, x_now, hidden)[0] * ts + tm)

    def _train_predict(self, X, y, X_pred, hidden):
        import torch
        from torch import nn
        torch.set_num_threads(2)
        x_pred = torch.tensor(X_pred)
        n_val = max(4, int(0.15 * len(X)))
        Xtr, ytr = torch.tensor(X[:-n_val]), torch.tensor(y[:-n_val])
        Xva, yva = torch.tensor(X[-n_val:]), torch.tensor(y[-n_val:])

        class Net(nn.Module):
            def __init__(s, n_in, hid):
                super().__init__()
                s.lstm = nn.LSTM(n_in, hid, batch_first=True)
                s.drop = nn.Dropout(0.2)
                s.out = nn.Linear(hid, 1)

            def forward(s, x):
                o, _ = s.lstm(x)
                return s.out(s.drop(o[:, -1])).squeeze(-1)

        preds = []
        for seed in self.seeds:
            torch.manual_seed(seed)
            net = Net(X.shape[2], hidden)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=1e-4)
            loss_fn = nn.MSELoss()
            best, best_state, wait = np.inf, None, 0
            for _ in range(self.max_epochs):
                net.train()
                opt.zero_grad()
                loss_fn(net(Xtr), ytr).backward()
                opt.step()
                net.eval()
                with torch.no_grad():
                    v = loss_fn(net(Xva), yva).item()
                if v < best - 1e-5:
                    best, wait = v, 0
                    best_state = {k: p.clone() for k, p in net.state_dict().items()}
                else:
                    wait += 1
                    if wait >= self.patience:
                        break
            net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                preds.append(net(x_pred).numpy())
        return np.mean(preds, axis=0)

    def describe(self):
        return "; ".join(f"h={h}: {c}" for h, c in self.cfg.items()) + f", seeds={len(self.seeds)}"


# =============================================================================
# Hybrid
# =============================================================================
class Hybrid:
    """SARIMA + XGBoost correction, trained on SARIMA's genuine out-of-sample
    errors. The model keeps the record a forecaster would have: SARIMA's
    h-step forecast made at every origin s from HYBRID_FIRST onwards, each with
    data up to s only. At origin t, XGBoost learns the errors of the forecasts
    whose targets (s+h) are already observed, from the ML features plus the
    SARIMA forecast. Final forecast = SARIMA forecast + predicted error.
    XGBoost settings are fixed in advance (shallow, heavily shrunk) because
    the error record is short."""
    name, family = "Hybrid (SARIMA+XGB)", "Hybrid"
    first_origin = "2015-12"
    xgb_params = dict(max_depth=1, n_estimators=100, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, min_child_weight=3)

    def __init__(self):
        self.sarima = SARIMA()
        self._cache = {}

    def tune(self, df, horizons=None):
        if not self._cache:                 # orders fixed at the first tuning date
            self.sarima.tune(df)

    def _sarima_fc(self, df_full, s, h):
        key = (s, h)
        if key not in self._cache:
            self._cache[key] = self.sarima.forecast(df_full.loc[:s], h)
        return self._cache[key]

    def forecast(self, df, h):
        t = df.index[-1]
        X, _ = make_supervised(df, h, base=True, target="level")
        origins = [s for s in df.loc[self.first_origin:].index if s + pd.DateOffset(months=h) <= t]
        fc_now = self._sarima_fc(df, t, h)
        rows, r = [], []
        for s in origins:
            f = self._sarima_fc(df, s, h)
            rows.append(pd.concat([X.loc[s], pd.Series({"sarima_fc": f})]))
            r.append(df.at[s + pd.DateOffset(months=h), Y] - f)
        Xtr = pd.DataFrame(rows).astype(float)
        ok = Xtr.notna().all(axis=1).values
        model = XGBRegressor(random_state=config.SEED, n_jobs=2, verbosity=0, **self.xgb_params)
        model.fit(Xtr[ok], np.asarray(r)[ok])
        x_now = pd.concat([X.loc[t], pd.Series({"sarima_fc": fc_now})]).to_frame().T.astype(float)
        return fc_now + float(model.predict(x_now[Xtr.columns])[0])

    def describe(self):
        return f"SARIMA {self.sarima.describe()}; XGB on out-of-sample errors {self.xgb_params}"


ALL_MODELS = [Naive, SeasonalBenchmark, ARDirect, AtkesonOhanian, UCSV, ARIMA, SARIMA, MoMSARIMA, SARIMAXModel, VARModel,
              RidgeModel, LASSOModel, RandomForest, XGBoost, LSTM, Hybrid]
