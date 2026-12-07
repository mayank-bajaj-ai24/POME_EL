"""Step 3 - pseudo-out-of-sample evaluation (v3).

For every horizon h and every target month T in [TEST_START, END]:
    origin t = T - h. Every model is re-estimated on data up to t only and
    forecasts T (expanding window). Orders and hyper-parameters are
    re-selected at the first origin of each horizon and then every December,
    each time with data up to that origin only.

Outputs (results/):
    forecasts.csv           every point forecast
    intervals.csv           80% / 95% intervals for the models that give them
    interval_metrics.csv    coverage, width and interval score
    metrics_overall.csv     RMSE / MAE / relative RMSE per model and horizon
    metrics_by_regime.csv   same, inside vs outside the RBI 2-6% band, and
                            in the hand-picked volatile episodes (v2 definition)
    tests.csv               Diebold-Mariano and Clark-West tests (+ Holm for ML vs SARIMA)
    cw_nested.csv           Clark-West for nested pairs (ARIMA<SARIMA<SARIMAX, SARIMA<Hybrid)
    mcs.csv                 Model Confidence Set (Hansen, Lunde & Nason 2011)
    model_settings.csv      orders / hyper-parameters at every tuning date

Run:  python -m src.evaluate
"""
import time

import numpy as np
import pandas as pd
from scipy import stats

import config
from src.models import ALL_MODELS

Y = config.TARGET
BENCH_RW, BENCH_SEAS = "Random walk", "Seasonal benchmark"


# ---------------------------------------------------------------------------
# Rolling forecasts
# ---------------------------------------------------------------------------
def tuning_points(origins):
    first = origins[0]
    return {first} | {o for o in origins if o.month == config.RETUNE_MONTH and o > first}


def rolling_forecasts(df, model_classes=ALL_MODELS, window=None, verbose=True, combine=True):
    """window=None: expanding window. window=k: only the last k months are
    used for estimation and tuning (fixed-length rolling window)."""
    targets = df.loc[config.TEST_START:config.END].index
    rows, ivals, settings = [], [], []
    for h in config.HORIZONS:
        models = [M() for M in model_classes]
        origins = [T - pd.DateOffset(months=h) for T in targets]
        tune_at = tuning_points(origins)
        t0 = time.time()
        for i, (T, origin) in enumerate(zip(targets, origins)):
            hist = df.loc[:origin]
            if window:
                hist = hist.iloc[-window:]
            if origin in tune_at:
                for m in models:
                    m.tune(hist, [h])
                    desc = m.describe() if hasattr(m, "describe") else ""
                    settings.append({"model": m.name, "family": m.family, "horizon": h,
                                     "tuning_origin": origin.strftime("%Y-%m"), "settings": desc})
            for m in models:
                if getattr(m, "predict", None):
                    p = m.predict(hist, h)
                    f = p["mean"]
                    ivals.append({"model": m.name, "horizon": h, "target_month": T,
                                  "actual": df.at[T, Y], **p})
                else:
                    f = m.forecast(hist, h)
                rows.append({"model": m.name, "family": m.family, "horizon": h, "origin": origin,
                             "target_month": T, "actual": df.at[T, Y], "forecast": f})
            if verbose and (i + 1) % 12 == 0:
                print(f"  h={h}: {i + 1}/{len(targets)} target months ({time.time() - t0:.0f}s)", flush=True)
    fc = pd.DataFrame(rows)
    if combine:
        fc = add_combinations(fc)
    return fc, pd.DataFrame(ivals), pd.DataFrame(settings)


ML_MODELS = ["Ridge", "LASSO", "Random Forest", "XGBoost", "LSTM"]


def add_combinations(fc):
    """Equal-weight combinations of the single statistical and ML models
    (benchmarks and the hybrid excluded): mean, median, trimmed mean (highest
    and lowest forecast dropped), and SARIMA 50/50 with the mean of the five ML
    models (the ML mean, not the best ML model, which would be picked with
    hindsight)."""
    keys = ["horizon", "origin", "target_month", "actual"]
    single = fc[fc["family"].isin(["Statistical", "ML"])]
    if single.empty:
        return fc
    g = single.groupby(keys)["forecast"]
    combos = {"Combination (mean)": g.mean(), "Combination (median)": g.median(),
              "Combination (trimmed mean)": g.apply(lambda s: np.sort(s.values)[1:-1].mean())}
    if "SARIMA" in set(fc.model):
        sar = fc[fc.model == "SARIMA"].set_index(keys)["forecast"]
        ml = fc[fc.model.isin(ML_MODELS)].groupby(keys)["forecast"].mean()
        combos["SARIMA + ML mean (50/50)"] = 0.5 * sar + 0.5 * ml
    parts = []
    for name, ser in combos.items():
        c = ser.rename("forecast").reset_index()
        c["model"], c["family"] = name, "Combination"
        parts.append(c[fc.columns])
    return pd.concat([fc] + parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Accuracy metrics
# ---------------------------------------------------------------------------
def band_regime(actual):
    lo, hi = config.TOLERANCE_BAND
    return "Inside 2-6% band" if lo <= actual <= hi else "Outside band"


def episode_regime(month):
    for start, end in config.VOLATILE_PERIODS:
        if pd.Timestamp(start) <= month <= pd.Timestamp(end):
            return "Volatile episodes"
    return "Other months"


def metrics(g):
    e = g["actual"] - g["forecast"]
    return pd.Series({"RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)), "n": len(g)})


def volatility_regime(df):
    """Target month is 'High volatility' if the SD of the monthly change in
    YoY inflation over the 12 months ending in it is above its median over the
    test period (rule taken from the team member's v3)."""
    test = df.loc[config.TEST_START:config.END].index
    vol = df[Y].diff().rolling(12).std().loc[test]
    return pd.Series(np.where(vol > vol.median(), "High volatility", "Low volatility"), index=test)


def metric_tables(fc, df=None):
    fc = fc.copy()
    overall = (fc.groupby(["horizon", "model", "family"]).apply(metrics, include_groups=False)
               .reset_index().sort_values(["horizon", "RMSE"]))
    for bench, col in [(BENCH_RW, "rel_RMSE_RW"), (BENCH_SEAS, "rel_RMSE_seasonal")]:
        b = overall[overall["model"] == bench].set_index("horizon")["RMSE"]
        overall[col] = overall["RMSE"] / overall["horizon"].map(b)
    parts = []
    for scheme, fn in [("band", lambda d: d["actual"].map(band_regime)),
                       ("episodes", lambda d: d["target_month"].map(episode_regime))]:
        d = fc.assign(regime=fn(fc), scheme=scheme)
        parts.append(d.groupby(["scheme", "regime", "horizon", "model", "family"])
                     .apply(metrics, include_groups=False).reset_index())
    if df is not None:
        vr = volatility_regime(df)
        d = fc.assign(regime=fc["target_month"].map(vr), scheme="volatility")
        parts.append(d.groupby(["scheme", "regime", "horizon", "model", "family"])
                     .apply(metrics, include_groups=False).reset_index())
    by_regime = pd.concat(parts).sort_values(["scheme", "regime", "horizon", "RMSE"])
    return overall.round(4), by_regime.round(4)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def _lrv(d, h):
    """Long-run variance of the mean of d, autocovariances up to lag h-1."""
    n, m = len(d), d.mean()
    g = [np.mean((d[k:] - m) * (d[:n - k] - m)) for k in range(h)]
    v = (g[0] + 2 * sum(g[1:])) / n
    return v if v > 0 else g[0] / n


def dm_test(e1, e2, h):
    """Diebold-Mariano, squared-error loss, HLN correction, t(n-1).
    H0: equal accuracy. Negative statistic -> model 1 more accurate."""
    d = np.asarray(e1) ** 2 - np.asarray(e2) ** 2
    n = len(d)
    stat = d.mean() / np.sqrt(_lrv(d, h)) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1)


def clark_west(e_small, e_big, f_small, f_big, h):
    """Clark-West (2007) test for nested models. H0: equal accuracy;
    H1: the larger model is more accurate. One-sided p-value; positive
    statistic favours the larger model."""
    e_small, e_big = np.asarray(e_small), np.asarray(e_big)
    adj = (np.asarray(f_small) - np.asarray(f_big)) ** 2
    d = e_small ** 2 - (e_big ** 2 - adj)
    stat = d.mean() / np.sqrt(_lrv(d, h))
    return stat, stats.norm.sf(stat)


def test_tables(fc):
    rows = []
    for h in config.HORIZONS:
        sub = fc[fc["horizon"] == h]
        F = sub.pivot(index="target_month", columns="model", values="forecast")
        a = sub.groupby("target_month")["actual"].first()
        E = F.rsub(a, axis=0)
        for m in F.columns:
            r = {"horizon": h, "model": m}
            if m != BENCH_RW:
                r["DM_vs_RW"], r["p_DM_vs_RW"] = dm_test(E[m], E[BENCH_RW], h)
                r["CW_vs_RW"], r["p_CW_vs_RW"] = clark_west(E[BENCH_RW], E[m], F[BENCH_RW], F[m], h)
            if m != BENCH_SEAS:
                r["DM_vs_seasonal"], r["p_DM_vs_seasonal"] = dm_test(E[m], E[BENCH_SEAS], h)
            for ref in ("SARIMA", "MoM-SARIMA"):
                if m != ref and ref in F:
                    r[f"DM_vs_{ref}"], r[f"p_DM_vs_{ref}"] = dm_test(E[m], E[ref], h)
            rows.append(r)
    out = pd.DataFrame(rows)
    # Holm (1979) adjustment of the DM p-values of the five ML models vs SARIMA
    out["p_holm_ML_vs_SARIMA"] = np.nan
    for h in config.HORIZONS:
        k = (out.horizon == h) & out.model.isin(ML_MODELS)
        out.loc[k, "p_holm_ML_vs_SARIMA"] = holm(out.loc[k, "p_DM_vs_SARIMA"].values)
    return out.round(4)


# Nested pairs (small, large) for Clark-West, besides "random walk vs every model"
NESTED = [("ARIMA", "SARIMA"), ("SARIMA", "SARIMAX"), ("SARIMA", "Hybrid (SARIMA+XGB)")]


def holm(p):
    """Holm (1979) step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def cw_nested_table(fc):
    rows = []
    for h in config.HORIZONS:
        sub = fc[fc["horizon"] == h]
        F = sub.pivot(index="target_month", columns="model", values="forecast")
        a = sub.groupby("target_month")["actual"].first()
        E = F.rsub(a, axis=0)
        for small, large in NESTED:
            if small in F and large in F:
                st, p = clark_west(E[small], E[large], F[small], F[large], h)
                rows.append({"horizon": h, "small": small, "large": large, "CW": st, "p_value": p})
    return pd.DataFrame(rows).round(4)


def mcs_table(fc):
    """Model Confidence Set on squared errors, per horizon (range statistic,
    stationary block bootstrap)."""
    from arch.bootstrap import MCS
    rows = []
    for h in config.HORIZONS:
        sub = fc[fc["horizon"] == h]
        F = sub.pivot(index="target_month", columns="model", values="forecast")
        a = sub.groupby("target_month")["actual"].first()
        L = F.rsub(a, axis=0) ** 2
        mcs = MCS(L, size=config.MCS_ALPHA, reps=config.MCS_REPS, block_size=config.MCS_BLOCK,
                  method="R", bootstrap="stationary", seed=config.SEED)
        mcs.compute()
        pv = mcs.pvalues["Pvalue"]
        for m in L.columns:
            rows.append({"horizon": h, "model": m, "mcs_pvalue": float(pv[m]),
                         "in_MCS_90": bool(m in mcs.included),
                         "in_MCS_75": bool(pv[m] >= 0.25)})
    return pd.DataFrame(rows).sort_values(["horizon", "mcs_pvalue"], ascending=[True, False]).round(4)


def interval_metrics(iv):
    """Empirical coverage, mean width and the interval score of Gneiting &
    Raftery (2007) (lower is better) for the 80% and 95% intervals."""
    rows = []
    for (m, h), g in iv.groupby(["model", "horizon"]):
        r = {"model": m, "horizon": h, "n": len(g)}
        for lev in config.INTERVAL_LEVELS:
            k, a = int(lev * 100), 1 - lev
            lo, hi, y = g[f"lo{k}"], g[f"hi{k}"], g["actual"]
            r[f"coverage{k}"] = ((y >= lo) & (y <= hi)).mean()
            r[f"width{k}"] = (hi - lo).mean()
            r[f"score{k}"] = ((hi - lo) + 2 / a * (lo - y) * (y < lo) + 2 / a * (y - hi) * (y > hi)).mean()
        rows.append(r)
    return pd.DataFrame(rows).sort_values(["horizon", "score80"]).round(4)


def tables_only():
    """Recompute every table from results/forecasts.csv and intervals.csv."""
    fc = pd.read_csv(config.RESULTS_DIR / "forecasts.csv", parse_dates=["origin", "target_month"])
    iv = pd.read_csv(config.RESULTS_DIR / "intervals.csv", parse_dates=["target_month"])
    df = pd.read_csv(config.PROCESSED_DIR / "dataset.csv", index_col=0, parse_dates=True)
    overall, by_regime = metric_tables(fc, df)
    overall.to_csv(config.RESULTS_DIR / "metrics_overall.csv", index=False)
    by_regime.to_csv(config.RESULTS_DIR / "metrics_by_regime.csv", index=False)
    test_tables(fc).to_csv(config.RESULTS_DIR / "tests.csv", index=False)
    cw_nested_table(fc).to_csv(config.RESULTS_DIR / "cw_nested.csv", index=False)
    mcs_table(fc).to_csv(config.RESULTS_DIR / "mcs.csv", index=False)
    interval_metrics(iv).to_csv(config.RESULTS_DIR / "interval_metrics.csv", index=False)


def main():
    df = pd.read_csv(config.PROCESSED_DIR / "dataset.csv", index_col=0, parse_dates=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("Rolling forecasts (re-tuned every December) ...")
    fc, iv, settings = rolling_forecasts(df)
    fc.to_csv(config.RESULTS_DIR / "forecasts.csv", index=False)
    iv.to_csv(config.RESULTS_DIR / "intervals.csv", index=False)
    settings.to_csv(config.RESULTS_DIR / "model_settings.csv", index=False)

    overall, by_regime = metric_tables(fc, df)
    overall.to_csv(config.RESULTS_DIR / "metrics_overall.csv", index=False)
    by_regime.to_csv(config.RESULTS_DIR / "metrics_by_regime.csv", index=False)
    tests = test_tables(fc)
    tests.to_csv(config.RESULTS_DIR / "tests.csv", index=False)
    cw_nested_table(fc).to_csv(config.RESULTS_DIR / "cw_nested.csv", index=False)
    mcs = mcs_table(fc)
    mcs.to_csv(config.RESULTS_DIR / "mcs.csv", index=False)
    im = interval_metrics(iv)
    im.to_csv(config.RESULTS_DIR / "interval_metrics.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nOut-of-sample accuracy:\n" + overall.to_string(index=False))
    print("\nTests:\n" + tests.to_string(index=False))
    print("\nModel Confidence Set:\n" + mcs.to_string(index=False))
    print("\nIntervals:\n" + im.to_string(index=False))


if __name__ == "__main__":
    main()
