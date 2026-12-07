"""Step 4 - robustness checks and diagnostics (run after src.evaluate).

1. Ablation of the ML design. Ridge, LASSO, Random Forest and XGBoost are
   re-run in the same rolling design with
      A  v2 design: 26 lag features, target = level of inflation
      B  26 features + base-effect features, target = level
      D  26 lag features, target = change in inflation
   The main run (C) uses base-effect features and the change target.
2. Regularized tree models with settings fixed in advance (not tuned).
3. IIP timing: ML models and SARIMAX re-run with IIP dated at its reference
   month (no lag, as in v2) and with a two-month lag (team member's choice).
   Also a fixed simple SARIMA(0,1,1)(1,0,0)12 order.
4. Fixed-length rolling window (69 months, the size of the first training
   sample) instead of an expanding window, for the main models.
5. Sub-samples of the main forecasts: later test starts, excluding COVID
   months, excluding the months with imputed CPI.
6. Diagnostics: in-sample vs out-of-sample RMSE, forecast bias, forecast spread.

Outputs (results/): robustness_ablation.csv, robustness_checks.csv,
    robustness_subsamples.csv, diagnostics.csv, forecasts_robustness.csv

Run:  python -m src.robustness
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

import config
from src.evaluate import BENCH_RW, BENCH_SEAS, dm_test, rolling_forecasts
from src.models import (ARDirect, LASSOModel, MoMSARIMA, Naive, RandomForest, RidgeModel,
                        SARIMA, SARIMAXModel, SeasonalBenchmark, XGBoost, _MLModel)
from src.prepare import build_dataset

Y = config.TARGET
ML = [RidgeModel, LASSOModel, RandomForest, XGBoost]


def _variant(M, base, target, tag):
    return lambda: M(base=base, target=target, suffix=f" [{tag}]")


class SARIMASimple(SARIMA):
    """SARIMA with a fixed simple order (team member's design F): checks that
    results do not hinge on the AIC-selected order, which changes over time."""
    name = "SARIMA (0,1,1)(1,0,0)12 fixed"

    def tune(self, df, horizons=None):
        self.order, self.seasonal_order = (0, 1, 1), (1, 0, 0, 12)

    predict = None


class _Fixed(_MLModel):
    fixed: dict = {}

    def tune(self, df, horizons=None):
        for h in horizons or config.HORIZONS:
            self.params[h] = dict(self.fixed)


class RandomForestReg(_Fixed):
    name = "Random Forest (reg.)"
    fixed = {"max_depth": 3, "min_samples_leaf": 8, "max_features": 0.33}

    def _make(self, **p):
        return RandomForestRegressor(n_estimators=300, random_state=config.SEED, n_jobs=-1, **p)


class XGBoostReg(_Fixed):
    name = "XGBoost (reg.)"
    fixed = {"max_depth": 1, "learning_rate": 0.03, "n_estimators": 150}

    def _make(self, **p):
        return XGBRegressor(min_child_weight=5, subsample=0.7, colsample_bytree=0.5, reg_lambda=10,
                            random_state=config.SEED, n_jobs=2, verbosity=0, **p)


def bias_test(e, h):
    """Mean error and p-value for H0: mean error = 0 (variance allows for
    autocorrelation up to lag h-1, HLN-type correction, t(n-1))."""
    e = np.asarray(e)
    n, m = len(e), e.mean()
    g = [np.mean((e[k:] - m) * (e[:n - k] - m)) for k in range(h)]
    var = (g[0] + 2 * sum(g[1:])) / n
    var = var if var > 0 else g[0] / n
    t = m / np.sqrt(var) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return m, 2 * stats.t.sf(abs(t), df=n - 1)


def summarize(fc, main, label):
    """RMSE of every model in fc, relative RMSE and DM test vs the seasonal
    benchmark of the main run (same target months)."""
    rows = []
    for (m, h), g in fc.groupby(["model", "horizon"]):
        b = main[(main.model == BENCH_SEAS) & (main.horizon == h)].set_index("target_month")
        g = g.set_index("target_month")
        e, eb = g["actual"] - g["forecast"], (b["actual"] - b["forecast"]).loc[g.index]
        s, p = dm_test(e.values, eb.values, h)
        rows.append({"check": label, "model": m, "horizon": h, "n": len(g),
                     "RMSE": np.sqrt(np.mean(e ** 2)), "rel_RMSE_seasonal": np.sqrt(np.mean(e ** 2)) /
                     np.sqrt(np.mean(eb ** 2)), "DM_vs_seasonal": s, "p_vs_seasonal": p})
    return rows


def main():
    df = pd.read_csv(config.PROCESSED_DIR / "dataset.csv", index_col=0, parse_dates=True)
    main_fc = pd.read_csv(config.RESULTS_DIR / "forecasts.csv", parse_dates=["origin", "target_month"])
    all_fc = []

    # 1. Ablation ---------------------------------------------------------------
    print("1. Ablation of the ML design ...", flush=True)
    variants = [_variant(M, False, "level", "A") for M in ML] + \
               [_variant(M, True, "level", "B") for M in ML] + \
               [_variant(M, False, "change", "D") for M in ML]
    fc_ab, _, _ = rolling_forecasts(df, variants, verbose=False, combine=False)
    all_fc.append(fc_ab.assign(check="ablation"))
    main_ml = main_fc[main_fc.model.isin([M.name for M in ML])].copy()
    main_ml["model"] = main_ml["model"] + " [C]"
    abl = pd.DataFrame(summarize(pd.concat([fc_ab, main_ml]), main_fc, "ablation"))
    abl["model_base"] = abl["model"].str.replace(r" \[.\]$", "", regex=True)
    abl["variant"] = abl["model"].str.extract(r"\[(.)\]$")[0]
    abl = abl.sort_values(["model_base", "horizon", "variant"])
    abl.round(4).to_csv(config.RESULTS_DIR / "robustness_ablation.csv", index=False)
    print(abl.pivot_table(index=["model_base", "variant"], columns="horizon", values="RMSE").round(3))

    checks = []
    # 2. Regularized trees ------------------------------------------------------
    print("2. Regularized trees ...", flush=True)
    fc_reg, _, _ = rolling_forecasts(df, [RandomForestReg, XGBoostReg], verbose=False, combine=False)
    all_fc.append(fc_reg.assign(check="regularized"))
    checks += summarize(fc_reg, main_fc, "Regularized trees (fixed settings)")

    # 3. IIP timing: no publication lag (v2) and a two-month lag ----------------
    lag0 = config.IIP_PUBLICATION_LAG
    for lag, label in [(0, "IIP without publication lag"), (2, "IIP lagged two months")]:
        print(f"3. {label} ...", flush=True)
        config.IIP_PUBLICATION_LAG = lag
        dfl = build_dataset()
        config.IIP_PUBLICATION_LAG = lag0
        dfl = dfl.loc[max(dfl.index[0], df.index[0]):]
        fc_iip, _, _ = rolling_forecasts(dfl, [SARIMAXModel, LASSOModel, XGBoost], verbose=False, combine=False)
        all_fc.append(fc_iip.assign(check=f"iip_lag{lag}"))
        checks += summarize(fc_iip, main_fc, label)

    # 3b. Fixed simple SARIMA order ----------------------------------------------
    print("3b. Fixed SARIMA(0,1,1)(1,0,0)12 ...", flush=True)
    fc_fix, _, _ = rolling_forecasts(df, [SARIMASimple], verbose=False, combine=False)
    all_fc.append(fc_fix.assign(check="sarima_fixed"))
    checks += summarize(fc_fix, main_fc, "Fixed SARIMA order (0,1,1)(1,0,0)12")

    # 4. Rolling window -----------------------------------------------------------
    print("4. Fixed 69-month rolling window ...", flush=True)
    fc_rw, _, _ = rolling_forecasts(df, [Naive, SeasonalBenchmark, ARDirect, SARIMA, MoMSARIMA,
                                         LASSOModel, XGBoost], window=69, verbose=False, combine=False)
    all_fc.append(fc_rw.assign(check="rolling_window"))
    checks += summarize(fc_rw, main_fc, "Rolling window (69 months)")
    pd.DataFrame(checks).round(4).to_csv(config.RESULTS_DIR / "robustness_checks.csv", index=False)
    pd.concat(all_fc).to_csv(config.RESULTS_DIR / "forecasts_robustness.csv", index=False)

    # 5. Sub-samples of the main forecasts -------------------------------------
    subs = {
        "Test from 2020-01": main_fc.target_month >= "2020-01-01",
        "Test from 2021-01": main_fc.target_month >= "2021-01-01",
        "Test from 2023-01": main_fc.target_month >= "2023-01-01",
        "Excluding COVID (2020-03 to 2021-12)": ~main_fc.target_month.between("2020-03-01", "2021-12-01"),
        "Excluding imputed CPI (2020-04, 2020-05)":
            ~main_fc.target_month.dt.strftime("%Y-%m").isin(config.IMPUTED_CPI_MONTHS),
    }
    sub_rows = []
    for label, mask in subs.items():
        sub_rows += summarize(main_fc[mask], main_fc[mask], label)
    pd.DataFrame(sub_rows).round(4).to_csv(config.RESULTS_DIR / "robustness_subsamples.csv", index=False)

    # 6. Diagnostics -------------------------------------------------------------
    print("6. Diagnostics ...", flush=True)
    fc = pd.concat([main_fc, fc_reg], ignore_index=True)
    targets = df.loc[config.TEST_START:config.END].index
    sd_actual = df.loc[targets, Y].std()
    initial = df.loc[:pd.Timestamp(config.TEST_START) - pd.offsets.MonthBegin(1)]
    diag = []
    for h in config.HORIZONS:
        init_h = initial.loc[:pd.Timestamp(config.TEST_START) - pd.DateOffset(months=h)]
        train_rmse = {}
        for M in ML + [RandomForestReg, XGBoostReg]:
            m = M()
            m.tune(init_h, [h])
            fitted, X, y = m.fit_full(init_h, h)
            train_rmse[m.name] = np.sqrt(np.mean((y - fitted.predict(X)) ** 2))
        for name, g in fc[fc.horizon == h].groupby("model"):
            e = (g["actual"] - g["forecast"]).values
            mean_e, p = bias_test(e, h)
            test = np.sqrt(np.mean(e ** 2))
            tr = train_rmse.get(name, np.nan)
            diag.append({"model": name, "horizon": h, "train_RMSE": tr, "test_RMSE": test,
                         "test_over_train": test / tr if tr > 1e-3 else np.nan,
                         "mean_error": mean_e, "bias_p_value": p,
                         "sd_forecast": g["forecast"].std(), "sd_actual": sd_actual})
    diag = pd.DataFrame(diag).round(4)
    diag.to_csv(config.RESULTS_DIR / "diagnostics.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(checks).round(3).to_string(index=False))
    print(diag.to_string(index=False))


if __name__ == "__main__":
    main()
