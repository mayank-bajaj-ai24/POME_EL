"""Step 2 - turn raw series into the modelling dataset.

* Converts indices/levels to year-on-year % changes, so every variable is a
  rate comparable with CPI inflation.
* Adds month-on-month CPI inflation (100 x change in log index). Year-on-year
  inflation is exactly the sum of the last 12 month-on-month rates, which is
  what makes base effects predictable (see `seasonal_benchmark`).
* Dates IIP growth by its publication lag (config.IIP_PUBLICATION_LAG), so a
  forecast made at origin t only uses IIP data that had been released.
* Runs ADF and KPSS tests (results/adf_tests.csv).
* Builds the lagged and base-effect features for the ML models.

Run:  python -m src.prepare
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

warnings.filterwarnings("ignore", message=".*p-value is (greater|smaller) than.*")

import config

Y, MOM = config.TARGET, config.MOM


def yoy(series):
    return series.pct_change(12, fill_method=None) * 100


def build_dataset():
    raw = pd.read_csv(config.RAW_DIR / "raw_monthly.csv", index_col="date", parse_dates=True)
    df = pd.DataFrame(index=raw.index)
    df[Y] = yoy(raw["cpi_index"])                       # target
    df[MOM] = 100 * np.log(raw["cpi_index"]).diff()      # month-on-month, log %
    df["food_inflation"] = yoy(raw["food_index"])
    df["oil_yoy"] = yoy(raw["brent_usd"])               # cost-push channel
    df["inr_usd_yoy"] = yoy(raw["inr_per_usd"])         # + = rupee depreciation
    # IIP is published with a lag: the value usable at origin t is for t-1.
    df["iip_growth"] = yoy(raw["iip_index"]).shift(config.IIP_PUBLICATION_LAG)
    df["repo_rate"] = raw["repo_rate"]                  # monetary policy
    if "m3" in raw:
        df["m3_growth"] = yoy(raw["m3"])
    df = df.loc[config.START:config.END]
    return df.dropna()


def adf_table(df):
    """ADF (H0: unit root) and KPSS (H0: stationary) side by side. KPSS p-values
    are reported by statsmodels only within [0.01, 0.10]."""
    rows = []
    for col in df.columns:
        stat, p, lags, nobs, crit, _ = adfuller(df[col].dropna(), autolag="AIC", result_object=False)
        k_stat, k_p, _, _ = kpss(df[col].dropna(), regression="c", nlags="auto")
        rows.append({"variable": col, "adf_stat": round(stat, 3), "p_value": round(p, 4),
                     "lags": lags, "crit_5pct": round(crit["5%"], 3),
                     "stationary_at_5pct": p < 0.05,
                     "kpss_stat": round(k_stat, 3), "kpss_p_value": round(k_p, 3),
                     "kpss_stationary_at_5pct": k_p >= 0.05})
    return pd.DataFrame(rows)


def predictors(df):
    """Economic predictors present in df (the target and its MoM version excluded)."""
    extra = ["m3_growth"] if "m3_growth" in df.columns else []
    return [c for c in config.PREDICTORS + extra if c in df.columns]


# -----------------------------------------------------------------------------
# Base effects
# -----------------------------------------------------------------------------
def seasonal_means(mom):
    """For every month t, the average month-on-month inflation of each calendar
    month (columns 1..12) over all years up to and including t."""
    out = {}
    for m in range(1, 13):
        s = mom.where(mom.index.month == m)
        out[m] = s.expanding().mean()
    return pd.DataFrame(out, index=mom.index)


def base_effect_parts(df, h):
    """Per origin t (rows of df), using data up to t only:
        known   = sum of the 12-h month-on-month rates that stay in the
                  year-on-year window of month t+h  (t+h-11 .. t)
        drop    = sum of the h rates that leave the window (t+h-12 .. t-11):
                  the 'base effect'
        season  = seasonal-mean guess of the h rates that enter it (t+1 .. t+h)
    """
    mom = df[MOM]
    sm = seasonal_means(mom)
    known = mom.rolling(12 - h).sum() if h < 12 else pd.Series(0.0, index=mom.index)
    drop = sum(mom.shift(12 - j) for j in range(1, h + 1))
    season = pd.Series(np.nan, index=mom.index)
    months = mom.index.month.values
    for i in range(len(mom)):
        season.iloc[i] = sum(sm.iloc[i][(months[i] - 1 + j) % 12 + 1] for j in range(1, h + 1))
    return known, drop, season


def seasonal_benchmark(df, h):
    """Year-on-year inflation h months ahead implied by the known part of the
    12-month window plus seasonal-mean month-on-month rates for the months
    still to come. No parameters are estimated. Returns a Series over origins."""
    known, _, season = base_effect_parts(df, h)
    return 100 * (np.exp((known + season) / 100) - 1)


# -----------------------------------------------------------------------------
# Supervised tables for the ML models
# -----------------------------------------------------------------------------
def make_supervised(df, h, base=True, target="change"):
    """Rows = forecast origins t. Features use data up to t; target is
    y(t+h) (target='level') or y(t+h) - y(t) (target='change').

    base=False reproduces the v2 feature set (26 features: lags of
    inflation and of the five predictors). base=True adds recent
    month-on-month inflation and three base-effect features."""
    feats = {}
    for lag in config.TARGET_LAGS:
        feats[f"{Y}_lag{lag}"] = df[Y].shift(lag)
    for col in predictors(df):
        for lag in config.PREDICTOR_LAGS:
            feats[f"{col}_lag{lag}"] = df[col].shift(lag)
    if base:
        for lag in config.MOM_LAGS:
            feats[f"{MOM}_lag{lag}"] = df[MOM].shift(lag)
        known, drop, season = base_effect_parts(df, h)
        feats["base_drop"] = drop
        feats["base_season"] = season
        feats["base_bench_change"] = 100 * (np.exp((known + season) / 100) - 1) - df[Y]
    X = pd.DataFrame(feats, index=df.index)
    y = df[Y].shift(-h)
    if target == "change":
        y = y - df[Y]
    return X, y.rename("target")


def main():
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    df.to_csv(config.PROCESSED_DIR / "dataset.csv")
    adf = adf_table(df)
    adf.to_csv(config.RESULTS_DIR / "adf_tests.csv", index=False)
    print(f"Dataset: {len(df)} months, {df.index.min():%Y-%m} to {df.index.max():%Y-%m}")
    print(df.describe().T.round(2).to_string())
    print("\nADF / KPSS tests:\n" + adf.to_string(index=False))


if __name__ == "__main__":
    main()
