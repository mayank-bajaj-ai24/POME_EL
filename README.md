# POME: Forecasting India's CPI inflation with statistical, machine-learning and hybrid models (v3)

This version merges the team member's parallel v3 (UCSV, Atkeson-Ohanian, AR on changes, four
combinations, nested Clark-West pairs, Holm, volatility regimes, fixed-SARIMA check). Model set frozen.

Code for the paper *"Base Effects, Not Algorithms: Do Machine Learning Models Forecast India's CPI
Inflation Better than Classical Time-Series Models?"* (target journal: *Journal of Forecasting*, Wiley).

## Setup (once)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Run everything

```powershell
.venv\Scripts\python run_all.py --skip-download
.venv\Scripts\python -m src.tables          # LaTeX tables for the paper, from results/*.csv
```

The full run takes roughly 60-90 minutes on a laptop: the main evaluation about 20 minutes, the
robustness step (which re-runs many models with yearly re-tuning) most of the rest. Drop
`--skip-download` to download fresh data. All settings are in [config.py](config.py).

## Pipeline

| Step | Script | What it does | Output |
|---|---|---|---|
| 1 | `src/fetch_data.py` | CPI, food CPI, IIP (MoSPI API); Brent, INR/USD (FRED); repo rate from `data/raw/repo_rate_decisions.csv` | `data/raw/raw_monthly.csv` |
| 2 | `src/prepare.py` | YoY rates, month-on-month CPI, IIP dated by its publication lag, ADF/KPSS, base-effect features | `data/processed/dataset.csv`, `results/adf_tests.csv` |
| 3 | `src/evaluate.py` | Expanding-window forecasts at 1, 3, 6 months with yearly re-tuning; combinations; RMSE/MAE; DM (+Holm) and Clark-West tests; Model Confidence Set; interval coverage and scores; three regime rules | `forecasts.csv`, `intervals.csv`, `metrics_*.csv`, `tests.csv`, `cw_nested.csv`, `mcs.csv`, `interval_metrics.csv`, `model_settings.csv` |
| 4 | `src/robustness.py` | ML ablation (A/B/C/D designs), regularized trees, IIP lag 0 and 2, fixed SARIMA order, 69-month rolling window, sub-samples, diagnostics | `robustness_*.csv`, `diagnostics.csv`, `forecasts_robustness.csv` |
| 5 | `src/explain.py` | SHAP for Random Forest and XGBoost (rolling refits and full sample) | `shap_importance*.csv`, figures |
| 6 | `src/figures.py` | Paper figures | `results/figures/*.png` |
| 7 | `src/tables.py` | LaTeX tables | `paper/tables/*.tex` |

## Models

* **Benchmarks:** random walk; **seasonal benchmark** (known part of the 12-month window + same-calendar-month
  average monthly rates; no parameters); AR on changes (BIC; nests the random walk); Atkeson-Ohanian
  (12-month mean); UCSV (Stock-Watson, particle filter).
* **Statistical:** ARIMA(p,1,q), SARIMA(p,1,q)(P,0,Q)<sub>12</sub>, **MoM-SARIMA** (seasonal ARMA on
  month-on-month inflation, aggregated to YoY), SARIMAX (predictors lagged h), VAR.
* **ML:** Ridge, LASSO, Random Forest, XGBoost (32 features incl. base effects, target = change in inflation,
  4-fold time-series CV), LSTM (sequence of inflation, MoM inflation and predictors; 3 seeds).
* **Hybrid:** SARIMA + XGBoost trained on SARIMA's genuine out-of-sample errors.
* **Combinations:** mean, median, trimmed mean of the statistical and ML forecasts; SARIMA 50/50 with the ML mean.

## Design choices (do not undo)

* **No look-ahead.** Every model is re-estimated at every origin with data up to the origin. Orders and
  hyper-parameters are re-selected every December (and at each horizon's first origin) with past data only.
* **IIP is dated one month late** (`config.IIP_PUBLICATION_LAG = 1`): it was published 42 days after the
  reference month until March 2025 (28 days since), after the CPI release that defines the forecast date.
* **Base effects.** YoY inflation = sum of the last 12 month-on-month log changes (exact identity, checked
  in `prepare`). The ML models must see the months leaving the window.
* **Tests.** DM (HLN-corrected) for non-nested pairs; Clark-West for nested pairs (vs random walk; hybrid vs
  SARIMA); Model Confidence Set for the whole set.
* **Regimes** are defined by the RBI 2-6% tolerance band; the old hand-picked episodes are a robustness check.
* **ARMA fits keep `enforce_stationarity=True`** (unconstrained fits explode at some origins).
* **Repo rate and SHAP:** the RBI reacts to inflation, so repo-rate importance is not causal.

## Data notes

* Repo-rate dates are verified against RBI tables and press releases: see `data/raw/repo_rate_sources.md`.
* Headline CPI for April-May 2020 was imputed by MoSPI; a robustness check drops these months.
* M3 (optional): save monthly M3 from RBI DBIE as `data/raw/m3_manual.csv` (`date,m3`); it is picked up
  automatically.
