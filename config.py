"""Central settings for the POME inflation-forecasting study (v3).

Change values here rather than inside the scripts, so every model uses the
same data window, horizons and evaluation design.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

# ---- Study period -----------------------------------------------------------
START = "2013-01"          # first month considered (rows with missing data are dropped)
END = "2025-12"            # last month of CPI base 2012 = 100

# ---- Forecast design --------------------------------------------------------
HORIZONS = [1, 3, 6]       # months ahead
# First *target* month of the expanding-window evaluation. Every horizon is
# scored on the same target months TEST_START..END.
TEST_START = "2019-01"
# Hyper-parameters and model orders are re-selected once a year (each
# December) using only data up to that forecast origin, plus once at the
# first origin of each horizon. The LSTM is tuned once (cost).
RETUNE_MONTH = 12

# ---- Real-time availability --------------------------------------------------
# CPI for month t is released around the 12th of month t+1, together with the
# food index. Brent and INR/USD monthly averages and the repo rate are known at
# the end of month t. IIP is released later (about four to six weeks after the
# month ends) and is revised, so at the time CPI(t) is published the latest
# IIP available is for month t-1. The dataset therefore dates IIP growth one
# month later than the reference month.
IIP_PUBLICATION_LAG = 1

# MoSPI imputed parts of the CPI for April and May 2020 (lockdown); these
# target months are excluded in a robustness check.
IMPUTED_CPI_MONTHS = ["2020-04", "2020-05"]

# ---- Regimes -----------------------------------------------------------------
# Primary, rule-based: a target month is "Outside band" if actual CPI inflation
# is outside the RBI's 2-6% tolerance band (fixed by the inflation-targeting
# framework, not chosen by us).
TOLERANCE_BAND = (2.0, 6.0)
# Secondary (v2 definition, kept as a robustness check): hand-picked episodes.
VOLATILE_PERIODS = [
    ("2020-03", "2022-12"),  # COVID lockdowns, supply shocks, 2022 oil/food surge
    ("2023-06", "2023-10"),  # vegetable (tomato) price spike
]

# ---- Variables -----------------------------------------------------------------
TARGET = "cpi_inflation"          # year-on-year CPI inflation, %
MOM = "cpi_mom"                   # month-on-month CPI inflation, 100*dlog(index)
PREDICTORS = ["food_inflation", "oil_yoy", "inr_usd_yoy", "iip_growth", "repo_rate"]
# (m3_growth is added automatically if data/raw/m3_manual.csv exists)

# ---- Feature design (ML models) ------------------------------------------------
TARGET_LAGS = [0, 1, 2, 3, 6, 12]
PREDICTOR_LAGS = [0, 1, 2, 3]
MOM_LAGS = [0, 1, 2]
LSTM_WINDOW = 12

# ---- Inference -------------------------------------------------------------------
MCS_ALPHA = 0.10                  # Model Confidence Set size 1 - alpha = 90%
MCS_REPS = 5000
MCS_BLOCK = 6                     # block length of the bootstrap (months)
INTERVAL_LEVELS = [0.80, 0.95]

SEED = 42
