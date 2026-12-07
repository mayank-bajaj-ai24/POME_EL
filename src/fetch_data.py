"""Step 1 - download the raw monthly series.

Sources
-------
* CPI (Combined, All India, base 2012=100): headline and Consumer Food Price
  index, from the MoSPI eSankhyiki API (api.mospi.gov.in).
* IIP (General index, base 2011-12): MoSPI eSankhyiki API.
* Brent crude oil, USD/barrel (IMF Primary Commodity Prices) and INR per USD
  (Federal Reserve H.10): FRED, St. Louis Fed.
* Repo rate: data/raw/repo_rate_decisions.csv, typed in from RBI monetary
  policy statements. Verify it against RBI DBIE before submitting the paper.
* Broad money M3 (optional): no open API has recent data. Download the monthly
  M3 series from RBI DBIE and save it as data/raw/m3_manual.csv with columns
  `date,m3` (date as YYYY-MM). If the file is missing, M3 is left out.

Run:  python -m src.fetch_data
"""
import io
import time

import pandas as pd
import requests

import config

MOSPI = "https://api.mospi.gov.in/api"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}


def _get_json(url, params, tries=4):
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90)
            r.raise_for_status()
            return r.json()
        except Exception:  # network hiccup: wait and retry
            if attempt == tries - 1:
                raise
            time.sleep(3 * (attempt + 1))


def _mospi_all_pages(endpoint, params):
    """MoSPI returns at most 100 rows per page, so walk through every page."""
    params = {**params, "limit": 100, "format": "JSON"}
    first = _get_json(f"{MOSPI}/{endpoint}", {**params, "page": 1})
    rows = list(first.get("data", []))
    pages = first.get("meta_data", {}).get("totalPages", 1)
    for page in range(2, pages + 1):
        rows += _get_json(f"{MOSPI}/{endpoint}", {**params, "page": page}).get("data", [])
    return pd.DataFrame(rows)


def fetch_cpi():
    print("Downloading CPI from MoSPI ...")
    df = _mospi_all_pages("cpi/getCPIIndex",
                          {"base_year": 2012, "state_code": 99, "sector_code": 3})
    keep = {"General-Overall": "cpi_index", "Consumer Food Price-Overall": "food_index"}
    df = df[df["subgroup"].isin(keep)].copy()
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"].map(MONTHS), day=1))
    df["index"] = pd.to_numeric(df["index"], errors="coerce")
    out = df.pivot_table(index="date", columns="subgroup", values="index").rename(columns=keep)
    return out.sort_index()


def fetch_iip():
    print("Downloading IIP from MoSPI ...")
    df = _mospi_all_pages("iip/getIIPMonthly", {"base_year": "2011-12", "type": "General"})
    df = df[(df["type"] == "General") & (df["category"] == "General")].copy()
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"].map(MONTHS), day=1))
    df["iip_index"] = pd.to_numeric(df["index"], errors="coerce")
    return df.groupby("date")[["iip_index"]].mean().sort_index()


def fetch_fred(series_id, name):
    print(f"Downloading {series_id} from FRED ...")
    text = requests.get(FRED.format(series_id), timeout=60).text
    df = pd.read_csv(io.StringIO(text))
    df.columns = ["date", name]
    df["date"] = pd.to_datetime(df["date"])
    df[name] = pd.to_numeric(df[name], errors="coerce")
    return df.set_index("date")


def load_repo():
    dec = pd.read_csv(config.RAW_DIR / "repo_rate_decisions.csv", parse_dates=["effective_date"])
    months = pd.date_range("2012-01-01", config.END, freq="MS")
    # Rate in force at the end of each month.
    month_end = months + pd.offsets.MonthEnd(0)
    idx = dec["effective_date"].searchsorted(month_end, side="right") - 1
    rates = [dec["repo_rate"].iloc[i] if i >= 0 else float("nan") for i in idx]
    return pd.DataFrame({"repo_rate": rates}, index=months)


def load_m3():
    path = config.RAW_DIR / "m3_manual.csv"
    if not path.exists():
        print("No data/raw/m3_manual.csv found - continuing without M3.")
        return None
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    return df.set_index("date")[["m3"]]


def main():
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    parts = [
        fetch_cpi(),
        fetch_iip(),
        fetch_fred("POILBREUSDM", "brent_usd"),
        fetch_fred("EXINUS", "inr_per_usd"),
        load_repo(),
    ]
    m3 = load_m3()
    if m3 is not None:
        parts.append(m3)
    raw = pd.concat(parts, axis=1, sort=True)
    raw = raw.loc["2012-01-01":config.END]
    raw.index.name = "date"
    out = config.RAW_DIR / "raw_monthly.csv"
    raw.to_csv(out)
    print(f"Saved {out}  ({len(raw)} months, {raw.index.min():%Y-%m} to {raw.index.max():%Y-%m})")
    print(raw.isna().sum().rename("missing values").to_string())


if __name__ == "__main__":
    main()
