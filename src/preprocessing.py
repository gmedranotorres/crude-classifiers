"""
Preprocessing pipeline for the WTI direction-prediction project.

Loads raw FRED and GDELT outputs, aligns them to a common trading-day
index, constructs derived features and the target variable, and returns
a single merged dataframe ready for feature engineering and modeling.

Inputs (produced by other scripts in this repo):
    data/fred/fred_features.csv      - merged FRED features (from fred_api.py)
    data/fred/wti_dcoilwtico.csv     - WTI series (from fred_api.py)
    data/gdelt/gdelt_oil_daily_*.parquet - per-year GDELT aggregates (from gdelt.py)

Output:
    data/processed/merged_dataset.csv - one row per trading day with all
    features and the binary next-day-direction target.

Usage:
    python -m src.preprocessing
"""

from __future__ import annotations

from pathlib import Path
import glob
import pandas as pd
import numpy as np


# --- Paths --------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

FRED_FEATURES_CSV = DATA_DIR / "fred" / "fred_features.csv"
WTI_CSV = DATA_DIR / "fred" / "wti_dcoilwtico.csv"
GDELT_GLOB = str(DATA_DIR / "gdelt" / "gdelt_oil_daily_*.parquet")
PROCESSED_OUT = DATA_DIR / "processed" / "merged_dataset.csv"


def load_fred_features(path=FRED_FEATURES_CSV):
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date").sort_index()


def load_wti(path=WTI_CSV):
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date").sort_index()


def load_gdelt(pattern=GDELT_GLOB):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No GDELT parquet files at {pattern}")
    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df = df.set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def align_to_trading_days(fred, wti, gdelt):
    base = fred.join(wti, how="inner")
    # Forward-fill US holiday gaps. On days when US markets are closed but
    # Brent still trades (MLK Day, Thanksgiving, etc.), some columns are NaN.
    # Carrying forward the last close is standard practice and prevents
    # holiday gaps from propagating through lagged/rolling features.
    base = base.ffill()
    gdelt_daily = gdelt.resample("D").last().ffill()
    return base.join(gdelt_daily, how="left")


def add_derived_features(df):
    df = df.copy()
    df["wti_return"] = df["wti"].pct_change()
    df["lag_return_1"] = df["wti_return"].shift(1)
    df["lag_return_5"] = df["wti_return"].shift(5)
    df["rolling_vol_5"] = df["wti_return"].rolling(5).std().shift(1)

    # Cumulative returns over longer windows
    df["cum_return_10"] = df["wti_return"].rolling(10).sum().shift(1)
    df["cum_return_20"] = df["wti_return"].rolling(20).sum().shift(1)

    # Moving averages and their crossover
    # shift(1) ensures only past data is used — no leakage
    df["ma_5"] = df["wti"].rolling(5).mean().shift(1)
    df["ma_20"] = df["wti"].rolling(20).mean().shift(1)
    df["ma_cross"] = df["ma_5"] - df["ma_20"]

    # Longer volatility windows
    df["rolling_vol_10"] = df["wti_return"].rolling(10).std().shift(1)
    df["rolling_vol_20"] = df["wti_return"].rolling(20).std().shift(1)

    return df


def add_target(df):
    df = df.copy()
    next_wti = df["wti"].shift(-1)
    df["target"] = (next_wti > df["wti"]).astype(float)
    df.loc[next_wti.isna(), "target"] = np.nan
    return df


def finalize(df):
    n_before = len(df)
    df = df.dropna()
    n_after = len(df)
    print(f"Finalize: kept {n_after}/{n_before} rows ({n_before - n_after} dropped).")
    return df


def build_dataset(save=True):
    print("Loading FRED features...")
    fred = load_fred_features()
    print(f"  {len(fred)} rows, {fred.index.min().date()} to {fred.index.max().date()}")

    print("Loading WTI...")
    wti = load_wti()
    print(f"  {len(wti)} rows")

    print("Loading GDELT...")
    gdelt = load_gdelt()
    print(f"  {len(gdelt)} rows, {gdelt.index.min().date()} to {gdelt.index.max().date()}")

    print("Aligning...")
    merged = align_to_trading_days(fred, wti, gdelt)
    print(f"  {len(merged)} rows after merge")

    print("Adding derived features...")
    merged = add_derived_features(merged)

    print("Adding target...")
    merged = add_target(merged)

    final = finalize(merged)

    if save:
        PROCESSED_OUT.parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(PROCESSED_OUT)
        print(f"Saved -> {PROCESSED_OUT}")
    return final


if __name__ == "__main__":
    df = build_dataset()
    print("\n--- Preview ---")
    print(df.head())
    print("\n--- Class balance ---")
    print(df["target"].value_counts(normalize=True))
    print("\n--- Date range ---")
    print(f"{df.index.min().date()} to {df.index.max().date()}")