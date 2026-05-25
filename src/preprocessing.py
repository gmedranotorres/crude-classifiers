"""
Final preprocessing pipeline for the WTI direction-prediction project.

    - Loads FRED features, WTI prices, and GDELT news/sentiment features
    - Aligns all data to a common trading-day index
    - Creates lagged, rolling, volatility, macro, news, and calendar features
    - Creates the binary next-day WTI direction target
    - Drops raw same-day columns to reduce leakage risk
    - Saves the final modeling dataset to data/processed/merged_dataset.csv

Inputs:
    data/fred/fred_features.csv
    data/fred/wti_dcoilwtico.csv
    data/gdelt/gdelt_oil_daily_*.parquet

Output:
    data/processed/merged_dataset.csv

Usage from the project root:
    python -m src.preprocessing
"""

from __future__ import annotations

from pathlib import Path
import glob

import numpy as np
import pandas as pd


# =============================================================================
# Paths
# =============================================================================

def find_project_root() -> Path:
    """
    Find the project root whether this file is placed in src/ or project root.
    """
    current = Path(__file__).resolve().parent

    for candidate in [current, *current.parents]:
        if (candidate / "data").exists() or (candidate / "pyproject.toml").exists():
            return candidate

    # Fallback: current working directory
    return Path.cwd()


PROJECT_ROOT = find_project_root()
DATA_DIR = PROJECT_ROOT / "data"

FRED_FEATURES_CSV = DATA_DIR / "fred" / "fred_features.csv"
WTI_CSV = DATA_DIR / "fred" / "wti_dcoilwtico.csv"
GDELT_GLOB = str(DATA_DIR / "gdelt" / "gdelt_oil_daily_*.parquet")
PROCESSED_OUT = DATA_DIR / "processed" / "merged_dataset.csv"


# =============================================================================
# Configuration
# =============================================================================

TARGET_COL = "target"

KEEP_RAW_COLUMNS = True

# Raw same-day columns. Listed here for documentation; only dropped when
# KEEP_RAW_COLUMNS is False.
RAW_COLUMNS_TO_DROP = [
    # Raw WTI columns
    "wti",
    "wti_return",

    # Raw macro / market columns
    "w_1",
    "w_2",
    "w_3",
    "w_4",
    "w_5",
    "w_6",
    "w_10",

    # Raw GDELT columns
    "gdelt_oil_news_count",
    "gdelt_oil_avg_tone",
    "gdelt_geopolitical_oil_tone",
    "gdelt_geopolitical_oil_count",
    "gdelt_geopolitical_oil_share",
]

# Always drop raw moving-average price LEVELS and keep only the crossover
# (ma_cross), which is a momentum signal rather than a price level. This is
# the one leakage-prevention drop we apply regardless of KEEP_RAW_COLUMNS.
PRICE_LEVEL_COLUMNS_TO_DROP = ["ma_5", "ma_20"]


# =============================================================================
# Loading helpers
# =============================================================================

def _require_file(path: Path, label: str) -> None:
    """Raise a clear error if an expected input file is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}\n"
            "Run the data download scripts first, or check your data folder paths."
        )


def load_fred_features(path: Path = FRED_FEATURES_CSV) -> pd.DataFrame:
    """Load merged FRED features."""
    _require_file(path, "FRED features CSV")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def load_wti(path: Path = WTI_CSV) -> pd.DataFrame:
    """Load WTI price series."""
    _require_file(path, "WTI CSV")
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.set_index("date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    return df


def load_gdelt(pattern: str = GDELT_GLOB) -> pd.DataFrame:
    """Load all yearly GDELT parquet files and combine them."""
    files = sorted(glob.glob(pattern))

    if not files:
        raise FileNotFoundError(
            f"No GDELT parquet files found at {pattern}\n"
            "Run the GDELT extraction script first."
        )

    frames = [pd.read_parquet(file) for file in files]
    df = pd.concat(frames, ignore_index=True)

    # GDELT files may store dates as YYYYMMDD integers/strings.
    if "date" not in df.columns:
        raise ValueError("GDELT data must contain a 'date' column.")

    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df = df.set_index("date").sort_index()

    # Keep only one row per day if duplicates exist.
    df = df[~df.index.duplicated(keep="last")]

    return df


# =============================================================================
# Feature engineering
# =============================================================================

def align_to_trading_days(
    fred: pd.DataFrame,
    wti: pd.DataFrame,
    gdelt: pd.DataFrame,
) -> pd.DataFrame:
    """
    Align FRED, WTI, and GDELT to the WTI/FRED trading-day index.

    FRED and WTI are joined on trading days. GDELT is daily news data, so it is
    resampled to daily frequency and forward-filled before joining.
    """
    base = fred.join(wti, how="inner")

    # Forward-fill holiday gaps in financial series.
    base = base.ffill()

    gdelt_daily = gdelt.resample("D").last().ffill()

    merged = base.join(gdelt_daily, how="left")
    merged = merged.ffill()

    return merged


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create lagged, rolling, macro, volatility, news, and calendar features.

    Most predictive features are shifted so the model uses information that
    would have been available before predicting the next-day target.
    """
    df = df.copy()

    if "wti" not in df.columns:
        raise ValueError("Input data must contain a 'wti' column before target creation.")

    # -------------------------------------------------------------------------
    # WTI return features
    # -------------------------------------------------------------------------
    df["wti_return"] = df["wti"].pct_change()

    for lag in [1, 2, 3, 5, 10, 20]:
        df[f"lag_return_{lag}"] = df["wti_return"].shift(lag)

    for window in [3, 5, 10, 20]:
        df[f"rolling_return_mean_{window}"] = (
            df["wti_return"].rolling(window).mean().shift(1)
        )
        df[f"rolling_vol_{window}"] = (
            df["wti_return"].rolling(window).std().shift(1)
        )

    # Cumulative return features
    for window in [10, 20]:
        df[f"cum_return_{window}"] = (
            df["wti_return"].rolling(window).sum().shift(1)
        )

    # Moving average crossover feature
    df["ma_5"] = df["wti"].rolling(5).mean().shift(1)
    df["ma_20"] = df["wti"].rolling(20).mean().shift(1)
    df["ma_cross"] = df["ma_5"] - df["ma_20"]

    # -------------------------------------------------------------------------
    # Market / macro features
    # -------------------------------------------------------------------------
    # pct_change for price/index variables:
    # w_1 = Brent, w_4 = S&P 500, w_5 = dollar index
    pct_cols = ["w_1", "w_4", "w_5"]

    for col in pct_cols:
        if col in df.columns:
            df[f"{col}_return_1"] = df[col].pct_change().shift(1)
            df[f"{col}_return_5"] = df[col].pct_change(5).shift(1)

    # diff for volatility/rate/spread variables:
    # w_2 = OVX, w_3 = VIX, w_6 = 10Y yield, w_10 = WTI-Brent spread
    diff_cols = ["w_2", "w_3", "w_6", "w_10"]

    for col in diff_cols:
        if col in df.columns:
            df[f"{col}_change_1"] = df[col].diff().shift(1)
            df[f"{col}_change_5"] = df[col].diff(5).shift(1)

    # -------------------------------------------------------------------------
    # GDELT lagged news/sentiment features
    # -------------------------------------------------------------------------
    gdelt_cols = [
        "gdelt_oil_news_count",
        "gdelt_oil_avg_tone",
        "gdelt_geopolitical_oil_tone",
        "gdelt_geopolitical_oil_count",
        "gdelt_geopolitical_oil_share",
    ]

    for col in gdelt_cols:
        if col in df.columns:
            df[f"{col}_lag_1"] = df[col].shift(1)
            df[f"{col}_lag_3"] = df[col].shift(3)
            df[f"{col}_ma_7"] = df[col].rolling(7).mean().shift(1)
            df[f"{col}_ma_14"] = df[col].rolling(14).mean().shift(1)

    # News volume changes. Replace infinite values caused by zero denominators.
    if "gdelt_oil_news_count" in df.columns:
        df["oil_news_change_1"] = (
            df["gdelt_oil_news_count"]
            .pct_change()
            .replace([np.inf, -np.inf], np.nan)
            .shift(1)
        )

    if "gdelt_geopolitical_oil_count" in df.columns:
        df["geo_news_change_1"] = (
            df["gdelt_geopolitical_oil_count"]
            .pct_change()
            .replace([np.inf, -np.inf], np.nan)
            .shift(1)
        )

    # -------------------------------------------------------------------------
    # Calendar features
    # -------------------------------------------------------------------------
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month

    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add binary next-day WTI direction target.

    target = 1 if tomorrow's WTI is higher than today's WTI.
    target = 0 otherwise.
    """
    df = df.copy()

    if "wti" not in df.columns:
        raise ValueError("Input data must contain a 'wti' column to create target.")

    next_wti = df["wti"].shift(-1)
    df[TARGET_COL] = (next_wti > df["wti"]).astype(float)

    # Last row has no known next-day price.
    df.loc[next_wti.isna(), TARGET_COL] = np.nan

    return df


# =============================================================================
# Final cleanup
# =============================================================================

def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean final modeling dataset.

    Drops the raw moving-average price levels (always), optionally drops the
    other raw same-day columns (only if KEEP_RAW_COLUMNS is False), removes
    infinite values, and drops rows with missing values caused by lags,
    rolling windows, or unavailable inputs.
    """
    n_before = len(df)

    # Always drop the price-level moving averages (leakage prevention).
    # Only drop the other raw columns if KEEP_RAW_COLUMNS is False.
    cols_to_consider = list(PRICE_LEVEL_COLUMNS_TO_DROP)
    if not KEEP_RAW_COLUMNS:
        cols_to_consider += RAW_COLUMNS_TO_DROP

    drop_cols = [col for col in cols_to_consider if col in df.columns]

    df = df.drop(columns=drop_cols)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    # Ensure target is integer-like after missing values are removed.
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].astype(int)

    n_after = len(df)

    print(f"Finalize: kept {n_after}/{n_before} rows ({n_before - n_after} dropped).")
    print(f"Dropped columns: {drop_cols}")
    print(f"Keeping raw columns: {KEEP_RAW_COLUMNS}")
    print(f"Final columns: {len(df.columns)}")

    return df


# =============================================================================
# Main build function
# =============================================================================

def build_dataset(save: bool = True) -> pd.DataFrame:
    """Build and optionally save the final modeling dataset."""
    print("Loading FRED features...")
    fred = load_fred_features()
    print(f"  {len(fred)} rows, {fred.index.min().date()} to {fred.index.max().date()}")

    print("Loading WTI...")
    wti = load_wti()
    print(f"  {len(wti)} rows, {wti.index.min().date()} to {wti.index.max().date()}")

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

    print("Finalizing...")
    final = finalize(merged)

    if save:
        PROCESSED_OUT.parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(PROCESSED_OUT)
        print(f"Saved -> {PROCESSED_OUT}")

    return final


if __name__ == "__main__":
    df = build_dataset(save=True)

    print("\n--- Preview ---")
    print(df.head())

    print("\n--- Class balance ---")
    print(df[TARGET_COL].value_counts(normalize=True))

    print("\n--- Date range ---")
    print(f"{df.index.min().date()} to {df.index.max().date()}")

    print("\n--- Columns ---")
    print(df.columns.tolist())