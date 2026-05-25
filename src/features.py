"""
Single source of truth for feature definitions and engineering.
Both random_forest.py and svm.py import from here.
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd


# ── Feature list ──────────────────────────────────────────────────────────────
# 15 features selected by RF importance from the full 64-column dataset.
# Dropped: 4 near-zero engineered signals (mom_signal, vol_regime,
# trend_consistency, brent_mom) and low-MDI raw columns.
FEATURES: list[str] = [
    # WTI short-term momentum
    "rolling_return_mean_5",
    "rolling_return_mean_10",
    "rolling_return_mean_3",
    "lag_return_1",
    "lag_return_2",
    # Volatility / fear
    "w_3_change_1",            # VIX 1-day change
    "w_2_change_1",            # OVX 1-day change
    "ovx_vix_change_gap",      # OVX minus VIX (oil fear vs broad fear)
    # Macro / cross-asset
    "w_1_return_5",            # Brent 5-day return
    "w_10_change_1",           # WTI-Brent spread
    "w_1_return_1",            # Brent 1-day return
    "w_4_return_1",            # S&P 500 1-day return
    "sp500_brent_diverg",      # S&P minus Brent (risk-on/off signal)
    # News / sentiment
    "gdelt_geopolitical_oil_share_ma_14",
    "gdelt_oil_avg_tone_lag_1",
]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add engineered features needed by Random Forest and SVM.
    This function creates missing lag, rolling, change, and divergence features.
    """
    df = df.copy()

    # ------------------------------------------------------------------
    # WTI short-term momentum features
    # ------------------------------------------------------------------
    if "lag_return_2" not in df.columns:
        df["lag_return_2"] = df["lag_return_1"].shift(1)

    if "rolling_return_mean_3" not in df.columns:
        df["rolling_return_mean_3"] = df["lag_return_1"].rolling(3).mean()

    if "rolling_return_mean_5" not in df.columns:
        df["rolling_return_mean_5"] = df["lag_return_1"].rolling(5).mean()

    if "rolling_return_mean_10" not in df.columns:
        df["rolling_return_mean_10"] = df["lag_return_1"].rolling(10).mean()

    # ------------------------------------------------------------------
    # Brent returns
    # ------------------------------------------------------------------
    if "w_1_return_1" not in df.columns:
        df["w_1_return_1"] = df["w_1"].pct_change(1)

    if "w_1_return_5" not in df.columns:
        df["w_1_return_5"] = df["w_1"].pct_change(5)

    # ------------------------------------------------------------------
    # OVX and VIX changes
    # ------------------------------------------------------------------
    if "w_2_change_1" not in df.columns:
        df["w_2_change_1"] = df["w_2"].diff(1)

    if "w_3_change_1" not in df.columns:
        df["w_3_change_1"] = df["w_3"].diff(1)

    # ------------------------------------------------------------------
    # S&P 500 return
    # ------------------------------------------------------------------
    if "w_4_return_1" not in df.columns:
        df["w_4_return_1"] = df["w_4"].pct_change(1)

    # ------------------------------------------------------------------
    # WTI-Brent spread change
    # ------------------------------------------------------------------
    if "w_10_change_1" not in df.columns:
        df["w_10_change_1"] = df["w_10"].diff(1)

    # ------------------------------------------------------------------
    # Combined engineered features
    # ------------------------------------------------------------------
    df["ovx_vix_change_gap"] = df["w_2_change_1"] - df["w_3_change_1"]
    df["sp500_brent_diverg"] = df["w_4_return_1"] - df["w_1_return_1"]

    # ------------------------------------------------------------------
    # GDELT / news features
    # ------------------------------------------------------------------
    if "gdelt_geopolitical_oil_share_ma_14" not in df.columns:
        if "gdelt_geopolitical_oil_share" in df.columns:
            df["gdelt_geopolitical_oil_share_ma_14"] = (
                df["gdelt_geopolitical_oil_share"].rolling(14).mean()
            )

    if "gdelt_oil_avg_tone_lag_1" not in df.columns:
        if "gdelt_oil_avg_tone" in df.columns:
            df["gdelt_oil_avg_tone_lag_1"] = df["gdelt_oil_avg_tone"].shift(1)

    return df

def load_features(csv_path: str | Path) -> pd.DataFrame:
    """Load the processed dataset, add engineered features, drop NaNs."""
    df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date")
    df = add_features(df)

    missing = [col for col in FEATURES + ["target"] if col not in df.columns]

    if missing:
        print("\nMissing columns after feature engineering:")
        for col in missing:
            print(f"  - {col}")

        print("\nAvailable columns:")
        for col in df.columns:
            print(f"  - {col}")

        raise KeyError(f"Missing columns after feature engineering: {missing}")

    return df[FEATURES + ["target"]].dropna()