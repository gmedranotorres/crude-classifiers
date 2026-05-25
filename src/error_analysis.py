"""
Do a simple error analysis for the neural network test predictions.

This script looks at whether the model does better or worse under a few
different market conditions:
1. high-volatility days
2. calm days
3. days with high geopolitical oil-news coverage

The goal is to keep the analysis simple and easy to explain in the report.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "merged_dataset.csv"


def _latest_results_dir() -> Path:
    """
    Find the most recent all_models_* results folder.

    Avoids hardcoding a timestamp: run_all_models.py writes a new
    timestamped folder each run, so we pick the latest one automatically.
    """
    results_root = PROJECT_ROOT / "data" / "results"
    candidates = sorted(results_root.glob("all_models_*"))
    if not candidates:
        raise FileNotFoundError(
            f"No all_models_* results folder found in {results_root}. "
            "Run run_all_models.py first."
        )
    return candidates[-1]


RESULTS_DIR = _latest_results_dir()
PREDICTIONS_FILE = RESULTS_DIR / "neural_network_test_predictions.csv"
SUMMARY_FILE = RESULTS_DIR / "error_analysis_summary.csv"
DETAIL_FILE = RESULTS_DIR / "error_analysis_test_rows.csv"


def make_summary(df, group_name):
    """Build one simple row of summary metrics for one subset."""
    if len(df) == 0:
        return {
            "group": group_name,
            "n_days": 0,
            "accuracy": None,
            "balanced_accuracy": None,
            "error_rate": None,
            "false_positives": 0,
            "false_negatives": 0,
            "up_share": None,
        }

    false_positives = ((df["actual_up"] == 0) & (df["predicted_up"] == 1)).sum()
    false_negatives = ((df["actual_up"] == 1) & (df["predicted_up"] == 0)).sum()

    return {
        "group": group_name,
        "n_days": len(df),
        "accuracy": accuracy_score(df["actual_up"], df["predicted_up"]),
        "balanced_accuracy": balanced_accuracy_score(df["actual_up"], df["predicted_up"]),
        "error_rate": 1 - accuracy_score(df["actual_up"], df["predicted_up"]),
        "false_positives": int(false_positives),
        "false_negatives": int(false_negatives),
        "up_share": df["actual_up"].mean(),
    }


def main():
    # Load the full processed data.
    data = pd.read_csv(DATA_FILE, parse_dates=["date"])

    # Load the saved neural network predictions for the 2025 test period.
    preds = pd.read_csv(PREDICTIONS_FILE, parse_dates=["date"])

    # Keep only the columns we need for the simple condition analysis.
    keep_cols = [
        "date",
        "rolling_vol_20",
        "gdelt_geopolitical_oil_count",
        "gdelt_geopolitical_oil_share",
        "w_2",
        "wti",
    ]
    data = data[keep_cols].copy()

    # Merge the predictions back to the test-set features.
    df = preds.merge(data, on="date", how="left")
    df["is_error"] = (df["actual_up"] != df["predicted_up"]).astype(int)

    # Use simple quartile rules on the test set.
    high_vol_cutoff = df["rolling_vol_20"].quantile(0.75)
    calm_cutoff = df["rolling_vol_20"].quantile(0.25)
    high_geo_cutoff = df["gdelt_geopolitical_oil_count"].quantile(0.75)

    # Create simple flags for the three market conditions.
    df["high_volatility"] = df["rolling_vol_20"] >= high_vol_cutoff
    df["calm_period"] = df["rolling_vol_20"] <= calm_cutoff
    df["high_geo_news"] = df["gdelt_geopolitical_oil_count"] >= high_geo_cutoff

    # Build a small summary table.
    rows = []
    rows.append(make_summary(df, "overall_test_set"))
    rows.append(make_summary(df[df["high_volatility"]], "high_volatility"))
    rows.append(make_summary(df[df["calm_period"]], "calm_period"))
    rows.append(make_summary(df[df["high_geo_news"]], "high_geo_news"))
    rows.append(make_summary(df[~df["high_volatility"]], "not_high_volatility"))
    rows.append(make_summary(df[~df["high_geo_news"]], "not_high_geo_news"))

    summary = pd.DataFrame(rows)

    # Add the cutoffs so the results are easy to reproduce later.
    summary["high_vol_cutoff"] = high_vol_cutoff
    summary["calm_cutoff"] = calm_cutoff
    summary["high_geo_cutoff"] = high_geo_cutoff

    # Save outputs.
    summary.to_csv(SUMMARY_FILE, index=False)
    df.to_csv(DETAIL_FILE, index=False)

    print("Saved summary to:", SUMMARY_FILE)
    print("Saved test rows to:", DETAIL_FILE)
    print()
    print("Condition cutoffs used:")
    print(f"  high volatility cutoff (75th percentile of rolling_vol_20): {high_vol_cutoff:.6f}")
    print(f"  calm cutoff (25th percentile of rolling_vol_20): {calm_cutoff:.6f}")
    print(f"  high geo-news cutoff (75th percentile of geopolitical count): {high_geo_cutoff:.2f}")
    print()
    print("Summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()