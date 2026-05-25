"""
Make a simple plot of the neural network predictions against the true labels.

This script uses the current processed dataset, fits the neural network on the
training period, predicts on the 2025 test period, saves the test predictions,
and makes one chart for the report.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

from evaluation import time_ordered_split
from neural_network import NeuralNetworkModel

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "merged_dataset.csv"


def _latest_results_dir() -> Path:
    """
    Find the most recent all_models_* results folder so the predictions
    file lands alongside the latest model run instead of a hardcoded one.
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
OUTPUT_FILE = PROJECT_ROOT / "report" / "neural_network_truth_vs_prediction.png"


FEATURE_COLS = [
    "w_1",
    "w_2",
    "w_3",
    "w_4",
    "w_5",
    "w_6",
    "w_10",
    "gdelt_oil_news_count",
    "gdelt_oil_avg_tone",
    "gdelt_geopolitical_oil_tone",
    "gdelt_geopolitical_oil_count",
    "gdelt_geopolitical_oil_share",
    "lag_return_1",
    "lag_return_5",
    "rolling_vol_5",
    "cum_return_10",
    "cum_return_20",
    "ma_cross",
    "rolling_vol_10",
    "rolling_vol_20",
]


def main():
    # Load the processed dataset and keep the date index.
    df = pd.read_csv(DATA_FILE, parse_dates=["date"])
    df = df.set_index("date").sort_index()

    # Split the data the same way as the rest of the project.
    split = time_ordered_split(df, FEATURE_COLS, target_col="target", test_fraction=0.2)

    # Fit the best-AUC model from the project.
    model = NeuralNetworkModel()
    model.fit(split.X_train, split.y_train)

    # Make test-set predictions.
    pred_up = model.predict(split.X_test)
    prob_up = model.predict_proba(split.X_test)[:, 1]

    pred_df = pd.DataFrame(
        {
            "date": split.test_index,
            "actual_up": split.y_test,
            "predicted_up": pred_up,
            "predicted_prob_up": prob_up,
        }
    )

    # Save the prediction table so the figure is reproducible.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(PREDICTIONS_FILE, index=False)

    # Make a simple chart for the report.
    fig, ax = plt.subplots(figsize=(9.2, 3.9))

    ax.plot(
        pred_df["date"],
        pred_df["predicted_prob_up"],
        color="#1f4e79",
        linewidth=2.0,
        label="Predicted probability of up day",
    )

    ax.step(
        pred_df["date"],
        pred_df["actual_up"],
        where="mid",
        color="#c0392b",
        linewidth=1.2,
        alpha=0.8,
        label="True outcome (0 = down, 1 = up)",
    )

    ax.axhline(0.5, color="#7f8c8d", linestyle="--", linewidth=1)
    ax.set_ylim(-0.08, 1.08)
    ax.set_xlabel("Date")
    ax.set_ylabel("Up-day scale")
    ax.grid(True, alpha=0.25)
    ax.set_yticks([0, 0.5, 1.0])

    # Remove extra borders to keep the chart clean.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=8.5,
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=220, bbox_inches="tight")

    print(f"Saved predictions to {PREDICTIONS_FILE}")
    print(f"Saved figure to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()