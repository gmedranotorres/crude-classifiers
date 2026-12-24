"""
Unified model runner for the WTI direction-prediction project.

Trains and evaluates ALL model families on a SINGLE feature set and a
SINGLE time-ordered train/test split, so the comparison is fair:
    - Baselines: always-up, coin flip, momentum
    - Linear: L1 Lasso, L2 Ridge, Elastic Net
    - Non-linear: Random Forest, XGBoost
    - Neural network: small MLP (PyTorch)

Produces one combined results table plus per-model interpretation
artifacts (coefficients for linear models, feature importance for the
tree models, permutation importance for the neural network).

Usage:
    python run_all_models.py
"""

import os

# PyTorch and XGBoost each bring their own OpenMP library. On macOS, running
# both with several threads crashes the process (segmentation fault), so use
# one thread unless told otherwise. Must be set before they are imported.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.linear_models import all_models as linear_models
from src.nonlinear_models import all_models as nonlinear_models
from src.neural_network import NeuralNetworkModel
from src.evaluation import run_comparison, time_ordered_split, confusion_matrix_df

warnings.filterwarnings("ignore")
pd.set_option("display.float_format", "{:.4f}".format)

RESULTS_DIR = Path("data/results")

# Note: ma_5 and ma_20 (raw price-level moving averages) are deliberately
# excluded to avoid any look-ahead concern; ma_cross (their difference, a
# momentum signal) is retained.
FEATURE_COLS = [
    "w_1", "w_2", "w_3", "w_4", "w_5", "w_6", "w_10",
    "gdelt_oil_news_count", "gdelt_oil_avg_tone",
    "gdelt_geopolitical_oil_tone", "gdelt_geopolitical_oil_count",
    "gdelt_geopolitical_oil_share",
    "lag_return_1", "lag_return_5", "rolling_vol_5",
    "cum_return_10", "cum_return_20", "ma_cross",
    "rolling_vol_10", "rolling_vol_20",
]


def build_model_list():
    """All model instances, in presentation order."""
    return linear_models() + nonlinear_models() + [NeuralNetworkModel()]


def save_interpretation(model, name, split, output_folder):
    """
    Save the appropriate interpretation artifact for each model type.

    - Linear models expose .get_coefficients()
    - Tree models expose .get_feature_importance() (no args)
    - The neural network exposes .get_feature_importance(X, y)

    We detect which is available and call it accordingly, so this single
    function handles every model family.
    """
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")

    # Linear models: coefficients
    if hasattr(model, "get_coefficients"):
        coefs = model.get_coefficients().reset_index()
        coefs.columns = ["feature", "coefficient"]
        coefs.to_csv(output_folder / f"{safe_name}_coefficients.csv", index=False)
        return

    # Tree / NN models: feature importance
    if hasattr(model, "get_feature_importance"):
        try:
            # Tree models work with no arguments
            imp = model.get_feature_importance()
            if imp is None:
                raise ValueError
        except (TypeError, ValueError):
            # Neural network needs the test data for permutation importance
            imp = model.get_feature_importance(split.X_test, split.y_test)
        imp = imp.reset_index()
        imp.columns = ["feature", "importance"]
        imp.to_csv(output_folder / f"{safe_name}_feature_importance.csv", index=False)


def main():
    # 1. Load data
    df = pd.read_csv(
        "data/processed/merged_dataset.csv", parse_dates=["date"]
    ).set_index("date")

    print(f"Dataset: {df.shape}, "
          f"{df.index.min().date()} to {df.index.max().date()}")
    print(f"Class balance: {df['target'].value_counts(normalize=True).round(3).to_dict()}")
    print(f"Features ({len(FEATURE_COLS)}): {', '.join(FEATURE_COLS)}\n")

    # 2. Run all models + baselines on the same split
    models = build_model_list()
    print(f"Running {len(models)} models + 3 baselines (this takes a few minutes)...\n")
    results, fitted = run_comparison(df, models, FEATURE_COLS)

    # 3. Sort by AUC (baselines have NaN AUC and sink to the bottom)
    results_sorted = results.sort_values("auc_roc", ascending=False, na_position="last")

    print("=== UNIFIED RESULTS (all models, same features & split) ===")
    print(results_sorted.to_string(index=False))

    print("\n=== Best hyperparameters ===")
    for name, model in fitted.items():
        print(f"  {name}: {model.best_params}")

    # 4. Save everything to a timestamped folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_folder = RESULTS_DIR / f"all_models_{timestamp}"
    output_folder.mkdir(parents=True, exist_ok=True)

    # 4a. Combined results table (the headline artifact)
    results_sorted.to_csv(output_folder / "results.csv", index=False)

    # 4b. Best hyperparameters for every model
    best_params_rows = [
        {"model": name, **model.best_params} for name, model in fitted.items()
    ]
    pd.DataFrame(best_params_rows).to_csv(
        output_folder / "best_params.csv", index=False
    )

    # 4c. Per-model interpretation artifacts + confusion matrices
    split = time_ordered_split(df, FEATURE_COLS)
    for name, model in fitted.items():
        save_interpretation(model, name, split, output_folder)
        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        y_pred = model.predict(split.X_test)
        confusion_matrix_df(split.y_test, y_pred).to_csv(
            output_folder / f"{safe_name}_confusion_matrix.csv"
        )

    # 4d. Run summary
    summary = {
        "timestamp": timestamp,
        "dataset_rows": len(df),
        "date_range_start": str(df.index.min().date()),
        "date_range_end": str(df.index.max().date()),
        "class_balance_up": float(df["target"].mean()),
        "n_features": len(FEATURE_COLS),
        "features": ", ".join(FEATURE_COLS),
        "n_models": len(fitted),
        "main_metric": "roc_auc",
    }
    pd.DataFrame([summary]).to_csv(output_folder / "run_summary.csv", index=False)

    print(f"\nAll outputs saved -> {output_folder}/")


if __name__ == "__main__":
    main()