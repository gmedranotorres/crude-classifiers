"""
Walk-forward validation for the exploratory RF and SVM workflow.

This script uses the 15-feature subset in src/features.py and evaluates
the exploratory Random Forest and SVM models across expanding time splits.

Run:
    uv run python src/run_walk_forward.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    from features import FEATURES, load_features
    from random_forest import RandomForestModel
    from svm import SVMModel
    from evaluation import run_walk_forward_validation
except ModuleNotFoundError:
    from src.features import FEATURES, load_features
    from src.random_forest import RandomForestModel
    from src.svm import SVMModel
    from src.evaluation import run_walk_forward_validation


ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "processed" / "merged_dataset.csv"

# Best params from the exploratory single-holdout search.
# We pass them as one-value grids so the model wrappers still use
# their existing GridSearchCV-based fit() method.
RF_BEST_GRID = {
    "n_estimators": [300],
    "max_depth": [3],
    "min_samples_leaf": [10],
    "max_features": ["sqrt"],
}

SVM_BEST_GRID = {
    "svc__C": [0.1],
    "svc__gamma": [0.005],
}


def main(n_splits: int = 5) -> None:
    df = load_features(CSV_PATH)
    feats = [col for col in FEATURES if col in df.columns]

    print(f"Walk-forward on {len(df)} rows, {n_splits} folds, {len(feats)} features\n")

    results = run_walk_forward_validation(
        df,
        models=[
            RandomForestModel(param_grid=RF_BEST_GRID),
            SVMModel(param_grid=SVM_BEST_GRID),
        ],
        feature_cols=feats,
        n_splits=n_splits,
    )

    print("Per-fold ROC AUC:")
    print(
        results.pivot_table(index="fold", columns="model", values="auc_roc")
        .round(4)
        .to_string()
    )

    print("\nSummary across folds (mean ± std):")
    summary = (
        results.groupby("model")
        .agg(
            auc_mean=("auc_roc", "mean"),
            auc_std=("auc_roc", "std"),
            acc_mean=("accuracy", "mean"),
            acc_std=("accuracy", "std"),
            bacc_mean=("balanced_acc", "mean"),
            bacc_std=("balanced_acc", "std"),
        )
        .round(4)
        .sort_values("auc_mean", ascending=False)
    )
    print(summary.to_string())


if __name__ == "__main__":
    main()
