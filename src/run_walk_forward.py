"""
Walk-forward validation for RF and SVM using evaluation.run_walk_forward_validation.

Pattern: pre-tune hyperparameters once on a single holdout (we already did
that in random_forest.py / svm_model.py), then walk forward with those
frozen params across 5 expanding-window folds. Re-tuning inside every fold
would be ~25 grid searches and is rarely worth the cost on this data.

Run:
    python src/run_walk_forward.py
"""

from __future__ import annotations
import pandas as pd

from random_forest import (
    RandomForestModel, add_model_features, FEATURES, load_dataset,
)
from svm import SVMModel
from evaluation import run_walk_forward_validation


# Best params from the single-holdout CV grid search we already ran.
RF_BEST = dict(n_estimators=300, max_depth=3, min_samples_leaf=10, max_features="sqrt")
SVM_BEST = dict(C=0.1, gamma=0.005, kernel="rbf")


def main(n_splits: int = 5) -> None:
    df = add_model_features(load_dataset())
    feats = [c for c in FEATURES if c in df.columns]
    df = df.dropna(subset=feats + ["target"])
    print(f"Walk-forward on {len(df)} rows, {n_splits} folds, {len(feats)} features\n")

    results = run_walk_forward_validation(
        df,
        models=[
            RandomForestModel(params=RF_BEST),
            SVMModel(params=SVM_BEST),
        ],
        feature_cols=feats,
        n_splits=n_splits,
    )

    # Per-fold AUC table (rows = fold, cols = model)
    print("Per-fold ROC AUC:")
    print(results.pivot_table(index="fold", columns="model", values="auc_roc")
                 .round(4).to_string())

    # Summary across folds
    print("\nSummary across folds (mean ± std):")
    summary = (results.groupby("model")
               .agg(auc_mean=("auc_roc", "mean"),
                    auc_std=("auc_roc", "std"),
                    acc_mean=("accuracy", "mean"),
                    acc_std=("accuracy", "std"),
                    bacc_mean=("balanced_acc", "mean"),
                    bacc_std=("balanced_acc", "std"))
               .round(4)
               .sort_values("auc_mean", ascending=False))
    print(summary.to_string())


if __name__ == "__main__":
    main()