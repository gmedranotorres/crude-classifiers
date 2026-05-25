"""
Walk-forward validation for Random Forest and SVM using
evaluation.run_walk_forward_validation.

Pattern: hyperparameters were pre-tuned once on a single holdout (see
random_forest.py / svm.py). Here we freeze those best params and walk
forward with them across expanding-window folds. Re-tuning inside every
fold would be ~25 grid searches and is rarely worth the cost on this data.

We freeze a parameter by passing a single-value grid: GridSearchCV then has
exactly one configuration to "search", so no real tuning happens — it just
fits that configuration on each fold.

"""

from __future__ import annotations

from pathlib import Path
import pandas as pd

# Imports work whether run as a module (python -m src.run_walk_forward)
# or as a script from inside src/ (python src/run_walk_forward.py).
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


_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = _ROOT / "data" / "processed" / "merged_dataset.csv"


# Best params from the single-holdout CV grid search already run in
# random_forest.py and svm.py. We express each as a single-value grid so
# the model "freezes" that configuration instead of re-tuning every fold.
RF_BEST_GRID = {
    "n_estimators": [300],
    "max_depth": [3],
    "min_samples_leaf": [10],
    "max_features": ["sqrt"],
}

# SVM grid keys use the pipeline prefix "svc__" (see svm.py). kernel is already
# fixed to "rbf" inside the pipeline, so we only freeze C and gamma.
# These match what svm.py selects when tuned on the current 15-feature data
# (C=0.1 from an earlier feature set was over-regularized and scored poorly).
SVM_BEST_GRID = {
    "svc__C": [1.0],
    "svc__gamma": [0.005],
}


def main(n_splits: int = 5) -> None:
    df = load_features(CSV_PATH)
    feats = [c for c in FEATURES if c in df.columns]
    df = df.dropna(subset=feats + ["target"])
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

    # Per-fold AUC table (rows = fold, cols = model)
    print("Per-fold ROC AUC:")
    print(
        results.pivot_table(index="fold", columns="model", values="auc_roc")
        .round(4)
        .to_string()
    )

    # Summary across folds
    print("\nSummary across folds (mean +/- std):")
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