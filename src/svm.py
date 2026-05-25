"""
RBF Support Vector Machine for WTI next-day direction prediction.

Plugs into evaluation.py via the standard interface:
    .name / .fit(X, y) / .predict(X) / .predict_proba(X)

Design choices
--------------
- StandardScaler inside a Pipeline: SVM is scale-sensitive. The scaler
  is fit inside each CV fold so test-set statistics never leak into training.
- RBF kernel: oil price direction is not linearly separable in this feature
  space. RBF is the standard choice for non-linear SVM.
- C controls regularization (lower = wider margin, more regularization).
- gamma controls RBF bandwidth (lower = smoother decision boundary).
- The grid includes gamma=0.001 explicitly because 'scale' can be too
  aggressive on this low-signal dataset.
- No threshold logic here: evaluation.py handles it via fit_with_threshold().

Run standalone:
    uv run src/svm.py
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

try:
    from features import FEATURES, load_features
    from evaluation import fit_with_threshold, time_ordered_split
except ModuleNotFoundError:
    from src.features import FEATURES, load_features
    from src.evaluation import fit_with_threshold, time_ordered_split

_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = _ROOT / "data" / "processed" / "merged_dataset.csv"

# Grid uses pipeline prefix "svc__" so GridSearchCV targets the right step
PARAM_GRID = {
    "svc__C":     [0.1, 1.0, 10.0],
    "svc__gamma": [0.001, 0.005, 0.01, "scale"],
}


class SVMModel:
    """
    RBF SVM with StandardScaler pipeline and TimeSeriesSplit grid search.
    Follows the evaluation.py interface.
    """

    name = "SVM (RBF)"

    def __init__(
        self,
        param_grid: dict = PARAM_GRID,
        n_splits: int = 5,
        random_state: int = 42,
    ):
        self.param_grid   = param_grid
        self.n_splits     = n_splits
        self.random_state = random_state
        self._pipeline    = None
        self.best_params_: dict = {}
        self.best_cv_auc_: float = 0.0

    def _make_pipeline(self) -> Pipeline:
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=self.random_state,
            )),
        ])

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SVMModel":
        search = GridSearchCV(
            estimator=self._make_pipeline(),
            param_grid=self.param_grid,
            cv=TimeSeriesSplit(n_splits=self.n_splits),
            scoring="roc_auc",
            n_jobs=-1,
        )
        search.fit(X, y)

        self._pipeline  = search.best_estimator_
        self.best_cv_auc_ = search.best_score_
        # Strip "svc__" prefix for clean display
        self.best_params_ = {
            k.replace("svc__", ""): v
            for k, v in search.best_params_.items()
        }
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._pipeline.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._pipeline.predict_proba(X)


# ── Standalone run ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df    = load_features(CSV_PATH)
    split = time_ordered_split(df, FEATURES, "target", test_fraction=0.20)

    model   = SVMModel()
    metrics, fitted = fit_with_threshold(
        model,
        split.X_train, split.y_train,
        split.X_test,  split.y_test,
    )

    print(f"\nSVM (RBF) results")
    print(f"  Best CV AUC : {fitted.best_cv_auc_:.4f}")
    print(f"  Best params : {fitted.best_params_}")
    print(f"  Threshold   : {metrics['threshold']:.2f}")
    print(f"  Test AUC    : {metrics['auc_roc']:.4f}")
    print(f"  Accuracy    : {metrics['accuracy']:.4f}")
    print(f"  Balanced Acc: {metrics['balanced_acc']:.4f}")
    print(f"  Precision   : {metrics['precision']:.4f}")
    print(f"  Recall      : {metrics['recall']:.4f}")
    print(f"  F1          : {metrics['f1']:.4f}")
