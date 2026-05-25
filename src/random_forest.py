"""
Random Forest for WTI next-day direction prediction.

Plugs into evaluation.py via the standard interface:
    .name / .fit(X, y) / .predict(X) / .predict_proba(X)

Design choices
--------------
- TimeSeriesSplit inside GridSearchCV: financial data cannot be shuffled.
  Each CV fold trains on the past and tests on the immediate future.
- class_weight="balanced": guards against predicting the majority class
  when class balance shifts across training windows.
- Regularization is controlled by max_depth, min_samples_leaf, max_features.
  The grid intentionally includes shallow/wide configs because this dataset
  has ~1000 rows and weak signal — deep trees overfit badly.
- No threshold logic here: evaluation.py handles it via fit_with_threshold().

Run standalone:
    uv run src/random_forest.py
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import roc_auc_score

try:
    from features import FEATURES, load_features
    from evaluation import fit_with_threshold, time_ordered_split
except ModuleNotFoundError:
    from src.features import FEATURES, load_features
    from src.evaluation import fit_with_threshold, time_ordered_split

_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = _ROOT / "data" / "processed" / "merged_dataset.csv"

PARAM_GRID = {
    "n_estimators":     [100, 200, 300],
    "max_depth":        [3, 5, 8, None],
    "min_samples_leaf": [10, 20, 40],
    "max_features":     ["sqrt", 0.5],
}


class RandomForestModel:
    """
    Random Forest with TimeSeriesSplit grid search.
    Follows the evaluation.py interface.
    """

    name = "Random Forest"

    def __init__(
        self,
        param_grid: dict = PARAM_GRID,
        n_splits: int = 5,
        random_state: int = 42,
    ):
        self.param_grid   = param_grid
        self.n_splits     = n_splits
        self.random_state = random_state
        self._model       = None
        self._feature_names: list[str] = []
        self.best_params_: dict = {}
        self.best_cv_auc_: float = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "RandomForestModel":
        self._feature_names = list(X.columns)

        base = RandomForestClassifier(
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )
        search = GridSearchCV(
            estimator=base,
            param_grid=self.param_grid,
            cv=TimeSeriesSplit(n_splits=self.n_splits),
            scoring="roc_auc",
            n_jobs=-1,
        )
        search.fit(X, y)

        self._model         = search.best_estimator_
        self.best_params_   = search.best_params_
        self.best_cv_auc_   = search.best_score_
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self._model.predict_proba(X)

    @property
    def feature_importances(self) -> pd.Series:
        return pd.Series(
            self._model.feature_importances_,
            index=self._feature_names,
        ).sort_values(ascending=False)


# ── Standalone run ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df    = load_features(CSV_PATH)
    split = time_ordered_split(df, FEATURES, "target", test_fraction=0.20)

    model   = RandomForestModel()
    metrics, fitted = fit_with_threshold(
        model,
        split.X_train, split.y_train,
        split.X_test,  split.y_test,
    )

    print(f"\nRandom Forest results")
    print(f"  Best CV AUC : {fitted.best_cv_auc_:.4f}")
    print(f"  Best params : {fitted.best_params_}")
    print(f"  Threshold   : {metrics['threshold']:.2f}")
    print(f"  Test AUC    : {metrics['auc_roc']:.4f}")
    print(f"  Accuracy    : {metrics['accuracy']:.4f}")
    print(f"  Balanced Acc: {metrics['balanced_acc']:.4f}")
    print(f"  Precision   : {metrics['precision']:.4f}")
    print(f"  Recall      : {metrics['recall']:.4f}")
    print(f"  F1          : {metrics['f1']:.4f}")
