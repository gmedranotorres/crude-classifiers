"""
Linear model wrappers for WTI direction prediction.

Each model class is a thin wrapper around scikit-learn that:
    - Standardizes features (fit on train only, applied to all splits)
    - Performs hyperparameter selection via TimeSeriesSplit cross-validation
    - Exposes a uniform interface (.fit, .predict, .predict_proba, .get_coefficients)

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


DEFAULT_C_GRID: Sequence[float] = (0.001, 0.01, 0.1, 1, 10, 100)
DEFAULT_L1_RATIO_GRID: Sequence[float] = (0.1, 0.3, 0.5, 0.7, 0.9)
DEFAULT_N_SPLITS = 5


@dataclass
class FittedModel:
    """Bundle of artifacts produced when a model is fitted."""

    name: str
    estimator: object         # the underlying sklearn estimator
    scaler: StandardScaler    # fit on training X
    feature_names: list[str]
    best_params: dict


class LinearModel:
    """
    Base class for the three logistic regression variants.

    Subclasses set `name` and override `_build_search()` to configure the
    hyperparameter search. The base class handles standardization and
    provides the predict/coefficients API.
    """

    name: str = "linear"

    def __init__(self, n_splits: int = DEFAULT_N_SPLITS, scoring: str = "roc_auc"):
        self.n_splits = n_splits
        self.scoring = scoring
        self._fitted: FittedModel | None = None

    def _build_search(self, cv):
        """Subclasses return an sklearn estimator or *CV/GridSearchCV object."""
        raise NotImplementedError

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LinearModel":
        feature_names = list(X.columns)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X.values)

        cv = TimeSeriesSplit(n_splits=self.n_splits)
        search = self._build_search(cv)
        search.fit(X_scaled, y)

        estimator = getattr(search, "best_estimator_", search)
        best_params = self._extract_best_params(search)

        self._fitted = FittedModel(
            name=self.name,
            estimator=estimator,
            scaler=scaler,
            feature_names=feature_names,
            best_params=best_params,
        )
        return self

    def _extract_best_params(self, search) -> dict:
        if hasattr(search, "best_params_"):
            return search.best_params_
        if hasattr(search, "C_"):
            return {"C": float(search.C_[0])}
        return {}

    def _check_fitted(self) -> FittedModel:
        if self._fitted is None:
            raise RuntimeError(f"{self.name} has not been fit yet. Call .fit() first.")
        return self._fitted

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        f = self._check_fitted()
        X_scaled = f.scaler.transform(X.values)
        return f.estimator.predict(X_scaled)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        f = self._check_fitted()
        X_scaled = f.scaler.transform(X.values)
        return f.estimator.predict_proba(X_scaled)

    def get_coefficients(self) -> pd.Series:
        """Return coefficients indexed by feature name, sorted by absolute value."""
        f = self._check_fitted()
        coefs = pd.Series(f.estimator.coef_[0], index=f.feature_names)
        return coefs.reindex(coefs.abs().sort_values(ascending=False).index)

    @property
    def best_params(self) -> dict:
        return self._check_fitted().best_params


class L1Logistic(LinearModel):
    """Logistic regression with L1 (Lasso) regularization."""

    name = "L1 Lasso"

    def __init__(self, c_grid=DEFAULT_C_GRID, **kwargs):
        super().__init__(**kwargs)
        self.c_grid = list(c_grid)

    def _build_search(self, cv):
        return LogisticRegressionCV(
            Cs=self.c_grid,
            cv=cv,
            penalty="l1",
            solver="liblinear",
            scoring=self.scoring,
            max_iter=2000,
        )


class L2Logistic(LinearModel):
    """Logistic regression with L2 (Ridge) regularization."""

    name = "L2 Ridge"

    def __init__(self, c_grid=DEFAULT_C_GRID, **kwargs):
        super().__init__(**kwargs)
        self.c_grid = list(c_grid)

    def _build_search(self, cv):
        return LogisticRegressionCV(
            Cs=self.c_grid,
            cv=cv,
            penalty="l2",
            scoring=self.scoring,
            max_iter=2000,
        )


class ElasticNetLogistic(LinearModel):
    """Logistic regression with Elastic Net regularization."""

    name = "Elastic Net"

    def __init__(
        self,
        c_grid=DEFAULT_C_GRID,
        l1_ratio_grid=DEFAULT_L1_RATIO_GRID,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.c_grid = list(c_grid)
        self.l1_ratio_grid = list(l1_ratio_grid)

    def _build_search(self, cv):
        return GridSearchCV(
            LogisticRegression(
                penalty="elasticnet",
                solver="saga",
                max_iter=5000,
            ),
            param_grid={"C": self.c_grid, "l1_ratio": self.l1_ratio_grid},
            cv=cv,
            scoring=self.scoring,
        )


def all_models(**kwargs) -> list[LinearModel]:
    """Convenience helper for evaluation scripts."""
    return [L1Logistic(**kwargs), L2Logistic(**kwargs), ElasticNetLogistic(**kwargs)]