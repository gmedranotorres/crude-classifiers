"""
XGBoost model for predicting whether WTI goes up or down.

Kept in its own file so it can be developed independently from the
other nonlinear models. It is imported by nonlinear_models.all_models()
so it participates in the shared evaluation pipeline automatically.

The class follows the same interface as RandomForestModel:
  - fit(X, y)
  - predict(X)
  - predict_proba(X)
  - get_feature_importance()
  - best_params (property)
"""

import pandas as pd

from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBClassifier


# --- Hyperparameter defaults --------------------------------------------------
DEFAULT_XGB_N_ESTIMATORS_GRID = [100, 300, 500]
DEFAULT_XGB_MAX_DEPTH_GRID = [3, 5, 7]
DEFAULT_XGB_LEARNING_RATE_GRID = [0.01, 0.05, 0.1]
DEFAULT_XGB_SUBSAMPLE_GRID = [0.7, 0.9, 1.0]
DEFAULT_N_SPLITS = 5


class XGBoostModel:
    """
    XGBoost classifier for WTI direction prediction.

    Uses the sklearn-compatible API (XGBClassifier) so it integrates
    seamlessly with GridSearchCV and TimeSeriesSplit, exactly like
    RandomForestModel.
    """

    name = "XGBoost"

    def __init__(
        self,
        n_estimators_grid=DEFAULT_XGB_N_ESTIMATORS_GRID,
        max_depth_grid=DEFAULT_XGB_MAX_DEPTH_GRID,
        learning_rate_grid=DEFAULT_XGB_LEARNING_RATE_GRID,
        subsample_grid=DEFAULT_XGB_SUBSAMPLE_GRID,
        n_splits=DEFAULT_N_SPLITS,
        scoring="roc_auc",
        random_state=42,
    ):
        # Save hyperparameter grids
        self.n_estimators_grid = n_estimators_grid
        self.max_depth_grid = max_depth_grid
        self.learning_rate_grid = learning_rate_grid
        self.subsample_grid = subsample_grid

        # Save model settings
        self.n_splits = n_splits
        self.scoring = scoring
        self.random_state = random_state

        # These will be filled after fitting the model
        self.model = None
        self.feature_names = None
        self._best_params = None

    def _build_search(self):
        """
        Create the GridSearchCV object.
        """

        # Use time-based cross-validation (same as RandomForestModel)
        cv = TimeSeriesSplit(n_splits=self.n_splits)

        # Base XGBoost model
        # eval_metric="logloss" suppresses a deprecation warning when no
        # early-stopping is used; use_label_encoder=False silences another
        # legacy warning present in older xgboost versions.
        base_model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=self.random_state,
            n_jobs=-1,
        )

        param_grid = {
            "n_estimators": self.n_estimators_grid,
            "max_depth": self.max_depth_grid,
            "learning_rate": self.learning_rate_grid,
            "subsample": self.subsample_grid,
        }

        search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv,
            scoring=self.scoring,
            n_jobs=-1,
        )

        return search

    def fit(self, X, y):
        """
        Train the XGBoost model.
        """

        # Save feature names
        self.feature_names = list(X.columns)

        # Create and run grid search
        search = self._build_search()
        search.fit(X, y)

        # Keep the best model and its hyperparameters
        self.model = search.best_estimator_
        self._best_params = search.best_params_

        return self

    def _check_fitted(self):
        """
        Check if the model has already been fitted.
        """

        if self.model is None:
            raise RuntimeError("XGBoost has not been fit yet. Call .fit() first.")

    def predict(self, X):
        """
        Predict whether WTI goes up or down.
        """

        self._check_fitted()
        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Predict the probability of each class.
        """

        self._check_fitted()
        return self.model.predict_proba(X)

    def get_feature_importance(self):
        """
        Return feature importance (gain) from largest to smallest.
        """

        self._check_fitted()

        importance = pd.Series(
            self.model.feature_importances_,
            index=self.feature_names,
            name="importance",
        )

        return importance.sort_values(ascending=False)

    @property
    def best_params(self):
        """
        Return the best hyperparameters found by GridSearchCV.
        """

        self._check_fitted()
        return self._best_params
