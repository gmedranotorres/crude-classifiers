"""
Nonlinear models for predicting whether WTI goes up or down.

This file currently creates a Random Forest model.
The model can:

- fit the data
- predict classes
- predict probabilities
- return best hyperparameters
- return feature importance
"""

import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit


# Hyperparameter options for GridSearchCV
DEFAULT_N_ESTIMATORS_GRID = [100, 300, 500]
DEFAULT_MAX_DEPTH_GRID = [3, 5, 10, None]
DEFAULT_MIN_SAMPLES_SPLIT_GRID = [2, 5, 10]
DEFAULT_N_SPLITS = 5


class RandomForestModel:
    """
    Random Forest model for WTI direction prediction.
    """

    name = "Random Forest"

    def __init__(
        self,
        n_estimators_grid=DEFAULT_N_ESTIMATORS_GRID,
        max_depth_grid=DEFAULT_MAX_DEPTH_GRID,
        min_samples_split_grid=DEFAULT_MIN_SAMPLES_SPLIT_GRID,
        n_splits=DEFAULT_N_SPLITS,
        scoring="roc_auc",
        random_state=42,
    ):

        # Save the hyperparameter grids
        self.n_estimators_grid = n_estimators_grid
        self.max_depth_grid = max_depth_grid
        self.min_samples_split_grid = min_samples_split_grid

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

        # Use time-based cross-validation
        cv = TimeSeriesSplit(
            n_splits=self.n_splits
        )

        # Create the basic Random Forest model
        base_model = RandomForestClassifier(
            random_state=self.random_state,
            n_jobs=-1
        )

        # Define the hyperparameters to test
        param_grid = {
            "n_estimators": self.n_estimators_grid,
            "max_depth": self.max_depth_grid,
            "min_samples_split": self.min_samples_split_grid,
        }

        # Create the grid search
        search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=cv,
            scoring=self.scoring,
            n_jobs=-1
        )

        return search

    def fit(self, X, y):
        """
        Train the Random Forest model.
        """

        # Save feature names
        self.feature_names = list(X.columns)

        # Create grid search
        search = self._build_search()

        # Fit grid search
        search.fit(X, y)

        # Save the best model
        self.model = search.best_estimator_

        # Save the best hyperparameters
        self._best_params = search.best_params_

        return self

    def _check_fitted(self):
        """
        Check if the model has already been fitted.
        """

        if self.model is None:
            raise RuntimeError("Random Forest has not been fit yet. Call .fit() first.")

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
        Return feature importance from largest to smallest.
        """

        self._check_fitted()

        importance = pd.Series(
            self.model.feature_importances_,
            index=self.feature_names,
            name="importance"
        )

        importance = importance.sort_values(
            ascending=False
        )

        return importance

    @property
    def best_params(self):
        """
        Return the best hyperparameters found by GridSearchCV.
        """

        self._check_fitted()

        return self._best_params


def all_models(**kwargs):
    """
    Return all nonlinear models used in the evaluation script.
    """
    from src.xgboost_model import XGBoostModel

    models = [
        RandomForestModel(**kwargs),
        XGBoostModel(**kwargs),
    ]

    return models