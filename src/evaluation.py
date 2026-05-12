"""
Evaluation utilities for the WTI direction-prediction project.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


# --- Data split ---------------------------------------------------------------
@dataclass
class Split:
    """Time-ordered split of features and target."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    train_index: pd.Index
    test_index: pd.Index


def time_ordered_split(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "target",
    test_fraction: float = 0.2,
) -> Split:
    """
    Split a time-indexed dataframe into train and test by date order.
    """
    n = len(df)
    split_idx = int(n * (1 - test_fraction))

    X = df[feature_cols]
    y = df[target_col].astype(int).values

    return Split(
        X_train=X.iloc[:split_idx],
        X_test=X.iloc[split_idx:],
        y_train=y[:split_idx],
        y_test=y[split_idx:],
        train_index=df.index[:split_idx],
        test_index=df.index[split_idx:],
    )


# --- Baselines ----------------------------------------------------------------
def baseline_always_up(y_test: np.ndarray) -> np.ndarray:
    return np.ones_like(y_test)


def baseline_coin_flip(y_test: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=len(y_test))


def baseline_momentum(df: pd.DataFrame, test_index: pd.Index) -> np.ndarray:
    """Predict the same direction as the previous day's return."""
    lag_returns = df.loc[test_index, "lag_return_1"].values
    return (lag_returns > 0).astype(int)


# --- Metrics ------------------------------------------------------------------
def compute_metrics(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> dict:
    """
    Compute standard binary classification metrics.

    AUC and Brier are only computed when probabilities are supplied
    """
    out = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    if y_proba is not None:
        out["auc_roc"] = roc_auc_score(y_true, y_proba)
        out["brier"] = brier_score_loss(y_true, y_proba)
    else:
        out["auc_roc"] = np.nan
        out["brier"] = np.nan
    return out


def confusion_matrix_df(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Confusion matrix as a labelled dataframe for nicer printing."""
    cm = confusion_matrix(y_true, y_pred)
    return pd.DataFrame(
        cm,
        index=["actual_down", "actual_up"],
        columns=["pred_down", "pred_up"],
    )


# --- End-to-end runner --------------------------------------------------------
def run_comparison(
    df: pd.DataFrame,
    models: Iterable,
    feature_cols: list[str],
    target_col: str = "target",
    test_fraction: float = 0.2,
) -> tuple[pd.DataFrame, dict]:
    """
    Run the full comparison: split, evaluate baselines, fit and evaluate each
    model. Returns a results dataframe and a dict of fitted models keyed by name.
    """
    split = time_ordered_split(df, feature_cols, target_col, test_fraction)
    results = []

    # Baselines
    results.append(compute_metrics(
        "Always up", split.y_test, baseline_always_up(split.y_test)
    ))
    results.append(compute_metrics(
        "Coin flip", split.y_test, baseline_coin_flip(split.y_test)
    ))
    results.append(compute_metrics(
        "Momentum", split.y_test, baseline_momentum(df, split.test_index)
    ))

    # Trained models
    fitted_models: dict[str, object] = {}
    for model in models:
        model.fit(split.X_train, split.y_train)
        y_pred = model.predict(split.X_test)
        y_proba = model.predict_proba(split.X_test)[:, 1]
        results.append(compute_metrics(model.name, split.y_test, y_pred, y_proba))
        fitted_models[model.name] = model

    return pd.DataFrame(results), fitted_models