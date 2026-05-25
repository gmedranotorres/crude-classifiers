"""
Evaluation utilities for the WTI direction-prediction project.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable
from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def choose_best_threshold(y_true, y_proba):
    """
    Choose the probability threshold that balances false positives
    and false negatives.

    Primary goal:
    - Minimize the gap between FP rate and FN rate.

    Tie-breaker:
    - Choose the threshold with higher balanced accuracy.
    """
    thresholds = np.arange(0.42, 0.59, 0.01)

    best_threshold = 0.50
    best_gap = float("inf")
    best_bacc = -1.0

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        cm = confusion_matrix(y_true, y_pred)

        if cm.shape != (2, 2):
            continue

        tn, fp, fn, tp = cm.ravel()

        fp_rate = fp / (tn + fp + 1e-9)
        fn_rate = fn / (fn + tp + 1e-9)

        gap = abs(fp_rate - fn_rate)
        bacc = balanced_accuracy_score(y_true, y_pred)

        if gap < best_gap or (gap == best_gap and bacc > best_bacc):
            best_gap = gap
            best_bacc = bacc
            best_threshold = threshold

    return best_threshold, best_bacc


def fit_with_threshold(model, X_train, y_train, X_test, y_test, validation_fraction=0.20):
    """
    Fit a model and choose the classification threshold using a validation set.
    The test set is not used to choose the threshold.
    """
    validation_start = int(len(X_train) * (1 - validation_fraction))

    X_subtrain = X_train.iloc[:validation_start]
    y_subtrain = y_train[:validation_start]

    X_valid = X_train.iloc[validation_start:]
    y_valid = y_train[validation_start:]

    # First fit: only to find the best threshold.
    threshold_model = deepcopy(model)
    threshold_model.fit(X_subtrain, y_subtrain)

    valid_proba = threshold_model.predict_proba(X_valid)[:, 1]
    best_threshold, validation_balanced_acc = choose_best_threshold(
        y_valid,
        valid_proba,
    )

    # Second fit: train again using all training data.
    final_model = deepcopy(model)
    final_model.fit(X_train, y_train)

    test_proba = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_threshold).astype(int)

    metrics = compute_metrics(
        model.name,
        y_test,
        test_pred,
        test_proba,
    )

    metrics["threshold"] = best_threshold
    metrics["validation_balanced_acc"] = validation_balanced_acc

    return metrics, final_model


def run_comparison_with_thresholds(
    df,
    models,
    feature_cols,
    target_col="target",
    test_fraction=0.20,
):
    """
    Similar to run_comparison(), but trained models use a tuned threshold
    instead of the default 0.50 cutoff.
    """
    split = time_ordered_split(df, feature_cols, target_col, test_fraction)
    results = []

    # Baselines
    always_up_pred = baseline_always_up(split.y_test)
    coin_flip_pred = baseline_coin_flip(split.y_test)
    momentum_pred = baseline_momentum(df, split.test_index)

    results.append(compute_metrics("Always up", split.y_test, always_up_pred))
    results.append(compute_metrics("Coin flip", split.y_test, coin_flip_pred))
    results.append(compute_metrics("Momentum", split.y_test, momentum_pred))

    fitted_models = {}

    for model in models:
        metrics, fitted_model = fit_with_threshold(
            model,
            split.X_train,
            split.y_train,
            split.X_test,
            split.y_test,
        )

        results.append(metrics)
        fitted_models[model.name] = fitted_model

    return pd.DataFrame(results), fitted_models


def run_walk_forward_validation(
    df,
    models,
    feature_cols,
    target_col="target",
    n_splits=5,
):
    """
    Walk-forward validation for time series.

    Example:
    Fold 1: train early period, test next period
    Fold 2: train longer period, test next period
    Fold 3: train even longer period, test next period
    """
    X = df[feature_cols]
    y = df[target_col].astype(int).values

    splitter = TimeSeriesSplit(n_splits=n_splits)
    all_results = []

    for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
        X_train = X.iloc[train_idx]
        y_train = y[train_idx]

        X_test = X.iloc[test_idx]
        y_test = y[test_idx]

        test_index = df.index[test_idx]

        # Baselines
        baseline_rows = [
            compute_metrics("Always up", y_test, baseline_always_up(y_test)),
            compute_metrics("Coin flip", y_test, baseline_coin_flip(y_test, seed=fold)),
            compute_metrics("Momentum", y_test, baseline_momentum(df, test_index)),
        ]

        for row in baseline_rows:
            row["fold"] = fold
            row["threshold"] = np.nan
            row["validation_balanced_acc"] = np.nan
            all_results.append(row)

        # Trained models
        for model in models:
            metrics, _ = fit_with_threshold(
                model,
                X_train,
                y_train,
                X_test,
                y_test,
            )

            metrics["fold"] = fold
            all_results.append(metrics)

    return pd.DataFrame(all_results)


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

    AUC and Brier are only computed when probabilities are supplied.
    """
    out = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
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
    Run the full comparison using the default model threshold.

    For the preferred threshold-tuned comparison, use:
        run_comparison_with_thresholds()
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