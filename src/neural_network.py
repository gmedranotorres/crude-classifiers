"""
Neural network model for WTI direction prediction.

A compact feed-forward multi-layer perceptron built in PyTorch.

Design rationale
----------------
Our dataset is small (~1,300 trading days) and tabular. In this regime,
large or deep neural networks overfit badly and are routinely outperformed
by linear models and gradient-boosted trees. We therefore deliberately use
a small MLP (one or two narrow hidden layers) with dropout and weight
decay. This is a principled choice for the data, not a limitation: the goal
is a well-regularized, well-tuned compact network that can be compared
fairly against the other model families.

The class follows the same interface as our linear and non-linear models
(.fit, .predict, .predict_proba, .best_params, .get_feature_importance)
so it plugs into evaluation.run_comparison() without changes.

"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


# --- Defaults -----------------------------------------------------------------
DEFAULT_DROPOUT = 0.2
DEFAULT_WEIGHT_DECAY = 1e-4         # L2 regularization
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_EPOCHS = 200
DEFAULT_PATIENCE = 15               # early-stopping patience (epochs)
DEFAULT_N_SPLITS = 5
DEFAULT_RANDOM_STATE = 42

# Hyperparameter search grid. Kept compact and appropriate for a small
# tabular dataset: shallow, narrow architectures plus light regularization.
DEFAULT_ARCH_GRID = [(32,), (64,), (64, 32)]
DEFAULT_LR_GRID = [1e-3, 5e-4]
DEFAULT_DROPOUT_GRID = [0.1, 0.3]


def _set_seed(seed: int) -> None:
    """Set seeds across numpy and torch for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --- Network architecture -----------------------------------------------------
class MLP(nn.Module):
    """
    Feed-forward network for binary classification.

    Architecture:
        input -> [Linear -> ReLU -> Dropout] x N -> Linear (1 logit)

    Outputs a single raw logit; sigmoid is applied outside the module
    """

    def __init__(self, input_size: int, hidden_sizes, dropout: float):
        super().__init__()
        layers = []
        prev_size = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = h
        layers.append(nn.Linear(prev_size, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class NeuralNetworkModel:
    
    name = "Neural Network (MLP)"

    def __init__(
        self,
        arch_grid=DEFAULT_ARCH_GRID,
        lr_grid=DEFAULT_LR_GRID,
        dropout_grid=DEFAULT_DROPOUT_GRID,
        weight_decay: float = DEFAULT_WEIGHT_DECAY,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_epochs: int = DEFAULT_MAX_EPOCHS,
        patience: int = DEFAULT_PATIENCE,
        n_splits: int = DEFAULT_N_SPLITS,
        random_state: int = DEFAULT_RANDOM_STATE,
    ):
        self.arch_grid = list(arch_grid)
        self.lr_grid = list(lr_grid)
        self.dropout_grid = list(dropout_grid)
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.n_splits = n_splits
        self.random_state = random_state

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Filled in after .fit()
        self.model = None
        self.scaler = None
        self.feature_names = None
        self._best_params = None

    # --- training -------------------------------------------------------------
    def _train_one_run(
        self, X_train_t, y_train_t, X_val_t, y_val_t,
        hidden_sizes, learning_rate, dropout, pos_weight,
    ):
        
        _set_seed(self.random_state)

        model = MLP(X_train_t.shape[1], hidden_sizes, dropout).to(self.device)
        optimizer = optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=self.weight_decay
        )
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best_val_auc = -np.inf
        best_state = None
        epochs_without_improvement = 0
        n_train = X_train_t.shape[0]

        for _ in range(self.max_epochs):
            perm = torch.randperm(n_train)
            model.train()
            for start in range(0, n_train, self.batch_size):
                idx = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                logits = model(X_train_t[idx])
                loss = loss_fn(logits, y_train_t[idx])
                loss.backward()
                optimizer.step()

            # Validation AUC (primary metric)
            model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
            y_val_np = y_val_t.cpu().numpy()
            if len(np.unique(y_val_np)) < 2:
                val_auc = 0.5
            else:
                val_auc = roc_auc_score(y_val_np, val_probs)

            if val_auc > best_val_auc + 1e-5:
                best_val_auc = val_auc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        model.load_state_dict(best_state)
        return model, best_val_auc

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "NeuralNetworkModel":
        """
        Standardize features (fit on training data only), then grid-search
        over architecture, learning rate, and dropout. Each configuration is
        evaluated by validation AUC on the last TimeSeriesSplit fold, and the
        best configuration is retained.
        """
        self.feature_names = list(X.columns)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X.values)
        y = np.asarray(y)

        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        train_idx, val_idx = list(tscv.split(X_scaled))[-1]

        X_train_t = torch.tensor(X_scaled[train_idx], dtype=torch.float32, device=self.device)
        y_train_t = torch.tensor(y[train_idx], dtype=torch.float32, device=self.device)
        X_val_t = torch.tensor(X_scaled[val_idx], dtype=torch.float32, device=self.device)
        y_val_t = torch.tensor(y[val_idx], dtype=torch.float32, device=self.device)

        n_pos = float((y[train_idx] == 1).sum())
        n_neg = float((y[train_idx] == 0).sum())
        pos_weight = torch.tensor(
            [n_neg / n_pos if n_pos > 0 else 1.0],
            dtype=torch.float32, device=self.device,
        )

        best_val_auc = -np.inf
        best_model = None
        best_config = None

        for arch in self.arch_grid:
            for lr in self.lr_grid:
                for dropout in self.dropout_grid:
                    model, val_auc = self._train_one_run(
                        X_train_t, y_train_t, X_val_t, y_val_t,
                        hidden_sizes=arch, learning_rate=lr,
                        dropout=dropout, pos_weight=pos_weight,
                    )
                    if val_auc > best_val_auc:
                        best_val_auc = val_auc
                        best_model = model
                        best_config = (arch, lr, dropout)

        self.model = best_model
        self._best_params = {
            "hidden_sizes": best_config[0],
            "learning_rate": best_config[1],
            "dropout": best_config[2],
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "best_val_auc": round(float(best_val_auc), 4),
        }
        return self

    def _check_fitted(self):
        if self.model is None:
            raise RuntimeError(
                "Neural network has not been fit yet. Call .fit() first."
            )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return shape (n, 2): [P(down), P(up)], matching sklearn convention."""
        self._check_fitted()
        X_scaled = self.scaler.transform(X.values)
        X_t = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        self.model.eval()
        with torch.no_grad():
            probs_up = torch.sigmoid(self.model(X_t)).cpu().numpy()
        return np.column_stack([1 - probs_up, probs_up])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Class predictions using the standard 0.5 threshold."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    # --- interpretation -------------------------------------------------------
    def get_feature_importance(
        self, X: pd.DataFrame = None, y: np.ndarray = None, n_repeats: int = 10
    ) -> pd.Series:
        """
        Permutation importance computed on real data.

        For each feature, shuffle its values (breaking its relationship with
        the target), re-score AUC, and measure how much AUC drops. A larger
        drop means the feature mattered more. Averaged over `n_repeats`
        shuffles per feature to reduce noise.

        X and y are required (unlike the tree models, which expose built-in
        importances). Pass the held-out test set for the most meaningful
        result. The optional signature keeps a uniform interface with the
        other models so a shared runner can call .get_feature_importance().
        """
        self._check_fitted()
        if X is None or y is None:
            raise ValueError(
                "Neural network feature importance requires X and y "
                "(e.g. the test set). Call get_feature_importance(X_test, y_test)."
            )
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        base_auc = roc_auc_score(y, self.predict_proba(X)[:, 1])

        importances = {}
        for col in self.feature_names:
            drops = []
            for _ in range(n_repeats):
                X_perm = X.copy()
                X_perm[col] = rng.permutation(X_perm[col].values)
                perm_auc = roc_auc_score(y, self.predict_proba(X_perm)[:, 1])
                drops.append(base_auc - perm_auc)
            importances[col] = float(np.mean(drops))

        s = pd.Series(importances, name="importance")
        return s.sort_values(ascending=False)

    @property
    def best_params(self) -> dict:
        self._check_fitted()
        return self._best_params


def all_models(**kwargs) -> list:
    """Convenience helper for evaluation scripts."""
    return [NeuralNetworkModel(**kwargs)]