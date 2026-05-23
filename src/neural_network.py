from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

DEFAULT_HIDDEN_SIZES = (64, 32)
DEFAULT_DROPOUT = 0.2
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_WEIGHT_DECAY = 1e-4         # L2 regularization
DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_EPOCHS = 100
DEFAULT_PATIENCE = 10               # early-stopping patience (epochs)
DEFAULT_N_SPLITS = 5
DEFAULT_RANDOM_STATE = 42


class MLP(nn.Module):
    """
    Simple feed-forward network for binary classification.

    Architecture:
        input -> [Linear -> ReLU -> Dropout] x N -> Linear -> Sigmoid

    Sigmoid output is interpreted as P(WTI up tomorrow).
    """

    def __init__(self, input_size: int, hidden_sizes=DEFAULT_HIDDEN_SIZES,
                 dropout: float = DEFAULT_DROPOUT):
        super().__init__()

        layers = []
        prev_size = input_size
        for h in hidden_sizes:
            layers.append(nn.Linear(prev_size, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_size = h
        layers.append(nn.Linear(prev_size, 1))  # single logit for binary

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)   


class NeuralNetworkModel:
    """
    placeholder for docstring to be completed 
    """

    name = "Neural Network (MLP)"

    def __init__(
        self,
        hidden_sizes=DEFAULT_HIDDEN_SIZES,
        dropout: float = DEFAULT_DROPOUT,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        weight_decay: float = DEFAULT_WEIGHT_DECAY,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_epochs: int = DEFAULT_MAX_EPOCHS,
        patience: int = DEFAULT_PATIENCE,
        n_splits: int = DEFAULT_N_SPLITS,
        random_state: int = DEFAULT_RANDOM_STATE,
    ):
        self.hidden_sizes = tuple(hidden_sizes)
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.n_splits = n_splits
        self.random_state = random_state

        self.model = None
        self.scaler = None
        self.feature_names = None
        self._best_params = None

    def _train_one_run(self, X_train_t, y_train_t, X_val_t, y_val_t):
        """
        placeholder
        """
        torch.manual_seed(self.random_state)

        model = MLP(
            input_size=X_train_t.shape[1],
            hidden_sizes=self.hidden_sizes,
            dropout=self.dropout,
        )
        optimizer = optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        loss_fn = nn.BCEWithLogitsLoss()

        best_val_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0

        n_train = X_train_t.shape[0]
        for epoch in range(self.max_epochs):
            # Shuffle and batch the training data
            perm = torch.randperm(n_train)
            for start in range(0, n_train, self.batch_size):
                idx = perm[start:start + self.batch_size]
                model.train()
                optimizer.zero_grad()
                logits = model(X_train_t[idx])
                loss = loss_fn(logits, y_train_t[idx])
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(X_val_t)
                val_loss = loss_fn(val_logits, y_val_t).item()

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        model.load_state_dict(best_state)
        return model, best_val_loss

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "NeuralNetworkModel":
        """
        placeholder
        """
        self.feature_names = list(X.columns)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X.values)

        tscv = TimeSeriesSplit(n_splits=self.n_splits)
        train_idx, val_idx = list(tscv.split(X_scaled))[-1]

        X_train_t = torch.tensor(X_scaled[train_idx], dtype=torch.float32)
        y_train_t = torch.tensor(y[train_idx], dtype=torch.float32)
        X_val_t = torch.tensor(X_scaled[val_idx], dtype=torch.float32)
        y_val_t = torch.tensor(y[val_idx], dtype=torch.float32)

        arch_grid = [(32,), (64, 32), (128, 64)]
        lr_grid = [1e-3, 5e-4]

        best_overall_loss = float("inf")
        best_model = None
        best_config = None

        for arch in arch_grid:
            for lr in lr_grid:
                self.hidden_sizes = arch
                self.learning_rate = lr
                model, val_loss = self._train_one_run(
                    X_train_t, y_train_t, X_val_t, y_val_t
                )
                if val_loss < best_overall_loss:
                    best_overall_loss = val_loss
                    best_model = model
                    best_config = (arch, lr)

        self.hidden_sizes, self.learning_rate = best_config
        self.model = best_model

        self._best_params = {
            "hidden_sizes": self.hidden_sizes,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "best_val_loss": round(best_overall_loss, 4),
        }
        return self

    def _check_fitted(self):
        if self.model is None:
            raise RuntimeError(
                "Neural network has not been fit yet. Call .fit() first."
            )

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Returns shape (n, 2): [P(down), P(up)], matching sklearn's convention.
        """
        self._check_fitted()
        X_scaled = self.scaler.transform(X.values)
        X_t = torch.tensor(X_scaled, dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(X_t)
            probs_up = torch.sigmoid(logits).numpy()
        return np.column_stack([1 - probs_up, probs_up])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Class predictions using the standard 0.5 threshold."""
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    
    def get_feature_importance(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        n_repeats: int = 10,
    ) -> pd.Series:
        """
        placeholder
        """
        self._check_fitted()
        from sklearn.metrics import roc_auc_score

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