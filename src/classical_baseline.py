"""Classical reference models: majority class and logistic regression.

Both are fitted on the training partition only and use the same normalized
features as the quantum model. The NumPy functions are shared by the
variational benchmark and the Workbench; :func:`run_logistic_baseline` keeps
the tensor API of the legacy hybrid experiments (PyTorch is imported only
there).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .metrics import classification_metrics


def majority_label(train_targets) -> float:
    """Most frequent -1/+1 label in train (ties go to +1)."""
    values = np.asarray(train_targets).reshape(-1)
    return 1.0 if np.sum(values == 1) >= np.sum(values == -1) else -1.0


def fit_logistic_regression(train_features, train_targets, seed: int = 42) -> LogisticRegression:
    """Logistic regression (C=1, lbfgs, max_iter=1000) fitted on train."""
    return LogisticRegression(random_state=seed, max_iter=1000).fit(
        np.asarray(train_features), np.asarray(train_targets).reshape(-1)
    )


def run_logistic_baseline(
    train_features,
    train_targets,
    test_features,
    test_targets,
    seed: int = 42,
) -> dict[str, float]:
    """Fit logistic regression on train and evaluate once on test (tensor API)."""
    import torch

    model = fit_logistic_regression(
        train_features.detach().cpu().numpy(), train_targets.detach().cpu().numpy(), seed
    )
    predictions = torch.from_numpy(
        np.where(model.predict(test_features.detach().cpu().numpy()) > 0, 1.0, -1.0)
    ).reshape(-1, 1)
    return classification_metrics(predictions, test_targets)
