"""Model-independent metrics for binary experiments (labels -1/+1).

NumPy is the single implementation used by every training line and by the
Workbench. :func:`classification_metrics` keeps the tensor API of the legacy
hybrid path (PyTorch) on top of the same counts; this module does not import
PyTorch.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _validated(predictions, targets) -> tuple[np.ndarray, np.ndarray]:
    prediction_values = np.asarray(predictions, dtype=float).reshape(-1)
    target_values = np.asarray(targets, dtype=float).reshape(-1)
    if prediction_values.shape != target_values.shape or not target_values.size:
        raise ValueError("predictions and targets must have equal non-empty shape.")
    if not np.isfinite(prediction_values).all() or not np.isfinite(target_values).all():
        raise ValueError("predictions and targets must be finite.")
    if not np.all((target_values == -1.0) | (target_values == 1.0)):
        raise ValueError("binary targets must use the -1/+1 encoding.")
    return prediction_values, target_values


def _labels(predictions, targets, validate: bool) -> tuple[np.ndarray, np.ndarray]:
    if validate:
        predicted_values, actual = _validated(predictions, targets)
    else:
        predicted_values = np.asarray(predictions, dtype=float).reshape(-1)
        actual = np.asarray(targets, dtype=float).reshape(-1)
    return np.where(predicted_values >= 0.0, 1.0, -1.0), actual


def _counts(predicted: np.ndarray, actual: np.ndarray) -> dict[str, int]:
    return {
        "tp": int(np.sum((actual == 1) & (predicted == 1))),
        "fp": int(np.sum((actual != 1) & (predicted == 1))),
        "tn": int(np.sum((actual != 1) & (predicted != 1))),
        "fn": int(np.sum((actual == 1) & (predicted != 1))),
    }


def confusion_counts(predictions, targets, *, validate: bool = False) -> dict[str, int]:
    """True/false positives/negatives of sign(predictions) against -1/+1 targets."""
    return _counts(*_labels(predictions, targets, validate))


def _ratios(counts: dict[str, int]) -> tuple[float, float, float]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def binary_metrics(predictions, targets, *, validate: bool = False) -> dict[str, Any]:
    """Accuracy, precision, recall, F1, balanced accuracy, confusion counts and support."""
    predicted, actual = _labels(predictions, targets, validate)
    counts = _counts(predicted, actual)
    precision, recall, f1 = _ratios(counts)
    specificity = counts["tn"] / (counts["tn"] + counts["fp"]) if counts["tn"] + counts["fp"] else 0.0
    return {
        "accuracy": float(np.mean(predicted == actual)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float(0.5 * (recall + specificity)),
        "confusion": counts,
        "support": int(actual.size),
    }


def basic_binary_metrics(predictions, targets, *, validate: bool = True) -> dict[str, float]:
    """Accuracy, precision, recall and F1 only (the format of the QGD records)."""
    metrics = binary_metrics(predictions, targets, validate=validate)
    return {name: metrics[name] for name in ("accuracy", "precision", "recall", "f1")}


def mse(predictions, targets) -> float:
    """Mean squared error between real-valued outputs and -1/+1 targets."""
    return float(np.mean((np.asarray(predictions).reshape(-1) - np.asarray(targets).reshape(-1)) ** 2))


def classification_metrics(predictions, targets) -> dict[str, float]:
    """Accuracy, precision, recall and F1 for -1/+1 tensors (legacy hybrid path).

    Same validation and output as before the NumPy unification; accuracy is a
    float32 mean, as the historical ``(predicted == expected).float().mean()``.
    """
    if predictions.numel() == 0 or predictions.shape != targets.shape:
        raise ValueError("predictions and targets must have the same non-empty shape.")
    if not predictions.is_floating_point() or not targets.is_floating_point():
        raise TypeError("predictions and targets must use floating-point tensors.")
    prediction_values = predictions.detach().cpu().numpy()
    target_values = targets.detach().cpu().numpy()
    if not np.isfinite(prediction_values).all() or not np.isfinite(target_values).all():
        raise ValueError("predictions and targets must contain only finite values.")
    if not np.all((target_values == -1.0) | (target_values == 1.0)):
        raise ValueError("targets must use the -1/+1 binary encoding.")
    counts = confusion_counts(prediction_values, target_values)
    precision, recall, f1 = _ratios(counts)
    total = sum(counts.values())
    correct = counts["tp"] + counts["tn"]
    return {
        "accuracy": float(np.float32(correct) / np.float32(total)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": float(total),
    }
