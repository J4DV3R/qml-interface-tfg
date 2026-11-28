"""Split and preprocess a dataset without leaking information from validation/test.

The split and the preprocessing are those of the core (``src.datasets``):
stratified ``train_test_split`` calls, scaler/PCA/min-max fitted on train only
and float32 rounding of the encoded features. A workflow configured like the
phase-C experiments therefore yields exactly the same partitions. This module
only adds the Workbench's choices (percentages, when to apply PCA) and the
provenance record shown in the report.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from src.datasets import PARTITIONS, prepare_binary_partitions

from .data import Dataset, Splits


def _fingerprint(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(array, dtype=float)).tobytes()).hexdigest()


def split_and_preprocess(dataset: Dataset, *, train_percent: int, validation_percent: int, seed: int,
                         n_features: int | None, reduction: str) -> Splits:
    """Stratified split + (standardization and PCA) + min-max to [0, 1], all fitted on train.

    ``reduction``: ``"auto"`` applies PCA when the dataset has more features than
    ``n_features``; ``"pca"`` always applies it; ``"none"`` never does (then the
    feature count must already match).
    """
    values = np.asarray(dataset.features, dtype=float)
    labels = np.asarray(dataset.labels)
    if len(np.unique(labels)) != 2:
        raise ValueError("solo se admiten problemas binarios (exactamente dos clases).")
    n = len(values)
    train_count = round(n * train_percent / 100)
    validation_count = round(n * validation_percent / 100)
    if train_count < 2 or validation_count < 1 or n - train_count - validation_count < 1:
        raise ValueError("los porcentajes dejan alguna partición vacía.")

    use_pca = reduction == "pca" or (reduction == "auto" and n_features is not None and values.shape[1] > n_features)
    if use_pca:
        if n_features is None:
            raise ValueError("PCA requiere que el algoritmo declare su número de características.")
        if n_features > values.shape[1] or n_features > train_count:
            raise ValueError("el número de componentes PCA supera las dimensiones de train.")
    elif n_features is not None and values.shape[1] != n_features:
        raise ValueError(
            f"el algoritmo necesita {n_features} características y el dataset tiene {values.shape[1]}; "
            "activa la reducción PCA.")

    prepared = prepare_binary_partitions(values, labels, train_count=train_count,
                                         validation_count=validation_count, seed=seed,
                                         n_components=n_features if use_pca else None)
    xs = [prepared.partition(name)[0].astype(float) for name in PARTITIONS]
    ys = [prepared.partition(name)[1] for name in PARTITIONS]
    classes = prepared.classes
    description: dict[str, Any] = {
        "percentages": {"train": train_percent, "validation": validation_percent,
                        "test": 100 - train_percent - validation_percent},
        "seed": seed,
        "stratified": True,
        "steps": list(prepared.steps),
        "label_mapping": {str(classes[0]): -1, str(classes[1]): 1},
        "sizes": {"train": len(ys[0]), "validation": len(ys[1]), "test": len(ys[2])},
        "fingerprints": {name: {"features_sha256": _fingerprint(x), "targets_sha256": _fingerprint(y)}
                         for name, x, y in zip(PARTITIONS, xs, ys)},
    }
    return Splits(xs[0], ys[0], xs[1], ys[1], xs[2], ys[2], description)
