"""Reproducible dataset loading and preprocessing.

NumPy core (shared by every training line and by the Workbench):

* :func:`load_binary_iris_arrays` and :func:`load_breast_cancer_arrays`: raw
  features and labels.
* :func:`stratified_split`: train/validation/test with two stratified
  ``train_test_split`` calls and a fixed seed.
* :func:`preprocess_partitions`: optional standardization + PCA and min-max to
  [0, 1], all fitted on train only; values outside the training range are
  clipped and the result is rounded to float32 (the precision of the encoders).
* :func:`prepare_binary_partitions`: both steps plus -1/+1 labels.

The tensor loaders (:func:`split_dataset`, :func:`load_binary_iris_splits`,
:func:`load_binary_breast_cancer_splits`) keep the API of the legacy hybrid
path; they convert the core's arrays to PyTorch tensors and import PyTorch only
when called. The partitions match the fingerprints stored with the phase B/C
results (``tests/test_datasets.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PARTITIONS = ("train", "validation", "test")


# --------------------------------------------------------------------- NumPy core
@dataclass(frozen=True)
class ArraySplits:
    """Preprocessed partitions as NumPy arrays (features float32, targets -1/+1 float)."""

    train_features: np.ndarray
    train_targets: np.ndarray
    validation_features: np.ndarray
    validation_targets: np.ndarray
    test_features: np.ndarray
    test_targets: np.ndarray
    classes: tuple[Any, Any]
    steps: tuple[str, ...]

    def partition(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        return getattr(self, f"{name}_features"), getattr(self, f"{name}_targets")


def load_binary_iris_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Iris setosa (-1) and versicolor (+1)."""
    iris = load_iris()
    selected = iris.target < 2
    return iris.data[selected], 2 * iris.target[selected] - 1


def load_breast_cancer_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Breast Cancer Wisconsin (30 features; labels 0 malignant, 1 benign)."""
    dataset = load_breast_cancer()
    return dataset.data, dataset.target


def partition_counts(n_samples: int, train_fraction: float, validation_fraction: float) -> tuple[int, int]:
    return round(n_samples * train_fraction), round(n_samples * validation_fraction)


def stratified_split(values, labels, *, train_count: int, validation_count: int, seed: int,
                     stratify: bool = True) -> list[np.ndarray]:
    """``[train_x, validation_x, test_x, train_y, validation_y, test_y]``.

    The test partition is what remains after taking ``train_count`` and then
    ``validation_count`` samples, both stratified by label.
    """
    labels = np.asarray(labels)
    flat = labels.reshape(-1) if labels.ndim == 2 else labels
    train_x, rest_x, train_y, rest_y = train_test_split(
        values, labels, train_size=train_count, random_state=seed, stratify=flat if stratify else None)
    rest_flat = rest_y.reshape(-1) if rest_y.ndim == 2 else rest_y
    validation_x, test_x, validation_y, test_y = train_test_split(
        rest_x, rest_y, train_size=validation_count, random_state=seed,
        stratify=rest_flat if stratify else None)
    return [train_x, validation_x, test_x, train_y, validation_y, test_y]


def preprocess_partitions(train, validation, test, *, n_components: int | None = None,
                          seed: int = 42) -> tuple[list[np.ndarray], list[str]]:
    """Fit on train only: optional standardization + PCA, then min-max to [0, 1].

    Returns the three float32 feature matrices and a description of the steps.
    """
    parts = [np.asarray(part, dtype=float) for part in (train, validation, test)]
    steps: list[str] = []
    if n_components is not None:
        scaler = StandardScaler().fit(parts[0])
        reducer = PCA(n_components=n_components, random_state=seed).fit(scaler.transform(parts[0]))
        parts = [reducer.transform(scaler.transform(part)) for part in parts]
        steps.append(f"estandarización + PCA a {n_components} componentes (ajustados en train)")
    minimum = parts[0].min(axis=0)
    scale = parts[0].max(axis=0) - minimum
    scale[scale == 0.0] = 1.0
    encoded = [np.asarray(((part - minimum) / scale).clip(0.0, 1.0), dtype=np.float32) for part in parts]
    steps.append("min-max a [0, 1] (ajustado en train, recorte fuera de rango)")
    return encoded, steps


def encode_binary_labels(labels, classes) -> np.ndarray:
    """-1 for ``classes[0]`` and +1 otherwise, flattened."""
    return np.where(np.asarray(labels).reshape(-1) == classes[0], -1.0, 1.0)


def prepare_binary_partitions(values, labels, *, train_count: int, validation_count: int, seed: int,
                              n_components: int | None = None, stratify: bool = True) -> ArraySplits:
    """Stratified split and train-only preprocessing of a binary dataset."""
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    train_x, validation_x, test_x, train_y, validation_y, test_y = stratified_split(
        values, labels, train_count=train_count, validation_count=validation_count, seed=seed,
        stratify=stratify)
    if n_components is not None and (n_components > train_x.shape[1] or n_components > len(train_x)):
        raise ValueError("n_components exceeds the available training dimensions.")
    (train_f, validation_f, test_f), steps = preprocess_partitions(
        train_x, validation_x, test_x, n_components=n_components, seed=seed)
    classes = np.unique(labels)
    if len(classes) != 2:
        raise ValueError("binary datasets must contain exactly two target classes.")
    return ArraySplits(
        train_f, encode_binary_labels(train_y, classes),
        validation_f, encode_binary_labels(validation_y, classes),
        test_f, encode_binary_labels(test_y, classes),
        (classes[0], classes[1]), tuple(steps),
    )


def load_dataset_partitions(dataset: str, seed: int = 42, *, n_components: int = 4,
                            train_fraction: float = 0.7, validation_fraction: float = 0.15) -> ArraySplits:
    """Iris binario or Breast Cancer (PCA to ``n_components``) as in the phase A-C experiments."""
    if dataset in ("iris", "iris-binary"):
        values, labels = load_binary_iris_arrays()
        components = None
    elif dataset in ("breast-cancer", "breast_cancer"):
        if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
            raise ValueError("n_components must be a positive integer.")
        values, labels = load_breast_cancer_arrays()
        components = n_components
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    train_count, validation_count = partition_counts(len(values), train_fraction, validation_fraction)
    return prepare_binary_partitions(values, labels, train_count=train_count,
                                     validation_count=validation_count, seed=seed, n_components=components)


# ------------------------------------------------------------- tensor API (legacy)
@dataclass(frozen=True)
class DatasetSplits:
    """Normalized train, validation, and test tensors (``torch.Tensor``)."""

    train_features: Any
    train_targets: Any
    validation_features: Any
    validation_targets: Any
    test_features: Any
    test_targets: Any


@dataclass(frozen=True)
class SplitConfig:
    """Configuration shared by dataset splitters."""

    train_fraction: float = 0.7
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42

    def __post_init__(self):
        fractions = (
            self.train_fraction,
            self.validation_fraction,
            self.test_fraction,
        )
        if any(not isinstance(value, (int, float)) or isinstance(value, bool)
               for value in fractions):
            raise ValueError("split fractions must be numeric.")
        if any(not math.isfinite(value) or value <= 0.0 or value >= 1.0 for value in fractions):
            raise ValueError("split fractions must be between 0 and 1.")
        if abs(sum(fractions) - 1.0) > 1e-9:
            raise ValueError("split fractions must sum to 1.")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ValueError("seed must be an integer.")


def _to_tensors(splits: ArraySplits) -> DatasetSplits:
    import torch

    def features(array):
        return torch.tensor(array, dtype=torch.float32)

    def targets(array):
        return torch.tensor(array, dtype=torch.float32).reshape(-1, 1)

    return DatasetSplits(
        features(splits.train_features), targets(splits.train_targets),
        features(splits.validation_features), targets(splits.validation_targets),
        features(splits.test_features), targets(splits.test_targets),
    )


def _as_numpy(data) -> np.ndarray:
    if hasattr(data, "detach"):  # torch.Tensor
        return data.detach().cpu().numpy()
    return np.asarray(data)


def split_dataset(
    features: Any,
    targets: Any,
    config: SplitConfig | None = None,
    *,
    stratify: bool = True,
) -> DatasetSplits:
    """Split, stratify, and min-max normalize any tabular dataset (tensor API).

    The normalization parameters are fitted on training features only and
    reused for validation and test. Values outside the training range are
    clipped to the interval required by the quantum encoders.
    """
    split_config = config or SplitConfig()
    values = np.asarray(_as_numpy(features), dtype=np.float64)
    labels = _as_numpy(targets)
    if values.ndim != 2:
        raise ValueError("features must be a two-dimensional matrix.")
    if not np.isfinite(values).all():
        raise ValueError("features must contain only finite values.")
    if labels.ndim not in (1, 2) or len(values) != len(labels):
        raise ValueError("targets must contain one label per feature row.")
    if not np.issubdtype(labels.dtype, np.number) or not np.isfinite(labels).all():
        raise ValueError("targets must contain finite numeric labels.")
    if len(values) < 3:
        raise ValueError("at least three samples are required.")
    train_count, validation_count = partition_counts(
        len(values), split_config.train_fraction, split_config.validation_fraction)
    if train_count < 1 or validation_count < 1 or len(values) - train_count - validation_count < 1:
        raise ValueError("split fractions produce an empty dataset partition.")
    return _to_tensors(prepare_binary_partitions(
        values, labels, train_count=train_count, validation_count=validation_count,
        seed=split_config.seed, stratify=stratify))


def load_binary_iris_splits(
    seed: int = 42,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
    test_fraction: float | None = None,
) -> DatasetSplits:
    """Load binary Iris and normalize using training data only (tensor API).

    The two selected classes are stratified across the three splits. The
    returned labels map setosa to -1 and versicolor to +1.
    """
    if test_fraction is None:
        test_fraction = 1.0 - train_fraction - validation_fraction
    values, labels = load_binary_iris_arrays()
    return split_dataset(
        values,
        labels,
        SplitConfig(
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
        ),
    )


def load_binary_breast_cancer_splits(
    seed: int = 42,
    n_components: int = 4,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
    test_fraction: float | None = None,
) -> DatasetSplits:
    """Load Breast Cancer Wisconsin reduced to quantum features (tensor API).

    Standardization and PCA are fitted on training samples only. The resulting
    components are min-max normalized using training statistics before being
    sent to the quantum encoder.
    """
    if test_fraction is None:
        test_fraction = 1.0 - train_fraction - validation_fraction
    if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
        raise ValueError("n_components must be a positive integer.")
    SplitConfig(train_fraction=train_fraction, validation_fraction=validation_fraction,
                test_fraction=test_fraction, seed=seed)
    return _to_tensors(load_dataset_partitions(
        "breast-cancer", seed, n_components=n_components,
        train_fraction=train_fraction, validation_fraction=validation_fraction))
