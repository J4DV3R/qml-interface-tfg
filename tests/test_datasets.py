"""Shared NumPy data, metrics and baselines: reproducibility and no PyTorch dependency."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from src.classical_baseline import fit_logistic_regression, majority_label
from src.datasets import PARTITIONS, load_dataset_partitions, prepare_binary_partitions
from src.metrics import basic_binary_metrics, binary_metrics, confusion_counts, mse

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(array) -> str:
    """Same fingerprint as experiments/run_variational_benchmark.py (rounded to 12 decimals)."""
    return hashlib.sha256(np.ascontiguousarray(np.round(array, 12), dtype=np.float64).tobytes()).hexdigest()


class StoredPartitionFingerprintTests(unittest.TestCase):
    """The core reproduces the partitions of every phase B and C manifest."""

    def test_partitions_match_the_fingerprints_stored_with_the_results(self):
        seen = {}
        for manifest in sorted((ROOT / "results" / "variational").rglob("manifest.json")):
            dataset = json.loads(manifest.read_text(encoding="utf-8")).get("dataset", {})
            if "partitions" in dataset:
                seen.setdefault((dataset["name"], dataset["seed"], dataset.get("n_components", 4)),
                                dataset["partitions"])
        self.assertGreaterEqual(len(seen), 20)  # 2 datasets x (10 partitions of phase C + 42)
        for (name, seed, components), stored in seen.items():
            splits = load_dataset_partitions(name, seed, n_components=components)
            for partition in PARTITIONS:
                x, y = splits.partition(partition)
                with self.subTest(dataset=name, seed=seed, partition=partition):
                    self.assertEqual(fingerprint(x.astype(float)), stored[partition]["features_sha256"])
                    self.assertEqual(fingerprint(y), stored[partition]["targets_sha256"])


class CoreDataTests(unittest.TestCase):
    def test_preprocessing_is_fitted_on_train_only(self):
        rng = np.random.default_rng(0)
        values = rng.normal(size=(80, 3))
        labels = np.repeat([0, 1], 40)
        splits = prepare_binary_partitions(values, labels, train_count=56, validation_count=12, seed=1)
        train = splits.train_features
        self.assertEqual(train.dtype, np.float32)
        np.testing.assert_allclose(train.min(axis=0), 0.0)
        np.testing.assert_allclose(train.max(axis=0), 1.0)
        for name in ("validation", "test"):
            x, y = splits.partition(name)
            self.assertTrue(np.all((x >= 0.0) & (x <= 1.0)))
            self.assertEqual(set(np.unique(y)) <= {-1.0, 1.0}, True)
        self.assertEqual([len(splits.partition(n)[1]) for n in PARTITIONS], [56, 12, 12])
        with self.assertRaises(ValueError):
            prepare_binary_partitions(values, np.arange(80) % 3, train_count=56, validation_count=12, seed=1)

    def test_metrics_and_baselines(self):
        predictions = np.array([0.4, -0.2, 0.9, -0.7, 0.1])
        targets = np.array([1.0, 1.0, 1.0, -1.0, -1.0])
        counts = confusion_counts(predictions, targets)
        self.assertEqual(counts, {"tp": 2, "fp": 1, "tn": 1, "fn": 1})
        metrics = binary_metrics(predictions, targets)
        self.assertAlmostEqual(metrics["accuracy"], 0.6)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.5 * (2 / 3 + 1 / 2))
        self.assertEqual(basic_binary_metrics(predictions, targets),
                         {k: metrics[k] for k in ("accuracy", "precision", "recall", "f1")})
        self.assertAlmostEqual(mse(predictions, targets), float(np.mean((predictions - targets) ** 2)))
        with self.assertRaises(ValueError):
            basic_binary_metrics(predictions, np.array([0.0, 1.0, 1.0, 1.0, 1.0]))
        self.assertEqual(majority_label(targets), 1.0)
        self.assertEqual(majority_label([-1, -1, 1]), -1.0)
        splits = load_dataset_partitions("iris", 42)
        model = fit_logistic_regression(splits.train_features, splits.train_targets, 42)
        self.assertEqual(model.predict(splits.test_features).shape, splits.test_targets.shape)


class NoTorchDependencyTests(unittest.TestCase):
    def test_core_data_and_workbench_model_do_not_import_torch(self):
        code = ("import sys; import src.datasets, src.metrics, src.classical_baseline, "
                "src.variational_training, src.workbench.model, src.workbench.controller; "
                "import src.workbench.model.nodes; print('torch' in sys.modules)")
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip().splitlines()[-1], "False")


if __name__ == "__main__":
    unittest.main()
