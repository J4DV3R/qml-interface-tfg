"""Smoke and regression tests for the experiment scripts that had none.

They run each script with minimal settings (or compare its derived outputs with
the files committed in the repository); they never write inside ``results/``
or ``docs/``.
"""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


class JobsAndCostTests(unittest.TestCase):
    def test_make_variational_jobs_writes_one_line_per_job_and_passes_the_architecture(self):
        from experiments.make_variational_jobs import main

        with tempfile.TemporaryDirectory() as tmp:
            jobs = Path(tmp) / "jobs.txt"
            lines = main(["--datasets", "iris", "--dataset-seeds", "1", "2", "--optimizers", "adam",
                          "--encodings", "angle", "--architecture", "qibo",
                          "--output-root", "results/variational/D-architectures/qibo", "--jobs-file", str(jobs)])
            self.assertEqual(len(lines), 2)
            self.assertEqual(jobs.read_text(encoding="utf-8").splitlines(), lines)
            self.assertTrue(all("--architecture qibo" in line and "--dataset-seed" in line for line in lines))
            v1 = main(["--datasets", "iris", "--dataset-seeds", "1", "--optimizers", "adam", "--encodings", "angle",
                       "--output-root", "out", "--jobs-file", str(Path(tmp) / "v1.txt")])
            self.assertNotIn("--architecture", v1[0])
            with self.assertRaises(SystemExit):
                main(["--dataset-seeds", "1", "--output-root", "out", "--jobs-file", str(jobs)])

    def test_estimate_hardware_cost_reproduces_the_committed_v1_figures(self):
        from experiments.estimate_hardware_cost import main

        with tempfile.TemporaryDirectory() as tmp:
            payload = main(["--output", str(Path(tmp) / "c.md"), "--json", str(Path(tmp) / "c.json")])
        committed = json.loads((ROOT / "docs" / "bsc" / "cost-estimates.json").read_text(encoding="utf-8"))
        self.assertEqual(payload.pop("architecture")["architecture"], "v1")
        self.assertEqual(json.loads(json.dumps(payload)), committed)


class DerivedReportTests(unittest.TestCase):
    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib not installed")
    def test_report_tables_are_regenerated_identically_from_the_results(self):
        from experiments.plot_variational_report import TABLES

        header = "% Generado por experiments/plot_variational_report.py; no editar a mano.\n"
        for name, builder in TABLES.items():
            with self.subTest(table=name):
                committed = (ROOT / "docs" / "reports" / "tables" / f"{name}.tex").read_text(encoding="utf-8")
                self.assertEqual(committed.replace("\r\n", "\n"), header + builder() + "\n")

    def test_architecture_analysis_refuses_incomplete_or_unfinished_designs(self):
        import shutil

        from experiments.analyze_architectures import main

        source = ROOT / "results" / "variational" / "D-architectures" / "primary-adam" / "qibo"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            for cell in ("init19/iris/ds1/adam-angle", "init23/iris/ds1/adam-angle", "init19/iris/ds1/adam-phase"):
                shutil.copytree(source / cell, root / cell)
            out = ["--output", str(Path(tmp) / "a.md"), "--json", str(Path(tmp) / "a.json")]
            with self.assertRaisesRegex(SystemExit, "missing runs per cell: primary/qibo/iris/phase: 1"):
                main([str(root), *out])
            shutil.copytree(source / "init23/iris/ds1/adam-phase", root / "init23/iris/ds1/adam-phase")
            manifest = root / "init23/iris/ds1/adam-phase/manifest.json"
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            payload["status"] = "started"
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "unfinished invocations"):
                main([str(root), *out])
            self.assertFalse((Path(tmp) / "a.md").exists())

    def test_light_cone_diagnostic_finds_the_v1_cancellation(self):
        from experiments.diagnose_light_cone import main

        with tempfile.TemporaryDirectory() as tmp:
            result = main(["--samples", "3", "--output-dir", str(Path(tmp) / "lc")])
            self.assertTrue((Path(tmp) / "lc" / "analysis.md").exists())
        for encoding in result["encodings"]:
            with self.subTest(encoding=encoding["encoding"]):
                self.assertEqual(encoding["features_without_influence"], [3])
                self.assertEqual((encoding["live_occurrences"], encoding["total_occurrences"]), (7, 16))
                self.assertLess(encoding["fast_vs_qibo_max_abs_difference"], 1e-9)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed (legacy hybrid experiments)")
class LegacyHybridExperimentTests(unittest.TestCase):
    """Legacy PyTorch experiments: one epoch, one seed, results not written."""

    def test_run_final_qcnn_experiment(self):
        from experiments.run_final_qcnn import run_experiment

        result = run_experiment("iris", (1,), "angle", None, 0.0, (19,))
        text = json.dumps(result, default=str)
        self.assertIn("accuracy", text)

    def test_diagnose_convergence(self):
        from experiments.diagnose_convergence import run_diagnosis

        result = run_diagnosis(epoch_values=(1,))
        self.assertIn("accuracy", json.dumps(result, default=str))

    def test_compare_execution_sweep(self):
        from experiments.compare_execution import SweepConfig, run_sweep
        from src.training import TrainingConfig

        result = run_sweep(SweepConfig(shots_values=(100,), noise_values=(0.0,), seeds=(1,)),
                           TrainingConfig(epochs=1, learning_rate=0.03, optimizer="adam"))
        self.assertIn("accuracy", json.dumps(result, default=str))


if __name__ == "__main__":
    unittest.main()
