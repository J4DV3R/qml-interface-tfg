"""BSC plan, phase 1: cost model, transpiler, hardware mock, readout mitigation and dry run."""

import json
import math
from pathlib import Path
import tempfile
import unittest
import sys

import numpy as np
from qibo import gates
from qibo.models import Circuit

from src.hardware_cost import SPLIT_SIZES, circuits_per_sample_step, default_scenarios, training_cost
from src.hardware_execution import (
    HardwareMockExecutor,
    MockNoise,
    QililabExecutor,
    calibrate_readout,
    execute_batch,
    mitigate_z_expectation,
    z_expectation,
)
from src.qcnn_engine import QCNNConfig, build_qcnn_circuit
from src.transpilation import NATIVE_GATES, measured_marginal, topology_edges, transpile, unitary

ROOT = Path(__file__).resolve().parents[1]


def equal_up_to_phase(a, b, tol=1e-9):
    index = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    phase = a[index] / b[index]
    return abs(abs(phase) - 1) < tol and np.allclose(a, phase * b, atol=tol)


class CostModelTests(unittest.TestCase):
    def test_circuits_per_sample_step_match_training_accounting(self):
        self.assertEqual(circuits_per_sample_step("gd"), 33)
        self.assertEqual(circuits_per_sample_step("adam"), 33)
        self.assertEqual(circuits_per_sample_step("spsa"), 2)
        self.assertEqual(circuits_per_sample_step("sequential"), 40)
        # Per-step totals reported in the phase-B READMEs.
        self.assertEqual(SPLIT_SIZES["breast-cancer"]["train"] * 33, 13_134)
        self.assertEqual(SPLIT_SIZES["iris"]["train"] * 40, 2_800)

    def test_training_cost_counts_validation_including_step_zero(self):
        estimate = training_cost("x", optimizer="spsa", n_train=70, n_validation=15, steps=10, shots=100)
        self.assertEqual(estimate.circuits, 10 * 70 * 2 + 11 * 15)
        self.assertEqual(estimate.total_shots, estimate.circuits * 100)
        self.assertTrue(all(len(s.hours) == 2 for s in default_scenarios()))

    def test_estimate_matches_an_actual_training_run(self):
        from src.fast_qcnn import FastQCNNConfig
        from src.variational_training import FastEvaluator, VariationalTrainingConfig, train_variational_qcnn

        rng = np.random.default_rng(0)
        x, y = rng.uniform(0, 1, (12, 4)), np.where(rng.random(12) > 0.5, 1.0, -1.0)
        xv, yv = rng.uniform(0, 1, (5, 4)), np.where(rng.random(5) > 0.5, 1.0, -1.0)
        for optimizer in ("gd", "adam", "spsa", "sequential"):
            with self.subTest(optimizer=optimizer):
                config = VariationalTrainingConfig(optimizer=optimizer, max_steps=4, evaluate_train_every=2)
                result = train_variational_qcnn(x, y, xv, yv, np.zeros((2, 4)), FastEvaluator(FastQCNNConfig(4)),
                                                config, np.random.default_rng(1))
                estimate = training_cost("x", optimizer=optimizer, n_train=12, n_validation=5, steps=4, shots=1,
                                         train_evaluation_every=2)
                self.assertEqual(estimate.circuits, result.optimization_circuits + result.evaluation_circuits)


class TranspilerTests(unittest.TestCase):
    def test_native_decompositions_are_exact(self):
        for name, build in (
            ("H", lambda c: c.add(gates.H(0))),
            ("CNOT", lambda c: c.add(gates.CNOT(0, 1))),
            ("SWAP", lambda c: c.add(gates.SWAP(0, 1))),
        ):
            with self.subTest(gate=name):
                logical = Circuit(2)
                build(logical)
                result = transpile(logical, [(0, 1)], measured=(0, 1), layout={0: 0, 1: 1})
                if name == "SWAP":
                    # Routing does not move qubits here, so the unitaries must agree.
                    self.assertEqual(result.final_layout, {0: 0, 1: 1})
                self.assertTrue(equal_up_to_phase(unitary(result.circuit), unitary(logical)))

    def test_qcnn_marginal_preserved_on_generic_topologies(self):
        rng = np.random.default_rng(7)
        for encoding in ("angle", "phase"):
            for topology, n in (("full", 4), ("line", 4), ("ring", 6), ("star", 5), ("grid", 9), ("line", 20)):
                with self.subTest(encoding=encoding, topology=topology, n=n):
                    x, w = rng.uniform(0, 1, 4), rng.uniform(-np.pi, np.pi, (2, 4))
                    logical = build_qcnn_circuit(x, w, QCNNConfig(4, encoding=encoding))
                    edges = topology_edges(topology, n)
                    result = transpile(logical, edges)
                    coupled = {tuple(sorted(e)) for e in result.coupling_edges}
                    for gate in result.circuit.queue:
                        name = gate.__class__.__name__
                        if name == "M":
                            continue
                        self.assertIn(name, NATIVE_GATES)
                        if len(gate.qubits) == 2:
                            self.assertIn(tuple(sorted(gate.qubits)), coupled)
                    bit = result.physical_qubits.index(result.measured_physical[0])
                    np.testing.assert_allclose(measured_marginal(result.circuit, [bit]),
                                               measured_marginal(logical, [0]), atol=1e-10)
                    if topology == "full":
                        self.assertEqual(result.stats["swaps"], 0)
                    if topology == "line":
                        # The (0, 2) interaction of the second layer cannot be embedded in a line.
                        self.assertGreater(result.stats["swaps"], 0)


class MockAndMitigationTests(unittest.TestCase):
    def setUp(self):
        self.logical = build_qcnn_circuit(np.array([0.2, 0.7, 0.4, 0.9]),
                                          np.random.default_rng(1).uniform(-2, 2, (2, 4)), QCNNConfig(4))
        self.result = transpile(self.logical, topology_edges("line", 5))
        self.bit = self.result.physical_qubits.index(self.result.measured_physical[0])

    def mock(self, **noise):
        return HardwareMockExecutor(self.result.coupling_edges, self.result.circuit.nqubits, MockNoise(**noise))

    def test_mock_rejects_untranspiled_circuits(self):
        circuit = Circuit(4)
        circuit.add(gates.CNOT(0, 2))
        circuit.add(gates.M(0))
        with self.assertRaises(ValueError):
            HardwareMockExecutor(topology_edges("line", 4), 4).execute_counts(circuit, shots=10)

    def test_noiseless_mock_matches_exact_distribution_and_is_seeded(self):
        mock = self.mock()
        np.testing.assert_allclose(mock.probabilities(self.result.circuit), measured_marginal(self.logical, [0]),
                                   atol=1e-10)
        a = execute_batch(mock, [self.result.circuit] * 3, shots=200, seed=5)
        b = execute_batch(mock, [self.result.circuit] * 3, shots=200, seed=5)
        self.assertEqual(a, b)
        self.assertTrue(all(sum(c.values()) == 200 for c in a))

    def test_depolarizing_noise_shrinks_the_expectation(self):
        exact = measured_marginal(self.logical, [0])
        noisy = self.mock(one_qubit_depolarizing=0.002, two_qubit_depolarizing=0.02).probabilities(self.result.circuit)
        self.assertLess(abs(noisy[0] - noisy[1]), abs(exact[0] - exact[1]))

    def test_readout_mitigation_recovers_expectation(self):
        mock = self.mock(readout_p01=0.03, readout_p10=0.08)
        probabilities = mock.probabilities(self.result.circuit)
        true_z = probabilities[0] - probabilities[1]
        calibration = calibrate_readout(mock, self.result.circuit.nqubits, [self.bit], shots=100_000, seed=1)
        self.assertAlmostEqual(calibration.p01[self.bit], 0.03, delta=0.004)
        self.assertAlmostEqual(calibration.p10[self.bit], 0.08, delta=0.004)
        raw = z_expectation(mock.execute_counts(self.result.circuit, shots=100_000, seed=2))
        mitigated = mitigate_z_expectation(raw, calibration.p01[self.bit], calibration.p10[self.bit])
        # Analytic readout bias: z_raw = (1 - p01 - p10) z + (p10 - p01).
        expected_raw = (1 - 0.03 - 0.08) * true_z + (0.08 - 0.03)
        self.assertAlmostEqual(raw, expected_raw, delta=0.012)
        self.assertAlmostEqual(mitigated, true_z, delta=0.015)
        # Symmetric errors bias the raw estimate towards zero; mitigation undoes it.
        symmetric = self.mock(readout_p01=0.08, readout_p10=0.08)
        raw_sym = z_expectation(symmetric.execute_counts(self.result.circuit, shots=100_000, seed=3))
        self.assertGreater(abs(raw_sym - true_z), 0.025)
        self.assertAlmostEqual(mitigate_z_expectation(raw_sym, 0.08, 0.08), true_z, delta=0.015)

    def test_qililab_adapter_is_an_explicit_placeholder(self):
        executor = QililabExecutor("runcard.yml", (0, 1, 2, 3), adapter_module="src.qililab_adapter")
        with self.assertRaisesRegex(RuntimeError, "Qililab is not installed"):
            executor.execute_batch([self.result.circuit], shots=10)

    def test_builtin_qililab_adapter_normalizes_counts(self):
        import types

        fake = types.ModuleType("qililab")

        class Result:
            def counts(self):
                return {"0": 6, "1": 4}

        fake.execute = lambda circuit, runcard, nshots: Result()
        previous = sys.modules.get("qililab")
        sys.modules["qililab"] = fake
        try:
            from src.qililab_adapter import execute_batch
            counts = execute_batch(
                [self.result.circuit],
                10,
                None,
                "runcard.yml",
                (0, 1, 2, 3),
            )
            self.assertEqual(counts, [{"0": 6, "1": 4}])
        finally:
            if previous is None:
                sys.modules.pop("qililab", None)
            else:
                sys.modules["qililab"] = previous

    def test_qililab_loads_external_adapter_and_validates_counts(self):
        module_name = "mock_qililab_adapter_for_test"
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as tmp:
            module_path = Path(tmp) / f"{module_name}.py"
            module_path.write_text(
                "def execute_batch(circuits, shots, seed, runcard, physical_qubits):\n"
                "    assert runcard == 'runcard.yml'\n"
                "    assert tuple(physical_qubits) == (0, 1, 2, 3)\n"
                "    return [{'0': shots // 2, '1': shots - shots // 2} for _ in circuits]\n",
                encoding="utf-8",
            )
            sys.path.insert(0, tmp)
            try:
                executor = QililabExecutor(
                    "runcard.yml", (0, 1, 2, 3),
                    adapter_module=module_name,
                    chip_id="test-chip",
                    max_qubits=4,
                    max_shots=100,
                    basis_gates=("RX", "RY", "RZ", "CZ"),
                    connectivity=((0, 1), (1, 2), (2, 3)),
                )
                counts = executor.execute_batch([self.result.circuit], shots=10, seed=7)
                self.assertEqual(counts, [{"0": 5, "1": 5}])
                self.assertEqual(executor.capabilities.metadata["chip_id"], "test-chip")
                self.assertEqual(executor.capabilities.metadata["compatibility"], "not validated with any real QPU")
                with self.assertRaises(ValueError):
                    executor.capabilities.validate_request(5, 10)
                with self.assertRaises(ValueError):
                    executor.execute_batch([self.result.circuit], shots=101)
            finally:
                sys.path.remove(tmp)
                sys.modules.pop(module_name, None)

    def test_qililab_rejects_malformed_external_counts(self):
        module_name = "mock_qililab_bad_counts_for_test"
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as tmp:
            module_path = Path(tmp) / f"{module_name}.py"
            module_path.write_text(
                "def execute_batch(circuits, shots, seed, runcard, physical_qubits):\n"
                "    return [{'2': shots} for _ in circuits]\n",
                encoding="utf-8",
            )
            sys.path.insert(0, tmp)
            try:
                executor = QililabExecutor(
                    "runcard.yml", (0, 1, 2, 3), adapter_module=module_name,
                )
                with self.assertRaisesRegex(ValueError, "invalid counts|invalid 1-bit"):
                    executor.execute_batch([self.result.circuit], shots=10)
            finally:
                sys.path.remove(tmp)
                sys.modules.pop(module_name, None)

    def test_qililab_rejects_incomplete_cli_configuration(self):
        from experiments.run_hardware_inference import main
        run = ROOT / "results/variational/B-confirm-iris/I1-exact/sequential-angle/run-angle-sequential-init19.json"
        with tempfile.TemporaryDirectory(dir=str(ROOT)) as tmp:
            output = Path(tmp) / "missing.json"
            with self.assertRaisesRegex(SystemExit, "--runcard"):
                main([str(run), "--executor", "qililab", "--output", str(output)])

    def test_smoke_runner_builds_one_qubit_x_circuit_and_defaults_to_100_shots(self):
        from experiments.run_qililab_smoke import build_parser, build_smoke_circuit

        circuit = build_smoke_circuit("x", (0,))
        self.assertEqual(circuit.nqubits, 1)
        names = [gate.__class__.__name__ for gate in circuit.queue]
        self.assertEqual(names, ["X", "M"])

        with tempfile.TemporaryDirectory(dir=str(ROOT)) as tmp:
            args = build_parser().parse_args([
                "--runcard", "runcard.yml",
                "--physical-qubits", "0",
                "--output", str(Path(tmp) / "smoke.json"),
            ])
            self.assertEqual(args.shots, 100)
            self.assertEqual(args.operation, "x")

    def test_smoke_runner_rejects_invalid_physical_qubits(self):
        from experiments.run_qililab_smoke import parse_physical_qubits

        self.assertEqual(parse_physical_qubits("4,5"), (4, 5))
        with self.assertRaises(Exception):
            parse_physical_qubits("4,4")

    def test_builtin_qililab_adapter_drops_zero_counts_and_casts_numpy_ints(self):
        import types

        fake = types.ModuleType("qililab")

        class Result:
            def counts(self):
                return {"0": np.int64(10), "1": np.int64(0)}

        fake.execute = lambda circuit, runcard, nshots: Result()
        previous = sys.modules.get("qililab")
        sys.modules["qililab"] = fake
        try:
            executor = QililabExecutor("runcard.yml", (0, 1, 2, 3), adapter_module="src.qililab_adapter")
            counts = executor.execute_batch([self.result.circuit], shots=10)
            self.assertEqual(counts, [{"0": 10}])
            self.assertIs(type(counts[0]["0"]), int)
            self.assertEqual(json.dumps(counts), '[{"0": 10}]')
        finally:
            if previous is None:
                sys.modules.pop("qililab", None)
            else:
                sys.modules["qililab"] = previous

    def test_qililab_adapter_rejects_circuit_outside_physical_qubits(self):
        import types

        fake = types.ModuleType("qililab")
        fake.execute = lambda circuit, runcard, nshots: {"0": nshots}
        previous = sys.modules.get("qililab")
        sys.modules["qililab"] = fake
        try:
            from src.qililab_adapter import execute_batch as adapter_execute_batch

            circuit = Circuit(3)
            circuit.add(gates.X(2))
            circuit.add(gates.M(2))
            with self.assertRaisesRegex(ValueError, "outside physical_qubits"):
                adapter_execute_batch([circuit], 10, None, "runcard.yml", (4, 5))
        finally:
            if previous is None:
                sys.modules.pop("qililab", None)
            else:
                sys.modules["qililab"] = previous

    def test_smoke_runner_executes_with_nonzero_physical_qubits(self):
        import types
        from experiments.run_qililab_smoke import main as smoke_main

        seen: list[tuple[int, set[int], str, int]] = []
        fake = types.ModuleType("qililab")

        def fake_execute(circuit, runcard, nshots):
            used = {int(q) for g in circuit.queue for q in getattr(g, "qubits", ())}
            seen.append((circuit.nqubits, used, runcard, nshots))
            n_meas = sum(len(getattr(g, "target_qubits", ())) for g in circuit.queue if g.__class__.__name__ == "M")
            return {"0" * n_meas: np.int64(nshots), "1" * n_meas: np.int64(0)}

        fake.execute = fake_execute
        previous = sys.modules.get("qililab")
        sys.modules["qililab"] = fake
        try:
            with tempfile.TemporaryDirectory(dir=str(ROOT)) as tmp:
                out_x = Path(tmp) / "smoke_x.json"
                rec_x = smoke_main([
                    "--runcard", "runcard.yml",
                    "--operation", "x",
                    "--physical-qubits", "4",
                    "--shots", "25",
                    "--output", str(out_x),
                ])
                self.assertEqual(rec_x["physical_qubits"], [4])
                self.assertEqual(rec_x["counts"], [{"0": 25}])
                self.assertTrue(out_x.exists())

                out_bell = Path(tmp) / "smoke_bell.json"
                rec_bell = smoke_main([
                    "--runcard", "runcard.yml",
                    "--operation", "bell",
                    "--physical-qubits", "4,5",
                    "--shots", "30",
                    "--output", str(out_bell),
                ])
                self.assertEqual(rec_bell["physical_qubits"], [4, 5])
                self.assertEqual(rec_bell["counts"], [{"00": 30}])
                self.assertTrue(out_bell.exists())
            self.assertEqual(seen[0], (5, {4}, "runcard.yml", 25))
            self.assertEqual(seen[1], (6, {4, 5}, "runcard.yml", 30))
        finally:
            if previous is None:
                sys.modules.pop("qililab", None)
            else:
                sys.modules["qililab"] = previous

    def test_transpile_non_compact_and_qililab_inference_use_physical_indices(self):
        import types
        from experiments.run_hardware_inference import main as inference_main

        edges = [(2, 3), (3, 4), (4, 5)]
        non_compact = transpile(self.logical, edges, compact=False)
        self.assertEqual(non_compact.physical_qubits, (2, 3, 4, 5))
        self.assertEqual(non_compact.circuit.nqubits, 6)
        used = {int(q) for g in non_compact.circuit.queue for q in getattr(g, "qubits", ())}
        self.assertTrue(used.issubset({2, 3, 4, 5}))
        np.testing.assert_allclose(
            measured_marginal(non_compact.circuit, [non_compact.measured_physical[0]]),
            measured_marginal(self.logical, [0]),
            atol=1e-10,
        )

        seen_used: list[set[int]] = []
        fake = types.ModuleType("qililab")

        def fake_execute(circuit, runcard, nshots):
            used_q = {int(q) for g in circuit.queue for q in getattr(g, "qubits", ())}
            seen_used.append(used_q)
            if len(circuit.queue) == 2 and circuit.queue[0].__class__.__name__ == "RX":
                return {"1": np.int64(nshots), "0": np.int64(0)}
            return {"0": np.int64(nshots), "1": np.int64(0)}

        fake.execute = fake_execute
        previous = sys.modules.get("qililab")
        sys.modules["qililab"] = fake
        run = ROOT / "results/variational/B-confirm-iris/I1-exact/sequential-angle/run-angle-sequential-init19.json"
        try:
            with tempfile.TemporaryDirectory(dir=str(ROOT)) as tmp:
                output = Path(tmp) / "qililab_inf.json"
                result = inference_main([
                    str(run),
                    "--executor", "qililab",
                    "--runcard", "runcard.yml",
                    "--edges", "2-3,3-4,4-5",
                    "--splits", "validation",
                    "--max-samples", "2",
                    "--shots", "20",
                    "--output", str(output),
                ])
                self.assertTrue(output.exists())
                self.assertEqual(result["layout"]["physical_qubits"], [2, 3, 4, 5])
                self.assertEqual(len(seen_used), 2 + 2 + 2)  # start cal + 2 samples + end cal
                self.assertTrue(all(u.issubset({2, 3, 4, 5}) for u in seen_used))
                self.assertIn({non_compact.measured_physical[0]}, seen_used)
        finally:
            if previous is None:
                sys.modules.pop("qililab", None)
            else:
                sys.modules["qililab"] = previous


class DryRunTests(unittest.TestCase):
    def test_inference_dry_run_reproduces_stored_exact_metrics(self):
        from experiments.run_hardware_inference import main

        run = ROOT / "results/variational/B-confirm-iris/I1-exact/sequential-angle/run-angle-sequential-init19.json"
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "dry.json"
            result = main([str(run), "--executor", "mock", "--topology", "line", "--device-qubits", "5",
                           "--shots", "4000", "--output", str(output)])
            stored = json.loads(run.read_text(encoding="utf-8"))["test"]["metrics"]["accuracy"]
            record = result["runs"][0]
            self.assertTrue(record["exact_matches_stored_test_accuracy"])
            self.assertTrue(math.isclose(record["splits"]["test"]["exact"]["metrics"]["accuracy"], stored))
            # Noise-free mock: only shot noise separates raw from exact expectations.
            self.assertLess(record["splits"]["test"]["mean_abs_error_raw_vs_exact"], 0.05)
            self.assertEqual(result["cost"]["circuits"], 15 + 15 + 2 * 2)
            self.assertTrue(output.exists())
            with self.assertRaises(SystemExit):
                main([str(run), "--output", str(output)])


class ArchitectureHardwarePathTests(unittest.TestCase):
    """v1-param-pool and qibo along the same hardware path as v1."""

    def test_two_qubit_rotations_decompose_exactly(self):
        for name in ("RXX", "RYY", "RZZ"):
            with self.subTest(gate=name):
                logical = Circuit(2)
                logical.add(getattr(gates, name)(0, 1, theta=0.7364))
                result = transpile(logical, [(0, 1)], measured=(0, 1), layout={0: 0, 1: 1})
                self.assertTrue(all(g.__class__.__name__ in NATIVE_GATES + ("M",) for g in result.circuit.queue))
                self.assertTrue(equal_up_to_phase(unitary(result.circuit), unitary(logical)))

    def test_every_architecture_keeps_its_readout_marginal_after_routing(self):
        from src.qcnn_architectures import ARCHITECTURES, build_ansatz, build_qibo_circuit

        rng = np.random.default_rng(11)
        for architecture in ARCHITECTURES:
            ansatz = build_ansatz(architecture, 4)
            for encoding in ("angle", "phase"):
                for topology, n in (("line", 5), ("ring", 5), ("star", 5)):
                    with self.subTest(architecture=architecture, encoding=encoding, topology=topology):
                        logical = build_qibo_circuit(ansatz, rng.uniform(-np.pi, np.pi, ansatz.weight_shape),
                                                     rng.uniform(0, 1, 4), encoding)
                        result = transpile(logical, topology_edges(topology, n), measured=(ansatz.readout_qubit,))
                        bit = result.physical_qubits.index(result.measured_physical[0])
                        np.testing.assert_allclose(measured_marginal(result.circuit, [bit]),
                                                   measured_marginal(logical, [ansatz.readout_qubit]), atol=1e-10)

    def test_cost_scenarios_count_each_architecture(self):
        from src.qcnn_architectures import build_ansatz

        v1 = default_scenarios(1000)
        self.assertEqual([s.circuits for s in v1],
                         [s.circuits for s in default_scenarios(1000, build_ansatz("v1", 4).weight_degrees)])
        qibo = default_scenarios(1000, build_ansatz("qibo", 4).weight_degrees)
        self.assertEqual([s.circuits for s in v1[:3]], [s.circuits for s in qibo[:3]])  # inference: same
        self.assertGreater(qibo[3].circuits, v1[3].circuits)  # sequential training: more weights

    def test_benchmark_architecture_run_feeds_hardware_inference(self):
        from experiments.run_hardware_inference import main as infer
        from experiments.run_variational_benchmark import run as benchmark
        from src.variational_training import AnsatzEvaluator

        with tempfile.TemporaryDirectory() as tmp:
            out = benchmark(["--dataset", "iris", "--optimizers", "adam", "--init-seeds", "19",
                             "--max-steps", "1", "--architecture", "qibo", "--output-dir", str(Path(tmp) / "b")])
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["configuration"]["architecture"], "qibo")
            run_path = out / manifest["runs"][0]
            run = json.loads(run_path.read_text(encoding="utf-8"))
            self.assertEqual(run["condition"]["architecture"], "qibo")
            self.assertEqual(np.asarray(run["training"]["best_weights"]).shape, (2, 21))

            result = infer([str(run_path), "--executor", "mock", "--topology", "line", "--device-qubits", "5",
                            "--splits", "test", "--max-samples", "3", "--shots", "4000",
                            "--output", str(Path(tmp) / "hw.json")])
            self.assertEqual(result["architecture"]["architecture"], "qibo")
            record = result["runs"][0]["splits"]["test"]
            self.assertEqual(len(record["per_sample"]["target"]), 3)
            # Noise-free mock: only shot noise separates raw from exact expectations.
            self.assertLess(record["mean_abs_error_raw_vs_exact"], 0.06)
            from experiments.run_variational_benchmark import load_partitions

            weights = np.asarray(run["training"]["best_weights"])
            test_x = load_partitions("iris", 42, 4)[0]["test"][0][:3]
            expected = AnsatzEvaluator("qibo", 4, "angle").predict(weights, test_x, shots=None, rng=None)
            np.testing.assert_allclose(record["per_sample"]["exact"], expected, atol=1e-12)

            with self.assertRaises(SystemExit):
                benchmark(["--dataset", "iris", "--optimizers", "adam", "--init-seeds", "19", "--max-steps", "1",
                           "--architecture", "qibo", "--backend", "qibo", "--output-dir", str(Path(tmp) / "c")])


if __name__ == "__main__":
    unittest.main()
