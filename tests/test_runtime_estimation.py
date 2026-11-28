"""Tests for runtime estimation (simulation + hardware assumptions) and mid-step cancellation."""

from __future__ import annotations

import sys
import unittest

import numpy as np

from src.fast_qcnn import FastQCNNConfig
from src.hardware_cost import circuits_per_sample_step, training_cost
from src.qcnn_architectures import build_ansatz
from src.runtime_estimation import (
    WorkloadSpec,
    clear_calibration_cache,
    detect_device_profile,
    estimate_runtime,
    format_compact_count,
    format_count,
    format_duration,
)
from src.variational_training import (
    AnsatzEvaluator,
    FastEvaluator,
    VariationalTrainingConfig,
    train_variational_qcnn,
)


class RuntimeEstimationTests(unittest.TestCase):
    def test_circuit_accounting_matches_real_training_for_all_architectures(self):
        rng = np.random.default_rng(0)
        x, y = rng.uniform(0, 1, (8, 4)), np.where(rng.random(8) > 0.5, 1.0, -1.0)
        xv, yv = rng.uniform(0, 1, (4, 4)), np.where(rng.random(4) > 0.5, 1.0, -1.0)

        expected = {
            "v1": {"adam": 33, "spsa": 2, "sequential": 40},
            "v1-param-pool": {"adam": 51, "spsa": 2, "sequential": 62},
            "qibo": {"adam": 205, "spsa": 2, "sequential": 246},
        }
        for arch, opt_map in expected.items():
            ansatz = build_ansatz(arch, 4)
            evaluator = AnsatzEvaluator(arch, 4, "angle")
            for opt, per_sample in opt_map.items():
                self.assertEqual(circuits_per_sample_step(opt, weight_degrees=ansatz.weight_degrees), per_sample)
                cfg = VariationalTrainingConfig(optimizer=opt, max_steps=1, evaluate_train_every=1, sequential_grid_points=32)
                res = train_variational_qcnn(
                    x, y, xv, yv, np.zeros(ansatz.weight_shape), evaluator, cfg, np.random.default_rng(1)
                )
                est = training_cost(
                    "test",
                    optimizer=opt,
                    n_train=8,
                    n_validation=4,
                    steps=1,
                    shots=100,
                    train_evaluation_every=1,
                    weight_degrees=ansatz.weight_degrees,
                )
                self.assertEqual(est.circuits, res.optimization_circuits + res.evaluation_circuits)

    def test_estimate_runtime_simulation_hardware_and_cache(self):
        clear_calibration_cache()
        device = detect_device_profile()
        self.assertGreaterEqual(device.logical_cores, 1)

        spec = WorkloadSpec(
            architecture="v1-param-pool",
            n_qubits=4,
            encoding="angle",
            optimizer="sequential",
            max_steps=20,
            n_train=70,
            n_validation=15,
            n_test=15,
            execution="exact",
            patience=5,
        )
        est = estimate_runtime(spec)
        self.assertGreater(est.simulation.seconds, 0.0)
        self.assertLessEqual(est.simulation.low_seconds, est.simulation.seconds)
        self.assertLessEqual(est.simulation.seconds, est.simulation.high_seconds)
        self.assertGreater(est.simulation.estimated_ram_mb, 0.0)
        self.assertTrue(est.simulation.is_upper_bound)
        self.assertTrue(est.hardware.shots_assumed_reference)
        self.assertEqual(est.hardware.shots_per_circuit, 1000)
        self.assertTrue(est.hardware.impractical_training)

        # Short SPSA run stays under 1 hour with batched Ona assumptions.
        short_spsa = WorkloadSpec(
            architecture="v1",
            n_qubits=4,
            encoding="angle",
            optimizer="spsa",
            max_steps=15,
            n_train=70,
            n_validation=15,
            n_test=15,
            execution="shots",
            shots=1000,
        )
        self.assertFalse(estimate_runtime(short_spsa).hardware.impractical_training)

        # Force recalibration also works and returns a valid estimate.
        est2 = estimate_runtime(spec, force_recalibrate=True)
        self.assertGreater(est2.simulation.seconds, 0.0)

        # Large Breast Cancer + Adam budget flags impractical QPU training.
        bc_adam = WorkloadSpec(
            architecture="v1",
            n_qubits=4,
            encoding="angle",
            optimizer="adam",
            max_steps=100,
            n_train=398,
            n_validation=85,
            n_test=86,
            execution="shots",
            shots=1000,
        )
        est_bc = estimate_runtime(bc_adam)
        self.assertTrue(est_bc.hardware.impractical_training)
        self.assertFalse(est_bc.hardware.shots_assumed_reference)
        self.assertNotIn("PySide6", sys.modules)

    def test_formatters(self):
        self.assertEqual(format_duration(0.02), "< 0,1 s")
        self.assertEqual(format_duration(2.4), "2,4 s")
        self.assertEqual(format_duration(45.0), "45 s")
        self.assertEqual(format_duration(130.0), "2 min 10 s")
        self.assertEqual(format_duration(7200.0), "2,0 h")
        self.assertEqual(format_count(57515), "57 515")
        self.assertEqual(format_compact_count(57_500_000), "57,5 M")


class MidStepCancellationTests(unittest.TestCase):
    def test_should_cancel_false_matches_baseline_bit_for_bit(self):
        rng = np.random.default_rng(11)
        x, y = rng.uniform(0, 1, (16, 4)), np.where(rng.random(16) > 0.5, 1.0, -1.0)
        xv, yv = rng.uniform(0, 1, (6, 4)), np.where(rng.random(6) > 0.5, 1.0, -1.0)

        # FastEvaluator + Adam + shots
        ev_fast = FastEvaluator(FastQCNNConfig(4, 1, "angle"))
        cfg_adam = VariationalTrainingConfig(optimizer="adam", max_steps=3, shots=50)
        w0 = np.zeros((2, 4))
        base = train_variational_qcnn(x, y, xv, yv, w0, ev_fast, cfg_adam, np.random.default_rng(5))
        with_flag = train_variational_qcnn(
            x, y, xv, yv, w0, ev_fast, cfg_adam, np.random.default_rng(5), should_cancel=lambda: False
        )
        np.testing.assert_array_equal(base.best_weights, with_flag.best_weights)
        np.testing.assert_array_equal(base.final_weights, with_flag.final_weights)
        self.assertEqual(base.optimization_circuits, with_flag.optimization_circuits)

        # AnsatzEvaluator("qibo") + sequential
        ansatz = build_ansatz("qibo", 4)
        ev_qibo = AnsatzEvaluator("qibo", 4, "phase")
        cfg_seq = VariationalTrainingConfig(optimizer="sequential", max_steps=1, sequential_grid_points=32)
        wq = np.zeros(ansatz.weight_shape)
        base_q = train_variational_qcnn(x, y, xv, yv, wq, ev_qibo, cfg_seq, np.random.default_rng(7))
        flag_q = train_variational_qcnn(
            x, y, xv, yv, wq, ev_qibo, cfg_seq, np.random.default_rng(7), should_cancel=lambda: False
        )
        np.testing.assert_array_equal(base_q.best_weights, flag_q.best_weights)
        self.assertEqual(base_q.optimization_circuits, flag_q.optimization_circuits)

    def test_mid_step_cancellation_interrupts_before_completing_step(self):
        rng = np.random.default_rng(3)
        x, y = rng.uniform(0, 1, (20, 4)), np.where(rng.random(20) > 0.5, 1.0, -1.0)
        xv, yv = rng.uniform(0, 1, (6, 4)), np.where(rng.random(6) > 0.5, 1.0, -1.0)

        ansatz = build_ansatz("qibo", 4)
        ev_qibo = AnsatzEvaluator("qibo", 4, "angle", depolarizing_probability=0.001)
        cfg = VariationalTrainingConfig(optimizer="sequential", max_steps=50)
        calls = 0

        def cancel_soon() -> bool:
            nonlocal calls
            calls += 1
            return calls > 8

        result = train_variational_qcnn(
            x,
            y,
            xv,
            yv,
            np.zeros(ansatz.weight_shape),
            ev_qibo,
            cfg,
            np.random.default_rng(9),
            should_cancel=cancel_soon,
        )
        self.assertEqual(result.stop_reason, "cancelled")
        self.assertEqual(result.steps_completed, 0)


if __name__ == "__main__":
    unittest.main()
