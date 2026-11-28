"""Execution-time estimation for local CPU simulation and BSC hardware (Ona).

Simulation estimates combine exact circuit/batch workload accounting with a
short cached micro-benchmark of the active NumPy simulator on the host machine
(CPU + BLAS + memory hierarchy), rather than relying on fragile theoretical
FLOPS formulas. Hardware estimates reuse :mod:`src.hardware_cost` and mark QPU
timings explicitly as assumptions until measured on MareNostrum5-Ona.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import math
import os
import platform
import sys
import threading
import time
from typing import Any

import numpy as np

if __package__:
    from .fast_qcnn import FastQCNN, FastQCNNConfig
    from .hardware_cost import TIME_MODELS, inference_cost, training_cost
    from .qcnn_architectures import AnsatzQCNN, build_ansatz
else:  # pragma: no cover - direct execution from src/
    from fast_qcnn import FastQCNN, FastQCNNConfig
    from hardware_cost import TIME_MODELS, inference_cost, training_cost
    from qcnn_architectures import AnsatzQCNN, build_ansatz

_CHUNK_SIZE = 2048
_CALIBRATION_LOCK = threading.Lock()
_CALIBRATION_CACHE: dict[tuple[str, int, str, bool], "_Calibration"] = {}


@dataclass(frozen=True)
class DeviceProfile:
    cpu_name: str
    physical_cores: int | None
    logical_cores: int
    cpu_freq_mhz: float | None
    ram_total_gb: float | None
    ram_available_gb: float | None
    python_version: str
    numpy_version: str
    simulator_device: str = "CPU (NumPy)"

    def short_summary(self) -> str:
        cores = (
            f"{self.physical_cores} núcl."
            if self.physical_cores is not None
            else f"{self.logical_cores} hilos"
        )
        if self.ram_total_gb is not None:
            return f"CPU · {cores} · {self.ram_total_gb:.0f} GB RAM"
        return f"CPU · {cores}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkloadSpec:
    architecture: str
    n_qubits: int
    encoding: str
    optimizer: str
    max_steps: int
    n_train: int
    n_validation: int
    n_test: int
    execution: str = "exact"
    shots: int | None = None
    noise: float = 0.0
    readout_error: float = 0.0
    patience: int | None = None
    evaluate_train_every: int = 1
    sequential_grid_points: int = 2048

    @property
    def noisy(self) -> bool:
        return self.execution == "noisy" and self.noise > 0.0


@dataclass(frozen=True)
class SimulationEstimate:
    seconds: float
    low_seconds: float
    high_seconds: float
    estimated_ram_mb: float
    calibration_eval_ms: float
    is_upper_bound: bool
    device: DeviceProfile
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass(frozen=True)
class HardwareEstimate:
    training_circuits: int
    inference_circuits: int
    shots_per_circuit: int
    shots_assumed_reference: bool
    training_total_shots: int
    training_batched_seconds: float
    training_unbatched_seconds: float
    inference_batched_seconds: float
    inference_unbatched_seconds: float
    impractical_training: bool
    assumptions_note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeEstimate:
    workload: WorkloadSpec
    simulation: SimulationEstimate
    hardware: HardwareEstimate

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload": asdict(self.workload),
            "simulation": self.simulation.to_dict(),
            "hardware": self.hardware.to_dict(),
        }


@dataclass(frozen=True)
class _Calibration:
    overhead_s: float
    row_rate_s: float
    grid_cell_rate_s: float
    eval_ms_per_circuit: float


@lru_cache(maxsize=1)
def detect_device_profile() -> DeviceProfile:
    """Inspect local CPU, memory and Python/NumPy runtime."""
    cpu_name = (platform.processor() or platform.machine() or "CPU").strip()
    logical_cores = os.cpu_count() or 1
    physical_cores: int | None = None
    cpu_freq_mhz: float | None = None
    ram_total_gb: float | None = None
    ram_available_gb: float | None = None
    try:
        import psutil  # type: ignore

        physical_cores = psutil.cpu_count(logical=False)
        freq = psutil.cpu_freq()
        if freq is not None and freq.current:
            cpu_freq_mhz = float(freq.current)
        mem = psutil.virtual_memory()
        ram_total_gb = float(mem.total) / (1024.0**3)
        ram_available_gb = float(mem.available) / (1024.0**3)
    except Exception:  # pragma: no cover - optional psutil fields
        pass
    return DeviceProfile(
        cpu_name=cpu_name,
        physical_cores=physical_cores,
        logical_cores=logical_cores,
        cpu_freq_mhz=cpu_freq_mhz,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        python_version=sys.version.split()[0],
        numpy_version=np.__version__,
    )


def clear_calibration_cache() -> None:
    """Drop cached host micro-benchmarks."""
    with _CALIBRATION_LOCK:
        _CALIBRATION_CACHE.clear()


def _build_probe_model(architecture: str, n_qubits: int, encoding: str, noisy: bool):
    noise_p = 0.001 if noisy else 0.0
    if architecture == "v1":
        model = FastQCNN(FastQCNNConfig(n_qubits, 1, encoding, depolarizing_probability=noise_p))
        weights = np.zeros((len(model.layers), 4), dtype=float)
        return model, weights
    ansatz = build_ansatz(architecture, n_qubits)
    model = AnsatzQCNN(ansatz, encoding, depolarizing_probability=noise_p)
    weights = np.zeros(ansatz.weight_shape, dtype=float)
    return model, weights


def _median_eval_seconds(model, angles: np.ndarray, features: np.ndarray, repeats: int = 3) -> float:
    timings: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model.expectations_from_angles(angles, features)
        timings.append(time.perf_counter() - t0)
    timings.sort()
    return timings[len(timings) // 2]


def _measure_grid_cell_rate() -> float:
    rng = np.random.default_rng(0)
    basis_grid = rng.normal(size=(256, 5)) + 1j * rng.normal(size=(256, 5))
    coeffs = rng.normal(size=(5, 16)) + 1j * rng.normal(size=(5, 16))
    targets = rng.normal(size=(1, 16))
    np.mean((np.real(basis_grid @ coeffs) - targets) ** 2, axis=1)
    timings: list[float] = []
    for _ in range(3):
        t0 = time.perf_counter()
        recon = np.real(basis_grid @ coeffs)
        losses = np.mean((recon - targets) ** 2, axis=1)
        int(np.argmin(losses))
        timings.append(time.perf_counter() - t0)
    timings.sort()
    return max(1e-12, timings[len(timings) // 2] / (256 * 5 * 16))


def _calibrate(architecture: str, n_qubits: int, encoding: str, noisy: bool, *, force: bool = False) -> _Calibration:
    key = (architecture, n_qubits, encoding, bool(noisy))
    if not force:
        with _CALIBRATION_LOCK:
            cached = _CALIBRATION_CACHE.get(key)
        if cached is not None:
            return cached

    model, weights = _build_probe_model(architecture, n_qubits, encoding, noisy)
    b1, b2 = (8, 48) if (noisy or architecture == "qibo") else (16, 128)
    rng = np.random.default_rng(7)
    x1 = rng.uniform(0.0, 1.0, (b1, n_qubits))
    x2 = rng.uniform(0.0, 1.0, (b2, n_qubits))
    base_angles = model.angles_from_weights(weights)
    a1 = np.repeat(base_angles, b1, axis=0)
    a2 = np.repeat(base_angles, b2, axis=0)

    # Warm-up pass (initializes NumPy/BLAS buffers).
    model.expectations_from_angles(a1, x1)
    t1 = _median_eval_seconds(model, a1, x1)
    t2 = _median_eval_seconds(model, a2, x2)
    grid_rate = _measure_grid_cell_rate()

    if t2 > t1 and b2 > b1:
        rate = max(1e-9, (t2 - t1) / (b2 - b1))
    else:
        rate = max(1e-9, t2 / b2)
    overhead = max(0.0, t1 - rate * b1)
    cal = _Calibration(
        overhead_s=overhead,
        row_rate_s=rate,
        grid_cell_rate_s=grid_rate,
        eval_ms_per_circuit=(t2 / b2) * 1000.0,
    )
    with _CALIBRATION_LOCK:
        _CALIBRATION_CACHE[key] = cal
    return cal


def _chunked_calls(rows: int) -> int:
    if rows <= 0:
        return 0
    return max(1, math.ceil(rows / _CHUNK_SIZE))


def estimate_simulation_time(spec: WorkloadSpec, *, force_recalibrate: bool = False) -> SimulationEstimate:
    """Estimate local CPU wall time and peak simulator RAM for ``spec``."""
    device = detect_device_profile()
    cal = _calibrate(spec.architecture, spec.n_qubits, spec.encoding, spec.noisy, force=force_recalibrate)
    ansatz = build_ansatz(spec.architecture, spec.n_qubits)
    degrees = [int(d) for row in ansatz.weight_degrees for d in row]
    n_occ = len(ansatz.occurrences)

    total_calls = 0
    total_rows = 0
    max_rows_single_call = max(spec.n_train, spec.n_validation, spec.n_test)

    # Evaluations at step 0 + every step.
    train_evals = 1 + spec.max_steps // max(1, spec.evaluate_train_every)
    val_evals = 1 + spec.max_steps
    total_calls += train_evals + val_evals
    total_rows += train_evals * spec.n_train + val_evals * spec.n_validation

    # Final test/validation/train predictions in QMLNode.
    total_calls += 3
    total_rows += spec.n_train + spec.n_validation + spec.n_test

    # Optimization steps.
    grid_cost = 0.0
    if spec.optimizer in ("gd", "adam"):
        shift_rows = 2 * n_occ * spec.n_train
        max_rows_single_call = max(max_rows_single_call, shift_rows)
        calls_per_step = 1 + _chunked_calls(shift_rows)
        rows_per_step = spec.n_train + shift_rows
        total_calls += spec.max_steps * calls_per_step
        total_rows += spec.max_steps * rows_per_step
    elif spec.optimizer == "spsa":
        total_calls += spec.max_steps * 2
        total_rows += spec.max_steps * 2 * spec.n_train
    elif spec.optimizer == "sequential":
        active_degrees = [d for d in degrees if d > 0]
        calls_per_step = 0
        rows_per_step = 0
        for d in active_degrees:
            points = 2 * d + 1
            rows = points * spec.n_train
            max_rows_single_call = max(max_rows_single_call, rows)
            calls_per_step += _chunked_calls(rows)
            rows_per_step += rows
        total_calls += spec.max_steps * calls_per_step
        total_rows += spec.max_steps * rows_per_step
        sum_k = sum(2 * d + 1 for d in active_degrees)
        grid_cost = spec.max_steps * spec.sequential_grid_points * sum_k * spec.n_train * cal.grid_cell_rate_s
    else:
        raise ValueError(f"unknown optimizer {spec.optimizer!r}")

    sampling_cost = 0.0
    if spec.execution in ("shots", "noisy") and spec.shots is not None:
        sampling_cost = total_rows * 1.5e-6

    seconds = max(0.01, total_calls * cal.overhead_s + total_rows * cal.row_rate_s + grid_cost + sampling_cost)
    low_seconds = max(0.005, seconds * 0.75)
    high_seconds = max(low_seconds, seconds * 1.35)

    dim = 1 << spec.n_qubits
    effective_batch = min(max_rows_single_call, _CHUNK_SIZE)
    bytes_per_row = (dim * dim * 16) if spec.noisy else (dim * 16)
    sim_bytes = effective_batch * bytes_per_row * 3  # state + workspace
    if spec.optimizer == "sequential":
        sim_bytes = max(sim_bytes, spec.sequential_grid_points * spec.n_train * 16)
    estimated_ram_mb = max(0.1, sim_bytes / (1024.0**2))

    notes: list[str] = [
        f"Calibrado en este equipo ({device.short_summary()}): {cal.eval_ms_per_circuit:.3f} ms/circuito.",
        "FastQCNN/AnsatzQCNN se ejecutan en CPU con NumPy (no usan GPU).",
    ]
    if spec.patience is not None:
        notes.append(f"Con patience={spec.patience}, puede detenerse antes de los {spec.max_steps} pasos.")
    return SimulationEstimate(
        seconds=float(seconds),
        low_seconds=float(low_seconds),
        high_seconds=float(high_seconds),
        estimated_ram_mb=float(estimated_ram_mb),
        calibration_eval_ms=float(cal.eval_ms_per_circuit),
        is_upper_bound=spec.patience is not None,
        device=device,
        notes=tuple(notes),
    )


def estimate_hardware_time(spec: WorkloadSpec) -> HardwareEstimate:
    """Estimate circuit budget and assumed QPU wall time for MareNostrum5-Ona."""
    ansatz = build_ansatz(spec.architecture, spec.n_qubits)
    shots_assumed = spec.execution == "exact" or spec.shots is None
    hw_shots = 1000 if shots_assumed else int(spec.shots)

    train_est = training_cost(
        "workbench-training",
        optimizer=spec.optimizer,
        n_train=spec.n_train,
        n_validation=spec.n_validation,
        steps=spec.max_steps,
        shots=hw_shots,
        train_evaluation_every=spec.evaluate_train_every,
        weight_degrees=ansatz.weight_degrees,
    )
    inf_est = inference_cost(
        "workbench-inference-h1",
        n_validation=spec.n_validation,
        n_test=spec.n_test,
        checkpoints=1,
        shots=hw_shots,
        calibration_repeats=2,
    )
    train_batched = train_est.hours["batched-assumption"] * 3600.0
    train_unbatched = train_est.hours["unbatched-upper-bound"] * 3600.0
    inf_batched = inf_est.hours["batched-assumption"] * 3600.0
    inf_unbatched = inf_est.hours["unbatched-upper-bound"] * 3600.0
    impractical = (train_batched > 3600.0) or (train_est.circuits > 100_000)

    batched_model = TIME_MODELS["batched-assumption"]
    assumptions_note = (
        f"Supuestos Ona (src/hardware_cost.py): {batched_model.seconds_per_job:.0f} s por envío, "
        f"{batched_model.circuits_per_job} circ./lote, {batched_model.seconds_per_shot * 1e6:.0f} µs/shot"
        + ("; referencia de 1000 shots (modo exacto en simulación)." if shots_assumed else f", {hw_shots} shots.")
    )
    return HardwareEstimate(
        training_circuits=int(train_est.circuits),
        inference_circuits=int(inf_est.circuits),
        shots_per_circuit=hw_shots,
        shots_assumed_reference=shots_assumed,
        training_total_shots=int(train_est.total_shots),
        training_batched_seconds=float(train_batched),
        training_unbatched_seconds=float(train_unbatched),
        inference_batched_seconds=float(inf_batched),
        inference_unbatched_seconds=float(inf_unbatched),
        impractical_training=impractical,
        assumptions_note=assumptions_note,
    )


def estimate_runtime(spec: WorkloadSpec, *, force_recalibrate: bool = False) -> RuntimeEstimate:
    """Compute both local simulation and assumed QPU estimates for ``spec``."""
    return RuntimeEstimate(
        workload=spec,
        simulation=estimate_simulation_time(spec, force_recalibrate=force_recalibrate),
        hardware=estimate_hardware_time(spec),
    )


def format_duration(seconds: float) -> str:
    """Format a duration in Spanish with comma decimal separator."""
    if not math.isfinite(seconds) or seconds < 0:
        return "—"
    if seconds < 0.1:
        return "< 0,1 s"
    if seconds < 10.0:
        return f"{seconds:.1f} s".replace(".", ",")
    if seconds < 60.0:
        return f"{round(seconds)} s"
    minutes = seconds / 60.0
    if minutes < 60.0:
        whole_m = int(minutes)
        rem_s = round(seconds - whole_m * 60)
        if rem_s == 60:
            whole_m += 1
            rem_s = 0
        if whole_m >= 10 or rem_s == 0:
            return f"{whole_m} min"
        return f"{whole_m} min {rem_s} s"
    hours = seconds / 3600.0
    if hours < 24.0:
        return f"{hours:.1f} h".replace(".", ",")
    days = hours / 24.0
    return f"{days:.1f} d".replace(".", ",")


def format_count(value: int) -> str:
    """Format an integer with thin/space thousands grouping (e.g. ``57 515`` or ``57,5 M``)."""
    return f"{int(value):,}".replace(",", " ")


def format_compact_count(value: int) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f} M".replace(".", ",")
    if value >= 10_000:
        return f"{value / 1_000:.1f} k".replace(".", ",")
    return format_count(value)


__all__ = [
    "DeviceProfile",
    "HardwareEstimate",
    "RuntimeEstimate",
    "SimulationEstimate",
    "WorkloadSpec",
    "clear_calibration_cache",
    "detect_device_profile",
    "estimate_hardware_time",
    "estimate_runtime",
    "estimate_simulation_time",
    "format_compact_count",
    "format_count",
    "format_duration",
]
