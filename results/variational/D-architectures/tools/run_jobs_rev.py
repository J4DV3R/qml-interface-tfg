"""Reverse-order companion of run_jobs.py (also skips existing output dirs or logs). Run a jobs file of run_variational_benchmark invocations with a pool of single-thread workers.

usage: python run_jobs.py <jobs.txt> <logs-dir> <workers>

Each log gets the benchmark output plus EXIT_CODE and WALL_SECONDS lines. Jobs whose
--output-dir already holds a manifest.json are skipped (resume), never overwritten.
"""
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(r"C:\Users\jadve\Documents\UPO\qml-interface-tfg")
PYTHON = ROOT / "qml_env" / "Scripts" / "python.exe"


def run(line: str, logs: Path) -> tuple[str, int, float]:
    args = shlex.split(line)
    out = Path(args[args.index("--output-dir") + 1])
    name = "--".join(out.parts[-4:]) if len(out.parts) >= 4 else "--".join(out.parts)
    log = logs / f"{name}.log"
    if (ROOT / out / "manifest.json").exists() or (ROOT / out).exists() or log.exists():
        return name, -1, 0.0
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8")
    start = time.time()
    with log.open("w", encoding="utf-8") as handle:
        handle.write(f"COMMAND={PYTHON} -B -m experiments.run_variational_benchmark {line}\n")
        handle.flush()
        code = subprocess.call([str(PYTHON), "-B", "-m", "experiments.run_variational_benchmark", *args],
                               cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
        wall = time.time() - start
        handle.write(f"EXIT_CODE={code}\nWALL_SECONDS={wall:.3f}\n")
    return name, code, wall


def main() -> int:
    jobs_file, logs, workers = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    logs.mkdir(parents=True, exist_ok=True)
    lines = [l.strip() for l in jobs_file.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Longest jobs first (qibo, breast-cancer) to balance the pool.
    lines.sort(key=lambda l: ("qibo" not in l, "breast-cancer" not in l))
    lines.reverse()  # second driver: walk the list from the other end
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, code, wall in pool.map(lambda l: run(l, logs), lines):
            status = "skipped" if code == -1 else f"exit {code}"
            print(f"{time.strftime('%H:%M:%S')} {name}: {status} ({wall:.0f} s)", flush=True)
            failures += code > 0
    print(f"done: {len(lines)} jobs, {failures} failures", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
