"""Entry point of the frozen QML Workbench executable (PyInstaller).

Equivalent to ``python -m src.workbench``. It lives outside ``src`` so the
package is imported as ``src.workbench`` with its relative imports intact.

``"QML Workbench.exe" --selftest report.txt`` runs the «Clasificación QML»
template headless (no window) and writes its log to ``report.txt``. It checks
that Qibo, scikit-learn and the simulator work inside the bundle; the exit
code is 0 only if every node finished.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import sys


def _selftest(report_path: str) -> int:
    from src.workbench.run import main as run_headless

    with open(report_path, "w", encoding="utf-8") as handle, contextlib.redirect_stdout(handle), \
            contextlib.redirect_stderr(handle):
        try:
            code = run_headless(["--template", "clasificacion-qml"])
        except Exception:  # noqa: BLE001 - report any failure in the file
            import traceback

            traceback.print_exc()
            code = 2
        print(f"\nselftest exit code: {code}")
    return code


def _run(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "--selftest":
        return _selftest(argv[1])
    from src.workbench.view.app import main

    return main(argv)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(_run(sys.argv[1:]))
