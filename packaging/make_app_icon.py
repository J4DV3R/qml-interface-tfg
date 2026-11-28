"""Write the QML Workbench application icon (.ico) for the executable.

Run by ``packaging/build_exe.ps1`` before PyInstaller; the generated icon is a
build artefact. The logo itself is drawn by
``src.workbench.view.icons.paint_app_logo``, the same code that sets the window
and taskbar icon at runtime, so both always match.
Usage: ``python packaging/make_app_icon.py <output.ico>``.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv: list[str]) -> int:
    from PySide6.QtGui import QGuiApplication

    from src.workbench.view.icons import app_logo_pixmap

    target = Path(argv[1] if len(argv) > 1 else "build/qml_workbench.ico")
    target.parent.mkdir(parents=True, exist_ok=True)
    app = QGuiApplication.instance() or QGuiApplication(argv[:1])  # noqa: F841 (needed for QPixmap)
    # Qt's .ico writer stores one image; 256 px is scaled down by Windows for small sizes.
    if not app_logo_pixmap(256).save(str(target), "ICO"):
        print(f"Could not write {target}", file=sys.stderr)
        return 1
    print(f"Wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
