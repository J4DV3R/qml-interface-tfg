"""Desktop entry point: ``python -m src.workbench``."""

from __future__ import annotations

import argparse
import sys

APP_USER_MODEL_ID = "UPO.QMLWorkbench"


def _set_windows_app_id() -> None:
    """Give the process its own taskbar identity on Windows.

    Without it, running from source groups the window under python.exe and the
    taskbar shows Python's icon instead of the window icon.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except (AttributeError, OSError):
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QML Workbench")
    parser.add_argument("flows", nargs="*", help="proyectos .qmlflow que abrir")
    parser.add_argument("--template", default="clasificacion-qml", help="plantilla inicial")
    args = parser.parse_args(argv)

    from PySide6.QtWidgets import QApplication

    from .icons import app_icon
    from .main_window import MainWindow

    _set_windows_app_id()
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("QML Workbench")
    app.setWindowIcon(app_icon())
    window = MainWindow(template=None if args.flows else args.template)
    for flow in args.flows:
        window.open_project(flow)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
