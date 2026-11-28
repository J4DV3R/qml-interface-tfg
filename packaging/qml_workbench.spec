# PyInstaller spec for the QML Workbench desktop executable.
# Build with packaging/build_exe.ps1 (it creates the icon and calls PyInstaller).
# Output: dist/QML Workbench/QML Workbench.exe (one-folder build, no console).

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
ICON = ROOT / "build" / "qml_workbench.ico"

hiddenimports = (
    collect_submodules("src.workbench")
    # Qibo picks its backend at runtime.
    + collect_submodules("qibo.backends")
    + ["matplotlib.backends.backend_qtagg"]
)

datas = (
    # Templates are read from src/workbench/templates relative to the module.
    [(str(ROOT / "src" / "workbench" / "templates"), "src/workbench/templates")]
    + collect_data_files("qibo")
    # Iris and Breast Cancer CSV files shipped with scikit-learn.
    + collect_data_files("sklearn.datasets", includes=["data/*"])
)

excludes = [
    # Not used by the Workbench (legacy hybrid path only); ~1.2 GB.
    "torch", "torchvision",
    "tensorflow", "tkinter", "IPython", "jupyter", "notebook", "pytest",
    # Qt modules the interface does not load.
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtQuick", "PySide6.QtQml", "PySide6.Qt3DCore", "PySide6.QtMultimedia",
    "PySide6.QtPdf", "PySide6.QtCharts", "PySide6.QtDataVisualization",
]

a = Analysis(
    [str(ROOT / "packaging" / "workbench_launcher.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="QML Workbench",
    icon=str(ICON) if ICON.exists() else None,
    console=False,
    debug=False,
    strip=False,
    upx=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="QML Workbench",
)
