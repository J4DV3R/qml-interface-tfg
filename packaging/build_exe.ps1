# Build the QML Workbench executable (Windows, one-folder, no console).
#
# Uses a separate build environment (.venv-build, Python 3.10) with the pins of
# requirements.txt except torch, plus PyInstaller. Create it once with:
#
#   py -3.10 -m venv .venv-build
#   Get-Content requirements.txt | Where-Object { $_ -notmatch '^torch==' } | Set-Content "$env:TEMP\build-requirements.txt"
#   .venv-build\Scripts\python.exe -m pip install -r "$env:TEMP\build-requirements.txt" pyinstaller
#
# Then, from the repository root:   .\packaging\build_exe.ps1
# Result: dist\QML Workbench\QML Workbench.exe

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv-build\Scripts\python.exe"
if (-not (Test-Path $python)) {
    throw ".venv-build not found; create it as described at the top of this script."
}

Push-Location $root
# PyInstaller logs to stderr; Windows PowerShell 5.1 would turn that into a
# terminating error under "Stop", so rely on $LASTEXITCODE for native commands.
$ErrorActionPreference = "Continue"
try {
    & $python packaging\make_app_icon.py build\qml_workbench.ico
    if ($LASTEXITCODE -ne 0) { throw "Icon generation failed." }
    & $python -m PyInstaller --noconfirm --clean --distpath dist --workpath build\pyinstaller packaging\qml_workbench.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed." }
    Write-Host "Executable: $(Join-Path $root 'dist\QML Workbench\QML Workbench.exe')"
}
finally {
    Pop-Location
}
