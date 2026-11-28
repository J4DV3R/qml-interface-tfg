# Instalación

_Instalar la plataforma como usuario (ejecutable) o como desarrollador (entorno Python)._

Hay dos formas de instalar QML Workbench:

| | Ejecutable de Windows | Entorno Python |
|---|---|---|
| Para quién | Quien solo quiere usar la aplicación | Quien quiere lanzar experimentos por lotes, ejecutar en hardware o modificar el código |
| Necesita Python | No | Sí (3.10) |
| Incluye | La aplicación completa | La aplicación, los scripts de experimentación, las pruebas y el código fuente |

## Requisitos

- **Sistema operativo:** Windows 10 u 11 de 64 bits para el ejecutable. El entorno Python funciona en cualquier sistema operativo.
- **Equipo:** basta con un ordenador personal. Antes de ejecutar, la aplicación estima el tiempo y la memoria de cada experimento en tu equipo. La simulación con ruido usa matrices de densidad y necesita bastante más memoria y tiempo que la exacta.
- **Espacio en disco:** unos 310 MB para el ejecutable. El entorno Python ocupa bastante más, porque PyTorch solo ya ocupa unos 1,2 GB.
- **Hardware cuántico (opcional):** acceso a un proveedor compatible. Consulta [Backends de ejecución](Backends).

## Opción 1: ejecutable de Windows

1. Consigue la carpeta `QML Workbench` (por ejemplo, descomprimiendo el ZIP de la versión).
2. Abre `QML Workbench.exe` con doble clic. No hace falta instalar nada más.
3. Si quieres, crea un acceso directo al `.exe` en el escritorio o en el menú Inicio. El `.exe` tiene que quedarse dentro de su carpeta, junto a la subcarpeta `_internal`.

> **Windows SmartScreen** puede avisar de que la aplicación no está firmada. Pulsa «Más información» y después «Ejecutar de todas formas».

### Generar el ejecutable a partir del código

Si tienes el repositorio, puedes generar tú mismo la carpeta `dist\QML Workbench\`. El proceso usa un entorno aparte, `.venv-build`, con las mismas dependencias salvo PyTorch (la aplicación no lo necesita) y con PyInstaller:

```powershell
py -3.10 -m venv .venv-build
Get-Content requirements.txt | Where-Object { $_ -notmatch '^torch==' } | Set-Content "$env:TEMP\build-requirements.txt"
.venv-build\Scripts\python.exe -m pip install -r "$env:TEMP\build-requirements.txt" pyinstaller
.\packaging\build_exe.ps1
```

El resultado queda en `dist\QML Workbench\QML Workbench.exe`.

## Opción 2: entorno Python

```powershell
git clone <url-del-repositorio> qml-workbench
cd qml-workbench
py -3.10 -m venv .venv-py310
.venv-py310\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` fija las versiones exactas de todas las dependencias, para que todas las instalaciones den los mismos resultados. Las principales son:
- Qibo, que construye y simula los circuitos;
- NumPy, SciPy y scikit-learn;
- PySide6, para la interfaz;
- Matplotlib y NetworkX;
- PyTorch, que solo usan los modelos híbridos heredados.

En Linux y macOS, cambia `py -3.10` por `python3.10` y `.venv-py310\Scripts\python.exe` por `.venv-py310/bin/python`.

Para abrir la aplicación:

```powershell
.venv-py310\Scripts\python.exe -m src.workbench
```

Para ejecutar un flujo sin abrir la ventana, por ejemplo en un servidor:

```powershell
.venv-py310\Scripts\python.exe -m src.workbench.run --template clasificacion-qml
```

## Comprobar que funciona

- **Con el ejecutable:** desde la carpeta de la aplicación, ejecuta la autoprueba. Entrena la plantilla de ejemplo sin abrir la ventana y escribe el resultado en un archivo de texto; el código de salida es 0 si todo ha ido bien.

  ```powershell
  & ".\QML Workbench.exe" --selftest informe.txt
  ```

- **Con el entorno Python:** ejecuta la batería de pruebas. Tarda alrededor de un minuto y debe terminar con `OK`. La variable `QT_QPA_PLATFORM` permite probar la interfaz sin abrir ventanas.

  ```powershell
  $env:QT_QPA_PLATFORM = "offscreen"
  .venv-py310\Scripts\python.exe -m unittest discover -s tests
  ```

## Problemas habituales

| Síntoma | Causa y solución |
|---|---|
| `ModuleNotFoundError: No module named 'qibo'` | Se está usando el Python del sistema y no el del entorno. Llama siempre a `.venv-py310\Scripts\python.exe` o activa el entorno con `.venv-py310\Scripts\Activate.ps1`. |
| PowerShell no deja ejecutar `build_exe.ps1` | La política de ejecución lo impide. Usa `powershell -ExecutionPolicy Bypass -File .\packaging\build_exe.ps1`. |
| `py -3.10` no encuentra Python | Instala Python 3.10 desde python.org. Con otra versión de Python la aplicación puede funcionar, pero las versiones fijadas de las dependencias son las de 3.10. |
| La ventana no se abre en un servidor sin pantalla | Usa la ejecución sin interfaz (`-m src.workbench.run`) o define `QT_QPA_PLATFORM=offscreen`. |
| Error al ejecutar en hardware: `qililab` no instalado | Qililab no forma parte de la instalación estándar; lo proporciona el entorno del proveedor. Consulta [Backends de ejecución](Backends). |

**Siguiente paso:** [Tu primer experimento](Primer-experimento).

<!-- Fuentes internas para redactar esta página:
     - README.md
     - AGENTS.md §11
     - packaging/
-->
