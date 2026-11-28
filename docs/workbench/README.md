# QML Workbench: interfaz de la plataforma

**Estado (28 de noviembre de 2026): implementado y validado** (`tests/test_workbench.py`, 30 pruebas OK con la plataforma Qt `offscreen`, en `qml_env` con Python 3.14.3 y en `.venv-py310` con Python 3.10.11; la versión de parche 3.10.13 no se ha validado; log técnico, sección 42). Es una aplicación de escritorio con PySide6, basada en flujos de nodos al estilo de Orange y organizada según el patrón MVC.

## Uso

Para crear el entorno de Python 3.10 e instalar las dependencias de la
interfaz, sigue las instrucciones de
[Entorno objetivo](../../README.md#entorno-objetivo).

```bash
.venv-py310/Scripts/python.exe -m src.workbench
```

- Se abre con la plantilla **«Clasificación QML»**: Dataset → QML → Procesado de resultados → Resultados, ya conectados. Es un flujo normal y se puede editar.
- **Configurar un nodo:** se selecciona y se usa el panel «Parámetros». Los campos se generan a partir del esquema del nodo y del algoritmo elegido. Los cambios válidos se aplican al momento; los errores (por ejemplo, porcentajes que no suman 100) se muestran en el formulario y no se aplican.
- **Ejecutar:** menú *Ejecutar* o F5. La ejecución va en segundo plano, con progreso y tiempo restante estimado en cada nodo, y se puede cancelar con Esc. La cancelación interrumpe también la simulación a mitad de paso (el botón muestra «Deteniendo» hasta que termina) y descarta ese paso. Solo se recalcula lo que ha cambiado.
- **Estimar el tiempo:** al seleccionar un nodo QML conectado a un Dataset, el panel «Parámetros» muestra una estimación antes de ejecutar: tiempo de simulación local (recuento exacto de circuitos y microcalibración del simulador en esta máquina, con horquilla y RAM) y tiempo supuesto en el hardware Ona (circuitos, shots y los supuestos de `src/hardware_cost.py`, sin medidas reales). Lo calcula `src/runtime_estimation.py`.
- **Ver resultados:** aparecen en los dos paneles inferiores al terminar, o al seleccionar un nodo que tenga informe. Con doble clic en «Resultados» se abre el informe completo, con métricas, curvas, matrices de confusión y configuración.
- **Editar el flujo:**
  - para añadir nodos, se arrastran desde la paleta (o doble clic);
  - para conectar, se arrastra de una salida a una entrada; solo se aceptan tipos compatibles, y los ciclos se rechazan;
  - para desconectar, se arrastra desde una entrada ya conectada;
  - la tecla Supr elimina lo seleccionado.
- **Proyectos:** se guardan y abren como `*.qmlflow` (JSON). Se pueden tener varios abiertos a la vez, cada uno en una pestaña de la barra de proyectos (clic derecho: cerrar, cerrar otros o cerrar todos). *Archivo* permite crear uno desde plantilla o vacío.
- **Sin proyectos abiertos:** se muestra una página de inicio con tres accesos (nuevo desde plantilla, proyecto vacío y abrir `.qmlflow`), la lista de plantillas y los atajos. Mientras tanto se ocultan la barra del lienzo y los paneles de resultados, que vuelven con la disposición elegida en *Ver* al abrir un proyecto.
- **Sin interfaz:** `.venv-py310/Scripts/python.exe -m src.workbench.run --template clasificacion-qml` o `... run proyecto.qmlflow`.

## Ejecutable de Windows

Para abrir la Workbench con doble clic, sin consola, se genera una carpeta con `QML Workbench.exe` (PyInstaller, modo *one-folder*):

```powershell
.\packaging\build_exe.ps1
```

- **Entorno de build:** `.venv-build`, con Python 3.10 y los pins de `requirements.txt` salvo `torch`, más PyInstaller. Cómo crearlo se explica en la cabecera de `packaging/build_exe.ps1`. Está separado de `qml_env` y de `.venv-py310`.
- **Archivos:** `packaging/qml_workbench.spec` (qué se incluye), `packaging/workbench_launcher.py` (punto de entrada) y `packaging/make_app_icon.py` (icono).
- **Resultado:** `dist/QML Workbench/QML Workbench.exe`, de unos 310 MB. Se ejecuta desde esa carpeta o con un acceso directo a ella, sin instalar Python. `build/` y `dist/` no se versionan.
- **Sin Torch:** la Workbench no lo importa; solo lo usa el legado híbrido.
- **Comprobación:** `"QML Workbench.exe" --selftest informe.txt` ejecuta la plantilla «Clasificación QML» sin ventana y escribe el registro en `informe.txt`.
- **Icono:** el mismo logo aparece en el ejecutable, en la barra de título y en la barra de tareas mientras está en marcha, también al ejecutar desde el código fuente. Se dibuja en `src/workbench/view/icons.py` (`app_icon`).
- No hay instalador: no crea accesos directos ni entradas en el menú Inicio.

## Diseño visual

La composición toma como referencia el IBM Quantum Composer solo en disposición de paneles, pero utiliza una **paleta propia** (fondos grafito, azul `#5B8CFF` como acción principal y fichas cian, violeta, ámbar y verde por categoría, aplicadas también a puertos y gráficas; log técnico, sección 39). La tipografía es **Bahnschrift** (estilo DIN, incluida en Windows 10/11) en la interfaz y las gráficas, y **Cascadia Code** en el código y el registro; si no están instaladas, se usan Segoe UI y Consolas.

- **Menú Ver:** muestra u oculta cada panel (Ctrl+1 a Ctrl+4) y la barra del lienzo, elige qué muestra cada panel, restablece la disposición y cambia el tema.
- **Clic derecho** en los paneles inferiores (o el botón ✕ de su cabecera): limpia las métricas y gráficas. Los resultados siguen en la caché; al seleccionar un nodo con informe o al volver a ejecutar, reaparecen. En el panel derecho, además, permite limpiar o copiar el registro.
- **Parámetros:** los cambios válidos se aplican al momento, sin botón. Antes, si no se pulsaba «Aplicar», la ejecución usaba los valores anteriores; por eso no se exportaban los archivos. «Valores por defecto» restablece el nodo.
- **Exportación:**
  - el JSON contiene el informe completo, incluidas las predicciones por muestra;
  - el CSV incluye las métricas y las baselines, y por defecto usa el formato de Excel en español (`;` como separador, coma decimal, UTF-8 con BOM);
  - la ruta exportada se muestra completa en el registro.

| Zona | Contenido |
|---|---|
| Barra superior | Nombre del proyecto, menús Archivo/Editar/Ver/Ayuda, «Guardar» y el botón principal azul «Ejecutar flujo», que pasa a «Cancelar» durante la ejecución y a «Deteniendo» mientras se cancela |
| Barra de proyectos | Una pestaña por proyecto abierto, con indicador de cambios sin guardar |
| Izquierda, «Nodos» | Fichas de colores por categoría (DS, QML, EV, RES), con búsqueda |
| Centro | Barra de herramientas del lienzo con iconos (ajustar, zoom, ejecutar hasta el nodo, eliminar, ajuste a cuadrícula y mostrar u ocultar la cuadrícula) y lienzo con nodos en forma de ficha de puerta |
| Derecha | Selector «Parámetros» / «Proyecto (.qmlflow)»: formulario del nodo seleccionado (con el panel de estimación de tiempo en el nodo QML) o el archivo del proyecto en vivo, como el panel de OpenQASM |
| Abajo, izquierda | «Accuracy por partición» (QML frente a las baselines) o «Tabla de métricas» |
| Abajo, derecha | «Curvas de entrenamiento», «Matriz de confusión» o «Registro» |
| Barra de estado | Mensajes, progreso y selector de tema claro/oscuro |

## Arquitectura MVC

| Capa | Paquete | Responsabilidad | Importa Qt |
|---|---|---|---|
| **Modelo** | `src/workbench/model/` | Grafo (`workflow.py`), puertos con tipo y tipos de datos (`data.py`), esquemas de parámetros (`parameters.py`), registro de nodos (`node.py`) y de algoritmos (`algorithms/`), motor con caché (`engine.py`), preprocesado sin fugas (`preprocessing.py`) y plantillas (`templates.py`) | No |
| **Controlador** | `src/workbench/controller/` | Único punto por el que la vista cambia o ejecuta el modelo. `WorkspaceController` gestiona los proyectos abiertos (orden, activo, apertura única por archivo, cierre con cambios sin guardar) y emite `project_added`, `project_removed`, `project_moved` y `active_changed`. `WorkflowController`, uno por proyecto, emite eventos (`workflow_reset`, `workflow_changed`, `node_state`, `node_progress`, `log`, `run_started`, `run_cancelling`, `run_finished`, `dirty`), ejecuta en un hilo aparte y estima el tiempo de un nodo sin ejecutarlo, también en segundo plano (`estimate_node_async`) | No |
| **Vista** | `src/workbench/view/` | Lienzo (`canvas.py`), formularios generados del esquema (`settings.py`), ventana de resultados (`results_view.py`) y ventana principal (`main_window.py`). `GuiDispatcher` lleva los eventos del hilo de ejecución al hilo de la interfaz | Sí |

La vista nunca modifica el modelo directamente: llama al controlador y se redibuja con sus eventos. Tampoco lanza hilos ni decide reglas por el tipo de nodo: lo que admite estimación (`supports_runtime_estimate`) y qué nodo da el informe final (`produces_final_report`) lo declara el modelo. Por eso el modelo y el controlador se prueban sin interfaz, y `ArchitectureTests` comprueba estas fronteras sobre el código (log técnico, sección 44).

## Tipos de datos (puertos)

| Tipo | Contenido |
|---|---|
| `Dataset` | Características, etiquetas, nombres y origen, sin partir ni preprocesar |
| `TrainingResult` | Particiones preprocesadas, predicciones en el checkpoint, historial, checkpoint, estado del modelo y coste |
| `EvaluationReport` | Métricas por partición, baselines, curvas, matrices de confusión y configuración |

## Reglas metodológicas que impone la plataforma

- La partición (estratificada, con porcentajes y semilla) y el preprocesado (estandarización + PCA si hacen falta, y min-max) se ajustan **solo con train**, dentro del nodo QML.
- El checkpoint lo elige el algoritmo **solo con validation**. El nodo QML predice test **una sola vez**, después.
- Las baselines (clase mayoritaria y regresión logística) usan las mismas características y se ajustan en train.
- **Reproducibilidad:** un flujo configurado como la fase C reproduce exactamente sus particiones, su checkpoint y su accuracy de test (prueba `PhaseCParityTests`). Solo difieren los pesos `w1`–`w3` de la capa 2, que no influyen en la salida (log, sección 37): su valor es arbitrario y el desempate depende del orden de las sumas en coma flotante.

## Cómo ampliarla

**Un algoritmo nuevo** se registra en `src/workbench/model/algorithms/` y aparece en el desplegable del nodo QML con su formulario. Puede implementar además `estimate_runtime(n_samples, params)` para que el panel de estimación lo muestre; por defecto devuelve `None` y el panel se oculta:

```python
@register_algorithm
class MiAlgoritmo(QMLAlgorithm):
    algorithm_id = "mi-algoritmo"
    label = "Mi algoritmo"
    n_features = 4                      # características que necesita (o None)

    def parameter_schema(self, values):  # hiperparámetros
        return [IntParam("max_steps", "Pasos", 50, minimum=1)]

    def fit(self, splits, params, context):  # usa solo train y validation
        ...
        return FitOutcome(predict=..., history=[...], checkpoint={...}, model_state={...})
```

**Un nodo nuevo** se registra en `src/workbench/model/nodes/` y aparece en la paleta:

```python
@register_node
class MiNodo(NodeType):
    type_id, title, category = "mi-nodo", "Mi nodo", "Evaluación"
    inputs = (PortSpec("result", TRAINING_RESULT, "Resultado"),)
    outputs = (PortSpec("report", EVALUATION_REPORT, "Informe"),)

    def parameter_schema(self, values=None):
        return [...]

    def run(self, inputs, params, context):
        return {"report": ...}
```

**Una plantilla nueva** es un archivo `src/workbench/templates/<id>.qmlflow`; se puede crear guardando un proyecto desde la aplicación.

## Limitaciones actuales

- **Algoritmo disponible:** solo la QCNN variacional de 4 qubits, con tres arquitecturas en el parámetro «Arquitectura» (grupo Modelo):
  - `v1` original (por defecto; reproduce las fases A-C). Arrastra el hallazgo del cono de luz: su salida ignora la cuarta característica y 3 de los 8 pesos, y la ventana de resultados lo avisa;
  - `v1` con pooling parametrizado (12 pesos, todos con influencia);
  - ansatz `QuantumCNN` de Qibo (42 pesos; sin sesgo entrenable y con nuestra codificación). Es unas 15 veces más lento por paso que `v1`.

  Las dos arquitecturas nuevas están validadas frente a Qibo, pero no evaluadas: una ejecución aislada en la plantilla no es una comparación (log técnico, sección 40).
- **Ejecución:** solo simulación (exacta, con shots o con ruido de sensibilidad). La ejecución en el BSC no está conectada al nodo QML.
- **Datos:** clasificación binaria; datasets Iris binario, Breast Cancer o CSV con columnas numéricas.
- **Edición:** no hay deshacer/rehacer, ni nodos de preprocesado o comparación todavía. Son ampliaciones previstas, posibles sin tocar el núcleo.
- **Estimación de tiempos:** la de simulación depende de la carga de la máquina durante la microcalibración; la de hardware usa supuestos de latencia, lote y tiempo por shot, sin medidas en Ona.
- **Pruebas de la vista:** se ejecutan con la plataforma Qt `offscreen`. No hay pruebas de usabilidad con usuarios.
