# Instrucciones del proyecto qml-interface-tfg

## 1. Identidad y objetivo

Este repositorio desarrolla el TFG «Plataforma para la experimentación con
Quantum Machine Learning» sobre Qibo. La QCNN es el primer algoritmo
implementado; la arquitectura debe permitir incorporar otros algoritmos QML en
incrementos posteriores. El proyecto incluye código Python, pruebas,
experimentos, resultados JSON, documentación Markdown y una memoria LaTeX en
`memory/`.

## 2. Fuentes de verdad y precedencia

Para afirmar algo sobre el estado del proyecto, usa este orden:

1. El código y las pruebas del repositorio.
2. Los resultados JSON persistidos y sus logs.
3. `docs/TFG-technical-log.md` y `docs/experimental-protocol.md`.
4. `README.md`.
5. `docs/quantum-training-plan.md` y las notas de reunión: son planes, no
   pruebas de implementación.
6. La memoria LaTeX: es un documento en construcción; contiene marcadores
   `\pending{}` y `\placeholderfigure{}`.

Si dos fuentes se contradicen, no elijas una por conveniencia: informa de la
contradicción, cita ambas y pide una decisión. No inventes una decisión de
reunión, una validación ni un resultado.

## 3. Estado del entrenamiento: legado híbrido y nueva ruta QGD

- **Decisiones de la tutoría (comunicadas por el responsable el 28-nov-2026;
  `docs/tutor-briefing-2026-11-28.md`):** la línea de entrenamiento
  principal es la **variacional**; QGD **no** es la principal y se conserva
  como opción de la plataforma. El requisito de «no híbrido» se refería a QGD
  y queda resuelto. Se **comparan las tres arquitecturas** (fase D,
  pre-registrada el 6-dic y evaluada el 13-dic; sección 48 del log). El alcance en el BSC se concretará con las
  ejecuciones. El siguiente algoritmo QML está por decidir. El piloto en
  hardware real se lanzó el 24-nov; sus resultados no están en el repositorio.
- **Legado híbrido (implementado y evaluado históricamente):** Qibo construye y
  ejecuta el circuito; PyTorch mantiene los pesos, el grafo de autograd y Adam o
  SGD actualiza los parámetros. El backward usa parameter-shift. Está en
  `src/hybrid_model.py` y `src/training.py`.
- **Nueva ruta de entrenamiento con QGD (M1-M5 implementada y validada
  unitariamente):** `src/qcnn_engine.py` aporta el motor Qibo/NumPy;
  `src/optimizers.py`, COBYLA/SPSA/Nelder-Mead autónomos;
  `src/quantum_update.py`, una actualización modular reversible; y
  `src/quantum_training.py` integra el bucle. `src/circuit_execution.py`
  define el contrato de executor y perfil de recursos; el adaptador disponible
  usa el simulador Qibo, no un proveedor de hardware. El CLI está en
  `experiments/run_quantum_training.py`. La suite de 92 pruebas se reejecutó
  en `bc877bd` limpio el 12 de noviembre de 2026 (OK). La validación más
  reciente pasó la suite completa de 212 pruebas el 28 de noviembre de 2026
  sobre un árbol de trabajo sucio basado en `c56c192` (núcleo NumPy único de
  datos/métricas/baselines y ruta de hardware por arquitectura, sección 46 del
  log; plataforma Qt `offscreen`) tanto en `qml_env` (Python 3.14.3) como en
  `.venv-py310` (Python 3.10.11); 73, 88, 92, 124, 138, 157, 176, 180, 189,
  190, 196 y 197 son conteos históricos.
- **Nueva línea variacional (implementada, validada unitariamente y evaluada
  en simulación):** `src/fast_qcnn.py` (simulador NumPy vectorizado, idéntico a Qibo
  con error < 1e-10, ~76 veces más rápido) y `src/variational_training.py`
  (GD, Adam, SPSA y optimizador secuencial tipo Rotosolve/NFT con gradientes
  parameter-shift o reconstrucción exacta, checkpoint por validation incluido
  el paso 0). Runner multi-semilla `experiments/run_variational_benchmark.py`
  y análisis `experiments/analyze_variational_benchmark.py`. Es el modelo de
  ejecución estándar en hardware actual (circuito + optimizador clásico).
  Fase A (ajuste en validation, sin test) en `results/variational/A-tuning-bc-exact/`;
  fase B (8 semillas, test una vez, exacto/shots/ruido/mismo coste, solo
  Breast Cancer) en `results/variational/B-confirm-bc/` y réplica en Iris en
  `results/variational/B-confirm-iris/` (secciones 31-33 del log), sobre la
  partición 42: Breast Cancer 0,846-0,919 (mayoritaria 0,628, logística
  0,907); Iris 0,858-1,000 (mayoritaria 0,467, logística 1,000). Fase C
  (sección 34, `results/variational/C-partitions/`, pre-registrada): 10
  particiones nuevas por dataset, exacto, 1280 entrenamientos, análisis por
  partición con Holm (`experiments/analyze_partitions.py`). Resultado:
  ninguna diferencia de accuracy frente a Adam es significativa tras Holm;
  GD > Adam en Iris no se replica; el secuencial llega al checkpoint con
  3,2-9,4 veces menos circuitos (replicado en las 40 combinaciones); la QCNN
  supera a la mayoritaria pero queda por debajo de la logística en ambos
  datasets (Breast Cancer −0,026 a −0,084; Iris −0,07 a −0,18). La partición
  42 era favorable a la QCNN. Solo simulación, sin QPU.
- **Hallazgo de arquitectura (24-nov, sección 37 del log, validado
  numéricamente):** en el circuito QCNN actual la convolución termina en
  `CNOT(derecha→izquierda)` y el pooling repite esa misma CNOT, que se anula.
  La salida no depende de la característica x3 ni de los pesos w1-w3 de la
  capa 2 (3 características y 5 pesos efectivos; 7 de 16 apariciones con
  gradiente). Afecta a todas las rutas. Los resultados siguen siendo válidos
  para este circuito; corregirlo cambia el modelo y es una decisión pendiente
  de la tutoría. Evidencia: `results/diagnostics/light-cone/`.
- **Arquitecturas alternativas (26-nov, sección 40 del log; implementadas,
  validadas unitariamente y evaluadas en simulación en la fase D):** `src/qcnn_architectures.py` añade
  `v1-param-pool` (pooling parametrizado `RY(a) RY(b) CNOT RY(-a)`, 12 pesos;
  las 4 características y los 12 pesos influyen) y `qibo` (ansatz de
  `qibo.models.QuantumCNN`, 42 pesos, sin sesgo y con nuestra codificación; 2
  pesos sin efecto). `v1` se conserva intacto para reproducir A-C. Evidencia:
  `results/diagnostics/light-cone-v1-param-pool/` y `light-cone-qibo/`. La
  comparación de las tres arquitecturas con el protocolo de la fase C está
  **evaluada** (fase D, sección 48 del log, `results/variational/D-architectures/`):
  pre-registro en `92be3ca`; Adam 100 pasos y secuencial patience 10, 10
  particiones por dataset, 8 semillas, exacto. Con Adam, `v1-param-pool` y
  `qibo` superan a `v1` (7 de 8 comparaciones significativas tras Holm);
  `qibo` solo mejora a `v1-param-pool` en Iris con fase (+0,070), con ~4 veces
  más circuitos; en Breast Cancer la diferencia con la logística baja a entre
  −0,015 y −0,001. Las arquitecturas difieren en número de pesos (8, 12, 42) y
  la tasa de `qibo` quedó en el borde de la rejilla. Solo simulación.
- **Ruido corregido:** desde el 12 de noviembre de 2026 el ruido por defecto
  es un canal local exacto (matriz de densidad, `PauliNoiseChannel`) con
  shots independientes. Los JSON M5/screens se generaron con el modo
  `legacy_shared_trajectory` (una trayectoria por ejecución compartida por
  todos los shots); no son estimaciones promediadas de ruido.
- **Perfiles exploratorios, no evaluación de rendimiento:** hay cinco JSON M5
  de dos pasos y 100 shots: cuatro perfiles Iris (angular/fase, ruido `0` y
  `0.001`) y uno Breast Cancer angular sin ruido, todos con una semilla. No
  establecen convergencia ni comparaciones concluyentes; tampoco hay ejecución
  QPU.
- **Screens S0/G0/U0, parciales:** 12 JSON válidos y 15 logs. S0 quedó
  incompleto (falta la segunda referencia exacta), G0 completó el bloque pareado
  definido y U0 tiene tres fallos de decodificación y una sola ejecución válida.
  Ninguno evalúa test. No son una evaluación de rendimiento; el inventario está
  en la sección 28 y el diagnóstico en la sección 29 del log.
- Frontera actual: sin executor, el primer gradiente usa parameter-shift exacto
  y sin ruido; gradientes posteriores usan shots cuando se configuran y el
  update Qibo se ejecuta como circuito medido con un shot determinista en el
  simulador local. `--measured-execution`, o un
  ruido solicitado mayor que cero, activa un executor de counts finitos para
  gradientes, predicciones y actualizaciones. El host prepara/decodifica
  registros, procesa counts, calcula pérdidas, acumula gradientes, selecciona
  por validación y controla el bucle. El módulo `src/quantum_training.py` no
  importa PyTorch, aunque el runner recibe los datos de `src/datasets.py` y
  convierte sus tensores a NumPy. Desde el 28-nov QGD es una opción de la
  plataforma, no la línea principal.
- M5 no proporciona adaptador de proveedor, transpilación/routing ni validación
  de conectividad/base de puertas para dispositivo. El ruido `p=0.001` es una
  sensibilidad del simulador, no una calibración de hardware.
- **Desviación metodológica pendiente:** QGD actualiza en una rejilla modular,
  conserva el registro del gradiente y satura gradientes fuera de rango; no usa
  clipping de pesos. El plan original de actualización con clipping no es una
  permutación unitaria como está formulado. La aceptación del tutor de esta
  variante concreta sigue pendiente. El objetivo indicado por el tutor es
  preparar la ejecución en hardware cuántico real y llevar al circuito el ajuste
  de pesos, evitando una actualización clásica. La implementación actual aún no
  cumple ese objetivo de extremo a extremo; no presentarla como hardware-ready,
  totalmente cuántica ni evaluada.
- Los resultados históricos están congelados en `results/initial-hybrid-adam/`.
  No los sobrescribas ni los presentes como resultados del método nuevo.

Etiqueta cada afirmación con uno de estos estados:

| Estado | Significado |
|---|---|
| **Propuesto** | Aparece en un plan, una nota o una propuesta; no hay código. |
| **Implementado** | El código existe, pero no necesariamente se ha ejecutado o validado. |
| **Validado** | Una prueba o comprobación concreta pasó sobre una revisión concreta. |
| **Evaluado** | Se ejecutó un experimento, se persistieron los resultados y se analizaron con sus limitaciones. |

No escribas «se ha implementado» si solo existe en el plan. No escribas «se ha
validado» sin comando, prueba y revisión. No escribas «se ha evaluado» sin un
JSON de resultados y su configuración.

## 4. Mapa del repositorio

- `src/data_encoding.py`: codificación angular `RY(pi*x)` y por fase
  `H + RZ(2*pi*x)`; valida características finitas en `[0, 1]`.
- `src/qcnn_circuit.py`: filtros convolucionales compartidos sobre pares de
  qubits adyacentes.
- `src/pooling.py`: CNOT del qubit descartado al superviviente; el registro de
  Qibo sigue teniendo el mismo tamaño (pooling lógico, no reducción física).
- `src/hybrid_model.py`: envoltorio PyTorch; expectativa Pauli Z y
  parameter-shift; legado híbrido.
- `src/qcnn_engine.py`: motor QCNN de Qibo/NumPy, pérdidas y gradientes
  parameter-shift sin importar PyTorch.
- `src/quantum_update.py`: actualización aritmética QGD reversible, medida con
  executor o exacta en el simulador sin executor; no equivale al clipping
  propuesto y su aceptación está pendiente. `QGDConfig.moving_gradient_codes`
  detecta configuraciones estáticas; los códigos con desplazamiento cero no se
  sintetizan.
- `src/circuit_execution.py`: contrato `CircuitExecutor`, perfil lógico de
  recursos, adaptador de counts del simulador Qibo y transformación de ruido
  local con modos `density_matrix`, `per_shot_trajectories` y
  `legacy_shared_trajectory`; no incluye backend QPU.
- `src/fast_qcnn.py`: simulador NumPy vectorizado de la QCNN (estado puro y
  matriz de densidad con ruido local y error de lectura), validado contra Qibo.
- `src/variational_training.py`: entrenamiento variacional sin PyTorch con
  GD, Adam, SPSA y optimizador secuencial; checkpoint solo por validation.
  `AnsatzEvaluator` entrena cualquier arquitectura de `qcnn_architectures`.
- `src/qcnn_architectures.py`: arquitecturas QCNN como programas de puertas
  (`v1`, `v1-param-pool`, `qibo`), simulador por lotes basado en `fast_qcnn`
  (estado puro o matriz de densidad) y constructor de circuitos Qibo.
- `src/quantum_training.py`: bucle integrado QGD con ejecución exacta o medida,
  gradientes parameter-shift y selección por validación; postprocesamiento y
  control siguen siendo clásicos.
- `src/optimizers.py`: COBYLA, SPSA y Nelder-Mead como optimizadores autónomos;
  no integrados en el bucle QGD.
- `src/execution.py`: `ExecutionConfig` para simulación exacta, shots, ruido
  depolarizante y semilla.
- `src/training.py`: bucle clásico con Adam o SGD; legado híbrido.
- `src/metrics.py`: implementación única (NumPy) de las métricas binarias
  `-1/+1` (accuracy, precision, recall, F1, accuracy balanceada, confusión) y
  MSE; `classification_metrics` conserva la API de tensores del legado.
- `src/classical_baseline.py`: clase mayoritaria y regresión logística
  ajustadas en train (NumPy); `run_logistic_baseline` es el envoltorio del legado.
- `src/datasets.py`: núcleo NumPy único de carga, partición estratificada y
  preprocesado ajustado solo en train (Iris binario, Breast Cancer con PCA),
  usado por los experimentos y por la Workbench; los cargadores de tensores del
  legado importan PyTorch solo al llamarse. `tests/test_datasets.py` comprueba
  que reproduce las 132 huellas de partición de las fases B y C (sección 46).
- `experiments/compare_execution.py`: barrido comparativo de ejecución.
- `experiments/diagnose_convergence.py`: diagnóstico de convergencia exacta.
- `experiments/run_final_qcnn.py`: batería focalizada de cierre.
- `experiments/run_quantum_training.py`: CLI para la nueva ruta QGD; ejecutado
  únicamente en los cinco perfiles exploratorios listados en el log técnico.
- `experiments/compare_qgd_adam.py`: runner pareado Adam–QGD y QGD-only; generó
  los screens S0/G0/U0.
- `experiments/run_variational_benchmark.py`: benchmark multi-semilla de la
  línea variacional (test una sola vez, baselines, procedencia con hash del diff;
  `--architecture` para `v1-param-pool` y `qibo`, `v1` por defecto).
- `experiments/analyze_variational_benchmark.py`: resumen estadístico
  (media, sd, IC bootstrap, diferencias pareadas, curvas) derivado de los JSON.
- `experiments/analyze_partitions.py`: análisis por partición de la fase C
  (Holm, baselines por partición, observaciones O1-O4 y patience reconstruida
  del historial, con reevaluación exacta del test una vez por regla).
- `experiments/analyze_architectures.py`: análisis pre-registrado de la fase D
  (Wilcoxon por partición, Holm por dataset y bloque, referencias clásicas,
  coste, huellas y coherencia con la fase C); se niega a analizar diseños
  incompletos o invocaciones sin terminar.
- `experiments/diagnose_light_cone.py`: qué características, pesos y
  apariciones influyen en la salida (cono de luz); salida en
  `results/diagnostics/light-cone/` (v1) y, con `--architecture`, en
  `results/diagnostics/light-cone-<arquitectura>/`.
- `experiments/plot_variational_report.py`: figuras y tablas LaTeX de
  `docs/reports/` derivadas de los JSON de las fases A-C.
- Plan BSC (fase 1 y preparación piloto, implementado y validado en
  simulación; sin acceso ni ejecución en hardware; `docs/bsc/README.md` y
  `docs/bsc/pilot-execution.md`, secciones 35 y 41 del log):
  `src/hardware_cost.py` (coste en circuitos y modelos de tiempo supuestos),
  `src/transpilation.py` (layout, SWAPs, puertas nativas supuestas
  `{RX,RY,RZ,CZ}` y opción `compact=False` para índices físicos reales; Qibo
  0.1.11 no trae transpilador), `src/hardware_execution.py` (ejecución por
  lotes, mock ruidoso de hardware, mitigación de lectura y `QililabExecutor`
  conectado por defecto a `src/qililab_adapter.py`), `src/qililab_adapter.py`
  (llamada pública `qililab.execute(circuit, runcard, nshots=...)`, no validado
  en hardware real), `experiments/run_qililab_smoke.py` (prueba mínima 1–2
  qubits), `experiments/run_hardware_inference.py`,
  `experiments/estimate_hardware_cost.py`, `experiments/make_variational_jobs.py`,
  `slurm/` (marcadores pendientes), `results/hardware/local-pilot/` y
  `tests/test_hardware_preparation.py` (21 pruebas). Las tres arquitecturas
  recorren la misma ruta: el transpilador descompone `RXX/RYY/RZZ`,
  `run_hardware_inference.py` lee la arquitectura de cada checkpoint y mide su
  qubit de lectura, y `estimate_hardware_cost.py --architecture` genera
  `docs/bsc/cost-estimates-<arquitectura>.md/json` (sección 46).
- `src/runtime_estimation.py`: estimación del tiempo de un entrenamiento sin
  ejecutarlo; simulación local (recuento exacto de circuitos + microcalibración
  en caché del simulador NumPy) y hardware Ona (supuestos de `hardware_cost`).
  Pruebas en `tests/test_runtime_estimation.py` (sección 42 del log).
- `src/workbench/`: interfaz QML Workbench (sección 38 del log; implementada
  y validada). Patrón MVC: `model/` (grafo con puertos tipados, esquemas de
  parámetros, registros de nodos y algoritmos, motor con caché, preprocesado
  ajustado solo en train, plantillas `*.qmlflow`; sin Qt), `controller/`
  (`WorkflowController` por proyecto y `WorkspaceController` para los
  proyectos abiertos; eventos, hilos de ejecución y de estimación, cancelación
  también a mitad de paso; sin Qt) y `view/` (PySide6; varios proyectos en
  pestañas, panel de estimación). Entradas: `python -m src.workbench` y
  `python -m src.workbench.run`. Documentación en `docs/workbench/README.md`;
  pruebas en `tests/test_workbench.py` (30 pruebas, incluidas `ArchitectureTests` que
  comprueban las fronteras MVC; sección 44 del log). Solo la vista importa Qt,
  no escribe el modelo, no lanza hilos ni decide reglas por `type_id`.
- `packaging/`: ejecutable de Windows de la Workbench con PyInstaller
  (`build_exe.ps1`, `qml_workbench.spec`, lanzador con `--selftest` e icono).
  Usa el entorno `.venv-build` (pins sin `torch` + PyInstaller); la salida
  `dist/` y `build/` no se versiona (sección 43 del log).
- `tests/test_qcnn.py`: pruebas unitarias del prototipo.
- `tests/test_quantum_engine.py`, `tests/test_optimizers.py`,
  `tests/test_quantum_update.py`, `tests/test_quantum_training.py`,
  `tests/test_circuit_execution.py` y `tests/test_compare_qgd_adam.py`: pruebas
  de componentes e integración QGD.
- `tests/test_fast_qcnn.py` y `tests/test_variational_training.py`: equivalencia
  con Qibo, optimizadores, runner y análisis de la línea variacional.
  `tests/test_partition_analysis.py`: equivalencia de la patience
  reconstruida con entrenamientos reales y Holm.
  `tests/test_qcnn_architectures.py`: estructura, equivalencia con Qibo, cono
  de luz y paridad de entrenamiento de las tres arquitecturas.
- `tests/test_datasets.py`: núcleo de datos, métricas y baselines; huellas de
  partición B/C; ausencia de PyTorch en el núcleo y la Workbench.
  `tests/test_experiment_clis.py`: pruebas de humo de los scripts de
  experimentación y regeneración idéntica de las tablas del informe.
- `results/README.md`: índice de resultados (cada subcarpeta tiene su README).
- `results/initial-hybrid-adam/`: resultados históricos congelados.
- `results/reproductions/legacy/`: repeticiones de experimentos antiguos.
- `results/quantum-training/`: cinco perfiles exploratorios M5 y README; no son
  una evaluación concluyente del método.
- `docs/TFG-technical-log.md`: registro técnico de decisiones.
- `docs/experimental-protocol.md`: protocolo experimental base.
- `docs/quantum-training-plan.md`: plan del entrenamiento no híbrido.
- `docs/tutor-briefing-2026-11-12.md`: resumen para la tutoría (actualizado el
  20, 24 y 27 de noviembre); su versión PDF está en `docs/reports/`.
- `docs/tutor-briefing-2026-11-28.md`: cambios desde la tutoría del 24-nov y
  decisiones tomadas (línea variacional principal, QGD opcional, fase D).
- `docs/tutor-briefing-2026-12-13.md` (y su PDF en `docs/reports/`): fase D
  evaluada, estado de la memoria y preguntas abiertas para la tutoría.
- **Wiki de producto:** vive en la wiki de GitHub
  (https://github.com/J4DV3R/qml-interface-tfg/wiki; repositorio
  `qml-interface-tfg.wiki.git`), no en este repositorio. `Home`, `_Sidebar` y
  37 páginas en 8 bloques, todas escritas (29-nov-2026; enlaces, anclas e
  imágenes comprobados, sin páginas huérfanas). Criterios: documenta el producto
  final de forma conceptual y práctica con un mínimo de teoría, es genérica
  respecto a los modelos (bloque «Modelos» con una página por modelo y
  `Plantilla-de-modelo`), no es historial (fechas, fases y tutorías van en el
  log), y las fuentes internas de cada página van en un comentario HTML.
- `docs/reports/`: informes LaTeX/PDF (resultados variacionales, resumen para
  la tutoría y guía de fundamentos para preparar la tutoría), con figuras y
  tablas generadas desde los JSON por
  `experiments/plot_variational_report.py`; la memoria incluye directamente
  esas tablas y figuras (`\input`/`\includegraphics` desde `memory/`).
- `docs/bsc/`: plan de ejecución en MareNostrum5-Ona, guía de ejecución piloto
  (`pilot-execution.md`) y datos técnicos para la solicitud RES
  (`cost-estimates.md/json`, generados).
- `memory/`: memoria LaTeX modular; `main.tex`, `preamble.tex`, capítulos,
  anexos y `bibliography.bib` (32 referencias verificadas, 6-dic).

## 5. Orquestación de agentes

El agente principal por defecto es `coordinator`. Los especialistas son
subagentes:

| Agente | Uso | Edición |
|---|---|---|
| `coordinator` | Planifica, delega, serializa ediciones e integra entregas. | Ninguna; solo delega. |
| `qml-developer` | Código Python/Qibo en `src/`, `experiments/`, `tests/` y `packaging/`. | Solo esas rutas. |
| `methodology` | Diseño experimental, particiones, fuga de datos, métricas, semillas, reproducibilidad, estadística y límites. | Solo lectura; excepción: `docs/reviews/methodology/` cuando se le asigne. |
| `thesis-writer` | Documentación Markdown y capítulos LaTeX en español académico. | `docs/`, `memory/` y `README.md`, con excepciones. |
| `reviewer` | Auditoría independiente de código, metodología, evidencia y coherencia. | Ninguna; solo lectura. |
| `literature-researcher` | Búsqueda y verificación de fuentes primarias/académicas. | Ninguna; solo lectura. |

Reglas:

1. El coordinador es el único responsable de integrar el resultado y comunicar
   el estado final.
2. No ejecutes dos agentes que puedan editar el mismo archivo a la vez. El
   coordinador debe serializar las ediciones y asignar un único dueño por
   archivo.
3. No delegues tareas triviales que el coordinador pueda resolver leyendo o
   inspeccionando el estado.
4. Cada delegación debe incluir: objetivo, alcance, archivos de entrada,
   entregable esperado, restricciones y evidencia requerida.
5. El revisor, el investigador bibliográfico y el metodólogo no editan código,
   resultados, documentación general ni memoria. El metodólogo solo puede crear
   artefactos en `docs/reviews/methodology/` cuando el coordinador se lo pida
   expresamente.
6. El escritor no edita código, resultados, JSON de origen, el plan
   `docs/quantum-training-plan.md` ni los artefactos del metodólogo.
7. El desarrollador no edita documentación, memoria, resultados ni
   dependencias. Si un cambio requiere documentación, devuelve notas para que
   el coordinador las pase al escritor.

Modelos configurados (OpenCode v2.2.5, catálogo verificado):

- `coordinator`: `openai/gpt-6-luna` (ChatGPT Luna 6).
- `qml-developer`: `opencode/deepseek-v4.1-flash-free` (DeepSeek Flash V4.1).
- `methodology`, `thesis-writer`, `reviewer`, `literature-researcher`:
  `openai/gpt-6-luna`.
- Fallback: si un modelo no está disponible en una instalación, OpenCode usa el
  modelo seleccionado por la sesión. No inventes IDs ni cambies credenciales.
- **Preferencia explícita del responsable:** si `qml-developer` no puede usar
  `opencode/deepseek-v4.1-flash-free` o alcanza su límite gratuito, continúa la
  tarea con una asignación puntual a `openai/gpt-6-luna#max`. No relances el
  modelo agotado en bucle ni cambies la configuración global o el modelo
  configurado del agente. Si Luna 6 Max tampoco está disponible, informa el
  bloqueo y pregunta cómo proceder.

## 6. Reglas de edición y concurrencia

Antes de editar:

1. Ejecuta `git status --short --branch` y revisa los cambios no confirmados.
2. Lee los archivos objetivo y los documentos de contexto aplicables.
3. Comprueba si otro agente está editando el mismo archivo. Si hay duda,
   detente y pide al coordinador que serialice.
4. No borres, muevas ni sobrescribas cambios existentes para «limpiar» el
   repositorio.
5. No hagas commits, pushes, instalaciones, despliegues ni cambios de
   configuración global.
6. No ejecutes experimentos completos ni la batería completa de pruebas salvo
   que el usuario lo pida explícitamente.

## 7. Reglas experimentales y trazabilidad

- Trata `docs/experimental-protocol.md` como el protocolo de referencia. El
  plan QGD registra M1-M4; el estado M5 y sus cinco perfiles exploratorios se
  describen en el log técnico. La evaluación de convergencia/rendimiento y la
  aceptación metodológica/tutoría siguen pendientes.
- Mantén las particiones train/validation/test y la semilla del dataset. La
  normalización, el PCA y cualquier ajuste se calculan solo con train.
- No uses test para seleccionar pesos, hiperparámetros ni la mejor época.
- Distingue la semilla del dataset, la semilla de inicialización de pesos y la
  semilla de ejecución (shots/ruido). No las mezcles.
- Cada resultado debe conservar: configuración completa, dataset, particiones,
  semillas, codificación, optimizador, presupuesto, comando, revisión del
  código, resultados individuales, agregados, tiempo y limitaciones.
- Conserva los JSON de origen. Genera tablas y figuras a partir de ellos; no
  escribas métricas a mano si puedes derivarlas del JSON.
- No presentes una media o una diferencia como concluyente con pocas semillas.
  Reporta dispersión, intervalos y limitaciones.
- Si un experimento falla o se interrumpe, conserva los logs y los resultados
  parciales; no los borres.

## 8. Reglas de documentación y memoria

- La memoria está en español académico claro. Respeta la estructura de
  `memory/main.tex` y los comandos de `memory/preamble.tex`.
- No elimines `\pending{}`, `\placeholderfigure{}` ni `\placeholdertable{}` sin
  sustituirlos por contenido verificado.
- Cada afirmación experimental debe citar el archivo de resultados y la
  configuración que la respalda. Cada afirmación bibliográfica debe tener una
  entrada localizable en `memory/bibliography.bib` con metadatos verificados.
- No escribas una referencia en `.bib` sin verificar autores, título, año,
  venue, DOI o URL. Si no puedes verificarla, déjala como pendiente.
- No inventes citas, resultados, métricas, decisiones de reuniones ni
  validaciones.
- Mantén la coherencia entre `README.md`, `docs/`, la memoria y el código.
- Compila la memoria solo cuando se solicite y con aprobación:
  `pdflatex main.tex`, `bibtex main`, `pdflatex main.tex`, `pdflatex main.tex`
  desde `memory/`. Si LaTeX no está disponible, indícalo.

## 9. Seguridad, Git y secretos

- No leas ni muestres `.env`, claves, certificados, `service.json` ni secretos.
- No modifiques la configuración global del usuario ni credenciales.
- No ejecutes `git push`, `git commit`, `git reset`, `git clean`, `git checkout`,
  `git switch`, `git restore`, `git rebase`, `git merge`, `git stash` ni
  operaciones equivalentes.
- No instales paquetes, no actualices OpenCode y no reinicies servicios.
- Los comandos de shell que puedan modificar datos, consumir recursos o tardar
  mucho deben pedir aprobación. Las operaciones destructivas están denegadas en
  `opencode.jsonc`.
- No envíes mensajes a terceros ni publiques archivos.

## 10. Comandos y skills disponibles

Comandos:

- `/plan-task <objetivo>`: planifica sin editar.
- `/implement <cambio>`: implementa código acotado con `qml-developer`.
- `/validate <cambio>`: valida con pruebas ligeras y revisión metodológica.
- `/record-results <json>`: verifica y registra resultados sin modificar los
  originales.
- `/write-results <sección>`: redacta documentación o memoria con evidencia.
- `/review-thesis <alcance>`: auditoría independiente de solo lectura.

Skills del proyecto:

- `qml-project-context`: arquitectura, módulos, decisiones y limitaciones.
- `experimental-protocol`: preparación, ejecución y registro reproducible.
- `academic-writing-latex`: redacción Markdown/LaTeX, citas, tablas y figuras.
- `evidence-and-results`: trazabilidad de afirmaciones y evidencias.

Carga una skill cuando la tarea lo requiera; no repitas todo el contexto del
TFG en cada mensaje.

## 11. Dependencias y entorno

- El manifiesto `requirements.txt` contiene una lista amplia similar a un freeze
  (la versión de HEAD incluía Jupyter y paquetes no importados directamente);
  no es una lista mínima curada.
- **Dependencias alineadas para Python 3.10.13:** `requirements.txt` conserva
  los pins de la rama `python3.10-variation` (integrada en `main` con `b5abe03`; eliminada el 28-nov-2026) y añade PySide6 6.12.0, aprobado para
  la Workbench. El archivo actual tiene 57 líneas UTF-8; elimina el stack
  Jupyter y `torchvision`, e incluye `scikit-learn==1.6.1`. Esta alineación se
  aprobó el 25 de noviembre de 2026.
- Imports directos de la aplicación: NumPy, Qibo, SciPy y scikit-learn; Torch
  solo en el legado híbrido (la línea variacional, QGD y la Workbench no lo
  cargan, comprobado por `tests/test_datasets.py`);
  la interfaz añade PySide6 6.12.0 (aprobada por el responsable el 25-nov-2026
  e incluida en `requirements.txt`) y usa Matplotlib y NetworkX.
  Las versiones fijadas son las de la rama objetivo; `torchvision` no se
  importa directamente desde `src/` ni `experiments/` y no se incluye.
- Entorno verificado de este checkout: `qml_env\Scripts\python.exe`, Python
  3.14.3, Qibo 0.1.11, NumPy 2.5.3, SciPy 1.18.1, Torch 2.14.0,
  scikit-learn 1.9.1; `pip check` informó que no hay dependencias rotas.
  Este entorno local no valida los pins objetivo.
- Entorno de pins objetivo: `.venv-py310\Scripts\python.exe`, **CPython
  3.10.11** (no 3.10.13), con todos los pins de `requirements.txt` instalados
  (comprobado con `pip freeze` el 28-nov-2026) y sin `qililab`. La suite
  completa pasó ahí el 28-nov-2026 (sección 42 del log). La versión de parche
  3.10.13 sigue sin validarse.
- El Python global no tiene Qibo. Ejecuta pruebas/comandos con `qml_env\Scripts\python.exe`
  o activa explícitamente el entorno del proyecto.
- No instales, elimines ni fijes dependencias sin aprobación; una futura limpieza
  debería separar dependencias runtime de notebooks/desarrollo y declarar Python
  >=3.10 (por la sintaxis de tipos actual).

## 12. Validación rápida

- Pruebas del proyecto: `qml_env\Scripts\python.exe -m unittest discover -s tests -v`.
- Comprobación de sintaxis: `qml_env\Scripts\python.exe -m compileall src experiments tests`
  o `qml_env\Scripts\python.exe -m py_compile <archivo>`.
- Estado de Git: `git status --short --branch` y `git diff --check`.
- Configuración de OpenCode: `opencode debug config` y
  `opencode debug agents`.
- No ejecutes la batería completa de experimentos para validar la configuración
  de OpenCode. Las pruebas y experimentos se ejecutan solo cuando la tarea lo
  requiera y con aprobación.

## 13. Limitaciones conocidas

- El pooling es lógico: Qibo mantiene el registro completo y no reduce la
  memoria del vector de estado.
- La salida de la QCNN actual ignora la característica x3 y los pesos w1-w3 de
  la capa 2 por la cancelación de CNOT entre convolución y pooling (sección 37
  del log). No presentar el modelo como si usara las 4 características. Las
  arquitecturas `v1-param-pool` y `qibo` no tienen esa limitación y se
  evaluaron en simulación en la fase D (sección 48 del log).
- El parameter-shift vuelve a ejecutar el circuito por cada aparición de puerta
  parametrizada; es el principal cuello de botella.
- La clasificación implementada es binaria; no hay multiclase ni minibatches.
- El ruido del modo legacy se aplica tras `RY`, `RZ` y `CNOT`. El modo de
  sensibilidad M5 aplica canales depolarizantes locales tras puertas lógicas a
  qubits tocados; ninguno incluye ruido de medición, amplitude damping ni phase
  damping, y el perfil `p=0.001` no es una calibración de hardware. Con el modo
  `legacy_shared_trajectory` (usado en M5/screens y en los históricos) Qibo
  0.1.11 muestrea el canal una vez por ejecución del circuito, no por shot; los
  shots comparten la misma trayectoria de Pauli y no promedian realizaciones de
  ruido. Una `mode_probability=1.0` no demuestra ausencia de ruido. El modo por
  defecto desde el 12-nov-2026 (`density_matrix`) es exacto; Qibo 0.1.11 tiene
  además dos defectos documentados en la sección 30 del log
  (`DepolarizingChannel` en matriz de densidad despolariza todo el registro, y la
  ejecución repetida con medidas reutiliza la muestra del primer shot), que el
  código evita. La línea variacional modela además un error de lectura
  simétrico opcional; no hay amplitude ni phase damping.
- La simulación es local en CPU y no representa hardware cuántico real.
- Preparación BSC (secciones 35 y 41 del log): las topologías y las puertas
  nativas `{RX,RY,RZ,CZ}` del transpilador son supuestas, el ruido del mock y
  el modelo de tiempo con lotes son supuestos, `QililabExecutor` delega por
  defecto en `src/qililab_adapter.py` (lanza `RuntimeError` si `qililab` no
  está instalado y solo está validado con mocks en memoria, nunca contra
  Qililab/Ona real) y los scripts `slurm/` tienen parámetros pendientes de
  confirmar con el BSC. No presentar esta preparación como ejecución en
  hardware.
- Los resultados históricos usan pocas semillas y un único test; no permiten
  afirmaciones fuertes de significación.
- La ruta QGD M1-M5 está implementada y validada unitariamente. Solo hay cinco
  perfiles exploratorios de dos pasos y screens parciales; no hay evaluación de
  convergencia o rendimiento ni ejecución en hardware. Con `b=5/lr=0.1`,
  `weight=[-π,π]` y `grad=[-1,1]`, el delta entero es cero para los 32 códigos
  de gradiente y los pesos solo se cuantizan; los runners avisan ahora de las
  configuraciones estáticas y las registran en el JSON. U0 tiene tres fallos y una sola
  ejecución válida. La actualización modular difiere del clipping propuesto y la
  aceptación del tutor sigue pendiente, con menor prioridad desde que QGD dejó
  de ser la línea principal (28-nov).
- La API pública `load_binary_iris()` fue eliminada de `src/datasets.py` en el
  árbol actual; no se encontraron usos internos. La ruptura se documenta como
  intencionada y no se restaura en esta revisión; debe usarse
  `load_binary_iris_splits()`.
- La memoria contiene 6 marcadores pendientes a 13-dic: planificación inicial
  (capítulos 3 y 8), resultados en hardware real, evaluación de usabilidad,
  entorno de MareNostrum5 (anexo A) y revisión final del glosario. La
  bibliografía tiene 32 referencias verificadas.
