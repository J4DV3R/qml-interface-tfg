# Resumen para la tutoría: cambios desde el 24 de noviembre

**Fecha:** 28 de noviembre de 2026. **Periodo:** desde la tutoría del 24 de noviembre, en la que el responsable lanzó la ejecución del piloto en hardware real, hasta hoy. **Base:** `main` en `c56c192` más los cambios de la sección 46 del log técnico. **Briefing anterior:** `docs/tutor-briefing-2026-11-12.md` (actualizado por última vez el 27-nov).

Estados: **Propuesto** (solo en plan), **Implementado** (código sin evaluar), **Validado** (prueba concreta superada) y **Evaluado** (experimento con resultados persistidos y analizados).

## 1. Decisiones tomadas

Las comunica el responsable el 28 de noviembre de 2026 y cierran las decisiones 1, 3, 5 y 6 del briefing anterior.

| # | Decisión | Consecuencia en el proyecto |
|---|---|---|
| 1 | **La línea de entrenamiento principal no es QGD.** QGD se mantiene como **opción de la plataforma**. | La línea variacional (circuito + optimizador clásico) es la principal de la memoria. La ruta QGD (M1–M5) se conserva como alternativa implementada y validada unitariamente, sin más evaluación prevista. |
| 3 | **«No híbrido» queda resuelto.** La exigencia se refería a llevar la actualización de pesos al circuito (QGD). | Con la decisión 1 deja de condicionar el diseño. El legado híbrido con PyTorch se conserva como histórico. |
| 5 | **Alcance en el BSC:** se irá concretando a medida que se manden ejecuciones. | Se mantiene la preparación (transpilación, Qililab, mitigación de lectura). Los resultados reales se registrarán en `results/hardware/` en cuanto existan. |
| 6 | **Se compararán las tres arquitecturas** (`v1`, `v1-param-pool` y `qibo`). | El código ya está preparado (sección 3). Falta el pre-registro de la fase D (sección 5). |
| — | **El siguiente algoritmo QML está por decidir.** | La plataforma ya admite registrar algoritmos nuevos (`register_algorithm`), pero de momento no se implementa ninguno. |

**Siguen abiertas:**
- La aceptación de la actualización modular de QGD frente al clipping (decisión 2). Pierde prioridad, porque QGD deja de ser la línea principal.
- Qué resultados serán los oficiales de la memoria (decisión 4). Se propone cerrarla después de la fase D.

## 2. Qué ha cambiado desde el 24 de noviembre

| Fecha | Cambio | Estado | Evidencia |
|---|---|---|---|
| 24-nov | Lanzamiento del piloto en hardware real (por el responsable). | Sin resultados en el repositorio. | Sección 6 |
| 25-nov | **QML Workbench:** aplicación de escritorio PySide6 con patrón MVC y flujos de nodos editables; paridad exacta con la fase C. | Implementado y validado | Log §38; `docs/workbench/README.md` |
| 25-nov | `requirements.txt` alineado con los pins de CPython 3.10 (rama `python3.10-variation`) más PySide6. | Implementado | Log §39 |
| 26-nov | **Arquitecturas alternativas** `v1-param-pool` (12 pesos) y `qibo` (42), que corrigen el cono de luz de `v1`. | Implementado y validado; no evaluado | Log §40; `results/diagnostics/` |
| 26–27-nov | Integración de la rama de ejecución real: adaptador `qililab.execute`, prueba mínima de 1–2 qubits, guía del piloto y corrección de tres defectos (conteos a cero, qubits físicos, índices reales con `compact=False`). | Validado con mocks; no en QPU | Log §41; `docs/bsc/pilot-execution.md` |
| 28-nov | **Estimación de tiempos** (simulación local calibrada y hardware supuesto) y **cancelación a mitad de paso**. | Validado | Log §42 |
| 28-nov | Primera validación completa en **Python 3.10** (`.venv-py310` con CPython 3.10.11; 3.10.13 sin probar). | Validado | Log §42 |
| 28-nov | **Ejecutable de Windows** de la Workbench (PyInstaller, sin Torch) con `--selftest`. | Validado en esta máquina | Log §43 |
| 28-nov | **Auditoría MVC** de la Workbench: la vista ya no escribe el modelo, no lanza hilos ni decide reglas; nuevo `WorkspaceController`; pruebas de arquitectura. | Validado | Log §44 |
| 28-nov | Limpieza de la estructura, un solo estilo de importación y memoria recompilada (43 páginas, sin errores). | Validado | Log §45 |
| 28-nov | **Una sola implementación** de datos, métricas y baselines (núcleo NumPy). La línea variacional y la Workbench ya no dependen de Torch. | Validado | Log §46 |
| 28-nov | **Ruta de hardware y benchmark para las tres arquitecturas:** `--architecture`, transpilación de `RXX/RYY/RZZ`, inferencia y coste por arquitectura. | Validado en simulación | Log §46 |

**Pruebas:** 212 OK en Python 3.14.3 y en Python 3.10.11 (Qt `offscreen`). Incluyen dos comprobaciones de reproducibilidad nuevas:
- las 132 huellas de partición guardadas en los manifiestos de las fases B y C se reproducen;
- las tablas del informe de resultados se regeneran idénticas desde los JSON.

## 3. Preparado para comparar arquitecturas

- **Benchmark:** `experiments/run_variational_benchmark.py --architecture {v1,v1-param-pool,qibo}`. Por defecto usa `v1`, de modo que reproduce las fases A–C sin cambios. Los runs registran la arquitectura en `condition.architecture`. `experiments/make_variational_jobs.py --architecture` genera los job arrays de MN5.
- **Hardware:** `experiments/run_hardware_inference.py` lee la arquitectura de cada checkpoint y mide el qubit de lectura que le corresponde (el 3 en `qibo`). El transpilador descompone `RXX`, `RYY` y `RZZ` en las puertas nativas supuestas `{RX, RY, RZ, CZ}`. Se ha comprobado que la distribución del qubit medido se conserva tras el routing, para las tres arquitecturas y en topologías lineal, anillo y estrella.
- **Coste estimado** (`docs/bsc/cost-estimates*.md`; topologías y tiempos **supuestos**; codificación angular):

| Arquitectura | Pesos | Puertas 2q lógicas | Línea de 5 qubits: SWAPs / prof. nativa / CZ | Inferencia Iris (H1) | Entrenamiento secuencial Iris, 10 pasos (H2) |
|---|---|---|---|---|---|
| `v1` | 8 (5 efectivos) | 11 | 2 / 35 / 17 | 248 circuitos | 28.165 circuitos (~1,9 h con lotes) |
| `v1-param-pool` | 12 | 11 | 2 / 36 / 17 | 248 | 43.565 (~2,9 h) |
| `qibo` | 42 (40 efectivos) | 18 | 6 / 173 / 51 | 248 | 172.365 (~11,5 h) |

**Lectura:** en inferencia las tres cuestan lo mismo en número de circuitos, pero `qibo` triplica las CZ y quintuplica la profundidad nativa, así que será más sensible al ruido real. Para entrenar en hardware, `qibo` multiplica el coste por 6 respecto a `v1`.

## 4. Eliminación de la duplicación

La Workbench tenía su propia copia de la carga de datos, la partición, el PCA, las métricas y las baselines, porque el núcleo importaba Torch. Además había cinco implementaciones de las métricas binarias.
- **Ahora:** `src/datasets.py`, `src/metrics.py` y `src/classical_baseline.py` son la única implementación, en NumPy. Torch solo se importa en los envoltorios de tensores del legado híbrido.
- **Sin cambios en los resultados:** 866 comparaciones antiguo frente a nuevo dan resultados idénticos bit a bit, y se reproducen las 132 huellas de partición de las fases B y C.

## 5. Propuesta: fase D, comparación de arquitecturas (Propuesto)

Se propone repetir el protocolo **pre-registrado** de la fase C para las tres arquitecturas, con los mismos datasets, las particiones 1–10, el test evaluado una sola vez y la corrección de Holm. Antes de ejecutar hay que fijar por escrito:

1. **Optimizadores.** `qibo` tarda unas 15 veces más por paso que `v1`. Se propone Adam y el secuencial; SPSA y GD, solo si el presupuesto lo permite.
2. **Hiperparámetros.** Se ajustaron en la fase A para `v1`. Hay que elegir entre transferirlos sin reajuste (como se hizo con Iris en la fase B) o hacer una fase de ajuste solo en validation para cada arquitectura.
3. **Contraste principal.** Arquitectura frente a `v1` con el mismo optimizador y la misma codificación, pareado por partición y semilla, y comparado también con la regresión logística.
4. **Dónde se ejecuta:** en local o en MN5-GPP con `make_variational_jobs.py --architecture`. Los resultados irían a una carpeta nueva, sin tocar A–C.

## 6. BSC

- **Piloto del 24-nov:** necesito los archivos de salida para registrarlos en `results/hardware/ona-<fecha>/`: los counts, la runcard sin credenciales, el comando, la revisión del código y la calibración de lectura. Sin ellos no se puede afirmar nada sobre su resultado.
- **Ya preparado:** inferencia de checkpoints de las tres arquitecturas, mitigación de lectura y estimaciones de coste por arquitectura.
- **Supuestos que hay que confirmar con el BSC:** las puertas nativas, la topología y los tiempos de los modelos de coste.

## 7. Qué necesito de la tutoría

1. El diseño de la fase D (sección 5): optimizadores, hiperparámetros y presupuesto.
2. Los datos del piloto del 24-nov y cómo seguir con el BSC.
3. Si QGD debe aparecer en la memoria como alternativa evaluada o solo como opción implementada.
4. Cuándo decidir el segundo algoritmo QML.

## 8. Fuentes

`docs/TFG-technical-log.md` (secciones 38–46), `docs/workbench/README.md`, `docs/bsc/cost-estimates*.md`, `results/README.md`, `results/diagnostics/`, `tests/test_datasets.py`, `tests/test_experiment_clis.py` y `tests/test_hardware_preparation.py`.
