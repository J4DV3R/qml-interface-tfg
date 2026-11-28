# qml-interface-tfg

El registro técnico de decisiones, explicaciones, validaciones y tareas
pendientes está en [docs/TFG-technical-log.md](docs/TFG-technical-log.md).
El protocolo experimental base está en
[docs/experimental-protocol.md](docs/experimental-protocol.md).

Trabajo de Fin de Grado para desarrollar una plataforma modular de experimentos
reproducibles de Quantum Machine Learning sobre Qibo. El primer algoritmo en
desarrollo es una QCNN; la arquitectura deberá permitir incorporar y comparar
otros algoritmos QML en incrementos posteriores.

## Entorno objetivo

La configuración prioritaria de dependencias sigue la rama
`python3.10-variation` (integrada en `main` con `b5abe03` y eliminada el 28-nov-2026), cuyo entorno objetivo es CPython 3.10.13. Se conservan
sus versiones fijadas y se añade PySide6 6.12.0 para la interfaz Workbench.
En Windows, se puede crear un entorno separado e instalar esos requisitos así.
El `.venv-py310` de este checkout usa CPython 3.10.11, tiene todos los pins
instalados y pasó la suite completa el 28-nov-2026 (sección 42 del log). La
versión de parche 3.10.13 sigue sin validarse.

```powershell
py -3.10 -m venv .venv-py310
.venv-py310\Scripts\python.exe -m pip install -r requirements.txt
```

## Interfaz: QML Workbench

Aplicación de escritorio (PySide6) de flujos de nodos al estilo de Orange, con
patrón MVC. Se abre con la plantilla «Clasificación QML» (Dataset → QML →
Procesado de resultados → Resultados), que es un flujo editable: se pueden
añadir, quitar y reconectar nodos con tipos comprobados. Implementado y
validado (secciones 38 y 42 del log). Admite varios proyectos abiertos en
pestañas, estima el tiempo de simulación local y de hardware (supuesto) antes
de ejecutar y cancela también a mitad de paso. Arquitectura y guía para añadir
algoritmos y nodos: [docs/workbench/README.md](docs/workbench/README.md).

```powershell
.venv-py310\Scripts\python.exe -m src.workbench
.venv-py310\Scripts\python.exe -m src.workbench.run --template clasificacion-qml
```

La segunda orden ejecuta el flujo sin interfaz. Para abrirla con doble clic se puede generar
`dist\QML Workbench\QML Workbench.exe` con `packaging\build_exe.ps1`, que usa su propio entorno
`.venv-build` (consulta [docs/workbench/README.md](docs/workbench/README.md#ejecutable-de-windows)).

## Descenso de gradiente cuántico discreto: M1-M5 integrado

**Decisión del 28 de noviembre de 2026:** QGD no es la línea de entrenamiento
principal; se conserva como opción de la plataforma. La línea principal es la
variacional (circuito + optimizador clásico; ver más abajo y
`docs/tutor-briefing-2026-11-28.md`).

El diseño previsto del descenso de gradiente cuántico discreto (QGD) está
descrito en [docs/quantum-training-plan.md](docs/quantum-training-plan.md). El
estado del código es **implementado y validado unitariamente**. Se ejecutaron
perfiles exploratorios breves para comprobar el flujo y estimar costes; no
constituyen una evaluación de convergencia o rendimiento del método.

- **Implementado (M1-M5):** el motor Qibo/NumPy está en
  [`src/qcnn_engine.py`](src/qcnn_engine.py), los optimizadores en
  [`src/optimizers.py`](src/optimizers.py), la actualización QGD discreta en
  [`src/quantum_update.py`](src/quantum_update.py) y la orquestación del
  entrenamiento en [`src/quantum_training.py`](src/quantum_training.py). La
  interfaz `CircuitExecutor`/`ResourceProfile` está en
  [`src/circuit_execution.py`](src/circuit_execution.py): el adaptador actual
  ejecuta en Qibo Simulator y devuelve counts medidos. La actualización QGD
  usa circuitos aritméticos reversibles con controlled-X y decodificación modal
  de counts, tanto para un peso (`quantum_update_weight`) como para un vector
  (`quantum_update_step`). El runner está en
  [`experiments/run_quantum_training.py`](experiments/run_quantum_training.py).
  COBYLA y SPSA están disponibles como optimizadores autónomos; no se afirma que
  estén integrados en el bucle QGD. El wrapper legado
  [`src/hybrid_model.py`](src/hybrid_model.py) sigue disponible y
  [`src/training.py`](src/training.py) conserva el entrenamiento clásico con
  PyTorch y Adam o SGD.
- **Validado:** las pruebas cubren el motor, los optimizadores, la actualización
  y el entrenamiento en
  [`tests/test_quantum_engine.py`](tests/test_quantum_engine.py),
  [`tests/test_optimizers.py`](tests/test_optimizers.py),
  [`tests/test_circuit_execution.py`](tests/test_circuit_execution.py),
  [`tests/test_quantum_update.py`](tests/test_quantum_update.py) y
  [`tests/test_quantum_training.py`](tests/test_quantum_training.py). La suite
  completa pasó con 92 pruebas el 10 de noviembre de 2026 en el árbol de trabajo
  sucio basado en `164eaee2b05ed53f9950afe8a272ca91f5e292df` mediante
  `qml_env\Scripts\python.exe -m unittest discover -s tests -v`; los conteos 73
  y 88 son validaciones históricas anteriores (sección 29 del log). También
  pasaron `qml_env\Scripts\python.exe -m compileall src experiments tests` y
  `git diff --check`. El 12 de noviembre de 2026 la suite de 92 pruebas pasó
  en `bc877bd` limpio. Tras las correcciones de la auditoría, la suite pasa con
  124 pruebas en un árbol de trabajo basado en `bc877bd` (sección 30 del log).
  El 20 de noviembre de 2026, con la línea variacional, la fase C y la
  preparación BSC, la suite completa pasó con 138 pruebas (sección 36 del log);
  el 26 de noviembre, con QML Workbench y las arquitecturas QCNN alternativas,
  pasó con 176 pruebas (sección 40); y el 27 de noviembre, tras corregir el
  adaptador Qililab y la transpilación sobre índices físicos reales, pasó con
  180 pruebas (sección 41). El 28 de noviembre, con la estimación de tiempos,
  la cancelación dentro de la simulación y el rediseño de la Workbench, la
  suite completa pasó con 190 pruebas (sección 42); tras la corrección MVC de
  la Workbench (sección 44), la limpieza (sección 45) y el núcleo NumPy único con
  la ruta de hardware por arquitectura (sección 46) pasa con **212 pruebas OK** (Qt `offscreen`) en
  Python 3.14.3 y en Python 3.10.11 (3.10.13 sin validar).
- **Flujo y frontera clásica-cuántica:** sin executor, el primer gradiente se
  obtiene mediante parameter-shift exacto y sin ruido; los gradientes siguientes
  usan shots si se configuraron. En M5, cada actualización se ejecuta como
  aritmética reversible mediante circuitos. Con el executor medido, sus
  resultados se leen por counts; el host decodifica el código modal, evalúa
  confianza/empates y preserva el registro del gradiente. `--measured-execution`
  fuerza shots finitos también con ruido cero; un ruido solicitado mayor que
  cero activa asimismo el executor medido. Sin executor, el update se simula con
  estado-vector exacto y se lee con un shot determinista; no es una ejecución
  finite-shots. Después de cada actualización, pérdidas y métricas de
  entrenamiento/validación se calculan en una pasada por muestra, exacta o
  muestreada según la configuración. Los gradientes posteriores usan circuitos
  desplazados exactos o con shots según el presupuesto; sus medidas se leen y
  las derivadas se combinan clásicamente. El cálculo de pérdidas,
  la acumulación de gradientes y el control del bucle, la selección de checkpoint
  por validación y la parada también son operaciones clásicas.
- **Límites:** `src/quantum_training.py` no importa PyTorch. El runner importa
  `src.datasets` al cargarse; este loader importa PyTorch y devuelve tensores
  heredados, que se convierten a NumPy en la frontera de entrada.
  La API de entrenamiento no acepta un conjunto test: el runner selecciona el
  checkpoint con validación y evalúa test una sola vez al final. Los contadores
  de circuitos son estimaciones estructurales, no instrumentación de ejecución.
  `ResourceProfile` declara límites de qubits, shots, base de puertas y
  conectividad, pero la base y conectividad aún no se validan ni transpilán de
  forma genérica. No existe adaptador de proveedor, selección de backend,
  transpilation/routing específico ni ejecución en hardware. Las estimaciones
  de instrucciones y profundidad son lógicas y no transpilladas. El ruido local
  es un canal depolarizante de una qubit por qubit tocado tras cada puerta
  lógica: sirve solo para análisis de sensibilidad, no es un modelo calibrado
  de hardware. En el modo `legacy_shared_trajectory` (usado por los perfiles M5
  y screens previos al 12 de noviembre), Qibo 0.1.11 muestrea el canal una vez
  por ejecución del circuito y no por shot, por lo que los shots comparten la
  misma trayectoria de Pauli; desde el 12 de noviembre el modo por defecto es
  matriz de densidad exacta (`density_matrix`, sección 30). La preparación de entradas, schedule, codificación/saturación de
  gradiente, decodificación y control siguen incluyendo procesamiento clásico.
  El objetivo indicado por el tutor es preparar la ejecución en hardware real y
  realizar el ajuste de pesos mediante circuitos, evitando la actualización
  clásica. Esta implementación todavía no satisface ese objetivo de extremo a
  extremo ni ha sido ejecutada en hardware.
- **Perfiles exploratorios, no evaluación de rendimiento:** hay cuatro JSON de
  perfiles de Iris (dos codificaciones, ruido `0` y `0.001`) y uno de Breast
  Cancer (angular, ruido `0`), todos de dos pasos, 100 shots y una sola semilla.
  Los cinco usan QGD `b=5/lr=0.1`, configuración en la que el delta entero es
  cero y los pesos solo se cuantizan; además, el ruido de Qibo se muestrea una
  vez por ejecución del circuito, no por shot. Se conservan en
  [`results/quantum-training/`](results/quantum-training/); el registro y sus
  limitaciones están en la sección 25 de
  [`docs/TFG-technical-log.md`](docs/TFG-technical-log.md). No permiten
  establecer convergencia, comparar rendimiento de forma concluyente ni afirmar
  preparación para QPU.
- **Screens S0/G0/U0, parciales:** hay 12 JSON válidos y 15 logs. S0 quedó
  incompleto (falta la segunda referencia exacta), G0 completó el bloque pareado
  definido y U0 tiene tres fallos de decodificación y una sola ejecución válida.
  Ninguno evalúa test. Tampoco son una evaluación de rendimiento; el inventario
  está en la sección 28 y el diagnóstico en la sección 29 del log.

Ejemplo no ejecutado de ejecución medida para Iris, un paso QGD, 100 shots,
codificación angular y semillas explícitas:

```powershell
qml_env\Scripts\python.exe -m experiments.run_quantum_training `
  --dataset iris --max-steps 1 --shots 100 --measured-execution `
  --noise 0.0 --learning-rate 0.1 --qgd-bits 5 --encoding angle `
  --dataset-seed 42 --initialization-seed 19 --execution-seed 101 `
  --output results/quantum-training/iris-angle-1step-shots100.json
```

Este comando es un ejemplo documentado, **no se ha ejecutado** y el JSON de
salida no se ha generado. El runner exige una ruta de salida nueva y rechaza
sobrescribir archivos existentes; también protege los resultados históricos de
`results/initial-hybrid-adam/`.

> **Advertencia sobre la configuración del ejemplo:** con `--qgd-bits 5
> --learning-rate 0.1`, el delta entero de QGD es cero para los 32 códigos de
> gradiente; la actualización solo cuantiza los pesos. El ejemplo conserva la
> configuración propuesta, pero no debe interpretarse como una trayectoria de
> aprendizaje. La revisión de `b/lr` sigue pendiente del tutor y se documenta en
> la sección 29 del log.

> **Desviación del plan y aprobación pendiente.** La actualización de
> [`src/quantum_update.py`](src/quantum_update.py) usa una permutación modular
> reversible y conserva el registro del gradiente, en lugar del mapeo con
> clipping y reinicio del registro propuesto en el plan. La propuesta original
> no es inyectiva y, por ello, no puede realizarse como una operación unitaria
> sobre esos registros. Además, la codificación satura los gradientes al rango
> finito configurado, lo que altera su magnitud cuando quedan fuera de ese rango.
> La aprobación del tutor sigue pendiente; esta variante no implica cumplimiento
> total del plan ni aceptación del término «no híbrido».

## Línea variacional: benchmark de optimizadores (evaluada en simulación, exploratoria)

Modelo de ejecución estándar en hardware actual: el circuito QCNN produce
valores esperados (exactos o por shots) y un optimizador clásico actualiza los
pesos. Implementado y validado unitariamente el 12 de noviembre de 2026
(sección 30 del log). Fase A (ajuste sin test) y fase B (confirmación con 8
semillas y test una vez, Breast Cancer) ejecutadas el mismo día: ver
[`results/variational/B-confirm-bc/README.md`](results/variational/B-confirm-bc/README.md)
y las secciones 31-32 del log. Resultado principal: accuracy de test entre
0,846 y 0,919 (clase mayoritaria 0,628, regresión logística 0,907), sin
diferencias afirmables entre GD, Adam y el optimizador secuencial; el
secuencial llega al checkpoint con muchos menos circuitos. Réplica en Iris
([`results/variational/B-confirm-iris/README.md`](results/variational/B-confirm-iris/README.md),
sección 33): 0,858-1,000 de accuracy de test frente a 1,000 de la regresión
logística; el orden de los optimizadores cambia entre datasets. Ambas fases B
usan una sola partición (semilla 42).

**Fase C** (pre-registrada; [`results/variational/C-partitions/README.md`](results/variational/C-partitions/README.md),
sección 34 del log): 10 particiones nuevas por dataset, simulación exacta,
1280 entrenamientos, análisis por partición con corrección de Holm. Ninguna
diferencia de accuracy frente a Adam es significativa tras Holm, y GD > Adam
en Iris no se replica. El optimizador secuencial llega al checkpoint con
3,2-9,4 veces menos circuitos que Adam en todas las particiones. La QCNN
supera a la clase mayoritaria, pero queda por debajo de la regresión
logística en ambos datasets (Breast Cancer 0,853-0,911 frente a 0,937; Iris
0,817-0,928 frente a 1,000). La partición 42 era favorable a la QCNN. Solo
simulación, sin QPU.

- [`src/fast_qcnn.py`](src/fast_qcnn.py): simulador NumPy vectorizado del mismo
  circuito, igual a Qibo con error < 1e-10, con ruido depolarizante local
  exacto (matriz de densidad), error de lectura y shots independientes.
- [`src/variational_training.py`](src/variational_training.py): GD, Adam, SPSA
  y optimizador secuencial tipo Rotosolve/NFT; checkpoint solo por validation
  (incluido el paso 0).
- [`experiments/run_variational_benchmark.py`](experiments/run_variational_benchmark.py):
  varias semillas, `--screening` sin test para el ajuste, test una vez en la
  confirmación, baselines de clase mayoritaria y logística, y procedencia con
  hash del diff.
- [`experiments/analyze_variational_benchmark.py`](experiments/analyze_variational_benchmark.py):
  media, sd, IC95 % bootstrap, diferencias pareadas y curvas, derivados de los JSON.
- [`experiments/analyze_partitions.py`](experiments/analyze_partitions.py):
  análisis por partición (fase C) con Holm, baselines por partición y
  patience reconstruida del historial.

El protocolo propuesto está al final de
[`docs/experimental-protocol.md`](docs/experimental-protocol.md).

**Ruido corregido:** el ruido local por defecto se simula ahora exactamente
(matriz de densidad, shots independientes). El modo
`legacy_shared_trajectory` reproduce el comportamiento con el que se generaron
los JSON M5/screens.

Informes PDF con figuras y tablas derivadas de los JSON, en
[`docs/reports/`](docs/reports/): `variational-results.pdf` y
`tutor-briefing-2026-11-12.pdf`. Se regeneran con
`experiments/plot_variational_report.py`.

## Hallazgo: la QCNN actual solo usa 3 características y 5 pesos

`experiments/diagnose_light_cone.py` (validado numéricamente; sección 37 del
log; [`results/diagnostics/light-cone/README.md`](results/diagnostics/light-cone/README.md))
muestra que la salida no depende de la característica x3 ni de los pesos
w1-w3 de la capa 2. La convolución termina en `CNOT(derecha→izquierda)` y el
pooling repite esa misma CNOT, de modo que se anulan. Afecta a todas las rutas
(híbrida, QGD y variacional). Corregirlo cambia el modelo; la decisión está
pendiente de la tutoría.

**Arquitecturas alternativas (implementadas y validadas, no evaluadas):**
`src/qcnn_architectures.py` añade, junto a la `v1` original e intacta,
`v1-param-pool` (pooling parametrizado con una sola CNOT; usa las 4
características y sus 12 pesos) y `qibo` (ansatz de `qibo.models.QuantumCNN`,
42 pesos). Se seleccionan en el nodo QML del Workbench o con
`AnsatzEvaluator` en `src/variational_training.py`; el diagnóstico acepta
`--architecture` (sección 40 del log).

## Preparación para hardware: plan BSC (fase 1, sin acceso)

Plan para ejecutar la línea variacional en MareNostrum5-Ona (BSC: chips de 20
y 35 qubits, Qibo + Qililab). Estado: **implementado y validado en
simulación; ninguna ejecución en hardware**. Detalle en
[`docs/bsc/README.md`](docs/bsc/README.md) y en la sección 35 del log.

- [`src/transpilation.py`](src/transpilation.py): layout, SWAPs, descomposición
  a puertas nativas supuestas `{RX, RY, RZ, CZ}` y opción `compact=False` para
  emitir circuitos sobre los índices físicos reales del chip.
- [`src/hardware_execution.py`](src/hardware_execution.py) y
  [`src/qililab_adapter.py`](src/qililab_adapter.py): ejecución por lotes, mock
  ruidoso de hardware, calibración y mitigación de lectura, y `QililabExecutor`
  conectado por defecto al adaptador público `qililab.execute(circuit, runcard, nshots=...)`
  (solo validado con mocks en memoria; **sin validar todavía en QPU real**).
- [`src/hardware_cost.py`](src/hardware_cost.py) y
  [`experiments/estimate_hardware_cost.py`](experiments/estimate_hardware_cost.py):
  datos técnicos para la solicitud RES, en
  [`docs/bsc/cost-estimates.md`](docs/bsc/cost-estimates.md).
- [`experiments/run_qililab_smoke.py`](experiments/run_qililab_smoke.py) y
  [`docs/bsc/pilot-execution.md`](docs/bsc/pilot-execution.md): prueba mínima de
  1–2 qubits y guía operativa del piloto en MareNostrum5-Ona.
- [`experiments/run_hardware_inference.py`](experiments/run_hardware_inference.py):
  inferencia de checkpoints entrenados, en seco con el mock o dirigida a Qililab.
- [`slurm/`](slurm/): job arrays para MN5-GPP y plantilla para Ona, con
  parámetros pendientes de confirmar con el BSC.

- [`src/runtime_estimation.py`](src/runtime_estimation.py): estimación del
  tiempo de un entrenamiento (simulación local con microcalibración y hardware
  Ona con los supuestos de `hardware_cost`); la usa la Workbench.
- [`experiments/make_variational_jobs.py`](experiments/make_variational_jobs.py):
  genera los trabajos del job array de Slurm.

`hardware_cost` cuenta ya los circuitos de cualquier arquitectura mediante
`weight_degrees`, pero `v1-param-pool` y `qibo` aún no están integradas en el
transpilador, en `run_hardware_inference.py` ni en
`experiments/estimate_hardware_cost.py`, que siguen asumiendo `v1`.

## Prototipo QCNN actual

El paquete `src` contiene:

- `data_encoding.py`: codificación angular (`RY(pi*x)`) y por fase (`H` seguido
  de `RZ(2*pi*x)`), ambas para características finitas normalizadas a `[0, 1]`.
- `qcnn_circuit.py`: filtros cuánticos locales compartidos sobre pares de
  qubits adyacentes.
- `pooling.py`: CNOT desde el qubit que se va a descartar hacia el superviviente.
  Qibo mantiene fijo el tamaño del registro; el pooling reduce los qubits
  activos en las capas y medidas siguientes, pero no reduce la memoria del
  vector de estado ni realiza una reducción física del circuito.
- `hybrid_model.py`: módulo PyTorch que devuelve expectativas Z sobre los
  qubits supervivientes. Calcula gradientes de entrada y pesos mediante la
  regla de desplazamiento de parámetros; los parámetros compartidos acumulan
  el gradiente de cada aparición de puerta.
- `execution.py`: configuración inmutable para simulación exacta (`shots=None`)
  o muestreada (`shots` positivo), con semilla opcional y ruido depolarizante.
- `training.py`: configuración del bucle clásico (`epochs`, optimizador y
  `learning_rate`) y función de entrenamiento que devuelve la pérdida por época.
- `metrics.py`: métricas binarias independientes del modelo.
- `classical_baseline.py`: regresión logística de referencia, aislada de la
  implementación del motor cuántico.
- `datasets.py`: proporciona un particionador genérico para datasets
  tabulares y un adaptador para Iris; divide de forma estratificada,
  reproducible y normaliza usando solo entrenamiento. También incluye Breast
  Cancer Wisconsin con estandarización y PCA ajustados únicamente en train.

El modo predeterminado simula circuitos de estado puro en CPU y calcula las
expectativas exactamente. También se puede configurar un número de `shots` para
estimarlas mediante muestreo, y una probabilidad de ruido depolarizante que se
aplica después de las puertas `RY`, `RZ` y `CNOT`. El ruido requiere `shots`
positivos. Ninguno de estos modos representa todavía una ejecución en hardware
cuántico real. Para entrenar una clasificación binaria se pueden mapear etiquetas
a `-1` y `+1` y usar, por ejemplo, una pérdida MSE sobre la expectativa Z de
salida. El backward vuelve a ejecutar el circuito por cada aparición de puerta
parametrizada; con shots y ruido esto también hace ruidosa la estimación del
gradiente, por lo que el prototipo está pensado para circuitos pequeños.

```python
import torch

from src.hybrid_model import QCNNModel

model = QCNNModel(n_qubits=4)
features = torch.tensor([[0.1, 0.5, 0.8, 0.2]], dtype=torch.float32)
targets = torch.tensor([[1.0]], dtype=torch.float32)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
optimizer.zero_grad()
loss = torch.nn.functional.mse_loss(model(features), targets)
loss.backward()
optimizer.step()
```

El entrenamiento reutilizable se puede configurar así:

```python
from src.training import TrainingConfig, train_qcnn

history = train_qcnn(
    model,
    features,
    targets,
    TrainingConfig(epochs=20, optimizer="adam", learning_rate=0.01),
)
```

Para usar mediciones muestreadas:

```python
from src.execution import ExecutionConfig

model = QCNNModel(
    n_qubits=4,
    execution_config=ExecutionConfig(
        shots=1000,
        depolarizing_probability=0.01,
        seed=42,
    ),
)
```

## Pruebas

Con las dependencias de `requirements.txt` instaladas:

En este checkout hay dos entornos verificados: `qml_env` (Python 3.14.3, sin
los pins objetivo) y `.venv-py310` (Python 3.10.11, con los pins de
`requirements.txt`). Para probar la configuración objetivo, usa
`.venv-py310\Scripts\python.exe` (consulta «Entorno objetivo» para crearlo). El
`requirements.txt` mantiene las versiones fijadas por la rama objetivo y añade
PySide6 para Workbench; `scikit-learn` está fijado en 1.6.1.

**Ruptura de API documentada:** `load_binary_iris()` se eliminó de
`src/datasets.py` en este árbol y no tiene usos internos. Debe usarse
`load_binary_iris_splits()`; la decisión de no restaurarla se registra en la
sección 29 del log.

```powershell
.venv-py310\Scripts\python.exe -m unittest discover -s tests -v
```

## Experimento comparativo

El experimento [compare_execution.py](experiments/compare_execution.py)
realiza un barrido reproducible sobre la misma QCNN pequeña, datos, pesos
iniciales y configuración clásica. Compara simulación exacta con combinaciones
de `shots` (`100`, `500`, `1000`) y ruido depolarizante (`0.0`, `0.01`, `0.05`).
Cada condición se repite con tres semillas y se muestran los resultados
individuales junto con medias y desviaciones estándar de las pérdidas de
entrenamiento y validación, métricas de test y tiempo:

```powershell
python -m experiments.compare_execution
```

Para guardar los resultados reproducibles en JSON:

```powershell
python -m experiments.compare_execution --output results/reproductions/legacy/iris_qcnn.json
```

Los resultados originales de esta etapa están congelados en
`results/initial-hybrid-adam/`; los comandos de reproducción escriben en
`results/reproductions/legacy/` para no sobrescribirlos.

La batería reducida de validación utilizada antes del experimento base está
en [results/initial-hybrid-adam/qcnn-validation.json](results/initial-hybrid-adam/qcnn-validation.json). No representa
todavía el resultado final: utiliza solo 2 épocas, 50 shots, una ejecución
exacta y dos semillas para cada condición muestreada.

La prueba intermedia está en
[results/initial-hybrid-adam/iris-qcnn-medium.json](results/initial-hybrid-adam/iris-qcnn-medium.json). Utilizó 3
épocas, 50/100 shots, ruido `0.0`/`0.01` y dos semillas muestreadas. La QCNN
obtuvo una accuracy de test entre `0.50` y `0.567`, mientras que la regresión
logística obtuvo `1.0` en la misma partición. Las 3 épocas no permiten evaluar
la convergencia. Además, el ruido multiplicó el tiempo hasta aproximadamente
162--164 segundos por repetición.

Antes del barrido definitivo se realizará un diagnóstico de convergencia en
simulación exacta con 3, 10, 20 y 30 épocas, pesos y partición fijos, Adam y
learning rate `0.03`. El objetivo es mantenerlo por debajo de 20 minutos y
decidir si la QCNN aprende con más épocas antes de invertir en simulaciones
ruidosas.

Para ejecutarlo y guardar también el progreso por configuración:

```powershell
python -m experiments.diagnose_convergence `
  --output results/reproductions/legacy/qcnn-convergence.json
```

El experimento usa un problema binario real basado en Iris: 100 muestras,
cuatro características y dos especies. Se divide en entrenamiento, validación
y test de forma estratificada; los mínimos y máximos se calculan solo con
entrenamiento antes de alimentar cuatro qubits. Las proporciones se pueden
configurar en `SweepConfig`:

```python
from experiments.compare_execution import SweepConfig, run_sweep

result = run_sweep(SweepConfig(
    train_fraction=0.6,
    validation_fraction=0.2,
    test_fraction=0.2,
    dataset_seed=123,
))
```

Para otros datasets tabulares binarios se puede reutilizar
`split_dataset(features, targets, SplitConfig(...))`, conservando las mismas
garantías de particionado, semilla, estratificación y normalización. Los
targets numéricos binarios se convierten al contrato común `-1/+1`. La
clasificación multiclase todavía no está implementada. Sigue siendo un
experimento inicial:
El experimento incluye una regresión logística como referencia externa al
motor QML. Este baseline no se introduce en la abstracción del motor porque
su función es exclusivamente contextualizar los resultados cuánticos.

## Batería final de cierre

El script [run_final_qcnn.py](experiments/run_final_qcnn.py) permite repetir
la convergencia, la variabilidad entre semillas, la comparación angular/fase y
una prueba ruidosa reducida. Para consultar todos los comandos y la
interpretación metodológica, véase
[experimental-protocol.md](docs/experimental-protocol.md).

Ejemplo para el dataset mayor:

```powershell
python -m experiments.run_final_qcnn `
  --dataset breast_cancer --encoding angle `
  --epochs 10 20 30 --seeds 19 `
  --output results/reproductions/legacy/breast-cancer-qcnn-convergence.json
```

Breast Cancer Wisconsin tiene 569 muestras y 30 variables originales. El
adaptador ajusta PCA a cuatro componentes solo con train, normaliza esos
componentes a `[0, 1]` y los asigna uno a uno a los cuatro qubits. La
codificación por fase se selecciona con `--encoding phase`; la angular es el
valor por defecto.
