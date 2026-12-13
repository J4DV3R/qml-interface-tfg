# Registro técnico del desarrollo del TFG

Este documento registra las decisiones de implementación del prototipo, el
motivo de cada cambio, su funcionamiento y las limitaciones conocidas. Sirve
como material de trabajo para redactar posteriormente la memoria del TFG. No
es todavía la memoria académica final: las afirmaciones experimentales deben
revisarse cuando exista un protocolo definitivo.

## 1. Alcance actual

El proyecto estudia una plataforma modular para ejecutar experimentos
reproducibles de Quantum Machine Learning sobre Qibo, usando PyTorch para el
entrenamiento clásico. La QCNN es el primer algoritmo implementado. La
plataforma deberá poder ampliarse posteriormente con otros algoritmos QML.

El prototipo actual trabaja con simulación local en CPU. Puede ejecutar
circuitos de estado puro de forma exacta o estimar las medidas mediante un
número configurable de shots. También permite añadir ruido depolarizante a
las puertas del circuito.

## 2. Estado inicial y problemas detectados

El primer prototipo permitía construir una codificación, una convolución y una
operación de pooling, pero no demostraba un entrenamiento correcto:

- los pesos se convertían a NumPy con `detach()`, rompiendo el grafo de
  autograd de PyTorch;
- la salida se basaba en una amplitud concreta del estado, en lugar de un
  observable definido;
- el pooling se describía como eliminación física de qubits, aunque Qibo
  conserva el registro completo;
- no había pruebas automáticas;
- no existía una separación entre ejecución exacta, muestreada y ruidosa;
- no había un bucle reutilizable que registrara épocas y pérdida.

La primera fase de desarrollo se centró por ello en hacer verificable el
motor QCNN antes de añadir una interfaz gráfica.

## 3. Codificación de datos

### Cambio

`src/data_encoding.py` implementa:

- codificación angular mediante `RY(pi * x)`;
- codificación por fase mediante `H` seguida de `RZ(2 * pi * x)`;
- validación de características finitas y normalizadas en `[0, 1]`.

### Motivo

Los datasets contienen números clásicos, mientras que el circuito recibe
ángulos de puertas. La codificación define cómo se representa la información
en el estado cuántico y, por tanto, forma parte del diseño experimental.

La codificación angular cambia amplitudes. La codificación por fase cambia
fases relativas y necesita una superposición previa para que esas fases puedan
afectar a una medición posterior. La QCNN actual usa la codificación angular;
la de fase queda disponible para una comparación futura.

### Detalle de implementación

Las funciones `angle_encoding` y `phase_encoding` crean circuitos nuevos.
Sus variantes `add_angle_encoding` y `add_phase_encoding` añaden puertas a un
circuito existente, que es la forma utilizada por la QCNN. El argumento
opcional `shifted_feature` permite desplazar una puerta durante el cálculo de
gradientes por parameter-shift.

## 4. Capa convolucional

### Cambio

`src/qcnn_circuit.py` aplica un filtro de cuatro ángulos sobre pares
adyacentes de qubits mediante rotaciones `RY`, `RZ` y puertas `CNOT`.

### Motivo

Los cuatro parámetros se comparten entre las distintas posiciones del filtro.
Esto mantiene la analogía con una convolución clásica: el mismo filtro se
reutiliza al recorrer la entrada y el número de parámetros no crece con el
número de posiciones.

Como un parámetro puede aparecer en varias puertas, el gradiente total debe
sumar la contribución de cada aparición.

## 5. Pooling

### Cambio

`src/pooling.py` aplica una `CNOT` desde cada qubit descartado al qubit
superviviente y valida que los grupos sean compatibles.

La QCNN mantiene una lista de qubits activos y excluye los descartados de las
capas posteriores y de la medición.

### Limitación

Qibo mantiene fijo el número de qubits del registro. El pooling actual reduce
los qubits activos desde el punto de vista de la arquitectura, pero no elimina
qubits del vector de estado ni reduce su coste de memoria. Esta diferencia debe
explicarse en la memoria para no confundir pooling lógico con reducción física
del registro.

## 6. Salida y gradientes

### Salida

`src/hybrid_model.py` calcula la expectativa del observable Pauli Z:

`<Z> = P(0) - P(1)`

El resultado está en `[-1, 1]` y se puede usar como salida binaria asociando
las etiquetas a `-1` y `+1`.

### Gradientes

La simulación de Qibo se ejecuta fuera del grafo automático de PyTorch. Para
conectar ambos sistemas se implementó una función `torch.autograd.Function`
con un `forward` y un `backward` propios.

El `backward` usa la regla de desplazamiento:

`df/dtheta = (f(theta + pi/2) - f(theta - pi/2)) / 2`

Para la codificación angular, el gradiente respecto a la característica
incluye además el factor `pi`, porque el ángulo es `theta = pi * x`.

Los pesos compartidos se derivan por cada aparición de puerta y sus
contribuciones se acumulan. El cálculo solo ejecuta gradientes de entradas o
pesos cuando PyTorch los necesita, evitando simulaciones innecesarias.

### Limitación de rendimiento

El método de parameter-shift vuelve a ejecutar el circuito muchas veces.
Resulta apropiado para validar circuitos pequeños, pero no es todavía una
implementación optimizada para muchos qubits o lotes grandes.

## 7. Generalización del número de qubits

La arquitectura permite distintos tamaños, pero el pooling actual exige que
el número de qubits y el número de salidas sean potencias de dos compatibles:

`n_qubits -> n_qubits/2 -> ... -> n_outputs`

Por ejemplo, `4 -> 2 -> 1` y `8 -> 4 -> 2 -> 1` son configuraciones válidas.
Tamaños como 3 o 6 qubits no se aceptan todavía. Es una restricción de esta
arquitectura jerárquica, no una imposibilidad general de las QCNN.

## 8. Configuración de ejecución cuántica

### Cambio

`src/execution.py` define `ExecutionConfig`:

- `shots=None`: simulación exacta de estado puro;
- `shots` positivo: estimación de expectativas mediante mediciones;
- `depolarizing_probability`: probabilidad de ruido depolarizante;
- `seed`: semilla para reproducir el muestreo.

El ruido requiere shots positivos. En modo muestreado, la expectativa se
estima como `(N0 - N1) / N`. Aumentar shots reduce la variabilidad estadística
aproximadamente como `1/sqrt(N)`, pero aumenta el coste total.

Actualmente el ruido solo se aplica después de `RY`, `RZ` y `CNOT`. Todavía no
se incluyen ruido de medición, amplitude damping o phase damping.

## 9. Entrenamiento clásico

### Cambio

`src/training.py` define `TrainingConfig` con:

- número de épocas;
- tasa de aprendizaje;
- optimizador `adam` o `sgd`.

`train_qcnn` ejecuta el ciclo:

1. poner a cero los gradientes;
2. ejecutar la QCNN;
3. calcular MSE;
4. ejecutar `backward`;
5. actualizar los pesos;
6. guardar la pérdida de la época.

La tasa de aprendizaje controla el tamaño de la actualización de los pesos.
No es un parámetro de ruido: el carácter exploratorio también depende de la
inicialización, el optimizador, los minibatches y, en modo cuántico
muestreado, la variabilidad de los shots.

## 10. Dataset Iris

### Cambio

`src/datasets.py` carga Iris mediante `scikit-learn`, selecciona `setosa` y
`versicolor`, conserva sus cuatro características y asigna etiquetas `-1` y
`+1`. Las cuatro características se normalizan a `[0, 1]`, por lo que encajan
directamente en una QCNN de cuatro qubits.

El experimento contiene 100 muestras binarias y utiliza:

`QCNNModel(n_qubits=4)`

### Dataset mayor para el cierre de la primera versión

Se añadió un adaptador para Breast Cancer Wisconsin, con 569 muestras, dos
clases y 30 características originales. Para mantener controlado el coste de
la QCNN se proyectan las características a cuatro componentes mediante PCA.
El `StandardScaler` y el PCA se ajustan exclusivamente con el subconjunto de
entrenamiento; después los componentes se normalizan a `[0, 1]` usando también
solo estadísticas de entrenamiento. Así, cada componente se asigna a uno de
los cuatro qubits sin fuga de información.

Este dataset permite evaluar una generalización más informativa que Iris sin
introducir a la vez una arquitectura de ocho o más qubits. El adaptador se
encuentra en `src/datasets.py` y el corredor reproducible de la batería final
en `experiments/run_final_qcnn.py`.

### Particionado y normalización

El pipeline actual separa primero las 100 muestras mediante particionado
estratificado configurable: por defecto usa 70% para entrenamiento, 15% para
validación y 15% para test. La semilla controla el particionado. Después
calcula mínimos y máximos solo con entrenamiento y aplica esa transformación a
los tres subconjuntos. Esto evita que la distribución del test influya en el
preprocesamiento.
Si una muestra de validación o test queda fuera del rango observado en
entrenamiento, el valor transformado se recorta a `[0, 1]` para respetar el
contrato del codificador cuántico. Este recorte no utiliza información de las
etiquetas ni recalcula la escala.

## 11. Experimento comparativo

`experiments/compare_execution.py` realiza un barrido sobre:

- simulación exacta;
- `shots` de 100, 500 y 1000;
- ruido depolarizante de 0.0, 0.01 y 0.05;
- semillas 1, 2 y 3.

Cada condición utiliza la misma arquitectura, partición de datos, pesos
iniciales, optimizador, tasa de aprendizaje y número de épocas. El modelo se
entrena solo con entrenamiento; la validación se usa para calcular una
pérdida independiente y la accuracy final se calcula sobre test. Se registran
pérdida inicial y final de entrenamiento, pérdida de validación, accuracy de
test y tiempo. Después se calculan medias y desviaciones estándar por
condición.

El experimento actual es una herramienta de validación y exploración. Para la
memoria será necesario acordar el protocolo estadístico y el número de
repeticiones. La separación train/validation/test ya está implementada.

## 12. Validación acumulada

La batería automática en `tests/test_qcnn.py` verifica:

- codificaciones;
- validación de entradas;
- filtro convolucional;
- pooling;
- gradientes;
- actualización de pesos;
- ejecución con shots;
- ejecución con ruido;
- configuración del entrenamiento.

La última ejecución validada produjo:

`Ran 17 tests - OK`

También se verificaron la compilación sintáctica y `git diff --check`.

## 13. Próximas tareas

1. Acordar el protocolo estadístico y el número de repeticiones.
2. Incorporar más modelos de ruido.
3. Comparar codificación angular y por fase si la tutoría lo considera útil.
4. Diseñar la interfaz después de estabilizar el flujo experimental.
5. Incorporar otros algoritmos QML después de validar la QCNN.

## 14. Registro de cambio: pipeline genérico de particionado

**Fecha:** 5 de octubre de 2026.

**Cambio:** se extrajo `split_dataset`, una utilidad reutilizable para
características y etiquetas de cualquier dataset tabular. `SplitConfig`
permite indicar explícitamente las proporciones de entrenamiento, validación y
test, además de la semilla. `load_binary_iris_splits` utiliza ahora esta misma
utilidad y acepta también las tres proporciones.

**Propósito:** evitar fuga de información del test hacia el entrenamiento y
permitir medir generalización en muestras no utilizadas para actualizar los
pesos, manteniendo el mismo protocolo al incorporar otros datasets.

**Validación:** se añadieron pruebas para porcentajes personalizados y para un
dataset genérico. Se comprueban tamaños, reproducibilidad y rangos; el
experimento expone ahora las proporciones mediante `SweepConfig`.

**Limitación:** Iris sigue siendo un dataset pequeño y el experimento todavía
no incluye intervalos de confianza.

## 15. Registro de cambio: cierre experimental de la QCNN

**Fecha:** 5 de octubre de 2026.

**Cambio:** se añadieron métricas binarias comunes (accuracy, precision,
recall y F1), una regresión logística como baseline externo y persistencia
opcional de resultados en JSON. El baseline se entrena exclusivamente con
`train` y se evalúa sobre `test`.

**Propósito:** separar la lógica científica de evaluación del motor cuántico y
obtener una referencia clásica sencilla. La regresión logística no se incluye
en la abstracción futura del motor QML porque no es una implementación de un
modelo cuántico, sino un control experimental.

**Validación:** se añadió una prueba de las métricas y se ejecutó un barrido
reducido de la QCNN con particionado train/validation/test. Los resultados
pueden guardarse con `--output` en formato JSON.

## 16. Revisión global de calidad y generalización

**Fecha:** 5 de octubre de 2026.

**Correcciones:** se garantizó que el particionador genérico convierta
cualquier problema binario numérico al contrato de etiquetas `-1/+1` de la
QCNN. Se validan valores finitos en configuraciones, entrenamiento y métricas.
Además, la evaluación de validación con shots reutiliza una única inferencia
para calcular pérdida y métricas, evitando comparar resultados obtenidos con
muestreos distintos.

**Decisiones de diseño:** las métricas permanecen independientes del modelo y
el baseline clásico queda en el módulo experimental. El núcleo QCNN conserva
su responsabilidad de ejecutar circuitos y calcular gradientes; no se añade
todavía una jerarquía abstracta de modelos QML hasta conocer el segundo
algoritmo.

**Limitaciones conocidas:** el particionador y las métricas siguen orientados a
clasificación binaria tabular; la clasificación multiclase queda pendiente. La
QCNN procesa lotes completos, sin minibatches. El cálculo parameter-shift
continúa siendo el principal coste de ejecución.

## 17. Cierre del código y protocolo experimental

**Fecha:** 5 de octubre de 2026.

**Revisión final:** se corrigió la gestión de la semilla de shots. Antes se
reiniciaba en cada llamada al modelo, lo que podía repetir la misma secuencia
entre épocas y evaluaciones. Ahora cada repetición experimental inicializa la
semilla una vez antes del entrenamiento; las ejecuciones internas consumen
muestras consecutivas y la repetición sigue siendo reproducible.

La condición exacta se ejecuta una sola vez, porque no tiene variabilidad de
shots ni ruido cuando los pesos y datos son iguales.

**Documentación:** se creó
`docs/experimental-protocol.md` con la matriz base de Iris, la configuración
de la QCNN, las condiciones exacta/muestreadas/ruidosas, las métricas, el
baseline y los experimentos posteriores.

**Criterio de cierre:** la QCNN queda preparada para la batería experimental
base. Las extensiones como multiclase, minibatches, nuevos datasets y un
segundo algoritmo QML se mantienen fuera de esta primera versión para no
mezclar objetivos.

**Batería previa:** se ejecutaron 5 configuraciones reducidas con 2 épocas,
50 shots cuando procedía, una ejecución exacta y dos semillas muestreadas con
ruido `0.0`/`0.01`. El resultado se guardó en
`results/initial-hybrid-adam/qcnn-validation.json`. Sirve como validación técnica del flujo, no
como resultado definitivo de la memoria.

## 18. Resultado de la prueba intermedia y siguiente experimento

**Fecha:** 5 de octubre de 2026.

Se ejecutó una prueba intermedia con 3 épocas, Adam, tasa de aprendizaje
`0.03`, 50 y 100 shots, ruido `0.0` y `0.01`, y dos semillas en las
condiciones muestreadas. El archivo
`results/initial-hybrid-adam/iris-qcnn-medium.json` contiene 9 ejecuciones y 5 resúmenes.

La accuracy de test de la QCNN quedó entre `0.50` y `0.567` en esta prueba,
mientras que la regresión logística alcanzó `1.0` sobre la misma partición.
La interpretación está limitada por las 3 épocas y por un conjunto test de
solo 15 muestras. Por ello, los resultados validan el flujo, pero no prueban
la convergencia ni permiten concluir que la arquitectura no pueda mejorar.

El coste del ruido fue el hallazgo operativo principal: las condiciones con
ruido `0.01` tardaron aproximadamente 162--164 segundos por repetición, frente
a unos 7 segundos para las condiciones sin ruido. Ejecutar directamente el
barrido completo de shots, ruido, semillas y 30 épocas tendría un coste
desproporcionado.

Como siguiente experimento se planifica un diagnóstico de convergencia solo
con simulación exacta: 3, 10, 20 y 30 épocas, Adam, learning rate `0.03`,
partición y pesos iniciales fijos. Su duración objetivo es inferior a
20 minutos. El resultado decidirá si se fija una configuración de entrenamiento
para un estudio posterior de ruido o si primero hay que revisar la QCNN.

Se implementó `experiments/diagnose_convergence.py`, que guarda la curva de
pérdida de cada configuración y muestra un mensaje al terminar cada número de
épocas. El resultado se guardará en
`results/initial-hybrid-adam/qcnn-convergence.json`, evitando que el progreso dependa de que
termine todo el experimento.

## 19. Batería final propuesta

La prueba `results/initial-hybrid-adam/qcnn-noisy-convergence-5epochs.json` comparó una ejecución
exacta con dos repeticiones de 50 shots y ruido depolarizante `0.01`, usando
cinco épocas. La ejecución exacta redujo la pérdida de `1.208` a `1.086` y
obtuvo `0.533` de accuracy en test. Las dos ejecuciones ruidosas obtuvieron
`0.267` y `0.467` en test, con pérdidas finales `1.173` y `1.176`.

El tiempo fue de unos 11 segundos en exacto y unos 270 segundos por repetición
ruidosa. Esto confirma que shots, ruido y parameter-shift forman el principal
cuello de botella. Por ello, el estudio ruidoso final se limita a pocas
semillas y cinco épocas, y no se considera necesario un barrido exhaustivo
para cerrar la primera versión.

Se añadió `experiments/run_final_qcnn.py` para ejecutar la batería enfocada:

- convergencia exacta en Breast Cancer Wisconsin reducido mediante PCA a
  cuatro componentes;
- variabilidad entre tres inicializaciones;
- comparación de codificación angular y por fase;
- una condición reducida de 50 shots y ruido `0.01`.

El adaptador ajusta estandarización, PCA y normalización solo con train. El
dataset mayor tiene 569 muestras y produce particiones de 398, 85 y 86
ejemplos, por lo que ofrece una evaluación más informativa que las 15
muestras de test de Iris sin aumentar inicialmente el número de qubits.

### Resultado ejecutado del experimento ruidoso

El experimento E se ejecutó sobre Breast Cancer con PCA a cuatro componentes,
codificación angular, Adam, cinco épocas, 50 shots, ruido depolarizante
`0.01` y dos semillas. La pérdida descendió de `1.028` a `0.915` para la
semilla 1 y de `1.068` a `0.944` para la semilla 2. Las accuracies de test
fueron `0.744` y `0.616`, con F1 `0.817` y `0.686`.

La regresión logística alcanzó `0.907` de accuracy y `0.931` de F1 en el mismo
test. Por tanto, la QCNN muestra aprendizaje bajo ruido, pero su rendimiento
medio (`0.680` de accuracy) queda por debajo del baseline y presenta
variabilidad apreciable entre semillas.

La repetición final, realizada con la suspensión automática desactivada,
registró aproximadamente 26,0 minutos para la semilla 1 y 26,1 minutos para
la semilla 2. Estos tiempos de reloj son coherentes entre sí y sustituyen a
los tiempos de la ejecución anterior, que quedó afectada por la suspensión
del equipo. No se utiliza la duración antigua en las conclusiones de coste.

## 20. Resultados exactos finales

La batería exacta sobre Breast Cancer se completó correctamente. La
convergencia con codificación angular produjo:

- 10 épocas: pérdida final `0.894`, accuracy de test `0.651`;
- 20 épocas: pérdida final `0.685`, accuracy de test `0.744`;
- 30 épocas: pérdida final `0.590`, accuracy de test `0.826`.

La mejora monotónica de la pérdida y de la accuracy de test justifica usar 30
épocas como configuración de referencia, sin afirmar que sea un óptimo global.

La comparación angular con tres semillas obtuvo accuracies de test `0.826`,
`0.872` y `0.849`, media `0.849`. La codificación por fase obtuvo `0.826`,
`0.872` y `0.895`, media `0.864`. La regresión logística alcanzó `0.907`.
La fase presenta una ventaja media pequeña, pero las tres semillas no
permiten establecer superioridad estadística.

Los tiempos exactos fueron aproximadamente 5,6 minutos por ejecución angular
y 6,0 minutos por ejecución en fase. Con estos resultados quedan cubiertos
convergencia, variabilidad, comparación de codificaciones y robustez frente a
ruido. La primera versión experimental de la QCNN puede considerarse
cerrada; las mejoras de rendimiento y las arquitecturas de más qubits pasan a
ser trabajo futuro.

## 21. Requisito de entrenamiento no híbrido

**Fecha:** 6 de noviembre de 2026.

**Origen:** reunión de seguimiento del TFG. El núcleo de la QCNN y la pipeline
experimental se consideran válidos, pero se pide evitar que el modelo y el
entrenamiento sean híbridos. En particular, el ajuste de pesos no debe depender
del descenso de gradientes clásico ni de Adam.

**Situación de partida:** Qibo ejecuta el circuito y calcula expectativas, pero
PyTorch mantiene los parámetros, construye el grafo de autograd y Adam actualiza
los pesos. El backward usa parameter-shift, pero el bucle exterior sigue siendo
una optimización clásica con retropropagación.

**Decisión:** sustituir el entrenamiento híbrido por un camino basado en Qibo y
NumPy. La pérdida se evaluará ejecutando circuitos cuánticos y la actualización
de cada peso se realizará mediante un circuito cuántico sobre un registro
discreto de pesos y gradientes (QGD discreto). Se usarán COBYLA y SPSA como
baselines sin gradientes. Adam se conserva únicamente como referencia histórica
de comparación.

**Alcance:** el control clásico del bucle (medición, discretización y parada)
es inevitable en un simulador. La memoria deberá distinguir con precisión qué
parte es cuántica y qué parte sigue siendo clásica, sin presentar el resultado
como un entrenamiento totalmente coherente.

**Plan:** el diseño completo, las alternativas, el protocolo experimental y los
criterios de aceptación están en
[`docs/quantum-training-plan.md`](quantum-training-plan.md). El plan incluye
la extracción de un motor QCNN puro, los optimizadores sin gradientes, el
prototipo QGD, las pruebas y la repetición de experimentos con presupuestos
ampliados y más semillas. También define las unidades de comparación para no
mezclar conceptos: época para Adam y QGD, evaluación para COBYLA e iteración
para SPSA, con equivalencias en pasadas sobre el entrenamiento y en coste de
simulación. La comparación se divide en un bloque A de igualdad de pasadas
sobre los datos y un bloque B de presupuesto ampliado para los métodos sin
gradientes.

**Experimentos previstos:** Breast Cancer con PCA a cuatro componentes, Adam
legado como referencia, COBYLA y SPSA con 300--1000 evaluaciones, QGD con
30--100 pasos, cinco semillas en la batería principal y una condición reducida
con shots y ruido. Se reportarán media, desviación estándar e intervalos de
confianza, evitando afirmaciones de significación con pocas semillas.

**Criterio de cierre:** existir un entrenamiento sin PyTorch, autograd ni Adam;
que la actualización cuántica coincida con la actualización clásica sobre la
rejilla discretizada; que la QCNN reduzca la pérdida y obtenga métricas de test
con el nuevo método; y que los resultados queden persistidos y documentados.

**Archivo histórico:** los resultados de la etapa híbrida se conservan
congelados en `results/initial-hybrid-adam/` y no se sobrescribirán. Las
repeticiones de experimentos antiguos deben guardarse en
`results/reproductions/legacy/`, y los resultados del nuevo entrenamiento en
`results/quantum-training/`.

**Estado:** planificado. No se ha modificado todavía el código de entrenamiento.

## 22. Estado de M1-M3 antes de integrar el runner (registro histórico)

**Fecha:** 7 de noviembre de 2026.

**Alcance — Implementado:** se incorporaron los componentes M1-M3 del diseño:

- `src/qcnn_engine.py` contiene el motor QCNN de Qibo/NumPy, con simulación,
  pérdida y gradiente parameter-shift. `src/hybrid_model.py` delega ahora la
  simulación al motor, manteniendo el wrapper legado.
- `src/optimizers.py` ofrece optimizadores autónomos, incluidos COBYLA y SPSA;
  aún no están conectados a un runner de entrenamiento.
- `src/quantum_update.py` implementa la actualización discreta mediante una
  permutación modular reversible.

**Validación — Validado:** existen pruebas para estos componentes en
`tests/test_quantum_engine.py`, `tests/test_optimizers.py` y
`tests/test_quantum_update.py`. Tras los ajustes menores posteriores en
comentarios y pruebas, la suite completa pasó con 41 pruebas mediante
`qml_env\\Scripts\\python.exe -m unittest discover -s tests -v`. También pasaron
`qml_env\\Scripts\\python.exe -m compileall src tests` y `git diff --check`.

**Desviación y limitación de la actualización:** frente al mapeo con clipping
del plan, la implementación conserva el registro del gradiente y actualiza el
código del peso de forma modular. La conservación del gradiente hace reversible
la transformación. En cambio, la propuesta original
`|theta_code>|grad_code> -> |theta_new_code>|0>` no es inyectiva y no puede ser
unitaria como está formulada. La codificación del gradiente recorta los valores
al intervalo finito configurado; para gradientes fuera de ese intervalo se
pierde magnitud y cambia la actualización efectiva. La variante modular se
desvía del plan y la aprobación del tutor está pendiente; no se registra como
cumplimiento total del diseño ni como aceptación de «no híbrido».

**Estado en la fecha de esta entrada:** `src/training.py` continúa usando
PyTorch con Adam o SGD. En este punto de la secuencia de trabajo no existían
`experiments/run_quantum_training.py` ni `tests/test_quantum_training.py`; por
tanto, todavía no había runner ni entrenamiento integrado. No se ejecutó ningún
experimento nuevo ni se generó un JSON de resultados. M1-M3 estaban
**Implementados** y **Validados** por la suite indicada, pero no había evaluación
experimental. La integración M4 posterior se registra en la sección 23.

**Siguientes tareas:** M4, integrar los componentes en el runner y el flujo de
entrenamiento experimental; M0, obtener la decisión del tutor sobre la variante
modular y sobre el uso de la denominación «no híbrido».

## 23. Integración M4 del entrenamiento con QGD discreto

**Fecha:** 7 de noviembre de 2026.

La sección 22 registra el estado de M1-M3 anterior a esta integración. Sus
menciones a la ausencia del runner y de las pruebas de integración quedan
actualizadas por esta entrada.

**Alcance — Implementado:** M1-M4 están integrados en los módulos
`src/qcnn_engine.py`, `src/optimizers.py`, `src/quantum_update.py` y
`src/quantum_training.py`. La orquestación publica `QuantumTrainingConfig`,
`QuantumTrainingResult`, `train_quantum_qcnn` y `derive_execution_seed`. El
runner de línea de comandos se encuentra en
`experiments/run_quantum_training.py`. Las pruebas asociadas son
`tests/test_quantum_engine.py`, `tests/test_optimizers.py`,
`tests/test_quantum_update.py` y `tests/test_quantum_training.py`.

**Validación — Validado unitariamente:** tras añadir métricas de validación y
pruebas de ruido/flujo de test, la suite completa pasó con 52 pruebas:

```powershell
qml_env\Scripts\python.exe -m unittest discover -s tests -v
```

También terminó correctamente la compilación sintáctica:

```powershell
qml_env\Scripts\python.exe -m compileall src experiments tests
```

`git diff --check` pasó; la salida incluyó únicamente avisos de conversión
LF/CRLF en documentación preexistente. Estas comprobaciones validan el código y
su integración unitaria, no el comportamiento experimental del entrenamiento.

> **Nota (12 de noviembre de 2026):** la descripción de la actualización por
> estado-vector y `argmax` de esta sección corresponde a M4 y quedó sustituida
> en M5 (sección 25): el update es un circuito medido (un shot determinista sin
> executor, counts con executor) y no usa la API de estado-vector.

**Flujo y frontera clásica-cuántica:** `src/quantum_training.py` no importa
PyTorch. El runner importa `src.datasets` al cargarse, y este loader importa
PyTorch; la conversión de sus tensores ocurre después, en la frontera de entrada
al entrenamiento. Para inicializar la primera actualización, Qibo ejecuta los circuitos
del gradiente parameter-shift en modo exacto y sin ruido; el host calcula las
diferencias. La actualización ejecuta un circuito reversible de Qibo por cada
peso, en estado-vector exacto y sin shots. El host obtiene el estado de salida
mediante `argmax` y decodifica el código del peso. Tras cada actualización, las
pérdidas de entrenamiento y validación se evalúan con shots. Los gradientes de
las actualizaciones posteriores se estiman con circuitos parameter-shift
muestreados: el host lee las expectativas, calcula las diferencias y acumula las
derivadas. El cálculo de pérdidas, la acumulación, el control del bucle, la
selección del checkpoint con la pérdida de validación y la parada también son
clásicos.

El runner carga los datos a través de `src.datasets`, que conserva tensores
PyTorch por compatibilidad con la pipeline heredada, y los convierte a NumPy en
la frontera con el entrenamiento nuevo. La API `train_quantum_qcnn` no acepta
datos de test. El runner selecciona el checkpoint con validación y evalúa el
test una sola vez al finalizar el entrenamiento.

**Métricas:** el historial registra pérdida y accuracy, precision, recall y F1
para train y validation en cada paso, a partir de la misma pasada de predicción
muestreada. El JSON del runner añade las métricas de test en la evaluación final.
El checkpoint continúa seleccionándose solo por pérdida de validation. El CLI
permite configurar ruido depolarizante para gradientes posteriores y evaluaciones
con shots; el gradiente inicial exacto y el circuito de actualización no usan ese
ruido.

**Límites y desviaciones:** los contadores de ejecuciones de circuitos son
estimaciones estructurales derivadas de la configuración y del número de
muestras; no son instrumentación del tiempo de ejecución. La actualización QGD
usa una permutación reversible con wrap-around modular del peso y conserva el
registro del gradiente. La codificación satura los gradientes fuera del rango
finito configurado; esto no equivale a clipping y altera la magnitud efectiva de
esos gradientes. La variante difiere del plan y requiere contraste con el tutor.
El postprocesamiento de medidas y el control clásico se hacen explícitos. No se
afirma que M4 satisfaga el objetivo de extremo a extremo ni que esté listo o
verificado para hardware real.

**Evaluación — No realizada:** no se ejecutó el CLI ni se lanzó ningún
experimento M4; tampoco se generó un JSON nuevo. La validación unitaria no debe
interpretarse como evaluación experimental.

**Siguientes pasos:** concretar una ruta de backend real compatible con la QCNN,
revisar el circuito de actualización modular y definir qué medición,
postprocesamiento y control clásico son inevitables. Ejecutar un piloto en
simulación o hardware solo cuando se solicite y autorice, con configuración y
destino acordados, sin sobrescribir resultados históricos.

## 24. Aclaración del objetivo de entrenamiento y hardware

**Fecha:** 7 de noviembre de 2026.

El responsable aclara que la intención de evitar un entrenamiento híbrido es
preparar la ejecución en un ordenador cuántico real. La indicación inicial del
tutor fue llevar el entrenamiento lo más posible a circuitos cuánticos y
eliminar el ajuste clásico de los pesos. Esta aclaración establece la dirección
del proyecto; no constituye una validación del código M4 ni una aprobación de su
regla modular concreta.

Por tanto, deben distinguirse:

- **Objetivo acordado:** compatibilidad con ejecución en hardware real y pesos
  actualizados mediante circuitos, evitando una actualización clásica.
- **Estado implementado (a 7 de noviembre; sustituido por la sección 25):** M4 ejecuta circuitos en el simulador Qibo; el circuito
  de actualización se decodifica desde el estado-vector exacto mediante
  postprocesamiento clásico y no usa shots. El módulo de entrenamiento sigue
  dependiendo de lógica clásica para extraer y combinar información de
  mediciones, pérdida, selección y control.
- **Pendiente para acercarse al objetivo:** identificar un backend/dispositivo,
  verificar compatibilidad de las operaciones y restricciones de hardware,
  revisar la actualización modular frente a la intención del tutor, y definir
  explícitamente la frontera clásica necesaria para la lectura de mediciones y
  el control iterativo.

No llamar a la implementación actual «hardware-ready» ni afirmar que satisface
el objetivo solo porque no importa PyTorch o porque la actualización se expresa
como un circuito de simulación.

## 25. M5: executor medido y perfiles exploratorios

**Fecha:** 7 de noviembre de 2026.

**Implementado:** M5 añade `src/circuit_execution.py`, con el contrato
`CircuitExecutor`, perfiles declarativos de recursos y un adaptador local de
simulación Qibo que devuelve counts. `src/quantum_update.py` ejecuta la
actualización aritmética reversible mediante circuitos controlled-X; se cubren
la actualización de un peso y la vectorial. Con executor, los counts se
decodifican en el host; la preparación de entradas y registros, la codificación
del gradiente, el cálculo y acumulación de derivadas, pérdidas, selección por
validation y control del bucle siguen siendo clásicos. La interfaz declara
límites de recursos, pero no transpila ni valida conectividad/base de puertas
contra un dispositivo.

El modo `--measured-execution` activa shots finitos incluso con ruido cero, para
que el gradiente inicial y las predicciones se midan. Un ruido solicitado mayor
que cero también activa el executor. Sin executor y con `shots=None`, los
gradientes y las evaluaciones de la QCNN son exactos y sin ruido, pero cada
actualización usa el circuito medido en el simulador Qibo con un shot
determinista. Con executor se requieren shots finitos. El ruido implementado es
un canal depolarizante local de sensibilidad, aplicado en la simulación a
qubits tocados por puertas; `p=0.001` no representa una calibración física.

**Validación — Validado unitariamente:** en el árbol de trabajo sucio basado en
`164eaee2b05ed53f9950afe8a272ca91f5e292df`, el 7 de noviembre de 2026 pasó la
suite completa con 73 pruebas (conteo histórico; la validación vigente es la
sección 29):

```powershell
qml_env\Scripts\python.exe -m unittest discover -s tests -v
qml_env\Scripts\python.exe -m compileall src experiments tests
git diff --check
```

`compileall` terminó correctamente y `git diff --check` no reportó errores de
espaciado; Git mostró únicamente avisos de conversión LF/CRLF. La suite valida
componentes y contratos de simulación, no compatibilidad con una QPU.

**Perfiles — Ejecutados para caracterizar flujo y coste, no para evaluar
rendimiento:** se generaron los siguientes JSON con partición completa, 100
shots, dos pasos, semillas dataset/inicialización/ejecución `42/19/101` y cuatro
qubits. Las duraciones son las registradas como `training.elapsed_seconds`; los
conteos son estimaciones lógicas estructurales.

| Perfil | Tiempo de entrenamiento | Ejecuciones de entrenamiento estimadas | JSON |
|---|---:|---:|---|
| Iris angular, `p=0` | 5,68 s | 4.806 | [`m5-profile-iris-angle-measured-shots100-noise0-2steps.json`](../results/quantum-training/m5-profile-iris-angle-measured-shots100-noise0-2steps.json) |
| Iris angular, `p=0.001` | 46,84 s | 4.806 | [`m5-profile-iris-angle-measured-shots100-noise0001-2steps.json`](../results/quantum-training/m5-profile-iris-angle-measured-shots100-noise0001-2steps.json) |
| Iris fase, `p=0` | 5,94 s | 4.806 | [`m5-profile-iris-phase-measured-shots100-noise0-2steps.json`](../results/quantum-training/m5-profile-iris-phase-measured-shots100-noise0-2steps.json) |
| Iris fase, `p=0.001` | 51,19 s | 4.806 | [`m5-profile-iris-phase-measured-shots100-noise0001-2steps.json`](../results/quantum-training/m5-profile-iris-phase-measured-shots100-noise0001-2steps.json) |
| Breast Cancer angular, `p=0` | 31,49 s | 27.250 | [`m5-profile-breast-cancer-angle-measured-shots100-noise0-2steps.json`](../results/quantum-training/m5-profile-breast-cancer-angle-measured-shots100-noise0-2steps.json) |

Cada JSON conserva `provenance.command_argv`, revisión y estado del árbol. La
revisión Git registrada es `164eaee2b05ed53f9950afe8a272ca91f5e292df`, con
cambios M5 sin commit. No se generó un log independiente. Los JSON incluyen
test una vez tras seleccionar por validation (15 casos Iris y 86 Breast Cancer);
las métricas de test de estos perfiles no se interpretan como comparación de
rendimiento: hay una inicialización y solo dos pasos por condición.

**Estimación para decidir coste — no ejecutada:** una extrapolación lineal desde
los tiempos de dos pasos da las siguientes proyecciones para 30/60/100 pasos:

| Condición perfilada | 30 pasos | 60 pasos | 100 pasos |
|---|---:|---:|---:|
| Iris angular, `p=0` | 1,4 min | 2,8 min | 4,7 min |
| Iris fase, `p=0` | 1,5 min | 3,0 min | 4,9 min |
| Iris angular, `p=0.001` | 11,7 min | 23,4 min | 39,0 min |
| Iris fase, `p=0.001` | 12,8 min | 25,6 min | 42,7 min |
| Breast Cancer angular, `p=0` | 7,9 min | 15,7 min | 26,2 min |

Para los cinco perfiles disponibles, 30/60/100 pasos y dos o tres semillas
sumarían aproximadamente 7,5–11,2 horas de entrenamiento bajo la hipótesis
lineal; la cifra excluye las condiciones de Breast Cancer no perfiladas y
la evaluación final de test y overhead de inicio. No es una cotización fiable ni
constituye autorización para ejecutar la matriz.

**Límites y siguientes pasos:** no hay backend/proveedor, transpilación,
validación de conectividad, ejecución QPU ni modelo calibrado de ruido. Las
estimaciones de circuitos no son instrumentación de jobs o shots. Los perfiles
solo permiten comparar coste operativo en estas condiciones y no demuestran
convergencia ni generalización. Antes de ampliar el protocolo, acordar el
alcance y el tiempo disponible; después perfilar las condiciones de Breast
Cancer restantes y decidir si se mantienen 30/60/100 pasos y 2–3 semillas.

## 26. Validación de componentes previa a la comparación

**Estado — Validado unitariamente, no evaluado experimentalmente:** en el árbol
sucio basado en HEAD `164eaee2b05ed53f9950afe8a272ca91f5e292df` se registraron
estas ejecuciones:

```text
qml_env\Scripts\python.exe -m unittest tests.test_quantum_update -v
Ran 17 tests in 1.722s — OK

qml_env\Scripts\python.exe -m unittest tests.test_quantum_update tests.test_quantum_training tests.test_circuit_execution -v
Ran 38 tests in 12.652s — OK

qml_env\Scripts\python.exe -m unittest tests.test_qcnn tests.test_quantum_engine -v
Ran 31 tests in 5.468s — OK
```

La primera ejecución incluye cuatro pruebas nuevas con executor fake y counts
controlados; la segunda corresponde al estado anterior a esas cuatro
adiciones. La suite completa no se ejecutó y estas pruebas no constituyen un
experimento. `git diff --check` pasó con solo avisos LF/CRLF. Los fake counts
verifican política de ejecución y propagación de counts, no ruido estadístico ni
comportamiento en QPU.

El protocolo comparativo está propuesto al final de
`docs/experimental-protocol.md`; no se ha ejecutado ni aprobado. El plan
`docs/quantum-training-plan.md` conserva una referencia antigua que presenta
Adam como solo histórico; la armonización documental sigue pendiente. No se
registra aprobación del tutor.

## 27. Prerrequisitos para la comparación emparejada QGD–Adam

**Fecha:** 7 de noviembre de 2026.

**Implementación:** se añadió `experiments/compare_qgd_adam.py` y se modificaron
`src/circuit_execution.py`, `src/hybrid_model.py`, `src/qcnn_engine.py` y
`src/quantum_training.py`, junto con pruebas para el runner, la ejecución, el
entrenamiento, la actualización y el motor QCNN. El runner construye un vector
inicial común: inicializa NumPy, cuantiza a `float32` y promueve a `float64`;
verifica que Adam, cuyos parámetros son `float32`, pueda almacenarlo sin pérdida.
QGD recibe valores numéricamente idénticos. Adam conserva el mismo optimizador
entre épocas y ambos métodos seleccionan el checkpoint con menor MSE de
validation. `--screening` evita acceder a test y fija exactamente dos
épocas/pasos (por defecto, dos); la configuración normal usa 30 por defecto.
`--qgd-only` omite Adam, exige `p_model=0` y solo permite estudiar `p_update`,
por lo que no constituye una comparación entre métodos. El runner evita
sobrescribir rutas existentes y resultados históricos.

**Ruido:** el runner inyecta un executor común en los circuitos QCNN de Adam y
QGD. `p_model` aplica canales depolarizantes locales de un qubit después de
`RY`, `RZ` y `CNOT`, en cada qubit tocado y excluyendo mediciones; cubre también
parameter-shift, predicción y evaluaciones de train, validation y test. Un
`update_executor` independiente aplica `p_update` a los circuitos aritméticos
QGD, cuya transformación cubre toda puerta no medición. Las coberturas son
distintas y no deben interpretarse como un mismo canal físico. Con `p=0` se
pueden usar counts con shots finitos sin canal. `shots=None` solo se admite con
`p_model=p_update=0`; en ese caso, los gradientes y evaluaciones QCNN son
exactos, mientras que el update QGD usa un shot determinista. Todo ello es
sensibilidad en simulador local; no representa hardware ni QPU.

**Validación — Validado unitariamente, no evaluado experimentalmente:** las
comprobaciones dirigidas se ejecutaron sobre un árbol de trabajo sucio basado
en HEAD `164eaee2b05ed53f9950afe8a272ca91f5e292df`. Se registraron 88 pruebas
correctas en estos grupos (suma de grupos dirigidos, no una suite completa; la
validación vigente es la sección 29):

```text
qml_env\Scripts\python.exe -m unittest discover -s tests -p test_compare_qgd_adam.py -v
12 pruebas, OK (0.055 s)
qml_env\Scripts\python.exe -m unittest discover -s tests -p test_circuit_execution.py -v
9 pruebas, OK (0.067 s)
qml_env\Scripts\python.exe -m unittest discover -s tests -p test_quantum_training.py -v
19 pruebas, OK (5.367 s)
qml_env\Scripts\python.exe -m unittest discover -s tests -p test_quantum_update.py -v
17 pruebas, OK (2.095 s)
qml_env\Scripts\python.exe -m unittest discover -s tests -p test_qcnn.py -v
18 pruebas, OK (1.357 s)
qml_env\Scripts\python.exe -m unittest discover -s tests -p test_quantum_engine.py -v
13 pruebas, OK (3.027 s)
```

`git diff --check` pasó sin errores; Git emitió solo avisos LF/CRLF. El árbol
estaba sucio y estas pruebas dirigidas/mockeadas comprueban contratos y
comportamientos acotados: no equivalen a ejecutar el runner, un experimento ni
la suite completa. En el momento de esa validación no se ejecutó
`experiments/compare_qgd_adam.py`, no se generaron resultados comparativos y no
se ejecutaron las matrices S0, G0, U0, S1, G1, G2 o U1; la ejecución posterior
de S0, G0 y U0 se registra en la sección 28. Se retira el hallazgo anterior que
indicaba que el test QGD no recibía `p_model`: el test reutiliza el executor con
su transformación.

**Estado metodológico y límites:** una revisión estática independiente considera
aptos con condiciones S0, G0 y U0 como screenings de dos pasos, sin bloqueo
técnico identificado. La semilla emparejada por identificador no garantiza
realizaciones de ruido idénticas. La instrucción de preparar el código no
constituye aprobación para confirmaciones. Tras los screenings debe revisarse
el coste total y presentarse al responsable antes de G1, G2, S1 o U1. En el
momento de redactar esta sección no se habían ejecutado screenings ni
confirmaciones; la ejecución posterior de S0, G0 y U0 se registra en la sección
28. La aceptación del tutor de la regla modular QGD sigue pendiente.

## 28. Screens S0, G0 y U0: inventario, tiempos y bloqueos

**Fecha de ejecución:** 8 de noviembre de 2026. **Registro:** 9 de noviembre
de 2026.

**Estado — Ejecutado parcialmente; no es evaluación de rendimiento:** este
apartado actualiza el estado de la sección 27. Se ejecutaron los screenings S0,
G0 y U0 del runner `experiments/compare_qgd_adam.py` sobre el árbol de trabajo
sucio basado en HEAD `164eaee2b05ed53f9950afe8a272ca91f5e292df`. Se conservaron
12 JSON válidos y 15 logs en `results/quantum-training/`; los tres logs sin JSON
corresponden a fallos de U0. No se ejecutaron S1, G1, G2, U1 ni hardware/QPU.
Todos los JSON declaran `screening=true`, dos épocas/pasos,
`test.evaluated=false` y la revisión citada; ninguno contiene métricas de test.

**Configuración común:** Iris binario, codificación angular, split estratificado
70/15/15, semilla de dataset `42`, semilla de inicialización `19`, semillas de
ejecución `101` y `102`, MSE frente a etiquetas `-1/+1`, selección de checkpoint
por menor MSE de validation, Adam con `lr=0.03` y QGD con `b=5`,
`weight=[-π,π]`, `grad=[-1,1]` y `lr=0.1`. La inicialización se comparte
exactamente entre métodos. `p_model` afecta a los circuitos QCNN y `p_update`
solo a los circuitos aritméticos de QGD; sus coberturas no son un mismo canal
físico. Cada JSON conserva `provenance`, semillas, configuración, pesos
iniciales y el estado de test; los logs conservan `WALL_SECONDS` y, salvo la
excepción indicada, `EXIT_CODE`.

**Inventario:**

| Bloque | JSON | Configuración ejecutada | Estado |
|---|---:|---|---|
| S0 | 7 | 1 referencia exacta (`shots=None`, `p=0`, ejecución 101) y 6 pares finite-shot (`shots=100/500/1000` × ejecuciones 101/102; `p_model=p_update=0`) | Parcial: falta la segunda referencia exacta prevista; no hay test. |
| G0 | 4 | Pares Adam–QGD con 100 shots, `p_model=0.001/0.01`, `p_update=0`, ejecuciones 101/102 | Completo para el bloque pareado definido; no hay test. |
| U0 | 1 + 3 fallos | QGD-only, `p_model=0`, 100 shots, `p_update=0.001/0.01`, ejecuciones 101/102 | Parcial: solo `p_update=0.001`, ejecución 101 produjo JSON; tres ejecuciones fallaron. El caso `p_update=0` no se lanzó como U0. |

**Tiempos observados:** son medidas de pared y de entrenamiento de este
checkout, no un presupuesto ni una extrapolación.

| Bloque | Pared por ejecución | Adam (entrenamiento) | QGD (entrenamiento) |
|---|---:|---:|---:|
| S0 exacto | 14,278 s | 4,025 s | 4,345 s |
| S0 finite-shot | 17,048–17,901 s | 5,512–5,740 s | 5,732–5,928 s |
| G0 | 99,440–102,606 s | 46,686–48,122 s | 46,981–48,558 s |
| U0 válido | 10,789 s | — | 6,171 s |
| U0 fallos | 7,255–10,374 s | — | — |

El total de pared de los 12 JSON válidos fue 531,969 s (≈8,9 min); incluyendo
los tres fallos, 556,924 s (≈9,3 min). G0 dominó el coste. Estas cifras no
permiten extrapolar 30 pasos, otras semillas, otros datasets ni hardware.

**Validez de los artefactos:** los 12 JSON se cargaron con `json.load` sin
errores. Hay 15 logs: 12 asociados a JSON y 3 de fallo. Uno de los logs
correctos (S0, 100 shots, ejecución 101) no contiene la línea `EXIT_CODE`, pero
termina con `Wrote ...` y `WALL_SECONDS=17.901`; el JSON correspondiente existe.
Los tres logs de fallo contienen `EXIT_CODE=1`. No se modificó ningún JSON ni
log.

**Hallazgos operativos y límites:**

1. **La actualización QGD no movió los pesos más allá de la cuantización
   inicial.** Los 12 JSON comparten exactamente el mismo vector final de QGD;
   ese vector coincide con la cuantización del vector inicial a la rejilla de
   32 niveles. La causa derivada del código es que, con `b=5`, `lr=0.1`,
   `weight=[-π,π]` y `grad=[-1,1]`, el delta entero
   `round(lr·g·(2^b−1)/(weight_max−weight_min))` es cero para los 32 códigos
   de gradiente (valor absoluto máximo ≈0,493). Por tanto, el primer paso solo
   cuantiza los pesos y los pasos siguientes no los mueven. No es un fallo de
   ejecución, pero impide interpretar estos screens como una trayectoria de
   aprendizaje QGD. El mismo patrón aparece en los cinco perfiles M5 de dos
   pasos: los cinco JSON declaran `qgd.n_bits=5` y `qgd.learning_rate=0.1`, y
   sus pesos finales coinciden con la cuantización inicial. La sección 29
   registra la comprobación read-only con `b=5/lr=0.2` y la tabla de compromiso
   `b/lr`. Antes de confirmar debe revisarse la resolución de la rejilla y el
   `lr` de QGD, junto con la aceptación metodológica pendiente.
2. **U0 no está completo.** Tres de las cuatro ejecuciones U0 fallaron con
   `RuntimeError: measured QGD gradient register differs from its input code.`,
   lanzado en `decode_update_counts` (`src/quantum_update.py`) a través de
   `quantum_update_step`. Ocurrió en `p_update=0.001` con ejecución 102 y en
   `p_update=0.01` con ejecuciones 101 y 102. El mensaje indica que el registro
   de gradiente medido no coincide con el código de entrada; la causa concreta
   no se ha aislado. Los logs se conservan y no hay JSON para esos fallos.
3. **La única ejecución U0 válida no demuestra inocuidad del ruido.** La
   ejecución `p_update=0.001`, semilla 101, produjo un historial y unos pesos
   finales idénticos a los de S0 con 100 shots y semilla 101; sus
   probabilidades de modo fueron 1,0. Ese valor es estructural bajo el muestreo
   de ruido de Qibo 0.1.11: el canal se aplica una vez por ejecución del
   circuito y los shots comparten la misma trayectoria de Pauli, de modo que no
   demuestra ausencia de ruido (sección 29). Es una observación de una sola
   semilla y dos pasos; no permite generalizar la causa, la tasa de fallo ni el
   efecto de `p_update`.
4. **G0 completó el bloque pareado definido.** Las cuatro ejecuciones
   (`p_model=0.001/0.01` × semillas 101/102, 100 shots, `p_update=0`)
   produjeron JSON con test no evaluado. No hubo fallos de ejecución en G0.
   Los checkpoints y las pérdidas no se interpretan como comparación de
   rendimiento.
5. **S0 quedó incompleto respecto al recuento previsto.** Hay una referencia
   exacta y seis pares finite-shot. La segunda referencia exacta no se generó;
   aunque la ejecución exacta es determinista, no se ha decidido si basta con
   una repetición o si debe documentarse su reutilización.
6. **Alcance limitado.** Los screens usan un dataset (Iris angular), una
   inicialización, dos semillas de ejecución y dos pasos; no evalúan test, no
   estiman convergencia ni generalización y no representan hardware. El ruido
   es una sensibilidad de simulador local, no una calibración de QPU. Los
   tiempos no autorizan un presupuesto.

**Consecuencia y siguiente puerta:** el trabajo se detiene antes de las
confirmaciones. Antes de S1, G1, G2 o U1 deben revisarse con el tutor la regla
modular y los parámetros de rejilla/`lr`; aislarse o acotarse el fallo de U0;
decidirse la segunda referencia exacta de S0 y si se reutiliza S0 para
`p_update=0`; y presentarse al responsable el coste observado y el alcance de
las confirmaciones. Estos resultados no autorizan ninguna confirmación. No se
modificaron `main.py`, los JSON históricos ni los resultados M5; no se hizo
commit. `git diff --check` no detectó errores; Git emitió solo avisos LF/CRLF.

## 29. Validación actual y decisiones pendientes antes de un commit (10 de noviembre de 2026)

**Estado — Validado unitariamente; screens parciales; no evaluación de rendimiento:** esta sección cierra la revisión del árbol de trabajo sucio basado en HEAD `164eaee2b05ed53f9950afe8a272ca91f5e292df`. No se ha hecho commit, no se han lanzado experimentos nuevos y no se han modificado los JSON ni los logs de `results/quantum-training/`.

**Validación ejecutada:** el 10 de noviembre de 2026 se ejecutaron las comprobaciones siguientes sobre el árbol de trabajo actual:

```text
qml_env\Scripts\python.exe -m unittest discover -s tests -v
Ran 92 tests in 9.774s
OK

qml_env\Scripts\python.exe -m compileall -q src experiments tests
OK

git diff --check
OK (solo avisos LF/CRLF)
```

Los 17 JSON de `results/quantum-training/` se cargaron con `json.load` sin errores. Los 12 screens declaran `configuration.screening=true` y `methods.*.test.evaluated=false`; los cinco perfiles M5 contienen un bloque `test` evaluado una vez tras seleccionar el checkpoint (`evaluated_once_after_checkpoint_selection=true`; corrección del 12 de noviembre de 2026: la redacción original decía que no declaraban evaluación de test, lo que contradecía los JSON, la sección 25 y el protocolo). Hay 15 logs: 12 asociados a JSON válidos y 3 de fallos de U0. Los 12 screens comparten exactamente la misma matriz final de QGD (dos pasos por cuatro pesos) y esa matriz coincide con la cuantización del vector inicial en la rejilla de 32 niveles. Los cinco JSON M5 declaran `qgd.n_bits=5` y `qgd.learning_rate=0.1`, y sus pesos finales también coinciden con la cuantización inicial.

**Aclaración de conteos:** 73 es la suite completa registrada el 7 de noviembre de 2026 (sección 25); 88 es la suma de los seis grupos dirigidos del 8 de noviembre (sección 27), no una suite completa; 92 es la suite completa actual. Los tres conteos son históricos y no se contradicen.

**Diagnóstico del no-op de QGD:** con `b=5`, `lr=0.1`, `weight=[-π,π]` y `grad=[-1,1]`, el delta entero

```text
round(lr · g · (2^b − 1) / (weight_max − weight_min))
```

es cero para los 32 códigos de gradiente. El máximo absoluto es `0.4934 < 0.5`, de modo que `rint` devuelve cero en todos los casos; el primer código se movería solo por encima de `lr = π/31 ≈ 0.10134` (en el valor exacto, `np.rint(0.5)` redondea a cero por redondeo al par). No es un fallo de ejecución: es un problema de resolución de la rejilla y del `lr`. Una comprobación read-only con `QGDConfig(n_bits=5, learning_rate=0.2)` y pesos/gradientes de prueba coincidió con `classical_grid_update` y movió 16 de los 32 códigos de gradiente; con `b=5/lr=0.1` movió 0 de 32. No se generaron resultados nuevos.

La tabla siguiente resume el compromiso entre resolución, número de códigos que se mueven y coste lógico. Las cotas de puertas son `gate_count_per_circuit_upper_bound` de `estimate_update_resources`: instrucciones lógicas de Qibo sin transpilar, no coste de hardware.

| Configuración | Qubits por update | Códigos de gradiente que mueven | Cota de puertas |
|---|---:|---:|---:|
| `b=5`, `lr=0.1` | 10 | 0/32 | 171 |
| `b=5`, `lr=0.15` | 10 | 12/32 | 651 |
| `b=5`, `lr=0.2` | 10 | 16/32 | 811 |
| `b=4`, `lr=0.5` | 8 | 10/16 | 303 |

`b=6` no está permitido por `QGDConfig` (solo admite 2–5). `b=4/lr=0.5` usa menos qubits, pero una rejilla más gruesa. Ninguna fila es una recomendación aprobada: la configuración oficial y la aceptación de la regla modular siguen pendientes del tutor.

**Limitación del muestreo de ruido en Qibo 0.1.11:** el canal depolarizante no se muestrea por shot. `NumpyBackend.apply_channel` (`qml_env/Lib/site-packages/qibo/backends/numpy.py:250`) sortea cada operador de Pauli una vez por llamada a `apply_channel`, y `execute(nshots=100)` llama al canal una vez por ejecución del circuito. Por tanto, los 100 shots comparten la misma trayectoria aleatoria de Pauli: los shots no promedian realizaciones de ruido. La comprobación empírica con un circuito de un qubit (`X`, `DepolarizingChannel((0,), lam=0.5)`, medida, 100 shots, semillas 0–9) produjo 100 copias del mismo resultado en cada semilla; 3 de 10 semillas invirtieron el bit. En consecuencia, una `mode_probability=1.0` no demuestra ausencia de ruido. La única ejecución U0 válida es una trayectoria sin error que afecte al registro de gradiente; los tres fallos son trayectorias con error. Esto aplica tanto a `p_model` como a `p_update` y no constituye un modelo de errores por shot ni una calibración de hardware.

**Decisiones pendientes antes del commit:**

1. `requirements.txt` — **resuelto:** HEAD está en UTF-16LE (122 líneas); el árbol actual está en UTF-8 (51 líneas) y elimina el stack Jupyter y `torchvision`. El responsable aprobó explícitamente el 10 de noviembre de 2026 incluir este cambio en el commit de cierre. Git sigue viendo el archivo antiguo como binario; el cambio es intencionado y queda registrado aquí.
2. `load_binary_iris()` — **resuelto:** se eliminó de `src/datasets.py` en el árbol actual. No se encontraron usos internos, pero era un loader público retrocompatible; es una ruptura de API. Se decide documentar la ruptura como intencionada y no restaurar la función en esta revisión; los consumidores deben usar `load_binary_iris_splits()`.
3. QGD `b/lr` y regla modular: la configuración `b=5/lr=0.1` es un no-op y la variante modular no es el clipping propuesto. La decisión corresponde al tutor.
4. Política de U0: hay tres fallos de decodificación y una sola ejecución válida. Debe decidirse si se mantiene el rechazo estricto, se relaja la comprobación del registro de gradiente, se reintenta o se registra el fallo como resultado ruidoso.
5. S0: falta la segunda referencia exacta prevista. Debe generarse o documentarse la decisión de reutilizar la existente.

**Documentos de planificación y memoria:** `docs/quantum-training-plan.md` conserva su encabezado histórico del 7 de noviembre y M1-M4; no se editó. Para el estado vigente prevalecen este log y el código. La memoria LaTeX conserva marcadores `\pending{}` y una bibliografía sin referencias verificadas; no se editó y no debe presentarse como finalizada.

**Veredicto de commit:** el árbol es apto para un commit que se presente como «implementación M1-M5 + screens parciales», no como evaluación de rendimiento. Condiciones: (i) no presentar S0/G0/U0 como convergencia, generalización o rendimiento; (ii) incluir `requirements.txt` con la aprobación explícita registrada; (iii) mantener documentada la ruptura de `load_binary_iris()` como intencionada; (iv) conservar los JSON, los logs y los fallos U0; (v) mantener `b/lr` y la política de U0 como decisiones pendientes del tutor. No se ha hecho commit.

## 30. Correcciones tras la auditoría independiente y nueva línea variacional (12 de noviembre de 2026)

**Origen:** auditoría independiente de `bc877bd` (informe `AUDIT.md`, fuera del repositorio, en el paquete de traspaso). Con autorización del responsable se ejecutó primero la suite en `bc877bd` limpio: `qml_env\Scripts\python.exe -B -m unittest discover -s tests -v` → `Ran 92 tests in 11.050s — OK`. Después se aplicaron las correcciones siguientes sobre un árbol de trabajo sucio basado en `bc877bd`. No se hizo commit, no se lanzaron experimentos y no se modificó ningún JSON ni log existente.

**Ruido (Implementado y Validado unitariamente).** Se comprobó en el código de Qibo 0.1.11 que `DepolarizingChannel` no es un `UnitaryChannel`: en estado-vector se muestrea una sola trayectoria por ejecución, compartida por todos los shots. Se encontraron además dos defectos de Qibo 0.1.11: (i) en modo matriz de densidad, `DepolarizingChannel.apply_density_matrix` despolariza todo el registro y no solo el qubit objetivo (comprobado con un circuito de dos qubits: el qubit no afectado pasó de `P(1)=1` a `0.5`); (ii) en ejecución repetida con medidas, todos los shots reutilizan la muestra del primero. Corrección: `qibo_local_depolarizing_sensitivity_transform` usa `PauliNoiseChannel(px=py=pz=p/4)` (equivalente a `rho -> (1-p) rho + p I/2`) con tres modos: `density_matrix` (por defecto, exacto, shots independientes), `per_shot_trajectories` (una trayectoria por shot; el executor ejecuta sin medidas y muestrea cada estado para evitar el defecto ii) y `legacy_shared_trajectory` (comportamiento anterior, solo para reproducir los JSON de noviembre). `ExecutionConfig.noise_simulation` controla el ruido integrado del motor, que ahora admite también valores esperados ruidosos exactos con `shots=None`. Los runners `run_quantum_training.py` y `compare_qgd_adam.py` usan matriz de densidad para la QCNN y trayectorias por shot para los circuitos de update (la matriz de densidad de 10 qubits es demasiado lenta), con `--noise-simulation legacy-shared-trajectory` para reproducir los resultados antiguos. El modo usado queda registrado en el JSON.

**QGD (Implementado y Validado unitariamente).** (a) `QGDConfig.moving_gradient_codes` e `is_static`; los runners avisan por `stderr` y registran `moving_gradient_codes`/`static_update` en el JSON; `train_quantum_qcnn` emite un `RuntimeWarning`. (b) Los códigos de gradiente con desplazamiento cero ya no se sintetizan: en `b=5/lr=0.1` el circuito aritmético pasa de 160 puertas `X` inertes a 0, lo que elimina exposición al ruido sin efecto lógico. Las cotas de puertas de la sección 29 cambian en consecuencia. (c) El historial QGD registra el gradiente crudo, la fracción saturada y los pesos tras el update. (d) Nuevas pruebas no vacuas: equivalencia exhaustiva circuito–referencia en `b=2/lr=2.0`, `b=3/lr=1.0`, `b=3/lr=0.5`, `b=4/lr=0.5` y `b=4/lr=1.3`, y un paso de entrenamiento que mueve pesos. Las pruebas anteriores de equivalencia usaban configuraciones con delta cero y solo comparaban identidades. Sin cambios en la rejilla (extremos ±π duplicados y sin cero representable) ni en la regla modular: siguen pendientes del tutor.

**Nueva línea variacional (Implementado y Validado unitariamente; no Evaluado).** Motivo: el modelo híbrido (circuito + optimizador clásico) es el modelo de ejecución estándar en hardware actual, y los resultados históricos sugieren un entrenamiento corto (30 épocas full-batch = 30 actualizaciones). Componentes:

- `src/fast_qcnn.py`: simulador NumPy vectorizado del mismo circuito (codificación, convolución, pooling lógico), con matriz de densidad, ruido local tras `RY`/`RZ`/`CNOT`, error de lectura simétrico opcional y shots binomiales independientes. Las pruebas comprueban la igualdad con Qibo (exacto, con ruido en matriz de densidad y gradiente parameter-shift) con tolerancia `1e-10`. En una medición local, un gradiente completo de Breast Cancer (398 muestras) tarda 0,23 s frente a unos 17,6 s con Qibo.
- `src/variational_training.py`: GD, Adam (igual a `torch.optim.Adam`, comprobado en prueba), SPSA y optimizador secuencial tipo Rotosolve/NFT. Este último reconstruye exactamente cada valor esperado como polinomio trigonométrico de grado `R` (número de apariciones del peso compartido: 3 en la capa 1 y 1 en la capa 2) con `2R+1` evaluaciones y minimiza el MSE en una rejilla fina. Checkpoint por pérdida de validation con el paso 0 como candidato; API sin test; contabilidad de circuitos de optimización y de evaluación por separado.
- `experiments/run_variational_benchmark.py`: varias semillas de inicialización; test una sola vez tras el checkpoint, más un diagnóstico exacto sin ruido del mismo checkpoint, nunca usado para seleccionar; `--screening` para ajustar hiperparámetros sin tocar test; baselines de clase mayoritaria y regresión logística; huellas SHA-256 de las particiones; procedencia con hash del diff y de los archivos no versionados; directorio de salida nuevo y protección de `results/initial-hybrid-adam/`.
- `experiments/analyze_variational_benchmark.py`: media, sd, mediana, IC95 % bootstrap sobre semillas, diferencias pareadas frente a una referencia (Wilcoxon solo con n ≥ 6), curvas de validation y aviso de no concluyente con n < 5.

**Validación:** `qml_env\Scripts\python.exe -B -m unittest discover -s tests` → `Ran 124 tests — OK` sobre el árbol de trabajo descrito (basado en `bc877bd`). `git diff --check` sin errores (solo avisos LF/CRLF). Se hizo una prueba de humo en memoria de los cuatro optimizadores en Breast Cancer (30 pasos, exacto, sin persistir resultados); no constituye evaluación y sus cifras no deben citarse.

**Pendiente:** ejecutar el protocolo variacional propuesto en `docs/experimental-protocol.md` (fase de ajuste con `--screening`, después confirmación con test una vez), solo con autorización; decisión del tutor sobre la regla y la rejilla QGD; política U0 con el ruido corregido; bibliografía verificada para SPSA, Adam y Rotosolve/NFT.

## 31. Fase A del benchmark variacional: ajuste sin test (12 de noviembre de 2026)

**Estado — Ejecutado (ajuste sobre validation); no es evaluación de rendimiento.** Con autorización del responsable se ejecutó la fase A del protocolo propuesto (`docs/experimental-protocol.md`, sección final) sobre el árbol de trabajo de la sección 30. Hash del diff sin commit: `de51dbcf89d418e91b063360751e10f90594896c21296757113fef4942513c6c`. 10 invocaciones × 2 codificaciones × 3 semillas = 60 entrenamientos en Breast Cancer, simulación exacta, 60 pasos, `--screening` (test no evaluado). Todas terminaron con `EXIT_CODE=0`. Los resultados, logs y análisis están en `results/variational/A-tuning-bc-exact/` (ver su `README.md`).

**Selección según la regla fijada (menor media de la mejor pérdida de validation):** GD `lr=0.5` (0,4585), Adam `lr=0.1` (0,4257), SPSA `a=0.4` (0,5211, en el borde de la rejilla) y secuencial sin hiperparámetros (0,4235). Las diferencias entre los dos mejores valores de GD y de Adam son mínimas con n = 3. Varias condiciones siguen mejorando en el paso 60.

**Decisiones pendientes antes de la fase B:** ampliar la rejilla de SPSA (`a ∈ {0.8, 1.6}`), también sin test; confirmar los valores elegidos; autorizar la fase B (8 semillas nuevas, 100 pasos, test una vez; exacto, 1000 shots y 1000 shots con ruido).

**Ampliación de SPSA (12 de noviembre de 2026, sin test):** se añadieron `a=0.8` y `a=1.6` con la misma configuración; ambas invocaciones terminaron con `EXIT_CODE=0`. Medias de la mejor pérdida de validation: 0,4734 (`a=0.8`) y 0,4565 (`a=1.6`). Según la regla, SPSA queda en `a=1.6`, otra vez en el borde de la rejilla: en angular el mejor valor es 0.8 y en fase 1.6. Todo apunta a que SPSA está limitado por el número de pasos, por lo que la fase B debe incluir un bloque con presupuesto común de circuitos de optimización. Selección final de la fase A: GD `lr=0.5`, Adam `lr=0.1`, SPSA `a=1.6`/`c=0.1` y secuencial. Análisis conjunto (72 entrenamientos) en `results/variational/A-tuning-bc-exact/analysis-v2.md`. Entre ambas tandas solo cambió documentación.

## 32. Fase B del benchmark variacional: confirmación con test una vez (12 de noviembre de 2026)

**Estado: evaluado en simulación** (línea variacional/híbrida, no QGD). Diseño pre-registrado antes de ejecutar en `results/variational/B-confirm-bc/README.md`:

- Hiperparámetros de la fase A: GD `lr=0.5`, Adam `lr=0.1`, SPSA `a=1.6`/`c=0.1`/`A=6`, y secuencial.
- 8 semillas de inicialización nuevas (19–47), semilla de ejecución 101, Breast Cancer 398/85/86 y codificaciones angular y fase.
- Bloques: B1 exacto; B2 1000 shots; B3 1000 shots con `p=0.001` y error de lectura 0.02 (los tres con 100 pasos); B4 con presupuesto común de 1 313 400 circuitos de optimización para SPSA y secuencial.
- Checkpoint por validation y test evaluado una vez.

Las 28 invocaciones (224 entrenamientos) terminaron con `EXIT_CODE=0`. Las de B3 sin SPSA tardaron 3,3–4,1 h cada una.

**Procedencia:** revisión `bc877bd` con árbol sucio y hash del diff `035098290b95…`. Respecto a la fase A cambiaron `src/fast_qcnn.py`, con un refactor de rendimiento de las puertas de un qubit (`einsum` → 2×2 explícitas), y el runner, con la opción `--spsa-stability`. `tests.test_fast_qcnn` y `tests.test_variational_training` (21 pruebas, equivalencia con Qibo < 1e-10) pasaron con ese código el 12 de noviembre de 2026.

**Resultados** (accuracy de test, media sobre 8 semillas; tablas completas con IC en `results/variational/B-confirm-bc/README.md` y `*-analysis.md`):

- Baselines en test: clase mayoritaria 0,6279; regresión logística 0,9070.
- Rango de la QCNN: 0,8459–0,9186. Mejor condición: Adam angular exacto, 0,9186, igual en las 8 semillas; está un caso por encima de la regresión logística, lo que no es una diferencia afirmable.
- GD, Adam y secuencial: sin diferencias afirmables frente a Adam (≤ 1 caso de test; Wilcoxon ≥ 0,0625; 26 comparaciones sin corregir).
- SPSA con 100 pasos, fase: −0,0392 frente a Adam (IC [−0,0494, −0,0276], 8/8 semillas, p=0,0078). Con presupuesto común (B4): −0,0160 (p=0,25). En angular: −0,0029.
- Coste hasta el checkpoint: el secuencial necesita unas 23 veces menos circuitos que Adam en fase (29 850 frente a 691 177) y unas 3,7 veces menos en angular, con la misma accuracy de test. Es una cifra *a posteriori*, que requiere un criterio de parada.
- Codificación: la angular supera a la de fase en las 13 combinaciones (1,3–6,4 puntos), observación descriptiva.
- Shots y ruido de sensibilidad: cambian poco la accuracy de test (Adam angular 0,9186 / 0,9099 / 0,9099).

**Desviaciones respecto al pre-registro:**

- El secuencial cuesta 15 920 circuitos por paso, más que GD/Adam (13 134); en B4 se detuvo en el paso 83, con su checkpoint idéntico al de B1.
- El presupuesto se comprueba tras cada paso, así que el secuencial lo superó en un 0,6 %.
- SPSA mantuvo `A=6` con 1650 pasos.

**Limitaciones:** un dataset, una partición, 86 casos de test, n = 8, una semilla de ejecución, simulación en CPU y ruido no calibrado. No hay QPU.

**Pendiente:** decidir si la memoria adopta la línea variacional como método principal; si se repite con otra partición o con Iris; si se añade patience al secuencial para medir el ahorro real; y la aceptación del tutor.

## 33. Replicación de la fase B en Iris binario (12 de noviembre de 2026)

**Estado: evaluado en simulación** (línea variacional, no QGD). Pre-registro en `results/variational/B-confirm-iris/README.md`, escrito antes de ejecutar:

- Mismo diseño que la sección 32 sobre Iris setosa/versicolor (partición 70/15/15 con semilla 42, sin PCA).
- Hiperparámetros transferidos de Breast Cancer sin reajuste.
- Mismas 8 semillas.
- Bloques I1–I4; I4 con un presupuesto de 231 000 circuitos.

Las 28 invocaciones (224 entrenamientos) terminaron con `EXIT_CODE=0`; I3 tardó 25–33 min por invocación. **Procedencia:** el código no versionado es idéntico al de la sección 32 (mismos hashes) y no se editó código versionado; el hash del diff (`1916248db836…`) solo difiere por la documentación.

**Resultados** (test con 15 casos, 1 caso = 6,7 puntos; detalle en el README y en `*-analysis.md`):

- Baselines: clase mayoritaria 0,467; regresión logística 1,000.
- La QCNN obtiene 0,858–1,000. Solo GD angular exacto llega a 1,000 (15/15 en las 8 semillas); el resto queda por debajo de la regresión logística. La pérdida de validation está en 0,27–0,51 en un problema linealmente separable, lo que indica una capacidad de ajuste limitada del modelo.
- **No se cumplió el efecto techo esperado.**
- GD angular supera a Adam angular en I1–I3: +0,117 (p = 0,016–0,031; MSE de test 0,28 frente a 0,41) con la misma pérdida de validation (0,3378 frente a 0,3379). No estaba pre-especificado, son 20 comparaciones sin corregir y no se repite en fase; se registra como observación a verificar.
- El secuencial queda igual o por encima de Adam en todas las condiciones (solo I2 angular con p < 0,05). Llega al checkpoint con unas 12 veces menos circuitos en fase y unas 2,1 veces menos en angular.
- SPSA es comparable a Adam; el presupuesto común no cambia nada.
- No hay un patrón consistente entre codificaciones.
- Contraste cualitativo con M5 Iris (QGD, 0,333–0,467): la línea variacional sí aprende el problema.

**Síntesis con Breast Cancer:**

- En ambos datasets la QCNN supera con claridad a la clase mayoritaria, queda a la altura de la regresión logística o por debajo, y el secuencial es el más eficiente en circuitos.
- El orden de optimizadores y codificaciones cambia entre datasets. No hay un optimizador consistentemente mejor.

**Limitaciones:** 15 casos de test y 15 de validation; una partición; n = 8; hiperparámetros no ajustados para Iris; simulación; sin QPU.

**Pendiente:** repetir con varias particiones (semillas de dataset) para separar el efecto del optimizador del de la partición; decidir qué línea adopta la memoria; aceptación del tutor.

## 34. Fase C: robustez frente a la partición y patience (12 de noviembre de 2026)

**Estado: evaluado en simulación exacta** (línea variacional, no QGD). Pre-registro y resultados en `results/variational/C-partitions/README.md`; tablas derivadas en `analysis.md`/`analysis.json` (principal, n = 10) y `analysis-with-42.*` (sensibilidad, n = 11).

**Diseño:**
- Semillas de dataset 1–10, nuevas. Breast Cancer (PCA 4) e Iris binario.
- 4 optimizadores × 2 codificaciones × 8 semillas de inicialización; simulación exacta; 100 pasos.
- Hiperparámetros de la fase A, sin reajuste.
- Unidad de análisis: la partición. Holm por dataset sobre 6 comparaciones frente a Adam; O1–O4 con Holm en bloque.
- Patience P ∈ {5, 10, 20} reconstruida a posteriori.

**Ejecución y procedencia:**
- 160/160 invocaciones con `EXIT_CODE=0` (1280 entrenamientos).
- Las 160 comparten el hash del diff `c1ddf4ac9293…` y el mismo código no versionado que las fases B. El hash solo cambia respecto a Iris B por ediciones de documentación: ningún `.py` se modificó después de las 11:27.
- `experiments/analyze_partitions.py` y `tests/test_partition_analysis.py` se añadieron después de la ejecución.
- **Validado:** 24 pruebas OK (`tests.test_partition_analysis`, `tests.test_variational_training` y `tests.test_fast_qcnn`), incluida la equivalencia de la patience reconstruida con ejecuciones reales con `patience=P`.
- El análisis reproduce las métricas de test almacenadas con error 0.
- **Desviación:** Holm sobre 7 contrastes (O4 por dataset y codificación) en lugar de los «4» del texto. Las p ajustadas de O1–O3 no cambian.

**Resultados (accuracy de test, media sobre particiones):**
- **Breast Cancer:**
  - Angular: 0,904–0,911. Fase: 0,853–0,874.
  - Logística 0,937 ± 0,018; mayoritaria 0,628.
- **Iris:**
  - Angular: 0,881–0,928. Fase: 0,817–0,855.
  - Logística 1,000 en las 10 particiones; mayoritaria 0,500.
- **Frente a Adam, ninguna diferencia es significativa tras Holm en ningún dataset.**
  - Sin corregir, SPSA queda por debajo en Breast Cancer (−0,008 y −0,021; Holm p = 0,094 y 0,098).
  - En Iris todos los IC cruzan 0. La dispersión entre particiones (sd 0,06–0,14) supera las diferencias entre optimizadores.
- **O1, GD angular > Adam en Iris: no se replica** (+0,003 [−0,038, 0,040], p = 0,84). Era propia de la partición 42.
- **O2 y O3 mantienen la dirección pero no son significativas tras Holm:**
  - O2 (Breast Cancer, SPSA fase < Adam fase): −0,021, Holm p = 0,059.
  - O3 (Breast Cancer, angular > fase con Adam): +0,037, Holm p = 0,074.
  - Con la partición 42 (n = 11) quedan en 0,029 y 0,049, pero esa partición sirvió para ajustar los hiperparámetros.
- **O4 se replica:** el secuencial llega al checkpoint con menos circuitos que Adam en las 40 combinaciones de partición, dataset y codificación (Holm p = 0,014 en los cuatro casos). La razón de medias va de 3,2 a 9,4.
- **QCNN − regresión logística:** negativa en ambos datasets.
  - Breast Cancer: −0,026 a −0,084; 0–1 de 10 particiones alcanzan a la logística.
  - Iris: −0,073 a −0,183.
  - La partición 42 era favorable a la QCNN en Breast Cancer.
- **Codificación (descriptivo):** la angular supera en media a la de fase con los cuatro optimizadores en ambos datasets.
- **Patience:**
  - Secuencial con P = 10: para con el 14–19 % de sus circuitos de 100 pasos, con una diferencia de accuracy de test entre −0,006 y 0.
  - Adam con P = 10: pierde hasta 0,032 (Iris angular).
  - Con la misma regla P = 10, el secuencial consume 1,2–2,2 veces menos circuitos que Adam hasta parar. Es una ventaja menor que la de O4, que mide circuitos hasta el mejor checkpoint.

**Conclusión:**
- Las diferencias de accuracy entre optimizadores de las fases B dependían de la partición.
- Lo robusto es:
  - el ahorro de circuitos del optimizador secuencial;
  - que la QCNN supera a la clase mayoritaria pero queda por debajo de la regresión logística con las mismas 4 características.
- La síntesis «a la altura de la logística» de las secciones 32–33 queda sustituida por esta.

**Limitaciones:** las particiones comparten muestras; 15 casos de test en Iris; hiperparámetros ajustados en la partición 42 de Breast Cancer; solo simulación exacta; sin QPU.

**Pendiente:** decidir qué línea adopta la memoria y qué resultados son oficiales (resumen para la tutoría en `docs/tutor-briefing-2026-11-12.md`); aceptación del tutor.

## 35. Plan BSC, fase 1: preparación para hardware sin acceso (20 de noviembre de 2026)

**Estado: implementado y validado en simulación; sin acceso al BSC ni ejecución en hardware.** Plan y entregables en `docs/bsc/README.md`.

**Contexto:**
- Se propone ejecutar la línea variacional en MareNostrum5-Ona (BSC).
- Según la guía de acceso de la RES (v3.3), son dos chips superconductores (20 y 35 qubits), con flujos basados en Qibo y Qililab.
- Los trabajos en la partición cuántica deben usar el chip; las simulaciones van a MN5-GPP o MN5-ACC.
- La solicitud pide qubits, profundidad, shots, puertas y duración.

**Implementado:**
- `src/hardware_cost.py`: coste en circuitos y modelos de tiempo supuestos.
- `src/transpilation.py`: layout, SWAPs y puertas nativas `{RX, RY, RZ, CZ}`. Es propio porque Qibo 0.1.11 no incluye transpilador.
- `src/hardware_execution.py`: ejecución por lotes; `HardwareMockExecutor`, un simulador con ruido local y error de lectura que solo acepta puertas nativas acopladas; calibración y mitigación de lectura; y `QililabExecutor` como esqueleto no funcional.
- `experiments/run_hardware_inference.py`, `experiments/estimate_hardware_cost.py`, `experiments/make_variational_jobs.py` y los scripts de `slurm/`, con marcadores `<...>`.

**Validado:**
- `tests/test_hardware_preparation.py` (10 pruebas) junto con `test_circuit_execution`, `test_variational_training`, `test_fast_qcnn` y `test_partition_analysis`: 47 OK sobre el árbol sucio basado en `25a0e69`.
- Las descomposiciones nativas son exactas (H, CNOT y SWAP, hasta fase global).
- La distribución medida de la QCNN se conserva con error < 1e-10 en 6 topologías.
- La mitigación de lectura recupera el valor esperado.
- La inferencia en seco reproduce la accuracy exacta guardada.

**Datos técnicos (`docs/bsc/cost-estimates.md`):**
- 4 qubits lógicos.
- Profundidad lógica de 25–26 con 11 CNOT.
- Profundidad nativa en topologías genéricas: 26–38 (0–2 SWAPs); 65–68 en estrella (6 SWAPs).
- La inferencia de 8 checkpoints cuesta 248 circuitos en Iris y 1376 en Breast Cancer.
- Entrenar con Adam en el chip no es viable: 1,3 millones de circuitos en Breast Cancer.

**Limitaciones:**
- Las topologías, las puertas nativas, el modelo de ruido del mock y los tiempos con lotes son supuestos.
- No hay API de Qililab verificada.
- Las páginas de usuario del BSC no se pudieron leer de forma automática.

**Pendiente:** fase 0 (decisión del tutor y solicitud RES) y fase 2, que requiere acceso.

## 36. Revisión global antes del push (20 de noviembre de 2026)

Revisión de los commits `25a0e69`, `52ce86c` y `b9499d0`, que aún no estaban en `origin/main`.

**Validado sobre el árbol basado en `b9499d0`:**
- **Suite completa:** `qml_env/Scripts/python.exe -B -m unittest discover -s tests`, 138 pruebas OK. Son las 124 anteriores, 3 de la fase C y 11 de la preparación BSC.
- `compileall` y `git diff --check`: OK.
- `experiments/make_variational_jobs.py` reproduce exactamente los 160 comandos de la fase C registrados en sus manifiestos.
- Las figuras regeneradas son idénticas byte a byte y las tablas LaTeX coinciden con las del commit.

**Correcciones:**
- `run_hardware_inference.py`: para checkpoints entrenados con shots o ruido, la comparación con el valor guardado usaba la accuracy medida. Ahora usa `test.exact_noiseless_diagnostic`. Se comprobó con un checkpoint de I2.
- `hardware_cost.training_cost`: no contaba la evaluación de la pérdida de train, que por defecto se hace en cada paso (`evaluate_train_every=1`). Se añade el parámetro `train_evaluation_every`; los escenarios de hardware la excluyen y lo dicen explícitamente. Una prueba nueva compara el estimador con los circuitos que cuenta un entrenamiento real para los cuatro optimizadores.
- `plot_variational_report.py`: los PDF y PNG ya no guardan la fecha de creación, así que son reproducibles. Se eliminó un `replace` sin efecto.
- `slurm/README.md`: Slurm no crea el directorio de logs, hay que crearlo antes de `sbatch`.

**Documentación:**
- `docs/experimental-protocol.md` decía que el benchmark variacional no se había ejecutado. Ahora remite a las fases A–C y añade el protocolo propuesto de inferencia en hardware (H1).
- `AGENTS.md` actualiza el conteo de pruebas y añade al mapa `docs/reports/`, `docs/bsc/` y el resumen para la tutoría, además de una limitación sobre la preparación BSC.
- `README.md`, `docs/bsc/README.md` y el resumen para la tutoría (Markdown y PDF) actualizan el conteo de pruebas.

## 37. Hallazgo: cono de luz de la QCNN, solo 3 características y 5 pesos efectivos (24 de noviembre de 2026)

**Estado: validado numéricamente** con `experiments/diagnose_light_cone.py` (40 entradas y pesos aleatorios por codificación, semilla 2026). Detalle en `results/diagnostics/light-cone/README.md`.

**Resultado, igual con ambas codificaciones:**
- La salida ⟨Z⟩ del qubit 0 no depende de la característica x3 ni de los pesos w1, w2 y w3 de la capa 2.
- Solo 7 de las 16 apariciones de pesos contribuyen al gradiente.
- El simulador rápido y el constructor de Qibo coinciden (≤ 7e-16).

**Causa:** la convolución termina con `CNOT(derecha → izquierda)` y el pooling aplica `CNOT(descartado → conservado)`. Cuando coinciden, la puerta se repite y se anula (CNOT² = I).
- Ocurre con `CNOT(3,2)` en la capa 1 y con `CNOT(2,0)` en la capa 2.
- Tras la cancelación, la capa 2 se reduce a `RY(w0)` sobre el qubit 0, y el par (2,3) de la capa 1 queda fuera del cono de luz de la medida.

**Alcance:**
- Afecta a todas las rutas: híbrida (`src/hybrid_model.py` usa `qcnn_engine`), QGD y variacional.
- Los resultados evaluados siguen siendo válidos para este circuito, pero describen un modelo con 3 características y 5 parámetros efectivos.
- Que esto explique la distancia a la regresión logística es una hipótesis no contrastada.

**Consecuencias de coste** (no implementadas): 15 circuitos por muestra en lugar de 33 con parameter-shift; 19 en lugar de 40 con el optimizador secuencial; un circuito efectivo de 3 qubits para hardware.

**Pendiente:** decisión de la tutoría sobre si corregir la arquitectura antes de la memoria y de la solicitud RES. Una corrección, por ejemplo un pooling con rotación controlada parametrizada, cambia el modelo y obliga a repetir la fase C (unas 7,5 h de CPU en exacto).

## 38. Interfaz de la plataforma: QML Workbench (PySide6, MVC, flujos de nodos) (25 de noviembre de 2026)

**Estado: implementado y validado.** Detalle en `docs/workbench/README.md`.

**Decisiones de diseño (acordadas con el responsable):**
- Interfaz de escritorio con PySide6, basada en flujos de nodos al estilo de Orange y con patrón MVC.
- Los proyectos parten de **plantillas** que son flujos ordinarios y editables, para admitir en el futuro nodos que no encajen en el flujo lineal.
- **Dependencia nueva aprobada por el responsable:** PySide6 6.12.0 (instalada en `qml_env` y añadida a `requirements.txt`).

**Implementado:**
- **Modelo sin Qt** (`src/workbench/model/`):
  - grafo con puertos tipados, validación de conexiones y ciclos;
  - esquemas de parámetros declarativos (visibilidad condicional y esquema dinámico según el algoritmo);
  - registros de nodos y de algoritmos;
  - motor con caché por firma (tipo, parámetros y firmas aguas arriba) e invalidación selectiva;
  - persistencia `*.qmlflow`, plantillas y un ejecutor sin interfaz (`python -m src.workbench.run`).
- **Nodos:** Dataset (Iris binario, Breast Cancer, CSV), QML (algoritmo, porcentajes de partición, semilla, reducción e hiperparámetros), Procesado de resultados (métricas, baselines y curvas) y Resultados (pantalla y exportación JSON/CSV).
- **Algoritmo:** QCNN variacional, que envuelve `variational_training` y `fast_qcnn` con las mismas semillas y flujos aleatorios que el benchmark.
- **Controlador sin Qt**, con eventos, ejecución en un hilo y cancelación.
- **Vista PySide6:** lienzo con arrastre de conexiones, paleta, formularios generados del esquema, registro, progreso por nodo y ventana de resultados con métricas, curvas (matplotlib), matrices de confusión y configuración.
- **Cambio compatible en `train_variational_qcnn`:** `callback` opcional para progreso y cancelación (`stop_reason="cancelled"`), sin alterar el flujo aleatorio. Una prueba lo verifica.

**Validado:**
- `tests/test_workbench.py`, 16 pruebas: parámetros, grafo, ramificación, persistencia, plantillas, caché e invalidación, errores, controlador, cancelación, callback, prueba de humo de la ventana (Qt `offscreen`) e interacción del lienzo con ratón simulado.
- **Reproducción de la fase C:**
  - las particiones son idénticas a `load_partitions` en Iris y Breast Cancer;
  - Iris (partición 1, Adam, angular) y Breast Cancer (partición 3, secuencial, fase) reproducen el paso del checkpoint, la pérdida de validation y la accuracy de test;
  - los pesos que influyen coinciden. Los pesos w2–w3 de la capa 2 del secuencial difieren, porque no influyen en la salida (sección 37) y su desempate depende del orden de las sumas en coma flotante.
- **Suite completa:** 157 pruebas OK. `compileall` y `git diff --check`: OK.

**Limitaciones:**
- Solo hay un algoritmo, y lo afecta el hallazgo de la sección 37.
- Solo simulación: el BSC no está conectado al nodo QML.
- Clasificación binaria; sin deshacer ni nodos de preprocesado o comparación.
- La vista se ha probado con la plataforma `offscreen`, sin pruebas de usabilidad.

**Actualización (25-nov):** la vista se rediseñó con la composición del IBM Quantum Composer (solo diseño): paleta Carbon con tema oscuro/claro, barra superior con botón principal «Ejecutar flujo», panel de fichas de nodos, lienzo con barra de herramientas y cuadrícula, panel derecho «Parámetros»/«Proyecto (.qmlflow)» y paneles inferiores de resultados en vivo. Solo cambia la vista; el modelo y el controlador no se tocan. Suite completa: 157 pruebas OK.

**Actualización (25-nov, refinado):** fuente Bahnschrift (interfaz y gráficas) y Cascadia Code (código y registro); menú Ver para mostrar u ocultar y configurar los paneles; clic derecho en los paneles inferiores para limpiar métricas y gráficas. Corrección de la exportación: los cambios del formulario no se aplicaban si no se pulsaba «Aplicar» (ahora se aplican al momento); el CSV pasa a formato de Excel en español con métricas y baselines; el JSON añade predicciones por muestra; las rutas se resuelven y se muestran completas. Suite completa: 158 pruebas OK.

## 39. Alineación de `main` con CPython 3.10.13 (25 de noviembre de 2026)

**Estado: implementado; validación en CPython 3.10 pendiente.**

**Decisión:** se priorizan en `requirements.txt` los pins de `origin/python3.10-variation` (objetivo CPython 3.10.13) y se añade únicamente `PySide6==6.12.0` para conservar la interfaz Workbench. `scikit-learn` queda fijado en 1.6.1, como en la rama. El README documenta la creación de un entorno separado `.venv-py310`.

**Auditoría de código:** los módulos locales de Workbench y el cambio de callback de entrenamiento usan sintaxis de Python 3.10; no se encontró uso de APIs de Python 3.11+ en las rutas revisadas. Los archivos Python locales y los archivos Python modificados por la rama pasaron un análisis AST con `feature_version=(3, 10)`. La rama añade anotaciones futuras en los módulos compartidos y su adaptador Qililab carga la dependencia externa solo al ejecutar; no se encontró conflicto de API con los usos de Workbench.

**Validado en el entorno local Python 3.14.3, no en Python 3.10:**
- `qml_env\Scripts\python.exe -m unittest discover -s tests -p test_workbench.py -v`: 17 pruebas OK.
- `qml_env\Scripts\python.exe -m unittest discover -s tests -p test_variational_training.py -v`: 13 pruebas OK.
- `qml_env\Scripts\python.exe -m unittest discover -s tests -p test_hardware_preparation.py -v`: 14 pruebas OK.
- Comparación del manifiesto: todos los pins de la rama se conservan; el único requisito adicional es PySide6 6.12.0. El árbol de trabajo y la rama solo coinciden en la ruta `requirements.txt`; `git diff --check` no detectó errores.

**Pendiente:** este entorno no tiene CPython 3.10.13; no se instalaron dependencias ni se ejecutó la suite completa en esta comprobación. Tampoco se ejecutó `git merge`, commit ni push. La compatibilidad de runtime con la versión objetivo requiere instalar el manifiesto en `.venv-py310` y ejecutar pruebas allí. La sección 38 contiene conteos previos contradictorios de 157 y 158 pruebas completas; no se reconcilian en esta tarea.

**Actualización (25-nov, pulido visual):** paleta propia (fondos grafito, azul #5B8CFF como acción principal y fichas cian, violeta, ámbar y verde por categoría, aplicadas también a puertos y gráficas); botones con texto y borde visibles, estados hover, pulsado y activo; nodos más grandes, plantilla más espaciada, paleta de nodos en filas con nombre y descripción, y selector de tema sincronizado. Solo cambia la vista. Pruebas de la Workbench OK.

## 40. Arquitecturas QCNN alternativas: pooling corregido y ansatz de Qibo (26 de noviembre de 2026)

**Estado: implementado y validado unitariamente; no evaluado.** Tras el merge `b5abe03` (rama de ejecución real en `main`), se aborda el hallazgo de la sección 37 sin alterar el circuito `v1`, que sigue respaldando las fases A-C.

**Implementado:**
- `src/qcnn_architectures.py` describe cada arquitectura como un programa de puertas con pesos `(capas, pesos por capa)` compartidos por todos los pares de una capa:
  - `v1`: el circuito original, sin cambios (8 pesos, 16 apariciones, 11 CNOT, lectura en el qubit 0).
  - `v1-param-pool`: la misma convolución con el pooling `RY(a) superviviente · RY(b) descartado · CNOT(descartado, superviviente) · RY(−a) superviviente`, que es la versión mínima, con una CNOT, del pooling de Qibo (12 pesos, 25 apariciones, 11 CNOT).
  - `qibo`: el ansatz de `qibo.models.QuantumCNN` con el ansatz de dos qubits por defecto, transcrito del código fuente de la rama `main` de Qibo (la clase no existe en Qibo 0.1.11). Convolución de 15 parámetros `R R RZZ RYY RXX R R` con `R = RX RY RZ`, sobre los pares `(0,1),(2,3)` y el anillo `(1,2),(3,0)` (una sola pasada con dos qubits activos), y pooling de 6 parámetros `R(sumidero) R(fuente) CNOT(fuente, sumidero) R(sumidero)⁻¹` de la primera a la segunda mitad de los qubits activos. Lectura en el qubit 3; 42 pesos, 102 apariciones y 3 CNOT.
  - **Diferencias deliberadas con la clase de Qibo:** sin sesgo entrenable, con nuestra codificación (angular o de fase) en lugar de un estado inicial y entrenado con nuestros optimizadores (MSE sobre etiquetas −1/+1) en lugar de `qibo.optimizers`.
- El simulador `AnsatzQCNN` reutiliza `FastQCNN` (estado puro, o matriz de densidad con ruido depolarizante local tras cada puerta y error de lectura) y añade rotaciones de dos qubits. `build_qibo_circuit` y `qibo_expectation` construyen el circuito Qibo de referencia, que es también la vía hacia el hardware.
- `src/fast_qcnn.py` extrae la codificación y la medida a métodos auxiliares (`_encode` y `_measure_z`) sin cambiar los resultados.
- En `src/variational_training.py`:
  - `AnsatzEvaluator` entrena cualquier arquitectura (parameter-shift por aparición con su coeficiente ±1);
  - el bucle acepta la forma de pesos del evaluador;
  - el optimizador secuencial usa el grado estructural de cada peso y omite los pesos de grado 0.

  `FastEvaluator` y `v1` no cambian.
- Workbench: parámetro «Arquitectura» en el nodo QML (`v1` por defecto, de modo que las plantillas y la paridad con la fase C se mantienen). El estado del modelo exportado incluye el resumen de la arquitectura.
- `experiments/diagnose_light_cone.py` acepta `--architecture`. Para `v1` hace el mismo análisis que antes; para las demás, el análisis equivalente sobre el simulador genérico contrastado con Qibo.

**Validado:**
- `tests/test_qcnn_architectures.py`, 14 pruebas:
  - estructura y disposición de Qibo;
  - `v1` genérico idéntico a `FastQCNN`, exacto y con ruido;
  - las tres arquitecturas coinciden con Qibo en las dos codificaciones;
  - cono de luz;
  - `AnsatzEvaluator("v1")` da los mismos pesos y circuitos que `FastEvaluator` con Adam, SPSA y secuencial y con shots;
  - gradiente parameter-shift igual a diferencias finitas (≤ 1e-6);
  - el barrido secuencial exacto no aumenta la pérdida.
- Prueba nueva en `tests/test_workbench.py` con las tres arquitecturas.
- Suite completa: 176 pruebas OK con Qt `offscreen` (Python 3.14.3; no se ha validado en CPython 3.10). `compileall` y `git diff --check`: OK.
- Diagnóstico del cono de luz (40 muestras por codificación, semilla 2026):

| | `v1` | `v1-param-pool` | `qibo` |
|---|---|---|---|
| Características con influencia | 3 de 4 (x3 no) | 4 de 4 | 4 de 4 |
| Pesos con influencia | 5 de 8 | 12 de 12 | 40 de 42 |
| Apariciones con gradiente | 7 de 16 | 25 de 25 | 99 de 102 |
| Circuitos por muestra, parameter-shift | 33 | 51 | 205 |
| Circuitos por muestra, secuencial | 40 | 62 | 246 |
| CNOT por circuito | 11 | 11 | 3 |

  Evidencia: `results/diagnostics/light-cone-v1-param-pool/` y `results/diagnostics/light-cone-qibo/`.
- **Hallazgo menor en el ansatz de Qibo:** el último parámetro del pooling (`pool5`, la `RZ` del qubit fuente justo antes de la CNOT) no influye en la salida en ninguna capa. `RZ` es diagonal y conmuta con el control de la CNOT, y el qubit fuente se descarta después. Son 2 de 42 pesos redundantes, que no afectan a la corrección.

**No evaluado:** la única ejecución de cada arquitectura fue una comprobación de funcionamiento en la plantilla del Workbench: Iris, partición 42, secuencial, 20 pasos y una semilla. No es una comparación. El ansatz de Qibo tarda unas 15 veces más por paso. La comparación de las tres arquitecturas con el protocolo pre-registrado de la fase C (particiones nuevas, test una vez y Holm) sigue pendiente de la tutoría (decisión 6). Tampoco se han preparado las arquitecturas nuevas para el transpilador ni para el adaptador Qililab: `hardware_cost`, `transpilation` y `run_hardware_inference` siguen asumiendo `v1`.

## 41. Auditoría integral, corrección de la integración Qililab y sincronización documental (27 de noviembre de 2026)

**Estado: implementado y validado unitariamente en el entorno local (Python 3.14.3); validación en CPython 3.10.13 y en hardware QPU pendiente.**

Tras el merge `b5abe03` (*Merge rama de ejecución real (Python 3.10.13, Qililab)*, que integró `src/qililab_adapter.py`, `experiments/run_qililab_smoke.py` y `docs/bsc/pilot-execution.md`) y los cambios sin confirmar de la sección 40 (`src/qcnn_architectures.py`), una auditoría completa detectó tres defectos en la ruta Qililab y desincronizaciones documentales:

**Correcciones de código:**
- `src/qililab_adapter.py`:
  - `_normalize_counts` ahora omite entradas con conteo `0` (evitando el rechazo de `validate_counts`, que exige `count >= 1`) y convierte explícitamente los conteos a `int` nativo (evitando fallos de serialización con `np.int64`); se eliminó el `if/elif/else` redundante.
  - `execute_batch` valida ahora que todos los qubits usados por las puertas del circuito pertenecen a `physical_qubits` en lugar de exigir `nqubits <= len(physical_qubits)`, corrigiendo el fallo inmediato de `experiments/run_qililab_smoke.py` para cualquier qubit físico distinto de `0` (p. ej. `--physical-qubits 4` o `4,5`).
- `src/transpilation.py` y `experiments/run_hardware_inference.py`:
  - `transpile(..., compact=True)` incorpora `compact=False` para emitir circuitos directamente sobre los índices físicos reales (`Circuit(max(used) + 1)`) sin compactar a `0..len(used)-1`.
  - `run_hardware_inference.py` usa `compact=True` con `mock` y `compact=False` con `qililab` (calibrando la lectura también sobre el índice físico real `measured_physical[0]`), asegurando coherencia entre el layout elegido y los qubits ejecutados por Qililab.
- `src/hardware_execution.py` y `experiments/run_hardware_inference.py`: actualizados los docstrings obsoletos que todavía describían `QililabExecutor` como «esqueleto no funcional».
- Mejoras menores de robustez: validación de longitud de `angles` en `build_qibo_circuit` (`src/qcnn_architectures.py`), filtrado de líneas vacías y comprobación `np.isfinite` en `load_csv` (`src/workbench/model/nodes/dataset.py`), rechazo de `bool` en `n_qubits`/`n_outputs`/`n_components` (`src/qcnn_engine.py`, `src/hybrid_model.py`, `src/datasets.py`) y corrección de docstring obsoleto en `src/qcnn_engine.py`.

**Validación (27-nov-2026, árbol sucio basado en `b5abe03`, Python 3.14.3, `QT_QPA_PLATFORM=offscreen`):**
- Añadidas 4 pruebas de regresión en `tests/test_hardware_preparation.py` (total: 21 pruebas en ese archivo): conteos con cero y `np.int64`, rechazo de circuitos fuera de `physical_qubits`, `run_qililab_smoke.main` en qubits `4` y `4,5`, y `transpile(..., compact=False)` + `run_hardware_inference.main --executor qililab` sobre `2-3,3-4,4-5` con módulo `qililab` simulado en memoria.
- `qml_env\Scripts\python.exe -B -m unittest discover -s tests -v`: **180 pruebas OK** (42,3 s).
- `qml_env\Scripts\python.exe -m compileall -q src experiments tests`: **OK**.
- **Nota de entorno:** en esta máquina están instalados Python 3.14 y 3.12 (no CPython 3.10.13); la validación de runtime en `.venv-py310` sigue pendiente.

**Sincronización documental e higiene:**
- Corregida la referencia errónea `python3.9-variation` → `python3.10-variation` en `AGENTS.md`, `README.md` y sección 39 de este log.
- Actualizados `AGENTS.md`, `README.md`, `docs/bsc/README.md`, `docs/bsc/res-application-draft.md`, `docs/workbench/README.md`, `docs/experimental-protocol.md`, `slurm/README.md`, `slurm/mn5_gpp_array.sbatch`, `docs/tutor-briefing-2026-11-12.{md,tex}`, `docs/reports/guia-fundamentos-tutoria.tex` y `docs/reports/variational-results.tex` para reflejar el estado real de `src/qililab_adapter.py`, Workbench, arquitecturas alternativas y las 180 pruebas.
- Sincronizada la configuración `.opencode/` (agentes, skills y `record-results`) con `AGENTS.md`.
- Corregidos los defectos estructurales de `memory/main.tex` y `memory/frontmatter/summary.tex` (`page.I` duplicado y `\phantomsection`) y alineados los guiones `\pending{}` de los capítulos 05–07 y Anexo A con la arquitectura real (QML Workbench PySide6 MVC, línea variacional A–C, cono de luz y plan BSC), manteniendo todos los marcadores `\pending{}` intactos.
- Añadidos `.gitattributes` (LF para código, docs y scripts Slurm), `.venv-py310/` en `.gitignore` y `results/hardware/local-pilot/README.md`; retirado el worktree obsoleto `tfg-qcnn-algorithm-development` (commit `97f0c0d`, ya contenido en `main`). El paquete externo `qml-interface-tfg-claude-handoff/` queda clasificado como instantánea histórica congelada del 12-nov (`bc877bd`).

## 42. Estimación de tiempos, cancelación dentro de la simulación, rediseño de la Workbench y validación en Python 3.10 (28 de noviembre de 2026)

**Estado: implementado y validado unitariamente sobre un árbol de trabajo sucio basado en `60d870c`, en Python 3.14.3 y en Python 3.10.11. No evaluado; sin commit.**

**Implementado:**
- **`src/runtime_estimation.py` (nuevo):** estima el tiempo de un entrenamiento sin ejecutarlo.
  - *Simulación local:* cuenta exactamente los circuitos y los lotes de cada paso según la arquitectura y el optimizador, y los combina con una microcalibración del simulador NumPy activo en la máquina (CPU, BLAS y memoria). La calibración se guarda en caché por arquitectura, número de qubits, codificación y presencia de ruido. Devuelve una horquilla, la RAM estimada y el perfil del dispositivo.
  - *Hardware (Ona):* reutiliza `src/hardware_cost.py` y marca explícitamente los tiempos de QPU como supuestos. En modo exacto toma 1000 shots como referencia.
- **`src/hardware_cost.py`:** `circuits_per_sample_step` y `training_cost` aceptan `weight_degrees` (grado estructural de cada peso), de modo que el recuento de circuitos sirve para `v1`, `v1-param-pool` y `qibo`. Sin ese argumento el resultado es el de antes. Solo lo usa `runtime_estimation`: `transpilation.py`, `run_hardware_inference.py` y `estimate_hardware_cost.py` siguen asumiendo `v1`.
- **Cancelación dentro de la simulación:**
  - `src/fast_qcnn.py` añade `SimulationCancelled` y el argumento opcional `should_cancel` en `expectations` y `expectations_from_angles`; `src/qcnn_architectures.py` hace lo mismo en `AnsatzQCNN`.
  - `src/variational_training.py` evalúa los lotes grandes en bloques de 2048 filas, lo que acota también la RAM con matriz de densidad, y propaga `should_cancel` a GD, Adam, SPSA y al optimizador secuencial.
  - Una cancelación a mitad de paso descarta ese paso y termina con `stop_reason="cancelled"`. Sin cancelación, el flujo aleatorio y los resultados no cambian.
- **Workbench, modelo y controlador (sin Qt):**
  - `estimate_dataset_size` en el nodo Dataset (Iris 100, Breast Cancer 569, CSV por número de líneas).
  - `estimate_runtime` en la interfaz de algoritmos y en la QCNN.
  - `WorkflowController.estimate_node` y el estado de cancelación en curso (`run_cancelling`, `is_cancelling`).
  - `Engine.prepare_run` y `run(..., clear_cancel=False)`, para que una cancelación pedida antes de arrancar el hilo no se pierda.
  - La QCNN muestra el tiempo restante estimado en el progreso. El estado exportado añade `estimated_seconds` y `hardware_estimate`.
- **Workbench, vista (PySide6):**
  - Pestañas para tener varios proyectos abiertos a la vez (cerrar, cerrar otros y cerrar todos).
  - Menús Archivo, Editar, Ver y Ayuda: nuevo desde plantilla, proyecto vacío, renombrar nodo, ajustar el flujo a la vista, contenido de los paneles y restablecer la disposición.
  - Panel de estimación en los parámetros del nodo QML.
  - Estado «Deteniendo» al cancelar.
  - Iconos de la barra del lienzo (`src/workbench/view/icons.py`, nuevo) y cuadrícula que se puede mostrar u ocultar.
  - La ventana de resultados muestra el coste estimado.
  - Revisión amplia de estilos.

**Validado (28-nov-2026, `QT_QPA_PLATFORM=offscreen`):**
- `tests/test_runtime_estimation.py`, 5 pruebas:
  - el recuento de circuitos coincide con entrenamientos reales en las tres arquitecturas;
  - simulación, hardware y caché de calibración;
  - formateadores;
  - con `should_cancel` devolviendo falso, el resultado es idéntico bit a bit al de referencia;
  - la cancelación a mitad de paso interrumpe antes de completar el paso.
- `tests/test_workbench.py` pasa de 18 a 22 pruebas: estimación con el Dataset conectado y desconectado, panel de estimación y estado «Deteniendo», iconos y cuadrícula, y varios proyectos (abrir, cambiar, guardar y cerrar).
- `qml_env\Scripts\python.exe -B -m unittest discover -s tests -v` (Python 3.14.3): **189 pruebas OK** (43,7 s).
- `.venv-py310\Scripts\python.exe -B -m unittest discover -s tests -v` (**Python 3.10.11**): **189 pruebas OK** (43,5 s). Es la primera ejecución completa registrada en Python 3.10.
- `compileall -q src experiments tests` en los dos entornos y `git diff --check`: OK.

**Entorno `.venv-py310`:** existe desde el 27-nov-2026, después de la redacción de la sección 41. Usa **CPython 3.10.11, no 3.10.13**, y tiene instalados todos los pins de `requirements.txt`, comprobado con `pip freeze`. No incluye `qililab`. Valida la rama 3.10 con los pins objetivo, pero no la versión de parche 3.10.13. Esto corrige las notas de las secciones 39 y 41, que daban el entorno 3.10 como inexistente.

**Limitaciones:**
- La estimación de simulación depende de la carga de la máquina durante la microcalibración.
- La estimación de hardware hereda los supuestos de `hardware_cost` (latencia por envío, tamaño de lote y tiempo por shot), sin ninguna medida en Ona.
- La vista sigue validada solo con Qt `offscreen`, sin pruebas de usabilidad.
- Si la cancelación llega antes de terminar la evaluación del paso 0, el historial queda vacío y la pérdida de validation es `NaN`.

**Actualización (28-nov, barra de proyectos y página de inicio):**
- *Problema:* al abrir, cerrar o seleccionar un proyecto, las pestañas cambiaban de ancho y recortaban el título («Clasificación Q…»). Qt las medía con la fuente del widget, pero la hoja de estilo las pintaba con otro tamaño y con la seleccionada en negrita. Además, sin proyectos, la barra vacía conservaba su ancho y el botón «+» se desplazaba a la derecha. La «×» de cerrar no se veía en el tema claro.
- *Corrección:*
  - `ProjectTabBar` (en `src/workbench/view/main_window.py`) mide cada pestaña con la fuente en negrita y la limita a 120–260 px con altura fija, y se oculta cuando no hay pestañas.
  - La «×» es ahora un botón propio con icono vectorial que sigue el tema (`close` en `icons.py`).
  - `style.py` deja de fijar `font-size` y `max-width` en las pestañas.
- *Página de inicio sin proyectos:*
  - sustituye la tarjeta pequeña (cuyo botón principal se cortaba) por una columna con explicación, tres tarjetas de acción (nuevo desde plantilla, proyecto vacío y abrir) con sus atajos, la lista de plantillas disponibles y una línea de atajos;
  - mientras no hay proyecto se ocultan la barra del lienzo y los paneles de resultados, y al abrir uno se restauran las preferencias del menú *Ver*;
  - `panels.py` tolera dibujar las gráficas con el panel oculto (antes `tight_layout` lanzaba `LinAlgError`).
- *Validado:* prueba nueva `test_project_tabs_keep_stable_sizes_and_start_page_fills_workspace` (`tests/test_workbench.py`, 23 pruebas). Suite completa **190 pruebas OK** con Qt `offscreen` en Python 3.14.3 y en Python 3.10.11. `compileall` y `git diff --check`: OK. También se revisaron capturas fuera de pantalla con las fuentes reales de Windows en los temas oscuro y claro.

## 43. Ejecutable de Windows de la Workbench (28 de noviembre de 2026)

**Estado: implementado y validado manualmente en esta máquina. No hay instalador; sin commit.**

**Implementado:**
- **Entorno de build** `.venv-build`, aprobado por el responsable el 28-nov-2026. Usa CPython 3.10.11, los pins de `requirements.txt` salvo `torch` y PyInstaller 6.22.3. `requirements.txt` no cambia.
- **Archivos en `packaging/`:**
  - `build_exe.ps1` genera el icono y llama a PyInstaller;
  - `qml_workbench.spec` define un build *one-folder* sin consola. Incluye las plantillas, los datos de Qibo y los CSV de `sklearn.datasets`. Excluye Torch (la Workbench no lo importa) y los módulos Qt no usados;
  - `workbench_launcher.py` es el punto de entrada, con la opción `--selftest`;
  - `make_app_icon.py` dibuja el icono.
- `.gitignore` añade `.venv-build/`, `build/` y `dist/`.

**Validado (28-nov-2026):**
- La build termina sin errores. Genera `dist/QML Workbench/QML Workbench.exe`, de unos 309 MB.
- `--selftest` ejecuta la plantilla «Clasificación QML» (Iris binario, QCNN variacional) en unos 7 s, con código de salida 0. Da train 0,9429, validation 0,9333 y test 0,8667 (checkpoint en el paso 15), igual que `python -m src.workbench.run --template clasificacion-qml` desde el código fuente en `.venv-py310`.
- La interfaz abre la ventana «Clasificación QML — QML Workbench» y se cierra con código 0.

**Limitaciones:**
- Solo se ha probado en esta máquina con Windows 11.
- No incluye la ruta híbrida con PyTorch ni `qililab`.
- No hay instalador ni accesos directos.
- La validación de la ventana se limitó a abrirla y cerrarla.

**Actualización (28-nov, icono de la aplicación):**
- El logo se dibuja en `src/workbench/view/icons.py` (`paint_app_logo` y `app_icon`, en tamaños de 16 a 256 px). `packaging/make_app_icon.py` genera el `.ico` del ejecutable con ese mismo código.
- La ventana principal y la aplicación (`app.py`) usan el logo en lugar del icono genérico de Qt.
- En Windows, `app.py` asigna al proceso su propio `AppUserModelID` (`UPO.QMLWorkbench`). Así la barra de tareas muestra el logo también al ejecutar desde el código fuente, y no el icono de Python.
- *Validado:* la prueba de la Workbench comprueba el icono de la ventana (23 pruebas OK en Python 3.14.3 y 3.10.11). Se reconstruyó el ejecutable y `--selftest` dio código 0 con test 0,8667. Con `WM_GETICON` sobre la ventana del ejecutable en marcha se comprobó que los iconos grande (32 px) y pequeño (16 px) son el logo y coinciden con el del `.exe`.

## 44. Auditoría MVC de la Workbench y corrección de A1–A4 (28 de noviembre de 2026)

**Estado: implementado y validado. Sin commit.**

Una auditoría general, sobre el árbol de trabajo con los cambios sin confirmar de las secciones 42–43, comprobó las fronteras de capa con un grafo de imports AST de `src/`, `experiments/`, `tests/` y `packaging/`. Los imports respetaban el MVC (el modelo y el controlador no importan Qt ni la vista; solo `view/` importa PySide6; el núcleo no importa la Workbench), pero el comportamiento tenía cuatro incumplimientos:

- **A1 (alta):** la vista modificaba el modelo directamente al crear un proyecto vacío (`c.workflow.name = name`) y llamaba a un método privado del controlador (`c._set_dirty(True)`), en contra de lo que afirmaba `docs/workbench/README.md`.
- **A2 (media):** la lista de proyectos abiertos, el proyecto activo, la apertura única de cada archivo y las reglas de cierre con cambios sin guardar vivían en `view/main_window.py`.
- **A3 (media):** `view/settings.py` creaba su propio hilo para la estimación de tiempos, mientras que el controlador ya gestionaba el hilo de ejecución.
- **A4 (baja):** la vista decidía reglas del modelo por el identificador del tipo de nodo (`type_id != "qml"` para la estimación; `type_id == "results"` para el informe final).

**Corrección:**
- `WorkflowController.new_project(name)` y la propiedad `display_name` (A1).
- `src/workbench/controller/workspace_controller.py` (nuevo, sin Qt): `WorkspaceController` mantiene los proyectos abiertos (un `WorkflowController` cada uno), el activo y el orden; abre cada `.qmlflow` una sola vez; no cierra un proyecto con cambios sin guardar salvo con `discard=True`; cancela la ejecución antes de cerrar. Emite `project_added`, `project_removed`, `project_moved` y `active_changed`. La ventana solo pregunta al usuario (diálogos) y dibuja pestañas y lienzos a partir de esos eventos (A2).
- `WorkflowController.estimate_node_async`: el controlador lanza el hilo de estimación y entrega el resultado por `dispatcher` en el hilo de la interfaz; la vista ya no importa `threading` (A3).
- El modelo declara las reglas en los tipos de nodo: `NodeType.supports_runtime_estimate` (`True` en QML) y `NodeType.produces_final_report` (`True` en Resultados). El controlador las expone con `supports_estimate`, `report` y `final_report`, y la vista las consulta (A4).

**Validado (28-nov-2026, Qt `offscreen`):**
- `tests/test_workbench.py` pasa de 23 a 29 pruebas:
  - controlador: reglas de estimación, estimación asíncrona, informe final y nombre del proyecto;
  - `WorkspaceControllerTests` (2, sin Qt): abrir, activar, mover, cerrar con y sin descartar y abrir cada archivo una vez;
  - `ArchitectureTests` (2): comprueban sobre el código fuente que el modelo y el controlador no importan Qt ni la vista y que la vista no escribe en el flujo, no usa API privada del controlador, no lanza hilos ni decide por `type_id`. Las cuatro líneas que causaban A1–A4 hacen fallar esas comprobaciones.
- Suite completa: **196 pruebas OK** en Python 3.14.3 y en Python 3.10.11.
- Ejecutable reconstruido: `--selftest` con código 0 (test 0,8667) y la ventana abre con su título.

**Pendiente de la auditoría (no abordado aquí):** dos estilos de importación en el núcleo (`if __package__` en siete módulos); carga de datos, partición, métricas y baseline duplicadas entre la Workbench y `src/datasets.py`, `metrics.py` y `classical_baseline.py` (estos importan Torch); `src/` plano de 23 módulos; `main.py` vacío versionado; carpetas vacías `data/`, `notebooks/` y `.dist/`; prompts `docs/opencode-orchestration-*.txt`; `memory/main.pdf` versionado y desactualizado; siete experimentos sin pruebas.

## 45. Limpieza de la estructura del repositorio (28 de noviembre de 2026)

**Estado: implementado y validado. Sin commit.** Continúa los puntos pendientes de la auditoría de la sección 44.

**Cambios:**
- **Archivos sobrantes:** se elimina `main.py`, que estaba vacío (0 bytes) y no se usaba. También las carpetas vacías y sin versionar `data/`, `notebooks/` y `.dist/`. El agente `qml-developer` de OpenCode ya no tiene como ámbito `main.py`, sino `packaging/**`, que antes no tenía responsable (`AGENTS.md`, `.opencode/agents/coordinator.md`, `.opencode/agents/qml-developer.md` y `.opencode/commands/implement.md`).
- **Prompts de configuración de OpenCode:** `docs/opencode-orchestration-setup.txt` y `docs/opencode-orchestration-skills-patch.txt` pasan a `.opencode/setup/`, porque son herramientas y no documentación del TFG. El escritor ya no necesita la excepción sobre ese archivo, y la regla que le impide editarlo apunta ahora a `.opencode/setup/**` (`.opencode/agents/thesis-writer.md` y `.opencode/commands/write-results.md`).
- **Un solo estilo de importación en el núcleo:** siete módulos tenían un bloque `if __package__: … else:` que repetía sus importaciones sin el prefijo del paquete, para poder ejecutarse con `python src/x.py`: `hybrid_model`, `qcnn_architectures`, `qcnn_engine`, `quantum_training`, `quantum_update`, `runtime_estimation` y `variational_training`. Ahora todos usan solo importaciones relativas, como el resto de `src/`. Los ejemplos de `qcnn_engine` y `hybrid_model` se ejecutan con `python -m src.qcnn_engine` y `python -m src.hybrid_model`. Ningún documento indicaba ejecutarlos como script.
- **Se mantiene, justificado:** `tests/test_hardware_preparation.py` modifica `sys.path` para cargar un adaptador de Qililab simulado, escrito en una carpeta temporal durante la prueba. No es un apaño de importación del proyecto.

**Validado (28-nov-2026):**
- Prueba nueva `ArchitectureTests.test_core_package_uses_one_import_style`.
- Suite completa: **197 pruebas OK** con Qt `offscreen`, en Python 3.14.3 y en Python 3.10.11.
- `compileall` OK.
- `python -m src.qcnn_engine`, `python -m src.hybrid_model` y `--help` de los experimentos funcionan.
- El ejecutable reconstruido pasa `--selftest` (test 0,8667).

**Siguen pendientes de la auditoría:**
- carga de datos, métricas y baseline duplicadas entre la Workbench y `src/datasets.py`, `metrics.py` y `classical_baseline.py`, que importan Torch;
- `src/` plano de 23 módulos;
- siete experimentos sin pruebas;
- las carpetas `results/diagnostics/`, `hardware/`, `reproductions/` y `variational/` sin README de índice.

**Actualización (28-nov, recompilación de la memoria, aprobada por el responsable):** `memory/main.pdf` se había compilado el 7-nov y no recogía los cambios del 27-nov. Se recompiló desde `memory/` con la secuencia del proyecto (`pdflatex`, `bibtex`, `pdflatex`, `pdflatex`) y MiKTeX 26.5 (pdfTeX 4.27), usando `--disable-installer` para que no se instalara ningún paquete.
- *Resultado:* 43 páginas, sin errores de LaTeX ni referencias sin resolver, y sin necesidad de otra pasada. `bibtex` termina con código 1 por «I found no \citation commands», lo esperado mientras `bibliography.bib` no tenga referencias verificadas. Por eso LaTeX avisa también de que la bibliografía está vacía. Queda un aviso de fuente: el resumen (`frontmatter/summary.tex`, línea 2) pide versalitas en negrita, que Latin Modern no tiene, y se usa la negrita normal.
- *Corrección de formato:* la primera compilación dio 8 desbordes del margen derecho (hasta 62,8 pt), todos en marcadores `\pending{}` de los capítulos 5 y 6 y del anexo A, causados por rutas largas en `\texttt` que no se pueden partir. `memory/preamble.tex` compone ahora `\pending{}` en bandera a la izquierda (`\raggedright`). Tras el cambio quedan 0 desbordes y 0 líneas demasiado holgadas. No se elimina ni se sustituye ningún marcador.
- *Contenido:* el marcador del apartado 5.4 (`chapters/05-platform-design.tex`) añade `WorkspaceController` y la comprobación de las fronteras MVC (sección 44). Sigue siendo un marcador pendiente.

## 46. Decisiones de tutoría, núcleo único de datos, hardware por arquitectura y memoria (28 de noviembre de 2026)

**Estado: implementado y validado (Python 3.14.3 y 3.10.11, Qt `offscreen`). Sin commit.**

**Decisiones comunicadas por el responsable (28-nov-2026):**
- **Línea principal.** La línea de entrenamiento principal no es QGD, sino la variacional. QGD se conserva como opción de la plataforma.
- **«No híbrido».** El requisito se refería a QGD y queda resuelto.
- **BSC.** El alcance se concretará a medida que se manden ejecuciones. El piloto en hardware real se lanzó en la tutoría del 24-nov y sus resultados no están en el repositorio.
- **Arquitecturas.** Se compararán las tres (fase D, pendiente de pre-registro).
- **Siguiente algoritmo QML.** Por decidir.

Resumen para la tutoría: `docs/tutor-briefing-2026-11-28.md`.

**Eliminación de la duplicación (punto 5 de la auditoría):**
- **Duplicados encontrados.** La Workbench reimplementaba la carga, la partición, el PCA, las métricas y las referencias, porque el núcleo importaba PyTorch. Además había cinco implementaciones de las métricas binarias: `variational_training`, `quantum_training`, `compare_qgd_adam`, `run_quantum_training` y `metrics`.
- **Núcleo único en NumPy.**
  - `src/datasets.py`: `load_*_arrays`, `stratified_split`, `preprocess_partitions`, `prepare_binary_partitions` y `load_dataset_partitions`.
  - `src/metrics.py`: `binary_metrics`, `basic_binary_metrics`, `confusion_counts` y `mse`.
  - `src/classical_baseline.py`: `majority_label` y `fit_logistic_regression`.
  - Los envoltorios de tensores del legado conservan su API e importan PyTorch solo al llamarse. `classification_metrics` mantiene la accuracy en float32 del cálculo histórico.
- **Quién lo usa.** Los nodos de la Workbench, el benchmark variacional y los tres módulos de QGD usan ahora el núcleo. La línea variacional, QGD y la Workbench ya no cargan PyTorch.
- **Sin cambios en los resultados.** Las salidas antiguas (`HEAD`) y nuevas son idénticas bit a bit en 866 comparaciones: cargadores de tensores con varias semillas, fracciones y componentes; `split_dataset` con etiquetas 1D, 2D, tensores y sin estratificar; métricas en 200 casos aleatorios; regresión logística. El código actual también reproduce las 132 huellas SHA-256 de partición guardadas en los 22 pares dataset/semilla de los manifiestos de las fases B y C.

**Ruta de hardware y benchmark para las tres arquitecturas (preparación de la fase D y del BSC):**
- **Benchmark.** `experiments/run_variational_benchmark.py --architecture {v1,v1-param-pool,qibo}`. Por defecto usa `v1`, con el mismo evaluador e inicialización que en A–C. Las demás usan `AnsatzEvaluator`. La arquitectura se registra en `condition.architecture`, y el backend `qibo` se rechaza para `v1-param-pool` y `qibo`. `experiments/make_variational_jobs.py --architecture` la pasa a cada trabajo.
- **Transpilación.** `src/transpilation.py` descompone `RXX`, `RYY` y `RZZ` en `{RX,RY,RZ,CZ}`, comprobado frente a Qibo salvo una fase global.
- **Inferencia en hardware.** `experiments/run_hardware_inference.py` lee la arquitectura del checkpoint (por defecto `v1`), construye el circuito, mide el qubit de lectura (3 en `qibo`) y rechaza mezclar arquitecturas en una invocación.
- **Costes.** `src/hardware_cost.default_scenarios(weight_degrees=...)` y `experiments/estimate_hardware_cost.py --architecture` generan `docs/bsc/cost-estimates-v1-param-pool.md/json` y `docs/bsc/cost-estimates-qibo.md/json`. Las cifras de `v1` no cambian: el JSON regenerado coincide con el versionado, salvo el nuevo campo `architecture`.

**Pruebas y resultados:**
- **Pruebas nuevas.**
  - `tests/test_datasets.py` (4): huellas B/C, preprocesado ajustado en train, métricas y referencias, y ausencia de PyTorch en el núcleo y la Workbench.
  - `tests/test_experiment_clis.py` (7): pruebas de humo de `make_variational_jobs`, `estimate_hardware_cost`, `diagnose_light_cone`, `run_final_qcnn`, `diagnose_convergence` y `compare_execution`. Las tablas de `docs/reports/tables/` se regeneran idénticas desde los JSON.
  - `ArchitectureHardwarePathTests` (4) en `tests/test_hardware_preparation.py`: descomposiciones, distribución medida tras el routing en las tres arquitecturas, escenarios de coste y benchmark `qibo` → inferencia con el simulador del dispositivo.
- **Índices de resultados.** `results/README.md` y README de índice en `results/variational/`, `diagnostics/`, `hardware/` y `reproductions/`.
- **Validación.** La suite completa da **212 pruebas OK** en Python 3.14.3 y en Python 3.10.11; `compileall` y `git diff --check` OK. El diagnóstico del cono de luz con 40 muestras reproduce exactamente `results/diagnostics/light-cone/analysis.json`, salvo la procedencia.

**Wiki y memoria:**
- **Wiki.** `docs/wiki/README.md` propone la estructura de la wiki: 7 bloques y 27 páginas, además de la portada, con el contenido y las fuentes de cada una. Es una propuesta; no hay páginas escritas.
- **Memoria redactada con información verificable del repositorio.**
  - Capítulo 1: motivación, problema, objetivos, alcance, metodología y estructura.
  - Capítulos 3–7.
  - Capítulo 8, reconstruido con este log y el historial de Git.
  - Anexos A–D y glosario.
  - Las tablas y figuras de resultados se incluyen directamente desde `docs/reports/`, que se generan de los JSON.
- **Lo que sigue pendiente en la memoria.** Siguen como `\pending{}` el estado del arte y el contexto (necesitan bibliografía verificada), el cierre y las conclusiones, los resultados de la fase D y del hardware real, la evaluación de usabilidad y las capturas. Los marcadores pasan de 91 a 31.
- **Formato.** `preamble.tex` añade `\emergencystretch` para las rutas largas.
- **Compilación.** 76 páginas, sin errores, sin desbordes y sin referencias sin resolver. `bibtex` sigue avisando de que no hay citas.

**Actualización (28-nov, wiki de producto):** a petición del responsable, la wiki deja de ser un mapa del TFG y pasa a documentar el producto final: explicación conceptual y práctica con un mínimo de teoría, genérica respecto a los modelos (bloque «Modelos» con un catálogo, una página por modelo y una plantilla común) y sin historial (fases, tutorías y decisiones quedan en este log). El esqueleto de `docs/wiki/` tiene `Home.md`, `_Sidebar.md` y 37 páginas en 8 bloques; las fuentes internas de cada página van en un comentario HTML. Sustituye a la estructura anterior de 27 páginas.

**Actualización (29-nov, wiki en GitHub):** la wiki se publica en la wiki de GitHub del repositorio (https://github.com/J4DV3R/qml-interface-tfg/wiki), creada por el responsable con una primera página y rellenada con un push al repositorio `qml-interface-tfg.wiki.git` (portada, barra lateral y 37 páginas; comprobado en la web). A petición del responsable se elimina `docs/wiki/` del repositorio principal, para que la wiki de GitHub sea la única versión; sus criterios pasan a `AGENTS.md` §4.

**Actualización (29-nov, wiki completa):** se escriben las 37 páginas de la wiki de GitHub (commits `fa22187`–`8f689ba` y siguiente del repositorio `qml-interface-tfg.wiki.git`), con 7 capturas en `images/`. Contenido verificado contra el código: parámetros y valores por defecto de los nodos, argumentos de los scripts, esquemas JSON, contrato de backend, reglas MVC y transpilación. Un script de comprobación confirmó que no hay enlaces internos rotos, anclas inexistentes, imágenes ausentes ni páginas huérfanas; en la web se comprobó que las tablas, las fórmulas y las imágenes se muestran.
- **Hallazgo (no determinismo del checkpoint entre versiones de NumPy).** Con la plantilla de ejemplo, el paso elegido como checkpoint es el 13 en un entorno y el 15 en otro, con métricas idénticas: varias pérdidas de validación difieren en torno a 1e-16 y el desempate cambia. No se modifica el código, para conservar la reproducibilidad de las fases A-C; se documenta en las páginas Reproducibilidad y Preguntas frecuentes.
- **Pendiente detectado para la wiki o el producto.** La URL de clonado y la descarga del ejecutable siguen como marcadores en Instalación. El comportamiento de SmartScreen con el ejecutable no firmado no se ha comprobado. Faltan resultados de hardware real, la evaluación de usabilidad y el siguiente modelo. Algunos textos de ayuda de la aplicación citan el historial del TFG («log técnico, sección 37», «Fase A: …», «fases A-C») en `src/workbench/model/algorithms/qcnn.py`; convendría reformularlos para el producto.

## 47. Memoria: bibliografía, diagramas, cierre y cronograma (6 de diciembre de 2026)

**Estado: redactado y compilado en una copia de trabajo (88 páginas). Commits `e2690d4` y `c65ec3b`–`0d0abbb`.**

- **Textos de ayuda de la Workbench** (`e2690d4`): `src/workbench/model/algorithms/qcnn.py` deja de citar el historial del TFG (pendiente anotado en la sección 46).
- **Bibliografía** (`c65ec3b`): `memory/bibliography.bib` tiene 32 entradas con autores, título, año, venue y DOI o URL comprobados en las fuentes. Se redactan con citas el contexto (capítulo 1) y el estado del arte (capítulo 2). Las claves citadas coinciden con las del `.bib` y BibTeX no da avisos.
- **Diagramas TikZ** (`64266f4`), en `memory/figures/diagrams/`: casos de uso, arquitectura, componentes, secuencia, modelo de datos y despliegue. Los estilos comunes están en `preamble.tex`.
- **Capturas** (`1519dbd`): seis capturas de la wiki en el manual de usuario (anexo B).
- **Capítulo 9, cierre del proyecto** (`8e6c03f`): estado, tabla de funcionalidad y evidencia, trabajo parcial y planificado, objetivos, limitaciones, reproducibilidad y extensibilidad.
- **Cronograma real** (`42c67d1`): diagrama de Gantt reconstruido con este log y el historial de Git. La comparación con la planificación inicial sigue pendiente, porque el repositorio no la conserva.
- **Conclusiones** (`0d0abbb`): conclusiones sobre la plataforma, trabajo futuro y 13 términos nuevos en el glosario. Las conclusiones generales y sobre la QCNN esperaban a la fase D.

## 48. Fase D: comparación de las tres arquitecturas (6–13 de diciembre de 2026)

**Estado: evaluado (simulación exacta). Pre-registro en `92be3ca`; resultados en `7f32c90`, `e8e32cd` y `68f4a4e`; análisis en `9fe5a4e`.**

**Diseño.** Pre-registrado en `results/variational/D-architectures/README.md` antes de ejecutar nada. Repite el protocolo de la fase C con `v1`, `v1-param-pool` y `qibo`:
- datasets: Breast Cancer e Iris, 10 particiones cada uno;
- 2 codificaciones;
- 8 semillas de inicialización;
- simulación exacta;
- dos bloques: principal (Adam, 100 pasos) y secundario (secuencial, patience 10).

Para que `qibo` (unas 76 h de CPU con la rejilla completa de la fase C) fuera asumible, el alcance se redujo a esos dos optimizadores antes de ver resultados. `v1` con Adam reutiliza la fase C.

**Ajuste de Adam (sin test, partición 42).** `v1-param-pool` se queda con 0,2, un óptimo interior. `qibo` se queda con 0,8 tras las dos ampliaciones permitidas, aún en el borde de la rejilla.

**Ejecución:**
- 1 662 entrenamientos nuevos: 54 de ajuste, 8 de reproducibilidad y 1 600 de los dos bloques, con procesos de un hilo en paralelo.
- `v1` reproduce exactamente la fase C: una invocación de 8 entrenamientos y los 320 entrenamientos secuenciales frente a la patience reconstruida.
- Dos apagados del equipo (6 y 12 de diciembre) dejaron 20 invocaciones a medias. Se conservan en `interrupted-2026-12-06/` e `interrupted-2026-12-12/` y se repitieron enteras. Los 29 entrenamientos que habían llegado a escribirse son idénticos a los repetidos.
- El código de `src/`, `experiments/` y `tests/` no cambió durante la ejecución: los commits intermedios solo tocaron `memory/` y documentación.

**Análisis.** `experiments/analyze_architectures.py` hace:
- Wilcoxon sobre las 10 particiones;
- Holm sobre las 6 comparaciones de cada dataset y bloque;
- IC bootstrap;
- comparación con las referencias clásicas por partición;
- comprobación de huellas y de la coherencia con la fase C.

Se niega a analizar si falta algún entrenamiento o si alguna invocación no terminó; `tests/test_experiment_clis.py` lo comprueba. Las salidas son `analysis.md` y `analysis.json`.

**Resultados (bloque principal; el secundario sigue el mismo patrón):**
- **La cancelación de `v1` le cuesta accuracy.**
  - `v1-param-pool` y `qibo` superan a `v1` en las 8 comparaciones; 7 son significativas tras Holm.
  - En Breast Cancer con codificación de fase: +0,057 y +0,063, con las 10 particiones a favor.
  - En Iris con codificación angular: +0,095 y +0,097.
- **`qibo` frente a `v1-param-pool`:**
  - No difiere en Breast Cancer (+0,005 y +0,006) ni en Iris con codificación angular.
  - Solo gana en Iris con codificación de fase (+0,070, p de Holm 0,012).
  - Consume unas 4 veces más circuitos y unas 17 veces más tiempo de pared.
- **Frente a la regresión logística**, la diferencia en Breast Cancer baja de −0,026/−0,063 (`v1`) a entre −0,015 y −0,001. Con `qibo` y codificación de fase es −0,001, con IC95 % [−0,008, +0,007]. En Iris, `qibo` con codificación angular iguala a la logística en las 10 particiones.
- **Coste del secuencial (descriptivo, no pre-registrado):** su ventaja en circuitos frente a Adam se reduce al aumentar los pesos.
  - Hasta el checkpoint, Adam usa entre 4,4 y 11,3 veces más circuitos con `v1`, entre 1,3 y 2,5 con `v1-param-pool` y entre 0,85 y 1,12 con `qibo`.
- **Límites:**
  - Las arquitecturas difieren en número de parámetros (8, 12 y 42).
  - La tasa de `qibo` quedó en el borde de la rejilla.
  - Iris tiene 15 casos de test por partición.
  - Es solo simulación exacta, sin shots, ruido ni QPU.
