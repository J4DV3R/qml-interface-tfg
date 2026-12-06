# Fase D: comparación de arquitecturas QCNN (`v1`, `v1-param-pool`, `qibo`)

**Pre-registro (escrito antes de ejecutar, 6 de diciembre de 2026).** Decisión de la tutoría del 28 de noviembre: comparar las tres arquitecturas con el protocolo de la fase C (`../C-partitions/`).

## Objetivo

La arquitectura `v1` (fases A-C) ignora la cuarta característica y 3 de sus 8 pesos (cono de luz, `../../diagnostics/light-cone/`; log técnico, sección 37). `v1-param-pool` (12 pesos) y `qibo` (42 pesos, ansatz de `qibo.models.QuantumCNN`) usan las 4 características (`../../diagnostics/light-cone-v1-param-pool/`, `light-cone-qibo/`). Esta fase mide si eso cambia la accuracy de test y el coste en circuitos, con las mismas particiones, semillas y reglas que la fase C.

## Coste y alcance

Tiempos medidos el 6 de diciembre de 2026 (un proceso, `OMP_NUM_THREADS=1`, Breast Cancer, Adam, 5 pasos): `v1` 0,6 s, `v1-param-pool` 1,3 s y `qibo` 21,6 s. Esto equivale a unos 12 s, 26 s y 430 s por entrenamiento de 100 pasos.

Repetir la rejilla completa de la fase C (4 optimizadores) con `qibo` costaría unas 76 h de CPU. Por eso el alcance se reduce **antes de ver ningún resultado**, así:

- **Análisis principal con Adam y 100 pasos sin parada temprana.** Es el optimizador de referencia de la fase C y el de mayor accuracy media en Breast Cancer (empatado con el secuencial en la codificación de fase).
- **Análisis secundario con el optimizador secuencial y patience 10.** Es el hallazgo robusto de la fase C: el mismo nivel con 3,2-9,4 veces menos circuitos y, con P = 10, sin pérdida de accuracy (≥ −0,006, reconstruido a posteriori).
- **Fuera del diseño GD y SPSA.** En la fase C, GD no difirió de Adam tras Holm, y SPSA quedó por debajo, sin significación tras Holm.

## Diseño

- **Datasets y particiones:** los de la fase C. Breast Cancer (PCA 4 ajustado en train) e Iris binario, semillas de dataset 1 a 10, partición 70/15/15 estratificada con preprocesado ajustado solo en train. Las huellas SHA-256 deben coincidir con las de la fase C; `tests/test_datasets.py` lo comprueba.
- **Semillas:** inicialización 19, 23, 29, 31, 37, 41, 43 y 47; ejecución 101. La inicialización de cada arquitectura es uniforme en [−0,25, 0,25], con su propio número de pesos.
- **Condición:** simulación exacta (`fast-numpy`), checkpoint por mínima pérdida de validation con el paso 0 incluido, y test evaluado una sola vez.
- **Codificaciones:** angular y fase.
- **`v1` en el análisis principal:** se reutilizan los entrenamientos con Adam de la fase C, que tienen la misma configuración. Como comprobación de reproducibilidad se reejecuta una invocación (Breast Cancer, `ds1`, Adam angular) con el código actual y se compara con la de la fase C.
- **`v1` en el análisis secundario:** se ejecuta de nuevo con `--patience 10` (es barato). Debe coincidir con la patience reconstruida de la fase C; si no coincide, se informa como desviación.

### Ajuste previo de Adam (sin test)

Los hiperparámetros de la fase A se ajustaron para `v1`. Antes de la fase D se ajusta la tasa de Adam de cada arquitectura nueva con el procedimiento de la fase A:

- **Configuración:** Breast Cancer, partición 42, semillas de inicialización 101, 102 y 103, 60 pasos, ambas codificaciones y `--screening`, de modo que test no se evalúa.
- **Rejilla:** `--adam-lr` ∈ {0,05, 0,1, 0,2}.
- **Regla de selección:** por arquitectura, el valor con menor media de la mejor pérdida de validation (media de las dos codificaciones y de las 3 semillas).
- **Bordes de la rejilla:** si gana 0,2 se añade 0,4, y si gana 0,05 se añade 0,02. Se repite hasta que el óptimo no esté en el borde, con un máximo de dos ampliaciones.
- **Transferencia:** Iris usa el valor elegido en Breast Cancer, como en la fase C.
- El secuencial no tiene hiperparámetros que ajustar: 2048 puntos de rejilla, como en las fases anteriores.

### Ejecuciones

| Bloque | Arquitecturas | Invocaciones (8 semillas cada una) | Entrenamientos |
|---|---|---|---|
| Ajuste | `v1-param-pool`, `qibo` | 2 × 3 tasas (más ampliaciones) | 36 (sin test) |
| Principal (Adam, 100 pasos) | `v1-param-pool`, `qibo` | 2 × 2 datasets × 10 particiones × 2 codificaciones = 80 | 640 |
| Secundario (secuencial, `--patience 10`) | `v1`, `v1-param-pool`, `qibo` | 3 × 40 = 120 | 960 |
| Reproducibilidad | `v1` | 1 | 8 |

**Carpetas:**
- `tuning/<arquitectura>/adam-lr<valor>/`;
- `primary-adam/<arquitectura>/<dataset>/ds<semilla>/adam-<codificación>/`;
- `secondary-sequential-p10/<arquitectura>/<dataset>/ds<semilla>/sequential-<codificación>/`;
- `reproduce-v1/`;
- `logs/`, con un log por invocación, que incluye `EXIT_CODE` y `WALL_SECONDS`.

Los archivos de trabajos se generan con `experiments/make_variational_jobs.py`, se guardan en `jobs/` y se ejecutan en paralelo con `OMP_NUM_THREADS=1`.

## Análisis principal (pre-especificado)

- **Unidad de análisis:** la partición (n = 10 por dataset). Para cada combinación de dataset, codificación y arquitectura se promedian primero las 8 semillas dentro de cada partición.
- **Métrica principal:** accuracy de test con Adam. Secundarias: accuracy balanceada, F1 y MSE de test, y mejor pérdida de validation.
- **Comparaciones:**
  - `v1-param-pool` − `v1`, `qibo` − `v1` y `qibo` − `v1-param-pool`, por codificación;
  - para cada una, la diferencia pareada por partición, su IC95 % bootstrap sobre particiones y Wilcoxon de rangos con signo bilateral sobre las 10 particiones;
  - **corrección de Holm dentro de cada dataset** sobre las 6 comparaciones (3 parejas × 2 codificaciones).
- **Referencias por partición:** diferencia de cada arquitectura con la regresión logística por partición, con su IC; la clase mayoritaria se da como contexto.
- **Coste (descriptivo):** circuitos de optimización hasta el checkpoint y tiempo de pared por entrenamiento.

## Análisis secundario (pre-especificado)

- **Comparaciones:** las mismas 6 comparaciones por dataset, ahora con el secuencial y `--patience 10`, con Holm dentro de cada dataset y separado del bloque principal.
- **Coste (descriptivo):** circuitos consumidos al parar y paso de parada, por arquitectura.
- **Coherencia con la fase C:** el `v1` secuencial con P = 10 debe reproducir la patience reconstruida de la fase C.

## Limitaciones declaradas de antemano

- **Particiones:** comparten muestras, así que no son conjuntos de test independientes.
- **Iris:** tiene 15 casos de test por partición.
- **Ajuste:** las tasas de Adam se ajustan en la partición 42 de Breast Cancer y se transfieren a Iris.
- **Alcance:** solo simulación exacta; sin shots, ruido ni QPU.
- **Número de parámetros:** las arquitecturas difieren en él (8, 12 y 42), y por eso también en su capacidad y en su coste. Esta fase compara los modelos tal como están definidos; no aísla el efecto del pooling del efecto del número de parámetros.
- **Potencia estadística:** Wilcoxon con n = 10 tiene una p mínima de 0,002.
