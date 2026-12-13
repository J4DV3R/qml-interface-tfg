# Línea variacional: fases A, B, C y D

Entrenamiento variacional de la QCNN `v1` (circuito simulado + optimizador clásico: GD, Adam, SPSA y secuencial tipo Rotosolve/NFT) con `experiments/run_variational_benchmark.py`. Cada subcarpeta tiene su README con el pre-registro, el diseño y el comando.

| Fase | Carpeta | Qué es | Test |
|---|---|---|---|
| A | [`A-tuning-bc-exact/`](A-tuning-bc-exact/) | Ajuste de hiperparámetros en Breast Cancer (partición 42). | No se toca (`--screening`). |
| B | [`B-confirm-bc/`](B-confirm-bc/) | Confirmación en Breast Cancer: 8 semillas; exacto, shots, ruido y mismo coste. | Una vez por entrenamiento. |
| B | [`B-confirm-iris/`](B-confirm-iris/) | Réplica de B en Iris binario. | Una vez por entrenamiento. |
| C | [`C-partitions/`](C-partitions/) | Robustez frente a la partición: 10 particiones nuevas por dataset, 1280 entrenamientos, análisis con Holm. | Una vez por entrenamiento. |
| D | [`D-architectures/`](D-architectures/) | Comparación de `v1`, `v1-param-pool` y `qibo` con las particiones de C: Adam (100 pasos) y secuencial (patience 10), análisis con Holm. | Una vez por entrenamiento. |

**Resultado principal (fase C, log técnico §34):** ninguna diferencia de accuracy frente a Adam es significativa tras Holm; el optimizador secuencial llega al checkpoint con 3,2–9,4 veces menos circuitos; la QCNN supera a la clase mayoritaria pero queda por debajo de la regresión logística. La partición 42 de A/B era favorable a la QCNN. Solo simulación.

Las fases A–C usan la arquitectura `v1`, cuya salida solo depende de 3 características y 5 pesos (cono de luz, `../diagnostics/light-cone/`).

**Resultado principal (fase D, log técnico §48):** `v1-param-pool` y `qibo` superan a `v1` (7 de 8 comparaciones significativas tras Holm con Adam). `qibo` solo mejora a `v1-param-pool` en Iris con codificación de fase, con unas 4 veces más circuitos. En Breast Cancer la diferencia con la regresión logística baja a entre −0,015 y −0,001. Detalle en `D-architectures/analysis.md`. Solo simulación.
