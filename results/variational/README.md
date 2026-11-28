# Línea variacional: fases A, B y C

Entrenamiento variacional de la QCNN `v1` (circuito simulado + optimizador clásico: GD, Adam, SPSA y secuencial tipo Rotosolve/NFT) con `experiments/run_variational_benchmark.py`. Cada subcarpeta tiene su README con el pre-registro, el diseño y el comando.

| Fase | Carpeta | Qué es | Test |
|---|---|---|---|
| A | [`A-tuning-bc-exact/`](A-tuning-bc-exact/) | Ajuste de hiperparámetros en Breast Cancer (partición 42). | No se toca (`--screening`). |
| B | [`B-confirm-bc/`](B-confirm-bc/) | Confirmación en Breast Cancer: 8 semillas; exacto, shots, ruido y mismo coste. | Una vez por entrenamiento. |
| B | [`B-confirm-iris/`](B-confirm-iris/) | Réplica de B en Iris binario. | Una vez por entrenamiento. |
| C | [`C-partitions/`](C-partitions/) | Robustez frente a la partición: 10 particiones nuevas por dataset, 1280 entrenamientos, análisis con Holm. | Una vez por entrenamiento. |

**Resultado principal (fase C, log técnico §34):** ninguna diferencia de accuracy frente a Adam es significativa tras Holm; el optimizador secuencial llega al checkpoint con 3,2–9,4 veces menos circuitos; la QCNN supera a la clase mayoritaria pero queda por debajo de la regresión logística. La partición 42 de A/B era favorable a la QCNN. Solo simulación.

Todas estas fases usan la arquitectura `v1`, cuya salida solo depende de 3 características y 5 pesos (cono de luz, `../diagnostics/light-cone/`). La comparación de arquitecturas con este mismo protocolo se hará en una fase nueva y en otra carpeta; nunca sobrescribiendo estas.
