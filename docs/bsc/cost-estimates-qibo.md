# Estimaciones técnicas para la solicitud RES (generado)

Generado por `experiments/estimate_hardware_cost.py`. Topologías **genéricas e hipotéticas**; puertas nativas supuestas `{RX, RY, RZ, CZ}`. Profundidad nativa: máximo sobre 20 circuitos con pesos y datos aleatorios.

Arquitectura QCNN: `qibo` (42 pesos, lectura en el qubit 3).

## Tamaño del circuito (4 qubits lógicos, 1 qubit medido)

| Cod. | Topología | Prof. lógica | Puertas 2q lógicas | SWAPs | Prof. nativa | CZ | Puertas 1q | Qubits físicos |
|---|---|---|---|---|---|---|---|---|
| angle | full-4 | 42 | 18 | 0 | 110 | 33 | 220 | 4 |
| angle | line-5 | 42 | 18 | 6 | 173 | 51 | 256 | 4 |
| angle | ring-5 | 42 | 18 | 3 | 127 | 42 | 238 | 5 |
| angle | star-5 | 42 | 18 | 6 | 196 | 51 | 255 | 4 |
| angle | grid-20 | 42 | 18 | 1 | 118 | 36 | 226 | 4 |
| angle | grid-35 | 42 | 18 | 1 | 118 | 36 | 226 | 4 |
| phase | full-4 | 43 | 18 | 0 | 112 | 33 | 228 | 4 |
| phase | line-5 | 43 | 18 | 6 | 175 | 51 | 264 | 4 |
| phase | ring-5 | 43 | 18 | 3 | 129 | 42 | 246 | 5 |
| phase | star-5 | 43 | 18 | 6 | 198 | 51 | 264 | 4 |
| phase | grid-20 | 43 | 18 | 1 | 120 | 36 | 234 | 4 |
| phase | grid-35 | 43 | 18 | 1 | 120 | 36 | 234 | 4 |

## Escenarios (1000 shots por circuito)

| Escenario | Circuitos | Shots totales | Horas (cota sin lotes) | Horas (supuesto con lotes) |
|---|---|---|---|---|
| H1-smoke | 17 | 17,000 | 0.1 | 0.01 |
| H1-iris | 248 | 248,000 | 1.4 | 0.02 |
| H1-breast-cancer | 1,376 | 1,376,000 | 7.6 | 0.09 |
| H2-iris-sequential-10-steps | 172,365 | 172,365,000 | 957.6 | 11.49 |
| H2-iris-spsa-100-steps-mb10 | 3,515 | 3,515,000 | 19.5 | 0.24 |
| H2-iris-adam-100-steps (reference, not proposed) | 1,436,515 | 1,436,515,000 | 7980.6 | 95.77 |
| simulation-equivalent: BC adam 100 steps (not proposed) | 8,167,585 | 8,167,585,000 | 45375.5 | 544.51 |

## Modelos de tiempo (supuestos)

- **unbatched-upper-bound**: 20 s por trabajo, 1 circuitos por trabajo, 0 µs por shot. RES guide reference: ~20 s per job (depth 1000, 10k shots), dominated by overhead; each circuit treated as its own job. Upper bound.
- **batched-assumption**: 20 s por trabajo, 500 circuitos por trabajo, 200 µs por shot. Assumption, not a BSC figure: 20 s overhead per connection, 500 circuits per connection and 200 microseconds per shot (typical superconducting repetition time). Must be replaced by measured values once access is granted.
