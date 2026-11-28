# Diagnósticos de los circuitos

Propiedades estructurales de cada arquitectura QCNN, independientes de los datos y del entrenamiento: qué características, pesos y apariciones de puertas influyen en la salida. Se generan con `experiments/diagnose_light_cone.py` (40 entradas y pesos aleatorios por codificación, semilla 2026) y se contrastan con Qibo.

| Carpeta | Arquitectura | Resultado |
|---|---|---|
| [`light-cone/`](light-cone/) | `v1` | Solo 3 de 4 características (x3 no influye), 5 de 8 pesos y 7 de 16 apariciones. La CNOT de la convolución y la del pooling se anulan (log técnico, §37). |
| [`light-cone-v1-param-pool/`](light-cone-v1-param-pool/) | `v1-param-pool` | Influyen las 4 características y los 12 pesos (§40). |
| [`light-cone-qibo/`](light-cone-qibo/) | `qibo` (ansatz de `QuantumCNN`) | Influyen las 4 características y 40 de 42 pesos (§40). |

Estado: **validado** numéricamente. No son resultados de rendimiento.
