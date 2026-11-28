# Preparación para hardware (BSC, MareNostrum5-Ona)

| Carpeta | Contenido | Estado |
|---|---|---|
| [`local-pilot/`](local-pilot/) | Inferencia de un checkpoint con `experiments/run_hardware_inference.py --executor mock`: el simulador `HardwareMockExecutor` imita un dispositivo (topología, puertas nativas supuestas, ruido y error de lectura). | Prueba en seco en simulador. |

**Estado:** no hay ninguna ejecución en una QPU real registrada en el repositorio. Cuando lleguen resultados de Ona deben guardarse en una carpeta nueva (por ejemplo `ona-<fecha>/`) con su runcard, comando, revisión del código, calibración de lectura y limitaciones, sin mezclarlos con el piloto en seco. El plan y la guía de ejecución están en `docs/bsc/README.md` y `docs/bsc/pilot-execution.md`.
