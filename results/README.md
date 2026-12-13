# Resultados del proyecto

Índice de los resultados persistidos. **No se edita ningún JSON a mano**: las tablas y figuras se derivan de ellos (`experiments/analyze_*.py`, `experiments/plot_variational_report.py`). Cada carpeta conserva su README con la configuración, el comando, la revisión del código y las limitaciones.

| Carpeta | Contenido | Estado |
|---|---|---|
| [`initial-hybrid-adam/`](initial-hybrid-adam/) | Primera etapa: QCNN + PyTorch + Adam (legado híbrido). | **Evaluado** (histórico, pocas semillas); congelado, no sobrescribir. |
| [`reproductions/`](reproductions/) | Reservado para repeticiones de los experimentos históricos. | Vacío salvo su README. |
| [`quantum-training/`](quantum-training/) | Ruta QGD (M5): cinco perfiles exploratorios de dos pasos y screens S0/G0/U0 parciales. | Exploratorio; **no** es una evaluación de rendimiento (log técnico, §§28–29). |
| [`variational/`](variational/) | Línea variacional (circuito + optimizador clásico): fases A, B, C y D (comparación de arquitecturas). | **Evaluado en simulación** (log técnico, §§31–34 y 48). |
| [`diagnostics/`](diagnostics/) | Propiedades de los circuitos (cono de luz) de las tres arquitecturas. | **Validado** numéricamente (§§37 y 40). |
| [`hardware/`](hardware/) | Preparación para el BSC: piloto en seco con el simulador que imita el hardware. | Prueba en seco; **no** es ejecución en QPU (§§35 y 41). |

## Reproducibilidad

- Las particiones de las fases B, C y D se identifican por sus huellas SHA-256 en cada `manifest.json`. `tests/test_datasets.py` comprueba que el código actual las reproduce todas.
- Las tablas de `docs/reports/tables/` se regeneran idénticas desde estos JSON (`tests/test_experiment_clis.py`).
- Los `*.csv` de curvas se pueden regenerar y no se versionan (`.gitignore`).
