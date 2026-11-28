# Wiki del repositorio: estructura inicial (propuesta)

**Estado: Propuesto (28-nov-2026).** Esto es solo la estructura: aún no hay páginas escritas.

Objetivo: que cualquier persona (el tutor, un tribunal o quien continúe el proyecto) entienda qué hace la plataforma, cómo se usa, cómo está construida y de dónde sale cada resultado, sin tener que leer el log técnico entero.

**Reglas para escribirla:**
- Cada página **resume y enlaza**; no copia. El log técnico, los README de `results/` y el código siguen siendo la fuente de verdad (orden de precedencia de `AGENTS.md`).
- Cada afirmación lleva su estado (Propuesto, Implementado, Validado o Evaluado) y enlaza su evidencia.
- Los nombres de página siguen la convención de GitHub Wiki (`Nombre-De-Pagina.md`, más `Home.md` y `_Sidebar.md`). Así se pueden publicar en la wiki de GitHub o mantener en `docs/wiki/` sin cambios.

## Árbol de páginas

```
Home
├── 1. Primeros pasos
│   ├── Instalacion-y-entornos
│   ├── Ejecutar-la-Workbench
│   └── Ejecutable-de-Windows
├── 2. Conceptos
│   ├── QCNN-y-codificaciones
│   ├── Arquitecturas-y-cono-de-luz
│   └── Entrenamiento-variacional-y-QGD
├── 3. Arquitectura del software
│   ├── Mapa-del-repositorio
│   ├── Nucleo-QML
│   ├── Workbench-MVC
│   └── Dependencias-y-fronteras
├── 4. Guías de desarrollo
│   ├── Anadir-un-algoritmo
│   ├── Anadir-un-nodo-o-plantilla
│   ├── Pruebas-y-calidad
│   └── Convenciones-y-flujo-de-trabajo
├── 5. Experimentación
│   ├── Protocolo-experimental
│   ├── Fases-A-B-C
│   ├── Fase-D-arquitecturas
│   ├── Reproducibilidad
│   └── Leer-los-resultados
├── 6. Hardware cuántico (BSC)
│   ├── Plan-BSC
│   ├── Transpilacion-y-puertas-nativas
│   ├── Ejecucion-con-Qililab
│   └── Costes-y-Slurm
└── 7. Referencia
    ├── Decisiones-y-tutorias
    ├── Limitaciones-conocidas
    ├── Glosario
    └── Preguntas-frecuentes
```

## Contenido y fuentes de cada página

| Página | Qué explica | Fuentes en el repositorio |
|---|---|---|
| **Home** | Qué es la plataforma, estado actual en una tabla y por dónde empezar según el perfil (usuario, desarrollador, evaluador). | `README.md`, `AGENTS.md` §3 |
| Instalacion-y-entornos | Los tres entornos (`qml_env`, `.venv-py310` y `.venv-build`), sus versiones de Python y para qué sirve cada uno; `requirements.txt`; problemas habituales. | `README.md` («Entorno objetivo»), `AGENTS.md` §11, log §§39 y 42 |
| Ejecutar-la-Workbench | Abrir, crear desde plantilla, configurar nodos, estimar tiempos, ejecutar, cancelar, exportar y gestionar varios proyectos. Con capturas. | `docs/workbench/README.md` |
| Ejecutable-de-Windows | Generar `QML Workbench.exe`, qué incluye y qué no (sin Torch) y `--selftest`. | `packaging/`, log §43 |
| QCNN-y-codificaciones | Circuito de 4 qubits, codificaciones angular y de fase, convolución, pooling lógico, lectura ⟨Z⟩ y etiquetas −1/+1. | `src/data_encoding.py`, `src/qcnn_circuit.py`, `src/pooling.py`, memoria cap. 5 |
| Arquitecturas-y-cono-de-luz | `v1`, `v1-param-pool` y `qibo`; por qué `v1` solo usa 3 características y 5 pesos; tabla de pesos, apariciones y CNOT. | `src/qcnn_architectures.py`, `results/diagnostics/`, log §§37 y 40 |
| Entrenamiento-variacional-y-QGD | Parameter-shift; GD, Adam, SPSA y secuencial; checkpoint por validation; QGD como opción de la plataforma (no es la línea principal); legado híbrido. | `src/variational_training.py`, `src/quantum_training.py`, `docs/quantum-training-plan.md`, log §§30–34 |
| Mapa-del-repositorio | Para qué sirve cada carpeta y qué no se toca (resultados congelados). | `AGENTS.md` §4, `results/README.md` |
| Nucleo-QML | Módulos de `src/` agrupados por función: datos y métricas, simuladores, entrenamiento, hardware y estimación. | `src/*.py` (docstrings) |
| Workbench-MVC | Modelo, controladores (`WorkflowController` y `WorkspaceController`), vista, eventos e hilos. Diagrama de capas. | `docs/workbench/README.md`, log §44 |
| Dependencias-y-fronteras | Qué importa cada capa; la Workbench y la línea variacional sin Torch; cómo lo comprueban `ArchitectureTests` y `tests/test_datasets.py`. | log §§44 y 46 |
| Anadir-un-algoritmo | Paso a paso con `register_algorithm`: esquema de parámetros, `fit` y `estimate_runtime`. Lista de comprobación de pruebas. | `docs/workbench/README.md` («Cómo ampliarla») |
| Anadir-un-nodo-o-plantilla | `register_node`, puertos tipados, `supports_runtime_estimate`, `produces_final_report` y plantillas `.qmlflow`. | `src/workbench/model/` |
| Pruebas-y-calidad | Cómo ejecutar la suite en cada entorno, qué cubre cada archivo de pruebas y las comprobaciones de reproducibilidad. | `tests/`, `AGENTS.md` §12 |
| Convenciones-y-flujo-de-trabajo | Estados de las afirmaciones, commits por bloques, agentes de OpenCode y reglas de edición. | `AGENTS.md` §§5–9, `.opencode/` |
| Protocolo-experimental | Particiones y semillas, ajuste solo en train, test una vez, baselines y pre-registro. | `docs/experimental-protocol.md` |
| Fases-A-B-C | Diseño y resultados de cada fase con sus limitaciones, y lo que no se puede concluir. | `results/variational/*/README.md`, `docs/reports/variational-results.pdf`, log §§31–34 |
| Fase-D-arquitecturas | Diseño pre-registrado de la comparación (cuando se apruebe) y sus resultados. | `docs/tutor-briefing-2026-11-28.md` §5 |
| Reproducibilidad | Huellas SHA-256 de las particiones, procedencia (revisión y hash del diff), cómo repetir un experimento y comprobarlo. | `experiments/run_variational_benchmark.py`, `tests/test_datasets.py` |
| Leer-los-resultados | Estructura de `manifest.json` y `run-*.json`, y qué campo usar para cada métrica. | `results/README.md` |
| Plan-BSC | Fases del plan, solicitud RES, piloto y estado real (qué se ha ejecutado en QPU y qué no). | `docs/bsc/README.md`, `docs/bsc/res-application-draft.md` |
| Transpilacion-y-puertas-nativas | Layout, SWAPs, descomposiciones (incluidas `RXX/RYY/RZZ`) y supuestos de topología. | `src/transpilation.py`, log §46 |
| Ejecucion-con-Qililab | Adaptador, prueba mínima, inferencia de checkpoints, mitigación de lectura y cómo registrar una ejecución real. | `docs/bsc/pilot-execution.md`, `results/hardware/README.md` |
| Costes-y-Slurm | Modelos de tiempo supuestos, costes por arquitectura y job arrays para MN5 y Ona. | `docs/bsc/cost-estimates*.md`, `slurm/README.md` |
| Decisiones-y-tutorias | Cronología de decisiones y briefings. | `docs/tutor-briefing-*.md`, log |
| Limitaciones-conocidas | Lista viva de limitaciones con su estado. | `AGENTS.md` §13 |
| Glosario | QCNN, parameter-shift, SPSA, Rotosolve/NFT, cono de luz, transpilación, mitigación de lectura… | `memory/frontmatter/glossary.tex` |
| Preguntas-frecuentes | Por qué no hay test en la fase A, por qué `v1` ignora x3, por qué el ejecutable no incluye Torch, etc. | — |

## Orden de redacción sugerido

1. **Home**, **Instalacion-y-entornos** y **Ejecutar-la-Workbench**: lo que necesita alguien para usar la plataforma.
2. **Mapa-del-repositorio**, **Workbench-MVC** y **Nucleo-QML**: lo que necesita alguien para modificarla.
3. Experimentación y BSC, a medida que avancen la fase D y las ejecuciones reales.
