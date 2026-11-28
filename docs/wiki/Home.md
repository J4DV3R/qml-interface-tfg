# QML Workbench

QML Workbench es una aplicación de escritorio para **experimentar con modelos de aprendizaje automático cuántico (QML)** sin necesidad de programar. Un experimento se monta como un flujo de nodos: unos datos, un modelo, su evaluación y un informe. La plataforma lo ejecuta en un simulador cuántico, lo compara con referencias clásicas y guarda todo lo necesario para repetirlo. El mismo modelo puede prepararse después para un procesador cuántico real.

```
 ┌──────────┐     ┌──────────────┐     ┌────────────────────────┐     ┌────────────┐
 │ Dataset  │ ──▶ │ Modelo (QML) │ ──▶ │ Procesado de resultados│ ──▶ │ Resultados │
 └──────────┘     └──────────────┘     └────────────────────────┘     └────────────┘
  datos            partición,           métricas y referencias          informe y
                   entrenamiento        clásicas                        exportación
```

## Qué puedes hacer

- **Entrenar y evaluar** clasificadores cuánticos con conjuntos de datos integrados o con tus propios CSV.
- **Comparar** modelos y sus variantes, codificaciones de datos, optimizadores y modos de ejecución: exacta, con shots y con ruido.
- **Saber antes de ejecutar** cuánto tardará un experimento en tu equipo y cuánto costaría en hardware real.
- **Confiar en los resultados**, porque la plataforma impide por diseño los errores metodológicos habituales:
  - el preprocesado se ajusta solo con los datos de entrenamiento;
  - el modelo se elige con validación;
  - el test se evalúa una única vez;
  - siempre hay referencias clásicas con las que comparar.
- **Repetir** cualquier experimento y obtener exactamente el mismo resultado.
- **Llevar** un modelo entrenado a un procesador cuántico real.
- **Ampliar** la plataforma con tus propios modelos, nodos y conjuntos de datos.

## Por dónde empezar

| Si quieres… | Empieza por |
|---|---|
| probar la aplicación | [Instalación](Instalacion) → [Tu primer experimento](Primer-experimento) |
| entender qué hay detrás | [Computación cuántica en breve](Computacion-cuantica-en-breve) → [Aprendizaje automático cuántico](Aprendizaje-automatico-cuantico) → [Catálogo de modelos](Catalogo-de-modelos) |
| hacer experimentos rigurosos | [Evaluación y métricas](Evaluacion-y-metricas) → [Buenas prácticas](Buenas-practicas) → [Reproducibilidad](Reproducibilidad) |
| ejecutar en hardware real | [Ejecutar en hardware real](Ejecutar-en-hardware-real) → [Backends](Backends) |
| ampliar la plataforma | [Arquitectura](Arquitectura) → [Añadir un modelo](Anadir-un-modelo) |

## Contenido

**Primeros pasos**

- [Instalación](Instalacion): instalar la plataforma como usuario (ejecutable) o como desarrollador (entorno Python).
- [Tu primer experimento](Primer-experimento): recorrido guiado de diez minutos, desde abrir la aplicación hasta leer un resultado.
- [Conceptos clave de la plataforma](Conceptos-clave): el vocabulario mínimo para usarla (proyecto, flujo, nodo, modelo, ejecución e informe).

**Fundamentos**

- [Computación cuántica en breve](Computacion-cuantica-en-breve): qubits, puertas, circuitos y medida.
- [Aprendizaje automático cuántico](Aprendizaje-automatico-cuantico): qué es un modelo de QML y en qué se diferencia de uno clásico.
- [Codificación de datos](Codificacion-de-datos): cómo un dato clásico se convierte en un estado cuántico.
- [Entrenamiento y optimizadores](Entrenamiento-y-optimizadores): cómo aprende un modelo y qué optimizador elegir.
- [Ejecución: exacta, con shots y con ruido](Ejecucion-exacta-shots-y-ruido): qué simula cada modo y cuándo usarlo.
- [Evaluación y métricas](Evaluacion-y-metricas): cómo saber si un modelo funciona de verdad.

**Modelos**

- [Catálogo de modelos](Catalogo-de-modelos): qué modelos hay y cómo elegir.
- [Modelo: red convolucional cuántica (QCNN)](Modelo-QCNN): estructura, variantes y cuándo usarla.
- [Plantilla de página de modelo](Plantilla-de-modelo): estructura común para documentar un modelo nuevo.

**Guía de uso**

- [La interfaz](La-interfaz) · [Flujos y nodos](Flujos-y-nodos) · [Trabajar con datos](Datos) · [Configurar y ejecutar un modelo](Configurar-y-ejecutar) · [Resultados y exportación](Resultados-y-exportacion) · [Proyectos](Proyectos)

**Experimentación avanzada**

- [Buenas prácticas experimentales](Buenas-practicas) · [Experimentos por lotes](Experimentos-por-lotes) · [Reproducibilidad](Reproducibilidad) · [Formato de resultados](Formato-de-resultados)

**Hardware cuántico**

- [Ejecutar en hardware real](Ejecutar-en-hardware-real) · [Transpilación](Transpilacion) · [Backends de ejecución](Backends)

**Desarrollo**

- [Arquitectura del software](Arquitectura) · [Mapa del código](Mapa-del-codigo) · [Añadir un modelo](Anadir-un-modelo) · [Añadir un nodo o una plantilla](Anadir-un-nodo) · [Añadir datos o un backend](Anadir-un-dataset-o-backend) · [Pruebas](Pruebas) · [Contribuir](Contribuir)

**Referencia**

- [Catálogo de nodos](Catalogo-de-nodos) · [Línea de órdenes](Linea-de-ordenes) · [Limitaciones conocidas](Limitaciones) · [Glosario](Glosario) · [Preguntas frecuentes](Preguntas-frecuentes)

## Licencia

QML Workbench se distribuye bajo la licencia GNU LGPL 2.1 (archivo `LICENSE` del repositorio).
