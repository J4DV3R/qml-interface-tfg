# QML Workbench

QML Workbench es una plataforma de escritorio para **experimentar con modelos de aprendizaje automático cuántico (QML)**. Permite montar un experimento como un flujo de nodos (datos, modelo, evaluación y resultados), ejecutarlo en simulación o prepararlo para hardware cuántico real, y obtener resultados reproducibles y comparables con referencias clásicas, sin necesidad de programar.

## ¿Qué puedes hacer?

- Entrenar y evaluar modelos cuánticos de clasificación con tus datos o con conjuntos integrados.
- Comparar optimizadores, codificaciones, variantes de modelo y modos de ejecución (exacto, shots y ruido).
- Estimar el tiempo y el coste de un experimento antes de lanzarlo.
- Repetir cualquier experimento con los mismos resultados.
- Preparar la ejecución en procesadores cuánticos reales.
- Añadir tus propios modelos, nodos y conjuntos de datos.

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

- [Instalación](Instalacion): Instalar la plataforma como usuario (ejecutable) o como desarrollador (entorno Python).
- [Tu primer experimento](Primer-experimento): Recorrido guiado de diez minutos: de abrir la aplicación a leer un resultado.
- [Conceptos clave de la plataforma](Conceptos-clave): El vocabulario mínimo para usarla: proyecto, flujo, nodo, modelo, ejecución, informe.

**Fundamentos**

- [Computación cuántica en breve](Computacion-cuantica-en-breve): Lo imprescindible para entender los modelos: qubits, puertas, circuitos y medida.
- [Aprendizaje automático cuántico](Aprendizaje-automatico-cuantico): Qué es un modelo de QML y en qué se parece y diferencia de uno clásico.
- [Codificación de datos](Codificacion-de-datos): Cómo un dato clásico se convierte en un estado cuántico.
- [Entrenamiento y optimizadores](Entrenamiento-y-optimizadores): Cómo aprende un modelo variacional y qué optimizador elegir.
- [Ejecución: exacta, con shots y con ruido](Ejecucion-exacta-shots-y-ruido): Qué simula cada modo de ejecución y cuándo usarlo.
- [Evaluación y métricas](Evaluacion-y-metricas): Cómo saber si un modelo funciona de verdad.

**Modelos**

- [Catálogo de modelos](Catalogo-de-modelos): Qué modelos ofrece la plataforma y cómo compararlos.
- [Modelo: red convolucional cuántica (QCNN)](Modelo-QCNN): El primer modelo de la plataforma: estructura, variantes y cuándo usarlo.
- [Plantilla de página de modelo](Plantilla-de-modelo): Estructura común que debe seguir la página de cada modelo nuevo.

**Guía de uso**

- [La interfaz](La-interfaz): Recorrido por la ventana: barra superior, pestañas, paleta, lienzo, parámetros y paneles.
- [Flujos y nodos](Flujos-y-nodos): Construir y editar flujos de trabajo.
- [Trabajar con datos](Datos): Conjuntos integrados, CSV propios y cómo se parten y preprocesan.
- [Configurar y ejecutar un modelo](Configurar-y-ejecutar): Parámetros del nodo de modelo, estimación de tiempos, ejecución y cancelación.
- [Resultados y exportación](Resultados-y-exportacion): Leer el informe y exportarlo.
- [Proyectos](Proyectos): Guardar, abrir y trabajar con varios proyectos a la vez.

**Experimentación avanzada**

- [Buenas prácticas experimentales](Buenas-practicas): Cómo diseñar un experimento cuyas conclusiones se sostengan.
- [Experimentos por lotes (línea de órdenes)](Experimentos-por-lotes): Lanzar estudios sistemáticos con los scripts y en clúster.
- [Reproducibilidad](Reproducibilidad): Repetir un experimento y comprobar que da lo mismo.
- [Formato de resultados](Formato-de-resultados): Estructura de los archivos que produce la plataforma.

**Hardware cuántico**

- [Ejecutar en hardware real](Ejecutar-en-hardware-real): Qué cambia al pasar de la simulación a un procesador cuántico.
- [Transpilación](Transpilacion): Adaptar un circuito a la topología y a las puertas nativas.
- [Backends de ejecución](Backends): Simuladores y proveedores de hardware disponibles.

**Desarrollo**

- [Arquitectura del software](Arquitectura): Cómo está organizada la plataforma por dentro.
- [Mapa del código](Mapa-del-codigo): Qué hay en cada carpeta y en cada módulo.
- [Añadir un modelo](Anadir-un-modelo): Incorporar un algoritmo nuevo paso a paso.
- [Añadir un nodo o una plantilla](Anadir-un-nodo): Ampliar el editor de flujos.
- [Añadir un conjunto de datos o un backend](Anadir-un-dataset-o-backend): Ampliar los datos y los destinos de ejecución.
- [Pruebas](Pruebas): Ejecutar y ampliar la batería de pruebas.
- [Contribuir](Contribuir): Normas para proponer cambios.

**Referencia**

- [Catálogo de nodos](Catalogo-de-nodos): Referencia de cada nodo: entradas, salidas y parámetros.
- [Línea de órdenes](Linea-de-ordenes): Referencia de los comandos y scripts.
- [Limitaciones conocidas](Limitaciones): Lo que la plataforma no hace (todavía).
- [Glosario](Glosario): Términos de QML y de la plataforma.
- [Preguntas frecuentes](Preguntas-frecuentes): Respuestas cortas a dudas habituales.
