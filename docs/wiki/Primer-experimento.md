# Tu primer experimento

_Recorrido guiado de diez minutos: de abrir la aplicación a leer un resultado._

Vas a entrenar un clasificador cuántico que distingue dos especies de flor del conjunto de datos Iris, comprobar si aprende y compararlo con un clasificador clásico. No hace falta escribir código. Si aún no tienes la aplicación, empieza por la [Instalación](Instalacion).

## 1. Abrir la plantilla de clasificación

Abre QML Workbench. Se carga la plantilla **«Clasificación QML»**, un flujo de cuatro nodos ya conectados:

```
Dataset ──▶ QML ──▶ Procesado de resultados ──▶ Resultados
```

- **Dataset** carga los datos.
- **QML** parte los datos, los prepara y entrena el modelo.
- **Procesado de resultados** calcula las métricas y las referencias clásicas.
- **Resultados** presenta el informe y puede exportarlo.

Si ves la página de inicio, pulsa **Nuevo desde «Clasificación QML»** o usa `Ctrl+N`.

## 2. Elegir los datos

Haz clic en el nodo **Dataset**. En el panel **Parámetros** de la derecha, la **Fuente** es **Iris (setosa / versicolor)**:
- 100 flores de dos especies;
- cuatro medidas por flor, que son las características;
- 50 flores de cada especie.

Déjalo así. Los otros conjuntos disponibles y la carga de tus propios CSV se explican en [Trabajar con datos](Datos).

## 3. Revisar el modelo

Haz clic en el nodo **QML**. El formulario agrupa los parámetros:

| Grupo | Qué controla | Valor en la plantilla |
|---|---|---|
| Algoritmo | El modelo que se entrena | QCNN variacional (4 qubits) |
| Partición | Cómo se reparten los datos y con qué semilla | 70 % entrenamiento, 15 % validación, 15 % test; semilla 42 |
| Modelo | Variante del circuito y codificación de los datos | Arquitectura `v1`, codificación angular |
| Optimización | Cómo se ajustan los pesos | Optimizador secuencial, 20 pasos |
| Ejecución | Cómo se simula el circuito | Exacta |
| Semillas | Inicialización de los pesos y muestreo | 19 y 101 |

Los cambios válidos se aplican al momento. Si un valor no es válido, por ejemplo unos porcentajes que no suman 100, el formulario lo indica y no se aplica.

Debajo del formulario, el recuadro **Tiempo estimado** muestra cuánto tardará el entrenamiento en tu equipo y cuánto costaría en un procesador cuántico real. Con la plantilla, la simulación tarda menos de un segundo.

> **Qué hace el modelo.** Cada flor se codifica en cuatro qubits, una medida por qubit. El circuito tiene pesos ajustables, se mide un qubit y el signo del resultado decide la especie. Entrenar consiste en buscar los pesos que mejor separan las especies de entrenamiento. Lo explican con más detalle [Aprendizaje automático cuántico](Aprendizaje-automatico-cuantico) y [Modelo: QCNN](Modelo-QCNN).

## 4. Ejecutar

Pulsa **«Ejecutar flujo»** o `F5`:
- cada nodo muestra su estado y su progreso, y el del modelo indica el paso y el tiempo restante;
- para cancelar, pulsa `Esc`; la ejecución se detiene aunque esté a mitad de un paso.

Al terminar, los cuatro nodos aparecen en estado **Hecho**.

## 5. Leer el resultado

Los paneles inferiores muestran el informe. Con la plantilla sin cambios deberías ver exactamente estos valores, porque todo está fijado por semillas:

| | Entrenamiento | Validación | Test |
|---|---|---|---|
| **QCNN** | 0,943 | 0,933 | **0,867** |
| Clase mayoritaria | | | 0,467 |
| Regresión logística | | | 1,000 |

**Cómo leerlo:**
- **El modelo aprende.** Acierta 13 de las 15 flores de test, muy por encima de la referencia que siempre predice la misma especie (clase mayoritaria).
- **El modelo se eligió con validación.** De todos los pasos del entrenamiento se conservó el de menor error en validación, que fue el paso 15. Test solo se usa al final, una vez, para no hacer trampa sin querer.
- **La referencia clásica gana.** Una regresión logística con las mismas cuatro medidas acierta todas. Estas dos especies son fáciles de separar, así que este experimento demuestra que el flujo funciona, no que el modelo cuántico tenga ventaja.
- **Con 15 flores de test, cada acierto vale casi siete puntos.** Una diferencia pequeña entre dos configuraciones puede ser casualidad. Consulta [Evaluación y métricas](Evaluacion-y-metricas).

Cambia el contenido de los paneles con sus selectores:
- el izquierdo muestra la accuracy por partición o la tabla de métricas;
- el derecho, las curvas de entrenamiento, la matriz de confusión o el registro.

Haz doble clic en el nodo **Resultados** para abrir el informe completo.

## 6. Experimentar

Cambia un parámetro del nodo **QML** y vuelve a ejecutar. Solo se recalcula lo que depende del cambio. Algunas ideas:

- **Arquitectura → `v1` con pooling parametrizado.** Es una variante del circuito que aprovecha las cuatro medidas, mientras que la `v1` solo usa tres ([Modelo: QCNN](Modelo-QCNN)).
- **Codificación → Fase.** Codifica cada medida de otra manera ([Codificación de datos](Codificacion-de-datos)).
- **Optimizador → Adam** o **SPSA.** Compara el resultado y el número de circuitos que ha necesitado ([Entrenamiento y optimizadores](Entrenamiento-y-optimizadores)).
- **Semilla de partición → otra.** Comprueba cuánto cambia el resultado con otro reparto de las flores.
- **Ejecución → Shots** o **Shots + ruido.** Simula la incertidumbre de medir un procesador real ([Ejecución: exacta, con shots y con ruido](Ejecucion-exacta-shots-y-ruido)).

Para comparar dos configuraciones lado a lado, abre otro proyecto en una pestaña nueva con `Ctrl+N`.

## 7. Guardar y exportar

- **Guardar el proyecto:** `Ctrl+S` lo guarda como un archivo `.qmlflow`, que conserva el flujo y todos sus parámetros.
- **Exportar el informe:** en el nodo **Resultados**, activa «Exportar informe JSON» o «Exportar métricas CSV», elige la ruta y vuelve a ejecutar. El CSV usa por defecto el formato de Excel en español.

## Siguientes pasos

- [Conceptos clave de la plataforma](Conceptos-clave): el vocabulario completo.
- [La interfaz](La-interfaz): todas las partes de la ventana y los atajos.
- [Buenas prácticas experimentales](Buenas-practicas): cómo pasar de un experimento de prueba a conclusiones sólidas.

<!-- Fuentes internas para redactar esta página:
     - docs/workbench/README.md
     - src/workbench/templates/clasificacion-qml.qmlflow
     - Resultado verificado: packaging/workbench_launcher.py --selftest y
       python -m src.workbench.run --template clasificacion-qml (28-nov-2026)
-->
