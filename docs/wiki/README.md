# Wiki de QML Workbench

**Estado (28-nov-2026):** escritas la portada (`Home.md`), [Instalación](Instalacion.md) y [Tu primer experimento](Primer-experimento.md). El resto de páginas son esqueleto, con sus apartados por escribir.

## Qué es y qué no es

- **Es** la documentación del **producto final**: explica la plataforma de forma conceptual y práctica, con el mínimo de fundamento teórico necesario para usarla y ampliarla. Está escrita como si todo estuviera terminado. Lo que aún no existe se describe en su sitio y se marca como pendiente o previsto.
- **No es** la memoria del TFG ni un historial. Las fechas, las fases de desarrollo, las tutorías y las decisiones van en `docs/TFG-technical-log.md` y en los resúmenes para la tutoría, no aquí.
- **Es genérica respecto a los modelos.** Los fundamentos hablan de modelos de QML en general. Cada modelo concreto (de momento, la QCNN) tiene su propia página en el bloque «Modelos», con una estructura común (`Plantilla-de-modelo.md`), para que añadir un modelo sea añadir una página.

## Convenciones

- Formato de GitHub Wiki: un archivo por página (`Nombre-De-Pagina.md`), `Home.md` y `_Sidebar.md`, con enlaces del tipo `[Título](Nombre-De-Pagina)`. Se puede publicar tal cual en la wiki de GitHub o leerse en `docs/wiki/`.
- Cada página empieza con una frase en cursiva que dice para qué sirve.
- Los archivos del repositorio en los que se basa cada página están en un comentario HTML al final. GitHub no lo muestra; sirve a quien redacta.
- Las cifras de rendimiento se toman de los resultados (`results/`), nunca se escriben a mano, y se presentan como orientación, con su incertidumbre.

## Estructura

```
Home
├── Primeros pasos        Instalacion · Primer-experimento · Conceptos-clave
├── Fundamentos           Computacion-cuantica-en-breve · Aprendizaje-automatico-cuantico ·
│                         Codificacion-de-datos · Entrenamiento-y-optimizadores ·
│                         Ejecucion-exacta-shots-y-ruido · Evaluacion-y-metricas
├── Modelos               Catalogo-de-modelos · Modelo-QCNN · Plantilla-de-modelo
├── Guía de uso           La-interfaz · Flujos-y-nodos · Datos · Configurar-y-ejecutar ·
│                         Resultados-y-exportacion · Proyectos
├── Experimentación       Buenas-practicas · Experimentos-por-lotes · Reproducibilidad ·
│   avanzada              Formato-de-resultados
├── Hardware cuántico     Ejecutar-en-hardware-real · Transpilacion · Backends
├── Desarrollo            Arquitectura · Mapa-del-codigo · Anadir-un-modelo · Anadir-un-nodo ·
│                         Anadir-un-dataset-o-backend · Pruebas · Contribuir
└── Referencia            Catalogo-de-nodos · Linea-de-ordenes · Limitaciones · Glosario ·
                          Preguntas-frecuentes
```

## Orden de redacción sugerido

1. **Para usar la plataforma:** Home, Instalación, Tu primer experimento, Conceptos clave, La interfaz.
2. **Para entenderla:** los Fundamentos, el Catálogo de modelos y Modelo QCNN.
3. **Para el uso avanzado y la ampliación:** Experimentación avanzada, Hardware cuántico, Desarrollo y Referencia.
