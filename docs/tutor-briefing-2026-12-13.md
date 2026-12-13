# Resumen para la tutoría: fase D y estado de la memoria

**Fecha:** 13 de diciembre de 2026.
**Periodo:** desde la tutoría del 28 de noviembre hasta hoy.
**Base:** `main` en `6b854e7`.
**Briefing anterior:** `docs/tutor-briefing-2026-11-28.md`.
**PDF:** `docs/reports/tutor-briefing-2026-12-13.pdf`.

Estados:
- **Propuesto:** solo aparece en un plan.
- **Implementado:** el código existe, sin evaluar.
- **Validado:** una prueba concreta se ha superado.
- **Evaluado:** experimento con resultados persistidos y analizados.

## 1. En resumen

- **La fase D está evaluada.** Compara las tres arquitecturas con el protocolo de la fase C (1 662 entrenamientos, en simulación exacta). Corregir la cancelación de CNOT de `v1` mejora la accuracy de forma consistente. `qibo` apenas mejora a `v1-param-pool` y cuesta unas 4 veces más circuitos. La QCNN se acerca mucho a la regresión logística en Breast Cancer, pero no la supera.
- **La memoria tiene 100 páginas.** Ya están escritos:
  - el estado del arte, con 32 referencias verificadas;
  - los diagramas y las capturas;
  - el cierre;
  - el cronograma;
  - los resultados de la fase D;
  - las conclusiones;
  - el resumen y el abstract.

  Quedan 6 marcadores, y casi todos dependen de información de la tutoría (sección 5).

## 2. Qué ha cambiado desde el 28 de noviembre

| Fecha | Cambio | Estado | Evidencia |
|---|---|---|---|
| 29-nov | Wiki de producto en GitHub: 37 páginas con capturas, enlaces comprobados. | Publicada | Log §46 |
| 6-dic | Pre-registro de la fase D (diseño, ajuste y análisis fijados antes de ejecutar). | — | `results/variational/D-architectures/README.md`, commit `92be3ca` |
| 6-dic | Memoria: bibliografía verificada, contexto, estado del arte, 6 diagramas TikZ, capturas, capítulo de cierre, cronograma real y conclusiones sobre la plataforma. | Redactado | Log §47 |
| 6–13-dic | Ejecución de la fase D. Dos apagados del equipo interrumpieron 20 invocaciones; se conservaron y se repitieron enteras. | Evaluado | Log §48 |
| 13-dic | Análisis pre-registrado (`experiments/analyze_architectures.py`), que se niega a analizar diseños incompletos. | Evaluado | `D-architectures/analysis.md` |
| 13-dic | Memoria: resultados de la fase D, conclusiones generales y sobre la QCNN, resumen y abstract. | Redactado | `memory/` |

## 3. Fase D: comparación de arquitecturas (Evaluado, solo simulación)

### Diseño (pre-registrado)

**Datos y semillas:**
- las mismas 10 particiones por dataset que la fase C (Breast Cancer con PCA 4 e Iris binario);
- codificación angular y de fase;
- 8 semillas de inicialización;
- simulación exacta;
- test evaluado una sola vez.

**Alcance reducido antes de ver resultados.** Con la rejilla completa de la fase C, `qibo` habría necesitado unas 76 h de CPU. Por eso solo se usan dos optimizadores:
- **Bloque principal:** Adam con 100 pasos.
- **Bloque secundario:** secuencial con patience 10.

**Ajuste de la tasa de Adam** en validation, sin test, en la partición 42 de Breast Cancer:
- `v1-param-pool`: 0,2.
- `qibo`: 0,8. Quedó en el borde de la rejilla tras las dos ampliaciones permitidas.

**Análisis:** Wilcoxon sobre las 10 particiones, con Holm dentro de cada dataset y bloque (6 comparaciones).

**Comprobaciones:**
- `v1` reproduce exactamente la fase C;
- las huellas de partición coinciden;
- los entrenamientos interrumpidos que llegaron a escribirse son idénticos a los repetidos.

### Resultados del bloque principal (accuracy de test, media sobre 10 particiones)

| Dataset | Cod. | `v1` | `v1-param-pool` | `qibo` | Logística |
|---|---|---|---|---|---|
| Breast Cancer | angular | 0,911 | 0,923 | 0,927 | 0,937 |
| Breast Cancer | fase | 0,874 | 0,931 | 0,937 | 0,937 |
| Iris | angular | 0,903 | 0,997 | 1,000 | 1,000 |
| Iris | fase | 0,855 | 0,924 | 0,994 | 1,000 |
| Circuitos por entrenamiento (Breast Cancer) | | 1 313 400 | 2 029 800 | 8 159 000 | — |

- **Corregir `v1` ayuda.** Las arquitecturas corregidas superan a `v1` en las 8 comparaciones, y 7 son significativas tras Holm. Por ejemplo, en Breast Cancer con codificación de fase: +0,057 y +0,063, con las 10 particiones a favor.
- **`qibo` frente a `v1-param-pool`:** solo hay diferencia significativa en Iris con codificación de fase (+0,070, p de Holm 0,012). En Breast Cancer, +0,005 y +0,006, sin significación.
- **Frente a la logística:** la diferencia en Breast Cancer pasa de −0,026/−0,063 con `v1` a entre −0,015 y −0,001. Con `qibo` y codificación de fase el IC95 % incluye el 0. En Iris, `qibo` con codificación angular la iguala en las 10 particiones.
- **Bloque secundario:** mismo patrón.
- **Coste del secuencial (descriptivo):** su ventaja en circuitos frente a Adam se pierde con más pesos. Hasta el checkpoint, Adam usa entre 4,4 y 11,3 veces más circuitos con `v1` y prácticamente los mismos con `qibo`.

### Límites

- Las arquitecturas difieren en número de pesos (8, 12 y 42), así que no se separa el efecto del pooling del de la capacidad.
- La tasa de `qibo` quedó en el borde de la rejilla de ajuste.
- Iris tiene 15 casos de test por partición.
- Es solo simulación exacta: sin shots, ruido ni QPU.

## 4. Estado de la memoria

- **Compilación:** 100 páginas, sin errores ni referencias sin resolver (compilación de comprobación en una copia de trabajo).
- **Capítulos:** todos tienen contenido, y los resultados se insertan desde tablas generadas a partir de los JSON.
- **Marcadores pendientes:** 6, en 5 temas:
  1. la planificación inicial y su comparación con el cronograma real (capítulos 3 y 8);
  2. los resultados en hardware real (capítulo 7);
  3. la evaluación de usabilidad con usuarios (capítulo 7);
  4. el entorno de MareNostrum5 (anexo A);
  5. la revisión final del glosario.

## 5. Qué necesito de la tutoría

1. **Siguiente algoritmo QML.** ¿Se implementa uno antes del depósito, para demostrar la extensibilidad con un segundo algoritmo, o queda como trabajo futuro? Si se implementa, ¿cuál?
2. **Hardware real.**
   - ¿Hay resultados del piloto del 24-nov? Para registrarlos en `results/hardware/` hacen falta los counts, la runcard sin credenciales, el comando, la revisión del código y la calibración de lectura.
   - ¿Qué alcance tendrá el BSC en la memoria?
3. **Fechas** de depósito y defensa, para planificar lo que queda.
4. **Planificación inicial.** El cronograma de los capítulos 3 y 8 necesita el plan con el que empezó el proyecto, y el repositorio no lo conserva.
5. **Usabilidad.** ¿Se espera un estudio con usuarios? Si es así, ¿con cuántas personas y qué tareas?
6. **Resultados oficiales de la memoria** (decisión 4, abierta desde noviembre). Propuesta:
   - la fase C como resultado de los optimizadores;
   - la fase D como resultado de las arquitecturas;
   - ambas en simulación, con A y B como antecedentes.
7. **QGD.** Confirmar que basta con presentarlo como opción implementada de la plataforma, con la actualización modular documentada como desviación del plan inicial.
8. **Opcional: ampliar la fase D.** Por ejemplo:
   - ampliar el ajuste de `qibo`;
   - repetir con shots y ruido las arquitecturas corregidas;
   - separar pooling y número de pesos.

   Solo si hay tiempo y se considera útil para la memoria.

## 6. Fuentes

- `results/variational/D-architectures/README.md` y `analysis.md`/`analysis.json`;
- `docs/TFG-technical-log.md` (secciones 47 y 48);
- `memory/chapters/07-experimentation.tex` y `10-conclusions.tex`;
- `docs/reports/tables/tab_phaseD_*.tex`.
