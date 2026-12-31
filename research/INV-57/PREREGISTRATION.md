# INV-57 — ¿Cuánta capacidad cuesta certificar? (Preregistro, BLOQUEADO antes de la ejecución confirmatoria)

**Fecha:** 2026-12-31. El investigador pidió ejecutarlo directamente, sin revisión previa del texto. Huella en `PREREGISTRATION.sha256`.

## 1. Pregunta

En `INV-46b` una base latente sin certificar resolvía más del doble que los métodos certificados. Esa diferencia mezcla varias causas. Aquí se usa **un único diccionario de funciones compartidas**, compilado a programas reales y con todos sus bytes contados, y solo cambia la condición para aceptar cada habilidad:

| Condición | Qué exige | ¿Certifica? |
|---|---|---|
| `none` | nada sobre el error máximo | no |
| `attack` | que el peor error **encontrado** (20.000 puntos más búsqueda local) no supere ε | no; es el límite superior de lo que podría aceptar cualquier verificador |
| `certified` | que la cota sólida en todo el dominio no supere ε | sí |

## 2. Hipótesis (ε = 0,30; 60 familias × 12; 4 agentes; 8 KiB)

- **H1 — el verificador no es el cuello de botella** si se le dan 32.768 divisiones en vez de 512: `certified / attack ≥ 90 %` (extremo inferior del IC95).
- **H2 — el diccionario certificado supera a los rivales certificados:** `≥ 25 %` más tareas que el mejor, por semilla, entre concatenar, reenlace voraz y Ciclo 2, cada uno con el verificador antiguo y con el reforzado. IC95 inferior `> 0` y ganancia en `≥ 90 %` de las semillas.
- **H3 — exigir error máximo sí cuesta:** `attack / none ≤ 85 %` (extremo superior del IC95).

H1 y H2 exigen además: 0 falsas aceptaciones, auditoría racional exacta y recarga correctas en todas las semillas, presupuesto respetado y Kill-Switch a 0 (semillas 300–304). **Falsación de H2:** ganancia media `< 5 %`.

## 3. Protocolo

- Desarrollo: semillas 42–51 y 101–106. Confirmatorias: **300–319, una sola ejecución**.
- El diccionario se ajusta a las salidas de los programas fusionados, nunca a las etiquetas. Tamaño (30–90) y uso de programas originales se eligen por número de habilidades guardadas, no por acierto.
- Tarea resuelta: `R² ≥ 0,75` en test, como en `INV-46`. Se informa también con `R² ≥ 0,95`.

## 4. Lo que ya se sabe del desarrollo (16 semillas)

`none` 622,9 · `attack` 485,8 · `certified` 458,9 · mejor rival medio 304,6. Ganancia por semilla entre `+36,6 %` y `+58,2 %`. Predicción: se cumplen las tres hipótesis.

## 5. Límites conocidos de antemano

- **Cómputo:** el diccionario es mucho más caro que los rivales y no se espera cumplir el `≤ 1,20×` de `INV-46`. Se informa; no es criterio aquí.
- **No reabre `INV-46`.** Es otro mecanismo, con otro coste.
- Funciones sintéticas de 6 entradas y rango 2. Los valores ε = 0,10, 0,20 y 0,45 son descriptivos.
- **Originalidad:** diccionario compartido entre tareas, **conocido** (ELLA, CoLLA); con certificación por habilidad y bytes contados, **adaptado**.
