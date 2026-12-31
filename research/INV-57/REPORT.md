# INV-57 — Informe: cuánta capacidad cuesta certificar (`APROBADO`, 3 de 3 hipótesis)

**Fecha:** 2026-12-31. Preregistro `2209287d…`, semillas 300–319, una sola ejecución en GCP (`c2d-highcpu-32`). Datos: [inv57_results.json](../../experiments/inv57_cost_of_certification/inv57_results.json). Código: [run_inv57.py](../../experiments/inv57_cost_of_certification/run_inv57.py).

## Resultado (4 agentes, 720 tareas, 8 KiB, ε = 0,30)

| Método | Tareas con `R² ≥ 0,75` | Con `R² ≥ 0,95` |
|---|---|---|
| Concatenar | 284,1 | 125,0 |
| Reenlace voraz certificado | 296,0 | 132,2 |
| Ciclo 2 certificado | 302,1 | 134,8 |
| Ciclo 2, verificador reforzado | 301,8 | 135,1 |
| **Diccionario compartido certificado** | 463,1 | 205,1 |
| Diccionario, verificador antiguo (512 divisiones) | 346,9 | 173,1 |
| Diccionario, peor error encontrado ≤ ε (sin certificar) | 486,9 | 207,2 |
| Diccionario sin límite de error (sin certificar) | 627,4 | 225,3 |

| Hipótesis | Umbral | Medido | Resultado |
|---|---|---|---|
| H1: `certified / attack` | IC95 inferior `≥ 90 %` | `95,1 %` (IC95 `94,5 %` a `95,7 %`) | se cumple |
| H2: ganancia frente al mejor rival certificado | `≥ 25 %`, `≥ 90 %` de semillas | `+51,8 %` (IC95 `+48,3 %` a `+55,3 %`), `20/20` | se cumple |
| H3: `attack / none` | IC95 superior `≤ 85 %` | `77,6 %` (IC95 `76,1 %` a `79,1 %`) | se cumple |

Controles: 0 falsas aceptaciones en 157.091 comprobaciones, auditoría racional exacta y recarga correctas en todas las semillas, presupuesto respetado y Kill-Switch a 0 (5 semillas). Con `R² ≥ 0,95` la ganancia es `+47,6 %` (IC95 `+41,1 %` a `+53,9 %`).

## Qué se deduce

1. **Certificar cuesta poco si el verificador trabaja lo suficiente:** se pierde en torno al 5 % de tareas respecto a lo máximo que podría aceptar cualquier verificador. Con el límite antiguo la ganancia del diccionario baja a `+13,7 %` (IC95 `+10,2 %` a `+17,0 %`).
2. **Lo que cuesta es exigir error máximo**, en torno al 22 % de las tareas, y depende mucho de ε: con `0,20` el diccionario certificado resuelve 299,2, como los rivales; con `0,45`, 600,3. Son valores descriptivos, y los rivales solo se midieron con `0,30`.
3. **Aprender el diccionario de forma conjunta es lo que faltaba al Ciclo 2.** El verificador reforzado, por sí solo, no mejora a los rivales.

## Límites

- **Cómputo muy superior:** como cota superior, `61×` el del reenlace. Incluye las tres condiciones, cinco tamaños de diccionario y los dos verificadores; no se ha medido el coste de usar solo la variante certificada. No cumpliría el `≤ 1,20×` de `INV-46`.
- **No reabre `INV-46`**, que queda `FALSIFICADO`: es otro mecanismo y otro coste.
- Funciones sintéticas de 6 entradas y rango 2. Falta probarlo con datos reales y contra una síntesis simbólica directa (tipo Stitch), que en `INV-49` resolvía todo.
- ε = 0,30 es holgado frente a salidas de magnitud en torno a 1. La certificación es respecto a la red aprendida, no respecto a la función verdadera.
- **Originalidad: adaptado.** El diccionario compartido entre tareas es conocido (ELLA, CoLLA); se añade certificación por habilidad y contabilidad de bytes.
- `attack` es una búsqueda, no una prueba: puede no encontrar el peor punto, así que la pérdida real del verificador puede ser menor que la medida.

## Nota posterior (2026-12-31)

[`INV-58`](../INV-58/REPORT.md): una regresión directa con base compartida, sin red neuronal, resuelve las mismas tareas (`460,4` vs `463,2`) y `+52,5 %` más con `R² ≥ 0,95`. El resultado de arriba solo vale frente a métodos que parten de las mismas redes.
