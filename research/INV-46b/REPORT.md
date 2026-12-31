# INV-46b — Informe: fusión certificada de bibliotecas (`FALSIFICADO`)

**Fecha:** 2026-12-31. Preregistro `2dd753dd…`, semillas 200–219, una sola ejecución en GCP (`c2d-highcpu-32`). Datos: [inv46b_results.json](../../experiments/inv46b_library_merge/inv46b_results.json). Decisiones y desarrollo: [IMPLEMENTATION_NOTES.md](IMPLEMENTATION_NOTES.md).

## Resultado confirmatorio

| Brazo (`N = 12`, 720 tareas, `8 KiB`) | Tareas resueltas (media) |
|---|---|
| Concatenar | 283,3 |
| Reenlace voraz certificado | 297,4 |
| **Ciclo 2** | **301,4** |
| INT8 compacto | 122,0 |
| Base latente tipo ELLA/CoLLA (**sin certificar**, optimista) | 673,0 |

| Criterio | Umbral | Medido | Cumple |
|---|---|---|---|
| Ganancia frente al mejor rival | `≥ 25 %` | `+1,4 %` (IC95 `-0,2 %` a `+2,7 %`) | no |
| Semillas con ganancia | `≥ 90 %` | `14/20` | no |
| Bytes recuperados | `≥ 6.000` | `982` | no |
| Cómputo relativo | `≤ 1,20×` | `1,24×` | no |
| Deriva | `≤ 0,002` | `0,0016` | sí |
| Falsas aceptaciones / auditoría exacta | `0` / todas | `0` / `19 de 20` | **no** |
| Kill-Switch | `0` | `0` | sí |

- **H1 (secuencial): se cumple**, `+0,0 %` (IC95 `-0,1 %` a `+0,2 %`). Sin pista, el Ciclo 2 no aporta en ese flujo.
- **H2: `FALSIFICADO`**. El reenlace queda a menos del `5 %`, que era la regla de falsación.
- **H3 (`N = 48`):** `+0,3 %` (IC95 `-1,2 %` a `+2,0 %`). Está bajo el `25 %`, pero no por el motivo previsto: tampoco lo alcanza con `N = 12`.
- Con el mismo formato de registro que el rival: `+0,9 %` (IC95 `-0,8 %` a `+2,4 %`).
- Control de familias no compartidas: `+5,6 %` (IC95 `+3,8 %` a `+7,8 %`), cuando se esperaba `≈ 0`. Las familias del generador se parecen más de lo supuesto, así que este control no aísla bien el efecto.

## Fallo encontrado en el motor

La semilla 214 no pasó la auditoría exacta. Al deshacer un descubrimiento, `_try_discover_subspace_on_subset` restauraba el diccionario, pero no los límites ya modificados de las habilidades dependientes. Consecuencias: algún límite guardado quedaba por debajo del real (el verificador exacto lo rechaza) y el error acumulado quedaba inflado, lo que restaba margen al propio Ciclo 2. El fallo ya estaba en `fef3738`. Corregido, con [test de regresión](../../tests/test_library_merge.py).

**Análisis posterior, exploratorio** ([posthoc_bugfix.json](../../experiments/inv46b_library_merge/posthoc_bugfix.json)), con el motor corregido y auditoría exacta limpia en todas las semillas:

| Semillas | `N = 12` | `N = 48` |
|---|---|---|
| 200–219 | `+3,0 %` (IC95 `+1,7 %` a `+4,3 %`) | `+2,4 %` (IC95 `+1,2 %` a `+3,8 %`) |
| Desarrollo (20) | `+2,7 %` (IC95 `+1,4 %` a `+3,9 %`) | `+1,6 %` (IC95 `+0,3 %` a `+2,8 %`) |

El fallo ocultaba parte del efecto, pero no cambia el veredicto.

## Por qué falla

1. **El modelo de costes partía de una premisa falsa.** Suponía que todas las habilidades llegan crudas; solo llega cruda en torno al `11 %`, porque cada agente ya reutiliza lo suyo.
2. **Lo que queda crudo es poco sustituible.** El `71 %` de los reenlaces rechazados en desarrollo tiene un contraejemplo concreto.
3. **Hipótesis, no demostrada:** el cuello de botella es la exigencia de certificación (`sup |error| ≤ 0,30`), no la falta de estructura común. La base latente sin certificar resuelve más del doble con los mismos bytes, aunque es optimista y solo se le pide `R² ≥ 0,75`.

## Límites

Funciones sintéticas de 6 entradas y rango 2. No descarta el Ciclo 2 en otros dominios ni con otra norma de error. El rival latente no es una reproducción de ELLA ni de CoLLA.
