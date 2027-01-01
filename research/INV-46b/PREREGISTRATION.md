# INV-46b — Preregistro (BLOQUEADO antes de implementar y ejecutar)

**Fecha:** 2026-12-31. Aprobado por el investigador; huella en `PREREGISTRATION.sha256`. No sustituye a `INV-46`, que queda `PARCIAL`. Decidido por el investigador: objetivo = fusión de bibliotecas; pesos de 8 bits también para ForwardOnly.

## 1. Por qué este régimen (deducción)

`R` = bytes de una habilidad cruda, `A` = de una abstracción, `c` = de una habilidad lineal, `r` = rango de la familia, `N` = habilidades de la familia.

- Llegada secuencial: ForwardOnly enlaza en cuanto puede y al Ciclo 2 no le queda casi nada que ahorrar (ablación sin pista: `+0,1 %`).
- Fusión: las habilidades se aprendieron sin verse y todas llegan crudas. El rival serio ya no es concatenar, sino **reenlazar**: conservar `r` crudas y expresar el resto sobre ellas.
  - Reenlace: `r·R + (N − r)·c`. Ciclo 2: `r·A + N·c`.

Tamaños medidos en semillas de desarrollo 42–51 ([storage_ceiling.py](../../experiments/inv46b_library_merge/storage_ceiling.py)): `R = 119,3`, `A = 55,0`. Techo teórico del Ciclo 2 frente al reenlace, con `r = 2`, `c = 11` y todo certificado:

| N por familia | Mismo registro | Con el registro propio del Ciclo 2 |
|---|---|---|
| 6 | +60,5 % | +70,5 % |
| 12 | +44,0 % | +57,5 % |
| 24 | +28,5 % | +44,4 % |
| 48 | +16,7 % | +34,1 % |
| 96 | +9,1 % | +27,2 % |
| 300 | +3,1 % | +21,5 % |

**La ventaja se diluye al crecer la familia.** Solo hay margen para `≥ 25 %` con familias pequeñas (`N ≲ 24`).

## 2. Hipótesis

- **H1 (secuencial, sin pista):** diferencia dentro de `±3 %`.
- **H2 (fusión, `N = 12`):** 4 agentes × 3 habilidades por familia, 60 familias. CPRN-X certifica `≥ 25 %` más tareas que el mejor rival.
- **H3 (límite, `N = 48`):** la ventaja baja del `25 %`.

**Riesgo conocido:** hoy el motor solo refactoriza `385/600` habilidades en `N = 6` (`7179 → 4122 B` de media). Un reenlace ideal ocuparía unos `2847 B`. Si no mejora, H2 fallará.

## 3. Protocolo

- `is_base_hint=False` en la llegada secuencial. En la fusión, cada agente aprende sin acceso a las bibliotecas de los demás, en todos los brazos por igual.
- Presupuesto tras la fusión: `8 KiB`. Si un brazo aloja las 720 habilidades, el resultado es `INDETERMINADO`.
- Desarrollo: semillas ya vistas (42–51, 101–110). Confirmatorias: 200–219, **una sola ejecución**.
- Registro: ambos brazos disponen de 8 bits. ForwardOnly usa el orden de cuantización que mejor le va en desarrollo (923 frente a 903 tareas de media, semillas 42–45). Se informa también el resultado con registro idéntico.
- Rivales: (a) concatenar; (b) **reenlace voraz certificado**; (c) base latente compartida al estilo ELLA/CoLLA, sin certificar, evaluada solo por `R²`; (d) INT8 compacto.
- Controles: Kill-Switch con 0 pasos; familias no compartidas (ahorro esperado `≈ 0`); programas falsos.

## 4. Criterios (sin relajar los de `INV-46`)

| Criterio | Umbral |
|---|---|
| Ganancia H2 frente al **mejor** rival certificado (a, b, d) | `≥ 25 %`, IC95 inferior `> 0` |
| Semillas con ganancia | `≥ 90 %` |
| Bytes recuperados | `≥ 6.000 B` |
| Cómputo total relativo, con fusión | `≤ 1,20×` |
| Deriva de habilidades antiguas | `≤ 0,002` |
| Falsas aceptaciones / auditoría exacta | `0` / `20 de 20` |
| Kill-Switch | `0` tareas |

**Falsación:** si el reenlace voraz queda a menos del `5 %`, descubrir abstracciones no aporta y H2 es `FALSIFICADO`.

## 5. Originalidad

- **Conocido:** base compartida y dispersa entre tareas, refinada con el tiempo (ELLA, 2013), y su versión con varios agentes que no comparten datos (CoLLA, 2017). Compresión de bibliotecas de programas (Stitch, babble). Compresión de modelos por SVD entre tareas (TSV, 2024).
- **Adaptado:** aplicar esa idea a programas certificados y contar todos los bytes.
- **No encontrado en esta revisión:** fusión de bibliotecas aprendidas por separado con equivalencia certificada en dominio continuo. No equivale a original: la búsqueda fue breve (arXiv, OpenAlex, PMLR) y se leyeron resúmenes, no textos completos.

## 6. Pendiente antes de ejecutar

Implementar la fusión y los rivales (b) y (c), y probarlos solo con semillas de desarrollo.
