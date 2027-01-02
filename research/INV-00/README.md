# INV-00 — Originalidad, Revisión Sistemática y Fundamentos de Arranque

> **Aviso, 2027-01-02.** Los rivales son reimplementaciones propias y los umbrales de rentabilidad salen de constantes supuestas, no de mediciones. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Fase:** Fase I — Originalidad y fundamentos  
**Estado:** **COMPLETADA** (2026-12-29; `8/8` pruebas automatizadas pasando en `tests/`)

---

## Estado final de las 4 subinvestigaciones

| ID | Objetivo | Entregables producidos y verificados | Estado |
|---|---|---|---|
| **INV-00.01** | Revisión sistemática de artículos científicos, tesis y patentes | [sota/PAPERS.md](../../sota/PAPERS.md) (30 refs verificadas + auditoría en texto completo de los 4 artículos más cercanos), [sota/PATENTS.md](../../sota/PATENTS.md) (7 familias de patentes + 4 tesis doctorales 2023–2026), [sota/NOVELTY_MATRIX.md](../../sota/NOVELTY_MATRIX.md); **9 PDFs descargados** en `data/downloads/papers/` y **4 descompuestos** con `paper-processing` en `data/downloads/papers/processed/`. | **Completada** |
| **INV-00.02** | Análisis de repositorios y reproducción de los rivales principales | **7 repositorios oficiales clonados** en `data/downloads/repos/`, auditoría línea a línea en [sota/REPRODUCTIONS/REPO_AUDIT.md](../../sota/REPRODUCTIONS/REPO_AUDIT.md), benchmark reproducible de 20 tareas en [sota/REPRODUCTIONS/run_rivals_benchmark.py](../../sota/REPRODUCTIONS/run_rivals_benchmark.py), resultados en [sota/REPRODUCTIONS/RESULTS.md](../../sota/REPRODUCTIONS/RESULTS.md) y `tests/test_inv00_reproductions.py` (**3/3 PASSED**). | **Completada** |
| **INV-00.03** | Identificación y formalización exacta del problema científico abierto | [OPEN_PROBLEM.md](OPEN_PROBLEM.md) + versiones refinadas de [vision/RESEARCH_QUESTION.md](../../vision/RESEARCH_QUESTION.md), [theory/DEFINITIONS.md](../../theory/DEFINITIONS.md) y [theory/HYPOTHESES.md](../../theory/HYPOTHESES.md). | **Completada** |
| **INV-00.04** | Evaluación honesta de utilidad frente a productos y optimizaciones actuales | Simulador ejecutable [amdahl_cost_model.py](amdahl_cost_model.py), datos en [utility_simulation.json](utility_simulation.json), informe en [UTILITY_ANALYSIS.md](UTILITY_ANALYSIS.md), resumen integrado en [sota/COMPETITORS.md](../../sota/COMPETITORS.md) y `tests/test_inv00_economics.py` (**5/5 PASSED**). | **Completada** |

---

## Veredicto de cierre de `INV-00` (puerta hacia `INV-01`)

1. **Originalidad verificada (sin colisión localizada):** tras leer en texto completo los 4 artículos más cercanos (ICML 2024, mar 2025, ICLR 2026, sep 2026), auditar los 7 repositorios clonados y barrer patentes/tesis, **sigue sin encontrarse** ningún sistema que cierre el bucle de *compilación de circuitos neuronales activos a programas independientes + certificación formal de equivalencia en $D$ y no-interferencia causal + reinicialización segura de pesos activos + ventaja neta bajo presupuesto total $B_{\text{total}}$ igualado*. (Ver el matiz crítico sobre NeSyBiCL Alg. 1 L8 en [OPEN_PROBLEM.md](OPEN_PROBLEM.md)).
2. **Factibilidad reforzada con mecanismos concretos:** `arXiv:2602.16823v1` aporta la codificación siamesa con $\alpha,\beta$-CROWN para no-interferencia (*patching-robustness*), y `arXiv:2609.15533v1` demuestra que el entrenamiento consciente de verificación (`SET`) reduce las cotas formales en $\approx -90\%$ y las características activas en $-81\%$.
3. **Empirismo de líneas base (`INV-00.02`):** en el flujo rotado de 20 tareas, Dense Adam y ReDo resuelven `1/20` (olvido masivo), la síntesis simbólica cruda solo `5/20` (falla sin descubrimiento representacional), y PackNet `18/20` con `0.000` de olvido pero inflando el almacenamiento a `14,160 B` (`516 B/tarea` en cabezas/sesgos) frente a `976 B` del límite teórico comprimido.
4. **Foco real de aplicación (`INV-00.04`):** descartado vender CPRN como ahorro genérico en LLMs frontera frente a *prompt caching* ($f^* = 79.6\%$). Los dominios con ventaja clara y amortización rápida son **IA científica** ($f^* = 30.8\%$), **robótica en borde** ($f^* = 38.6\%$) y **flujos auditables descubiertos de datos** ($f^* = 54.7\%$).

**Decisión:** **GO hacia `INV-01`** (`INV-01.01` Teorema del Dividendo de Consolidación, `INV-01.02` Criterio de No-Interferencia Causal, `INV-01.03` Límites de compresión y plasticidad).
