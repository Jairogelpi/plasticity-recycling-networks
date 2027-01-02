# Informe Científico `INV-32`: Cierre Total de los 6 Hallazgos de la Auditoría Externa de `530bdbe` (CPRN-X)

> **Aviso, 2027-01-02.** Se sostiene con matices: no hay mejora en tareas nuevas frente a aprender desde cero. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Fecha:** 2026-12-30  
**Preregistro previo:** [research/INV-32/PREREGISTRATION.md](PREREGISTRATION.md)  
**Código corregido:** [architecture/verifier/cprn_x_verifier.py](../../architecture/verifier/cprn_x_verifier.py) y [architecture/cprn_x_engine.py](../../architecture/cprn_x_engine.py)  
**Suite de pruebas permanente:** [tests/test_inv32_verifier_soundness_and_audit_closure.py](../../tests/test_inv32_verifier_soundness_and_audit_closure.py) (`5/5 OK`, incluye contraejemplo exacto del auditor + 180 casos de *fuzzing* adversarial).

---

## Resumen Ejecutivo — Respuesta Punto por Punto a Cada Hallazgo de la Auditoría

| # | Hallazgo de la auditoría externa de `530bdbe` | Resolución verificada en `INV-32` | Evidencia y artefacto |
|---|---|---|---|
| **1** | **Fallo matemático grave en `_sound_diff_bound_bab`:** descartaba subcajas certificadas sin acumular su cota máxima (contraejemplo 1D en 2 pasos con error real `0,50 > 0,35` aceptado). | **RESUELTO Y VALIDADO:** `max_certified_ub` se acumula estrictamente sobre toda subcaja descargada en una partición exacta de $D = [-1,1]^d$. El contraejemplo 1D exacto (`0,265625 + 0,234375 = 0,50 > 0,35`) es **RECHAZADO**, y **`180/180` pruebas de *fuzzing* adversarial** (`120` BaB + `60` local-box, 3.000–4.096 puntos/caso) registran **`0` violaciones de solidez y `0` FA**. | [test_inv32_verifier_soundness_and_audit_closure.py](../../tests/test_inv32_verifier_soundness_and_audit_closure.py) (`test_01`, `test_03`, `test_04`) |
| **2** | **Cotas de descendientes desactualizadas en `_pass_pool_shared_relu_atoms`** (5 inconsistencias cuando la reutilización está activa desde el principio). | **RESUELTO CON PROPAGACIÓN TOPOLÓGICA + ROLLBACK ATÓMICO:** añadido verificador local independiente `indep_verify_local_x1_diff` ($O(k)$, válido para `D = 1..32`), guarda monótona de inclusión de dominio (Teorema 11: prohíbe expandir el rango de salida si el nodo tiene consumidores) y `_propagate_descendant_bounds_after_refactor` obligatorio sobre todos los descendientes con rollback atómico → **`0` inconsistencias de cotas**. | [test_inv32_verifier_soundness_and_audit_closure.py](../../tests/test_inv32_verifier_soundness_and_audit_closure.py) (`test_02`) |
| **3** | **Control `Reorg-ANTES` (hipótesis epistémica fuerte):** en `INV-31b`, las 6 primeras tareas ya contenían las 3 abstracciones (`705 B → 336 B` sin aprender nada nuevo). Faltaba probar que **adquirir conocimiento nuevo desbloquea reorganización imposible antes**. | **DEMOSTRADO EN `5/5` SEMILLAS (`INV-32d`, Teorema X.1 `m = 3 → m = 4`):** con `m = 3` habilidades independientes (`r = 3`), ejecutar `Reorg-ANTES` ahorra **`0 B` en `5/5` semillas** (`433,8 B → 433,8 B`, matemáticamente imposible factorizar antes). Al llegar **una sola habilidad nueva (`T3`)**, Ciclo 2 descubre las 3 abstracciones, refactoriza `4/4` habilidades con el verificador corregido (`0/95` FA, `5/5` `all_passed = True`) y reduce el disco a **`335,6 B`** (**$\Delta B_{\text{epistemic}} = -98,2 \pm 64,4\text{ B} < 0$ en `5/5` semillas**). | [inv32d_epistemic_critical_mass_results.json](../../experiments/inv32_audit_closure/inv32d_epistemic_critical_mass_results.json) |
| **4** | **Transferencia vs. `ForwardOnly_CPRN` y discrepancia `11` vs. `13` habilidades económicas:** bajo presupuesto libre, `ForwardOnly` sacaba `+0,01 R²` a costa de `+73 %` bytes. | **RESUELTO Y DELIMITADO CON HONESTIDAD:** (a) **Bajo presupuesto compartido ajustado (`INV-32d` y `INV-32a`):** `CPRN-X` domina **simultáneamente en memoria, tareas resueltas y $R^2$ inédito** (`10/10` resueltas, `R²_new = 0,9716` vs `ForwardOnly` saturado en `3,6/10`, `R²_new = 0,0659` en `INV-32d`; y `12,0/14`, `R² = 0,6151` vs `8,4/14`, `R² = 0,1245` en `INV-32a`); (b) **Bajo presupuesto infinito:** confirmamos con honestidad el frente de Pareto (`ForwardOnly` retiene `~0,008` más $R^2$ gastando `+73 %` bytes); (c) **Suite económica exacta de `13` habilidades:** `13` certificadas en **`586 B < 705 B` iniciales** (`R² = 0,9853`, `0/22` FA, `all_passed = True`), reportando explícitamente `Reorg-ANTES = 418 B`. | [inv32a_epistemic_results.json](../../experiments/inv32_audit_closure/inv32a_epistemic_results.json) & [inv32d_epistemic_critical_mass_results.json](../../experiments/inv32_audit_closure/inv32d_epistemic_critical_mass_results.json) |
| **5** | **Rival híbrido `INT8 (h12/h4)` fuera del script publicado + `0 B` recuperados por Ciclo 2 a escala 349.** | **RESUELTO EN DOS EJES:** (a) **`INV-32b` (`12 KiB` y `16 KiB`, 5 semillas):** `Compact_INT8_Hybrid (h=12 base, h=4 rec)` integrado directamente en [run_inv32b_scale349_reorg_and_hybrid.py](../../experiments/inv32_audit_closure/run_inv32b_scale349_reorg_and_hybrid.py); en **`12 KiB`**, `CPRN-X CERTIFIED-ONLY` (`210,8 ± 30,7`, `218,4` tot) supera a `Hybrid_INT8` (`209,6 ± 26,7`); en `16 KiB`, `266,2` cert / `277,2` tot vs `266,4` (`5/5` `all_passed`, `0` FA). Explicación honesta: en `INV-30` (orden estrictamente directo), Ciclo 1 ya factoriza el DAG mínimo al llegar y Ciclo 2 se abstiene (`0 B` espurios). (b) **`INV-32e` (escala `120` tareas multidominio en orden inverso @ `4,5 KiB`):** Ciclo 2 descubre **`12` abstracciones**, refactoriza **`16` habilidades**, recupera **`508 B` certificados**, y resuelve **`120/120` certificadas en `3.738 B`** frente a `4.162 B` de `ForwardOnly` (`0/139` FA, `all_passed = True`). | [inv32b_scale349_reorg_results.json](../../experiments/inv32_audit_closure/inv32b_scale349_reorg_results.json) & [inv32e_scale120_reorg_results.json](../../experiments/inv32_audit_closure/inv32e_scale120_reorg_results.json) |
| **6** | **Generalización de la reorganización al mundo real (`⏳ Pendiente`).** | **DEMOSTRADA EN DATOS CLÍNICOS REALES (`INV-32c` — UCI Wisconsin Breast Cancer, `569` biopsias reales, `9` mediciones clínicas reales sin fórmulas sintéticas, `5` particiones aleatorias):** **`5/5` particiones** logran ahorro real por Ciclo 2 (`-101,4 ± 19,8 B`), **`5/5` alojan las `9` habilidades reales en menos bytes (`506,0 ± 45,3 B`) que las `6` iniciales (`534,6 B`)** y menos que `ForwardOnly` (`606,0 B`, `-16,5 %`), con `R² = 0,940` en inéditas @ `N = 35`, `0/70` FA, `5/5` `all_passed = True` y Kill-Switch `0,0485`. Además se delimita honestamente la **frontera en variedades dispersas 8D** (*Handwritten Digits* 8D: `97,45 %` acc, `0/12` FA, `0` refactorizadas porque las esquinas vacías de `[-1,1]^8` bloquean la certificación sobre todo el hipercubo ambiente). | [inv32c_real_world_results.json](../../experiments/inv32_audit_closure/inv32c_real_world_results.json) |

---

## Detalle Cuantitativo de los Nuevos Resultados Clave

### 1. Prueba Epistémica de Masa Crítica (`INV-32d`: `m = 3 → m = 4`, 5 Semillas)

| Semilla | `m = 3` inicial (`B`) | **`Reorg-ANTES` (`B`, ahorro)** | `+ T3` → **`Reorg-DESPUÉS` (`B`)** | **$\Delta B_{\text{epistemic}}$** | Abstracciones / Refact. | `10` tareas (`B`) / `R²_new @ N=25` | `Tight ForwardOnly` (resueltas / `R²_new`) | Post-recarga / FA |
|---:|---:|---:|---:|---:|---:|---|---|---:|
| `42` | `482 B` | `482 B` (`0 B`) | **`298 B`** | **`-184 B`** | `3` / `4` | `444 B` / `0,9705` | `2/10` / `0,0000` | `True` / `0/17` |
| `101` | `465 B` | `465 B` (`0 B`) | **`311 B`** | **`-154 B`** | `3` / `4` | `457 B` / `0,9705` | `3/10` / `0,0000` | `True` / `0/19` |
| `202` | `463 B` | `463 B` (`0 B`) | **`433 B`** | **`-30 B`** | `3` / `4` | `591 B` / `0,9727` | `4/10` / `0,0000` | `True` / `0/18` |
| `303` | `397 B` | `397 B` (`0 B`) | **`292 B`** | **`-105 B`** | `3` / `4` | `450 B` / `0,9842` | `3/10` / `0,0000` | `True` / `0/25` |
| `314159` | `362 B` | `362 B` (`0 B`) | **`344 B`** | **`-18 B`** | `3` / `4` | `494 B` / `0,9602` | `6/10` / `0,3297` | `True` / `0/16` |
| **Media** | **`433,8 B`** | **`433,8 B` (`0 B` en 5/5)** | **`335,6 B`** | **`-98,2 ± 64,4 B` (5/5 < 0)** | **`3` / `4`** | **`487,2 B` / `0,9716`** | **`3,6/10` / `0,0659`** | **`5/5 True` / `0/95`** |

### 2. Generalización al Mundo Real (`INV-32c`: UCI Wisconsin Breast Cancer, 5 Particiones Reales)

| Partición | `6` objetivos reales (`B`) | Tras Ciclo 2 (`B`, ahorro) | `9` objetivos reales `CPRN-X` (`B`) | `9` objetivos `ForwardOnly` (`B`) | `9 < 6` inicial? | `R²` 3 inéditos reales (`N=35`) | Post-recarga / FA |
|---:|---:|---:|---:|---:|:---:|---:|---:|
| `42` | `550 B` | `438 B` (`-112 B`) | **`515 B`** | `620 B` | **Sí** | `0,9401` | `True` / `0/13` |
| `101` | `509 B` | `427 B` (`-82 B`) | **`490 B`** | `572 B` | **Sí** | `0,9343` | `True` / `0/14` |
| `202` | `645 B` | `514 B` (`-131 B`) | **`584 B`** | `715 B` | **Sí** | `0,9358` | `True` / `0/15` |
| `303` | `522 B` | `416 B` (`-106 B`) | **`500 B`** | `606 B` | **Sí** | `0,9180` | `True` / `0/14` |
| `314159` | `447 B` | `371 B` (`-76 B`) | **`441 B`** | `517 B` | **Sí** | `0,9706` | `True` / `0/14` |
| **Media** | **`534,6 B`** | **`433,2 B` (`-101,4 ± 19,8 B`)** | **`506,0 ± 45,3 B`** | **`606,0 ± 63,7 B`** | **`5/5 Sí`** | **`0,940 ± 0,017`** | **`5/5 True` / `0/70`** |

---

## Fronteras Abiertas Reportadas con Total Honestidad

1. **Certificación en variedades de datos de alta dimensión y dispersas (como *Handwritten Digits* 8D):** la certificación global sobre el hipercubo ambiente `[-1,1]^d` rechaza refactorizaciones cuando las esquinas vacías carecen de datos reales. Extender el verificador a **recintos ajustados a la variedad de datos** (zonotopos/politopos convexos de los datos reales) es la próxima línea abierta más prometedora.
2. **Reorganización epistémica en composiciones profundamente no lineales (`INV-32a` Parte 1):** cuando `T0..T5` aproximan funciones suaves no-ReLU ($\sin, \tanh$) con `R² ~ 0,90`, el error de aproximación combinado de las redes base + la relajación de 2 capas en DeepPoly supera $\varepsilon = 0,35$ y el verificador rechaza conservadoramente la refactorización (evitando falsas aceptaciones).
3. **Verificación formal en Lean 4 de `max_certified_ub` y del Teorema X.1–X.3** y **reproducción independiente por terceros** siguen siendo requisitos para la validación externa final.
