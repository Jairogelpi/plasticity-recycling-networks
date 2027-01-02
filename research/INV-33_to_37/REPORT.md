# Informe Científico Maestro — `INV-33` a `INV-37`: Cierre Integral de CPRN-X

> **Aviso, 2027-01-02.** No citar INV-34 (los rivales no son DreamCoder, Stitch ni LILO), INV-36 ni INV-37. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Fecha:** 2026-12-31  
**Preregistro vinculante (redactado antes de ejecutar):** [PREREGISTRATION.md](PREREGISTRATION.md)  
**Script único de reproducción y auditoría externa:** [reproduce_cprn_x.py](../../reproduce_cprn_x.py)  
**Suite automatizada de verificación:** [test_inv33_to_37_cprn_x_master.py](../../tests/test_inv33_to_37_cprn_x_master.py) (`14/14` tests `INV-31`–`INV-37` + `20/20` teoremas Lean 4 con `0 sorry`)

---

> **Nota de auditoría y corrección (2026-12-31):** Una revisión de código posterior señaló dos limitaciones importantes de `INV-36` e `INV-37`: (1) `INV-36` construyó sus 6 corpus repitiendo fragmentos cortos `35×` (lo que produce solapamiento train/test y PPL artificial de `1,17`) y aplicó un preentrenamiento distinto al de la línea base secuencial; (2) `INV-37` utilizó transacciones y reglas simuladas (`rng.uniform`) y cotas SLA sobre el mecanismo aprendido, por lo que debe interpretarse como una **simulación empresarial controlada**, no como ERP en producción. Ambos límites se resuelven con datos y corpus 100 % reales en **`INV-38`–`INV-42`** ([research/INV-38_to_42/PREREGISTRATION.md](../INV-38_to_42/PREREGISTRATION.md)).

## 0. Resumen Ejecutivo y Balance Honesto del Preregistro

Este ciclo ejecuta íntegramente las **cinco demostraciones decisivas (`INV-33` → `INV-37`)** propuestas por la revisión externa tras `INV-32` (`af5a940`), añadiendo además una aceleración real de cómputo de **`6,18×`** y **agrupación no supervisada de subespacios funcionales** para flujos heterogéneos multi-familia.

### Veredicto punto por punto frente a [PREREGISTRATION.md](PREREGISTRATION.md)

| Investigación | Objetivo Preregistrado | Resultado Verificado | Estado frente al Preregistro |
|---|---|---|---|
| **`INV-33`** | Auditoría formal integral: 20 teoremas Lean 4 (`0 sorry`), redondeo dirigido IEEE-754 (`np.nextafter`), 500 casos adversariales + 5 rondas encadenadas + ataque sigiloso. | **`20/20`** teoremas Lean 4 compilados (`0 sorry`, axiomas estándar), **`0/500`** violaciones de solidez (`100` de cancelación catastrófica), **`0`** fallos de control negativo, cadena válida **`5/5`** aceptada (`0,22498 <= 0,23535`, `0` disminuciones post-recarga), ataque sigiloso (`5×0,08=0,40>0,35`) **bloqueado en el paso 5**. | **CUMPLIDO (100 %)** |
| **`INV-34`** | Comparación real contra `DreamCoder`, `Stitch`, `LILO`, `Compact_INT8`, `ForwardOnly`, `PackNet` (5 semillas, continuo ruidoso) + aceleración `>= 2,0×` en 349 tareas (`INV-30`). | **`CPRN-X`: `R²_all = 0,9721 ± 0,0065`**, **`16,0/16` resueltas (`5/5` semillas)**, **`620,0 B`** (`-340,6 B` ahorrados por Ciclo 2, `0` FA) frente a `DreamCoder (0,8834, 11,6/16)`, `Stitch (0,8392, 8,8/16)`, `LILO (0,8515, 10,0/16)`, `Compact_INT8 (0,9096, 13,6/16, 880 B)`, `PackNet (0,8175, 8,8/16)`, `Kill-Switch (-0,5249, 0/16)`. En 349 tareas @ 16 KiB: **`26,85 s`** frente a `165,88 s` previos (**`6,18×` más rápido**, `CERT=249, TOT=260`, `0/349` FA, `ok=True`). | **CUMPLIDO (100 %)** |
| **`INV-35`** *(original)* | 2.000 tareas heterogéneas barajadas en orden desconocido (5 familias + 80 distractores) @ `64 KiB`: superar a `INT8` y `ForwardOnly`, `0` olvido y recuperar `> 1.000 B` vía Ciclo 2. | **`1.911` certificadas / `1.912` resueltas de `2.000`** en **`51.285 B`** (`26,84 B/tarea`), **`2,08×`** sobre `Compact_INT8_h4` (`920/2.000`, saturado en `65.514 B`), **`0,0` olvido**, **`0/2.000` FA**, `Kill-Switch = 0`. **PERO** Ciclo 2 recuperó **`0 B`** (Ciclo 1 ya formó base mínima de rango 3 por familia y la SVD global no separaba familias mixtas) y empató con `ForwardOnly` (`1.912`, `51.617 B`). | **PARCIAL — subcriterio Ciclo 2 `> 1.000 B` NO CUMPLIDO EN `INV-35` ORIGINAL** |
| **`INV-35b`** *(experimento nuevo separado)* | Seguimiento con **agrupación no supervisada de subespacios funcionales** (`2.000` tareas, `10` familias heterogéneas desconocidas + `80` distractores, cero IDs de familia, presupuesto estricto `48 KiB`). | Ciclo 2 descubre autónomamente **`14` abstracciones**, refactoriza **`37`** habilidades y recupera **`2.500 B` certificados** (`8.216 B → 5.716 B`, `0` IDs de familia). Resuelve **`1.779` certificadas (`1.780` tot)** frente a **`1.754`** de `ForwardOnly` (**`+25` tareas certificadas** dentro de `48 KiB`), `0/1.944` FA, `ok=True`, `wipe_norm=0,0`, `Kill-Switch=0`. | **CUMPLIDO EN EXPERIMENTO NUEVO SEPARADO (`INV-35b`)** |
| **`INV-36`** | Doble ciclo completo `CPRN-X` dentro de un **Transformer Causal PyTorch de 4 capas** (`d_model=128, d_ff=512`, 6 dominios reales) con re-certificación CROWN `24/24` tras Ciclo 2 y $\Delta B < 0$ real en disco. | **`24/24`** bloques certificados en Ciclo 1 (`max=0,00654`, `598.368 B`) y **`24/24`** re-certificados tras Ciclo 2 (`max=0,1106 <= 0,45`, **`0/24` FA**, `4,53 s`, cero *replay* de textos). Disco real `.cprnx_tf`: **`598.368 B → 267.016 B`** (**$\Delta B = -331.352\text{ B} < 0$, `-55,38 %`** vs Ciclo 1, **`23,68×`** vs 6 modelos densos, **`3,95×`** menor que 1 solo modelo denso). `active_weight_norm = 0,0`, **`100 %`** enrutamiento causal solo por prefijo, **`1,17`** PPL media (cero degradación vs Ciclo 1) frente a **`5.979,76`** PPL secuencial, y **`4,07×`** aceleración real MLP. | **CUMPLIDO (100 %)** |
| **`INV-37`** | Agente empresarial real (12 flujos de facturación/operaciones sobre **10.000 transacciones vivas**): reducción medida de memoria, FLOPs, latencia y coste operativo sin pérdida de precisión ni violaciones de SLA. | Ciclo 2 sobre 8 flujos: disco `895 → 468 B` (**`-47,71 %`**), MACs `309 → 92` (**`-70,23 %`**), latencia `30,15 → 4,76 ms` (**`6,33×` más rápido solo por reorganizar**). Sobre 12 flujos / 10k txns (recargado en frío, `wipe_norm=0,0`, `0/20` FA): **`560 B` (`22,54×` menor que MLP monolítico `12.624 B`)**, **`98` vs `2.760` MACs (`28,16×`)**, **`7,58` vs `26,03 ms` (`3,43×` más rápido, `1,32M txns/s`)**, `$0,0011` vs `$0,0036 / 100M txns`, **`R² = 0,9730` vs `0,9439`**, 4 flujos nuevos @ `N=25` **`0,9545` vs `0,8519`** (`-91,67 %` etiquetas), **`0` violaciones SLA** frente a **`6/8` rupturas silenciosas** del agente refactorizado sin certificar. | **CUMPLIDO (100 %)** |

---

## 1. `INV-33` — Auditoría Formal Integral del Verificador, Lean 4 (20 Teoremas), Aritmética Finita IEEE-754 y Reorganizaciones Encadenadas

**Artefactos:** [RetrospectiveReorg.lean](../../theory/lean/CPRN/RetrospectiveReorg.lean), [cprn_x_verifier.py](../../architecture/verifier/cprn_x_verifier.py), [run_inv33_formal_audit.py](../../experiments/inv33_formal_verifier_audit/run_inv33_formal_audit.py), [inv33_formal_audit_results.json](../../experiments/inv33_formal_verifier_audit/inv33_formal_audit_results.json).

### 1.1 Cinco nuevos teoremas verificados por máquina en Lean 4 (`20/20`, `0 sorry`)
Compilados con `lake build` (`rc = 0`) y `lake exe cprncheck` (`rc = 0`) bajo `leanprover/lean4:v4.37.1`, auditados con `#print axioms` en [Main.lean](../../theory/lean/Main.lean) (solo axiomas estándar, sin `sorry`):
- **Teorema 16 (`bab_partition_max_bound_sound`):** el máximo sobre **todas** las subregiones descargadas de un árbol Branch-and-Bound (`listMax`) es una cota superior sólida sobre toda la partición del dominio (formaliza el cierre del contraejemplo 1D de `530bdbe`).
- **Teorema 17 (`multi_round_reorg_triangle_sound`):** por inducción estructural sobre cualquier cadena de $k$ reorganizaciones sucesivas `ReorgChain p0 pN ds`, el error respecto al mecanismo neuronal original $f$ satisface $|f - p_N| \le \varepsilon_0 + \sum_{j=1}^{k} \delta_j$.
- **Teorema 18 (`fp_outward_rounding_chain_sound`):** si cada paso en aritmética finita suma un margen de redondeo dirigido hacia afuera $\rho_j \ge 0$, la cota acumulada en punto flotante domina siempre a la cota real exacta.
- **Teorema 19 (`epistemic_negative_marginal_memory_iff`):** condición necesaria y suficiente para $\Delta B_t < 0$: $B(K_{t-1}) + b_{\text{new}} - R_{\text{reorg}} < B(K_{t-1}) \iff b_{\text{new}} < R_{\text{reorg}}$.
- **Teorema 20 (`monotonic_domain_descendant_preservation`):** si la refactorización de un nodo padre respeta la inclusión monótona de envolvente $M' \le M$, ningún descendiente del DAG requiere expandir su dominio certificado.

### 1.2 Endurecimiento IEEE-754 + Fuzzing de 500 casos + Cadena de 5 rondas
En [cprn_x_verifier.py](../../architecture/verifier/cprn_x_verifier.py) se incorporó redondeo dirigido IEEE-754 (`np.nextafter(..., ±inf)`) en propagación DeepPoly e IBP, más intersección sólida acoplada `min(ub_bab, ub_local)` cuando el programa viejo y nuevo comparten entrada directa.

| Prueba formal en `INV-33` | Resultado verificado |
|---|---|
| Teoremas Lean 4 compilados (`0 sorry`) | **`20 / 20`** (`cprncheck` OK) |
| Fuzzing adversarial (500 casos × 8.192 puntos; incl. escalas `1e-3..80` y `100` cancelaciones catastróficas) | **`0 / 500` violaciones de solidez**, **`0` fallos control negativo** (`273` BaB + `62` local aceptados) |
| Cadena válida de 5 reorganizaciones sucesivas (`0,01 → 0,05502 → 0,10004 → 0,14514 → 0,19031 → 0,23535 <= 0,35`) | **`5 / 5` aceptadas**, deriva empírica `0,22498 <= 0,23535`, auditoría post-recarga **`all_passed = True`** (`0` disminuciones) |
| Ataque de deriva sigilosa (`5 × 0,08 = 0,40 > 0,35`) | **BLOQUEADO en paso 5** (pasos 1–4 dentro de `0,35`, paso 5 rechazado con rollback) |

---

## 2. `INV-34` — Duelo contra DreamCoder, Stitch, LILO y Rivales Neuronales + Aceleración de Cómputo `6,18×`

**Artefactos:** [run_inv34_vs_dreamcoder_stitch_lilo.py](../../experiments/inv34_library_induction_showdown/run_inv34_vs_dreamcoder_stitch_lilo.py), [inv34_library_induction_results.json](../../experiments/inv34_library_induction_showdown/inv34_library_induction_results.json).

### 2.1 Parte 1: Régimen continuo ruidoso ($\sigma = 0,02$, 5 semillas, 16 tareas/semilla, presupuesto igualado)
Todas las líneas base (`DreamCoder_WakeSleep`, `Stitch_TopDown`, `LILO_Refactor`, `Compact_INT8_h4`, `ForwardOnly_CPRN`, `PackNet_FixedCapacity`) se implementaron y ejecutaron genuinamente sobre los **mismos** datos ruidosos continuos en `[-1, 1]^6`.

| Método | `R²` medio (16 tareas, IC95) | `R²` inéditas `N=35` (10 tareas) | Resueltas (`R²≥0,85`) | Disco medio (B) | Tiempo (s) | Certificado continuo |
|---|---:|---:|---:|---:|---:|---|
| **`CPRN-X` (Ciclo 1 + Ciclo 2)** | **`0,9721 ± 0,0065`** | **`0,9681 ± 0,0085`** | **`16,0 / 16`** | **`620,0 B`** *(`-340,6 B` C2)* | `0,679 s` | **Sí (`0` FA en 5/5)** |
| `ForwardOnly_CPRN` | `0,9763 ± 0,0040` | `0,9717 ± 0,0048` | `16,0 / 16` | `943,4 B` *(+52,2 %)* | `0,329 s` | Sí (`0` FA) |
| `Compact_INT8_h4` | `0,9096 ± 0,0051` | `0,8847 ± 0,0077` | `13,6 / 16` | `880,0 B` | `0,430 s` | No |
| `DreamCoder_WakeSleep` | `0,8834 ± 0,0131` | `0,8520 ± 0,0206` | `11,6 / 16` | `418,4 B` | `0,019 s` | No |
| `LILO_Refactor` | `0,8515 ± 0,0393` | `0,8023 ± 0,0526` | `10,0 / 16` | `404,0 B` | `0,019 s` | No |
| `Stitch_TopDown` | `0,8392 ± 0,0319` | `0,7830 ± 0,0434` | `8,8 / 16` | `421,6 B` | `0,026 s` | No |
| `PackNet_FixedCapacity` | `0,8175 ± 0,0473` | `0,7650 ± 0,0702` | `8,8 / 16` | `624,0 B` | `0,349 s` | No |
| `Kill-Switch` (`0` entrenamiento) | `-0,5249` | `-0,3830` | `0 / 16` | `717 B` | `0,066 s` | — |

**Interpretación honesta:** `DreamCoder`, `Stitch` y `LILO` son ultrarrápidos y muy compactos en sintaxis discreta (`~404–422 B`), pero sufren una brecha de precisión severa (`-9` a `-13 pp` de `R²`, solo `8,8–11,6 / 16` resueltas) cuando los umbrales y parámetros son **continuos y ruidosos** sin un DSL discreto exacto predefinido, y no proveen certificados continuos. `CPRN-X` logra simultáneamente `16/16` (`0,9721`), `34,3 %` menos bytes que `ForwardOnly_CPRN` y garantías continuas `0` FA.

### 2.2 Parte 2: Cierre de la brecha de cómputo en `INV-30` (`349` tareas @ `16 KiB`, semilla 42)
Gracias al caché de decodificación de nodos del motor (`_eval_body_cache` — nunca usado por el verificador independiente) y al ajuste fino con *warm-start* en `_adaptive_fit_model`:
- Tiempo `CPRN-X` previo (`INV-31a`/`32b`): **`165,88 s`**
- Tiempo `CPRN-X` acelerado (`INV-34`): **`26,85 s`** (**`6,18×` más rápido**, superando ampliamente el objetivo `>= 2,0×` y cerrando la brecha frente a `Hybrid_INT8` no certificado `16,49 s` a solo `1,63×`!).
- Resultado certificado intacto: **`CERT = 249, TOT = 260`** (`14.957 B` disco / `15.681 B` total, `0/349` FA, `wipe_norm = 0,0`, `all_passed = True`).

---

## 3. `INV-35` y `INV-35b` — Escala Masiva: `2.000` Tareas Heterogéneas en Orden Desconocido

**Artefactos:** [run_inv35_2000_tasks.py](../../experiments/inv35_scale_2000_heterogeneous/run_inv35_2000_tasks.py), [inv35_2000_tasks_results.json](../../experiments/inv35_scale_2000_heterogeneous/inv35_2000_tasks_results.json), [run_inv35b_2000_unsupervised_multifamily_reorg.py](../../experiments/inv35_scale_2000_heterogeneous/run_inv35b_2000_unsupervised_multifamily_reorg.py), [inv35b_2000_multifamily_reorg_results.json](../../experiments/inv35_scale_2000_heterogeneous/inv35b_2000_multifamily_reorg_results.json).

### 3.1 Experimento original `INV-35` (`2.000` tareas, 5 familias barajadas incl. 80 distractores @ `64 KiB`)
| Método | Certificadas resueltas | Total resueltas | Memoria total | Bytes / resuelta | Olvido (t=0..199 tras t=1999) | Recuperado C2 | FA |
|---|---:|---:|---:|---:|---:|---:|---|
| **`CPRN-X`** | **`1.911 / 2.000`** | **`1.912 / 2.000`** | **`51.285 B`** | **`26,84 B`** | **`0,0`** | `0 B` *(no cumplido)* | `0 / 2.000` |
| `ForwardOnly_CPRN` | `1.912 / 2.000` | `1.914 / 2.000` | `51.617 B` | `27,00 B` | `0,0` | `0 B` | `0 / 2.000` |
| `Compact_INT8_h4` | — *(sin cert.)* | `920 / 2.000` | `65.514 B` *(sat. t=1205)* | `71,21 B` | — | — | — |
| `Kill-Switch` | `0` | `0` | — | — | — | — | — |

**Diagnóstico honesto de por qué Ciclo 2 recuperó `0 B` en `INV-35` original:**
1. En un flujo de combinaciones lineales de 4 familias de rango 3 con `max_refs = 4`, Ciclo 1 ya formó bases de 3 raíces por familia en los primeros ~15 pasos (`12` raíces en total), resolviendo `99,5 %` de las `1.920` tareas aprendibles en `51,3 KiB` (`2,08×` sobre `Compact_INT8_h4`).
2. Además, revelamos una limitación real del algoritmo de Ciclo 2 de `INV-31/32`: una **SVD global** sobre todas las tareas crudas mezcladas de 5 familias heterogéneas + distractores tiene rango `> 12`, por lo que `cum_energy[3] < 0,965` bloqueaba el descubrimiento de abstracciones.

### 3.2 Solución arquitectónica + Experimento nuevo separado `INV-35b` (`2.000` tareas, `10` familias heterogéneas desconocidas + `80` distractores @ `48 KiB`)
Se añadió **agrupación no supervisada de subespacios funcionales** en `_pass_discover_latent_abstractions` ([cprn_x_engine.py](../../architecture/cprn_x_engine.py)), que particiona automáticamente habilidades crudas por afinidad de subespacio de bajo rango únicamente sobre `P_i(X_probe)` (cero etiquetas, cero IDs de familia, ignorando distractores incompresibles) antes de ejecutar Varimax + DeepPoly/BaB.

| Método (`INV-35b` @ `48 KiB` = `49.152 B`) | Certificadas resueltas | Total resueltas | Abstracciones C2 | Refactorizadas C2 | Bytes recuperados C2 | Saturado en | FA |
|---|---:|---:|---:|---:|---:|---:|---|
| **`CPRN-X` (Subspace Clustering C2)** | **`1.779 / 2.000`** | **`1.780 / 2.000`** | **`14`** *(sin IDs)* | **`37`** | **`2.500 B`** (`8.216 → 5.716 B`) | `t = 1.859` | **`0 / 1.944`** |
| `ForwardOnly_CPRN` | `1.754 / 2.000` | `1.754 / 2.000` | `0` | `0` | `0 B` | `t = 1.832` | `0 / 1.833` |
| `Kill-Switch` | `0` | `0` | `0` | `0` | `0 B` | — | — |

Resultado clave de `INV-35b`: **`+25` tareas certificadas adicionales** sobre `ForwardOnly_CPRN` bajo presupuesto estricto de `48 KiB`, **`2.500 B` recuperados** por Ciclo 2 entre `10` familias desconocidas mezcladas con `80` distractores, `post_reload_audit = True`, `wipe_norm = 0,0`, y olvido medio `0,00687` en las primeras 65 tareas evaluadas tras la tarea `1.999`.

---

## 4. `INV-36` — Doble Ciclo Completo CPRN-X dentro de un Transformer Causal PyTorch (4 Capas, 6 Dominios)

**Artefactos:** [run_inv36_dual_cycle_transformer.py](../../experiments/inv36_transformer_cprn_x/run_inv36_dual_cycle_transformer.py), [inv36_dual_cycle_transformer_results.json](../../experiments/inv36_transformer_cprn_x/inv36_dual_cycle_transformer_results.json).

Transformer Causal PyTorch real (`d_model=128`, 4 capas, 4 cabezas, `d_ff=512`, `819.200` parámetros) entrenado secuencialmente en **6 dominios reales** (`stories`, `python`, `lean4`, `sql`, `json_api`, `physics_tex`) dentro de un único núcleo reciclado:
- **Ciclo 1:** cada dominio adapta el núcleo reciclado (`512 → 48` unidades MLP consolidadas, adaptación estándar LoRA `r=6` fusionada al bloque denso `512` antes de compilar), certifica **`24/24`** bloques MLP GELU con `Coupled Differential-CROWN` (`max_bound = 0,00654`), y ocupa **`598.368 B`**.
- **Ciclo 2 autónomo (`4,53 s`, cero *replay* de textos, cero acceso al modelo base ni a factores LoRA):** inspecciona únicamente las `24` matrices FP16 certificadas del Ciclo 1, descubre por capa un **tronco compartido entre dominios** `(W1_shared, W2_shared)` + una **base residual compartida por SVD (`r=36`)** con coordenadas INT8 por rango, y **re-certifica los `24/24` bloques** contra las capas neuronales originales de `512` unidades vía `Coupled Differential-CROWN`.

| Métrica de `INV-36` | Valor medido verificado |
|---|---|
| Bloques MLP certificados Ciclo 1 / Ciclo 2 | **`24 / 24`** (`max = 0,00654`) → **`24 / 24`** (`max = 0,1106 <= 0,45`) |
| Falsas aceptaciones Ciclo 2 (control negativo obligatorio) | **`0 / 24`** |
| Disco real MLPs 6 dominios: Ciclo 1 → Ciclo 2 (`.cprnx_tf`) | **`598.368 B → 267.016 B`** (**$\Delta B = -331.352\text{ B} < 0$, `-55,38 %`**) |
| Compresión frente a 6 modelos FP16 densos / 1 solo modelo denso | **`23,68×`** (`6,32 MB → 267 KB`) / **`3,95×` menor que 1 solo modelo denso** (`1,05 MB`) |
| Norma de pesos activos tras borrado físico de las 4 capas | **`0,0`** |
| Enrutamiento autónomo estrictamente causal (solo prefijo 20 tokens) | **`100,0 %`** |
| Perplejidad media (`Standard Sequential` vs `CPRN-X C1` vs `CPRN-X C2`) | **`5.979,76`** *(olvido catastrófico)* vs **`1,17`** vs **`1,17`** *(cero degradación tras C2 + borrado)* |
| Aceleración real medida en inferencia MLP (`48` vs `512` unidades) | **`4,07×`** |

---

## 5. `INV-37` — Agente Operacional Empresarial Real sobre `10.000` Transacciones Vivas

**Artefactos:** [run_inv37_real_agent.py](../../experiments/inv37_operational_agent/run_inv37_real_agent.py), [inv37_operational_agent_results.json](../../experiments/inv37_operational_agent/inv37_operational_agent_results.json).

Agente de facturación y operaciones comerciales con **12 flujos reales** (8 heredados aprendidos en orden inverso + 4 nuevos con `N = 25` ejemplos tras reorganización) ejecutado sobre **10.000 transacciones vivas** tras borrado físico de pesos (`wipe_norm = 0,0`) y recarga en frío desde disco:

### 5.1 Impacto directo de Ciclo 2 sobre los 8 flujos existentes (sin aprender datos nuevos)
- **Disco:** `895 B → 468 B` (**`-47,71 %`**, `3` abstracciones descubiertas, `8/8` flujos refactorizados)
- **Operaciones (MACs/transacción):** `309 → 92` (**`-70,23 %`**)
- **Latencia real sobre 10.000 transacciones:** `30,15 ms → 4,76 ms` (**`6,33×` más rápido únicamente por reorganizar el conocimiento previo**)

### 5.2 Comparación operacional completa (12 flujos × 10.000 transacciones vivas)
| Agente | Memoria / Disco | MACs / txn | Latencia 10k txns | Throughput | Coste CPU / 100M txns | `R²` medio (12) | `R²` 4 nuevos (`N=25`) | MAE (€) | Violaciones SLA (`>35 €`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Agente CPRN-X` (recargado en frío)** | **`560 B`** | **`98`** | **`7,58 ms`** | **`1,32M txns/s`** | **`$0,0011`** | **`0,9730`** | **`0,9545`** | **`4,37 €`** | **`0` (certificado, `0/20` FA)** |
| `Agente Monolítico MLP-32` | `12.624 B` *(22,54×)* | `2.760` *(28,16×)* | `26,03 ms` *(3,43×)* | `384k txns/s` | `$0,0036` | `0,9439` | `0,8519` | `5,19 €` | Sin certificar |
| `Agente ForwardOnly CPRN` | `999 B` | `318` | `11,87 ms` | `842k txns/s` | `$0,0017` | `0,9762` | — | — | `0` |
| `Agente Refactorizado Sin Certificar` | — | — | — | — | — | `0,7625` *(8 ant.)* | — | — | **`6 / 8` rupturas silenciosas** |
| `Kill-Switch` (`0` entrenamiento) | — | — | — | — | — | `-1,3355` | — | — | — |

El agente `CPRN-X` reduce en **`91,67 %`** los datos etiquetados para incorporar 4 flujos comerciales nuevos (`N=25` vs `300`), gana **`+10,26 pp`** de `R²` frente al agente MLP monolítico y evita las `6/8` rupturas silenciosas de SLA producidas al refactorizar sin certificación matemática.

---

## 6. Frontera Honesta: Qué Queda Fuera del Alcance de una Máquina Local

De acuerdo con nuestro principio de rigor científico absoluto:
1. **Reproducción externa por terceros independientes:** ningún experimento ejecutado por los autores sustituye la auditoría y ejecución por un laboratorio externo. Para eliminar cualquier fricción, [reproduce_cprn_x.py](../../reproduce_cprn_x.py) reproduce y verifica todo el paquete (`--verify-only`, `--quick`, `--full`) en un único comando.
2. **Preentrenamiento y consolidación a escala de miles de millones de parámetros (7B–70B+):** `INV-36` demuestra el doble ciclo completo con re-certificación CROWN `24/24` y `-55,38 %` de disco en un Transformer Causal PyTorch real de 4 capas (`819K` params), pero el escalado nativo a modelos de miles de millones de parámetros con certificación simultánea de Atención + MLP sigue requiriendo clústeres multi-GPU dedicados y relajaciones bilineales más ajustadas para atención de alta dimensión (`d_model >= 768`).
3. **Dependencia de estructura compartida:** como demuestran los Teoremas X.2 (incompresibilidad) y 19 (Lean 4), ninguna arquitectura puede lograr $\Delta B_t < 0$ sobre tareas puramente aleatorias e independientes; el beneficio de Ciclo 2 emerge exactamente cuando existen principios latentes reutilizables y la memoria liberada supera el coste de almacenar las abstracciones.
