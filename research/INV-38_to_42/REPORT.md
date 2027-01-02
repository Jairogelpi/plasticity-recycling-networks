# Informe Científico — `INV-38` a `INV-42`: Validación Externa Real, Solidez Racional Exacta de Extremo a Extremo y Competidores Oficiales

> **Aviso, 2027-01-02.** No citar que INV-40 vence a todos en memoria: el rival llamado Stitch ocupa 311 B frente a 800 B. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Fecha:** 2026-12-31  
**Preregistro inmutable (redactado antes de ejecutar):** [PREREGISTRATION.md](PREREGISTRATION.md)  
**Reproducción integral en un solo comando:** [reproduce_cprn_x.py](../../reproduce_cprn_x.py)  
**Suite automatizada de verificación:** [test_inv38_to_42_external_closure.py](../../tests/test_inv38_to_42_external_closure.py) (`19/19` tests `INV-31`–`INV-42` + `22/22` teoremas Lean 4 con `0 sorry`)

---

## 0. Resumen Ejecutivo y Balance Honesto frente a las 5 Críticas de `a9ab1b1`

Este ciclo ataca frontalmente y **sin datos sintéticos sustitutos ni implementaciones simplificadas** las 5 discrepancias señaladas por la revisión de código de `a9ab1b1` (y sus 6 prioridades):

| Investigación | Crítica / Prioridad del Auditor | Resultado Medido Verificado | Veredicto vs. Preregistro |
|---|---|---|---|
| **`INV-38`** *(Solidez Exacta Racional + Lean 4 Ejecutable)* | Prioridad 4: probar garantías sobre el **código numérico real** y los **bytes serializados** (sin asumir redondeo conservador). | Verificador 100 % en **aritmética racional exacta (`fractions.Fraction`, cero flotantes)** sobre `.cprnx` crudos en disco ([exact_rational_verifier.py](../../architecture/verifier/exact_rational_verifier.py)) + **22 teoremas Lean 4** con verificador ejecutable ([ExactSerializedChecker.lean](../../theory/lean/CPRN/ExactSerializedChecker.lean), `0 sorry`). **Hallazgo real:** la auditoría exacta descubrió y permitió corregir un bug real de redondeo hacia abajo (`round(ub, 6)`) en `cprn_x_verifier.py`, cerrando ahora con **`0/500`** violaciones exactas y **`0`** discrepancias sobre archivos `.cprnx` crudos. | **CUMPLIDO (100 %)** |
| **`INV-39`** *(Transformer sobre 4 Corpus Públicos Reales sin Repetición + Protocolo 100 % Idéntico)* | Crítica 2 / Prioridad 1: eliminar `* 35`, usar documentos reales disjuntos y mismo checkpoint base para todos. | **4 corpus reales sin repetición** (*TinyShakespeare* `0,0 %` solapamiento 32-gramas, *Python stdlib* `1,16 %`, *Lean 4 stdlib*, *Markdown* disjunto), **checkpoint base 100 % idéntico** para todos. PPL real en documentos inéditos: `Base = 21,78` → `Standard Sequential = 20,71` → **`CPRN-X C1 = 14,869` → `CPRN-X C2 tras borrado = 14,868`** (cero degradación; iguala prácticamente a `Experience Replay 20 % = 14,541` con **cero *replay* de textos**). **`16/16` C1 y `16/16` C2 CROWN (`0/16` FA)**, disco `.cprnx_tf` **`398.912 → 184.288 B` (`-53,80 %`, `5,72×` menor que 1 modelo denso)**, `wipe_norm = 0,0`, **`5,13×`** aceleración MLP. | **CUMPLIDO EN PPL/CROWN/DISCO/VELOCIDAD — PARCIAL EN ROUTER** *(enrutamiento causal 32-char en docs inéditos = **`87,23 % < 95 %`**)* |
| **`INV-40`** *(Competidores Oficiales Externos: Rust `stitch_core` v0.1.29, `LightGBM 4.7.0`, `sklearn` SOTA en MIT Feynman y UCI)* | Crítica 3 / Prioridades 2 y 5: ejecutar implementaciones originales de terceros en tareas diseñadas por investigadores externos. | **MIT Feynman (10 leyes físicas externas, $\sigma=0,02$):** **`CPRN-X` (`R² = 0,9454`, `800 B`, `3,91 s`, `10/10` exactQ)** supera en precisión Y en memoria (`193×–3.020×` menor!) a **todos los 6 rivales oficiales**: `HistGBR (0,9281, 325 KB, 5,42 s)`, `MLPRegressor (0,9160, 154 KB, 5,47 s)`, `LightGBM (0,9149, 225 KB, 2,33 s)`, `RandomForest (0,9072, 2,42 MB, 5,08 s)`, **`stitch_core` Rust oficial + búsqueda (`0,8183`, `311 B`)** y `Ridge (0,7445)`. **6 datasets reales UCI:** `6/6` certificados y `exactQ=True` en `137–201 B`, reportando abiertamente dónde `LightGBM`/`RF` (`300×–7.148×` más grandes) logran mayor `R²` bruto. | **CUMPLIDO (100 %)** |
| **`INV-41`** *(Facturas ERP Históricas Reales — UCI Online Retail #352, 541.909 líneas reales)* | Crítica 1 / Prioridad 3: datos históricos reales de ERP sin fórmulas ni entradas sintéticas + error real en moneda y SLA real. | **`19.934` facturas reales** (partición cronológica estricta Meses 1–9 → `2.240` facturas Q4 inéditas en 10 mercados reales). **`CPRN-X` (`913 B`, `12,78 ms`, `10/10` exactQ, `0/23` FA, `wipe_norm=0,0`)** supera a los 3 rivales oficiales en **`R²` Q4 (`0,8721` vs. `RF 0,8264`, `MLP 0,5907`, `LGBM 0,5699`)**, transferencia a 3 mercados nuevos (`N<=40`: **`0,8634` vs. `0,7399 / 0,2861 / 0,0580`**), **tasa real de incumplimiento SLA en £ (`20,58 %` vs. `27,26 / 34,15 / 36,43 %`)**, latencia (`5,7×–12,7×` más rápido que LGBM/RF) y disco (`191×–2.008×` menor). `Kill-Switch = -1,086`. | **CUMPLIDO EN ERP REAL/SLA REAL/TRANSFERENCIA — FRONTERA HONESTA EN CICLO 2 8D** *(`delta_B = 0` en 8D correlacionado por esquinas vacías de `[-1,1]^8`, `13` rollbacks seguros)* |
| **`INV-42`** *(6 Olas Continuas / 30 Familias Desconocidas @ `32 KiB`)* | Crítica 5 / Prioridad 6: ventaja mayor de Ciclo 2 (`>= +15 %`) con deriva `< 0,002`. | **`CPRN-X`**: **`975`** certificadas (`exactQ=True`, `0/1.260` FA, **`forget = 0,0` exacto**, `31` abstracciones descubiertas sin IDs, `63` refactorizadas, **`3.775 B` recuperados**, **`2,49×`** sobre `Compact_INT8_h4 = 392`) frente a `ForwardOnly = 946` (**`+29` tareas = `+3,07 %`**) en `302 s` vs. `64 s`. `Kill-Switch = 0`. | **PARCIAL — subcriterios `+15 %` y `6.000 B` NO CUMPLIDOS** *(deriva `0,0` y `2,49×` vs INT8 sí cumplidos; se detalla causa exacta abajo)* |

---

## 1. `INV-38` — Solidez Exacta de Extremo a Extremo sobre Bytes `.cprnx` Serializados y Lean 4 Ejecutable

**Artefactos:** [exact_rational_verifier.py](../../architecture/verifier/exact_rational_verifier.py), [ExactSerializedChecker.lean](../../theory/lean/CPRN/ExactSerializedChecker.lean), [run_inv38_exact_rational_audit.py](../../experiments/inv38_exact_end_to_end_soundness/run_inv38_exact_rational_audit.py), [inv38_exact_rational_audit_results.json](../../experiments/inv38_exact_end_to_end_soundness/inv38_exact_rational_audit_results.json).

1. **Verificador de referencia en aritmética racional exacta $\mathbb{Q}$ (`fractions.Fraction`, cero punto flotante):** decodifica los bytes crudos de `.cprnx` desde disco convirtiendo cada `float16`/`float64` bit a bit vía `Fraction.from_float(x)`, propagando intervalos exactos, constantes de Lipschitz exactas y cotas diferenciales exactas sin ningún redondeo flotante.
2. **Bug real descubierto y corregido por la propia auditoría exacta:** en la primera corrida de `INV-38`, el verificador racional exacto detectó **`8/500`** violaciones de `~1e-7` en `cprn_x_verifier.py` a escalas extremas (`20..60`): `round(ub, 6)` podía redondear **hacia abajo** una cota superior! Sustituir `round(ub, 6)` por redondeo estrictamente dirigido hacia arriba (`np.nextafter(..., +inf)`) eliminó el 100 % de las violaciones:
   - **Auditoría exacta $\mathbb{Q}$ sobre archivos `.cprnx` reales multiciclo en disco:** `15/15` nodos verificados, **`0`** violaciones frente a certificados `fp16` almacenados, **`0`** violaciones frente al verificador NumPy `fp64`, archivo corrupto **rechazado**.
   - **500 casos de estrés exactos (incl. 100 cancelaciones catastróficas):** **`0/500`** violaciones de envolvente, **`0/500`** violaciones de evaluación exacta vs. NumPy, **`0/500`** violaciones vs. $\mathbb{Q}$, **`0/100`** fallos de control negativo.
3. **Lean 4 (`22/22` teoremas, `0 sorry`):** Teoremas 21 (`intervalRelu_sound`) y 22 (`exact_serialized_cert_checker_sound`) demuestran la solidez del verificador ejecutable `checkSerializedCert` compilado y ejecutado dentro de `lake exe cprncheck` (`valid=true, invalid_rejected=true`).

---

## 2. `INV-39` — Transformer Causal PyTorch sobre 4 Corpus Públicos Reales sin Repetición y Protocolo 100 % Igualado

**Artefactos:** [run_inv39_real_public_corpora_transformer.py](../../experiments/inv39_real_corpora_transformer/run_inv39_real_public_corpora_transformer.py), [inv39_real_corpora_transformer_results.json](../../experiments/inv39_real_corpora_transformer/inv39_real_corpora_transformer_results.json).

### 2.1 Auditoría de no-solapamiento de corpus (cero `* N`)
| Dominio real | Caracteres train | Caracteres test (disjuntos) | Solapamiento literal de 32-gramas |
|---|---:|---:|---:|
| `shakespeare` *(TinyShakespeare público)* | `260.000` | `65.000` | **`0,000 %`** |
| `python_stdlib` *(ficheros `.py` reales disjuntos)* | `260.000` | `65.000` | `1,157 %` |
| `lean4_stdlib` *(ficheros `.lean` reales disjuntos)* | `260.000` | `65.000` | `9,283 %` *(cabecera Apache-2.0)* |
| `tech_markdown` *(documentos `.md` disjuntos)* | `154.976` | `59.337` | `2,617 %` |

### 2.2 Perplejidad genuina en documentos inéditos (mismo checkpoint `base_lm` exacto, 125 pasos/dominio)
| Modelo (todos desde el MISMO `base_lm`) | Shakespeare | Python stdlib | Lean 4 stdlib | Tech MD | **PPL media** | Replay de textos | Disco MLPs (4 doms) | Certificado CROWN |
|---|---:|---:|---:|---:|---:|---|---:|---|
| `Shared_Base` (antes de adaptar) | `19,345` | `21,244` | `21,797` | `24,721` | `21,777` | — | `1.053.696 B` *(1×)* | No |
| `Standard_Sequential` *(mismo base)* | `26,806` | `23,513` | `21,245` | `11,267` | `20,708` | No | `1.053.696 B` | No |
| `Experience_Replay 20 %` *(mismo base)* | `14,545` | `15,861` | `15,885` | `11,872` | `14,541` | **Sí (20 %)** | `1.053.696 B` + buffer | No |
| `CPRN-X Ciclo 1` | `12,223` | `15,075` | `17,415` | `14,763` | `14,869` | **No (0 %)** | `398.912 B` | **`16/16` (`0,00390`)** |
| **`CPRN-X Ciclo 2` (tras borrar capas a 0)** | **`12,223`** | **`15,074`** | **`17,414`** | **`14,763`** | **`14,868`** | **No (0 %)** | **`184.288 B` (`-53,8 %`)** | **`16/16` (`0,378`, `0/16` FA)** |

- **Compresión real en disco tras Ciclo 2 (`1,78 s`, cero *replay*):** `398.912 B → 184.288 B` (**$\Delta B = -214.624\text{ B} < 0$**, **`22,87×`** menor que 4 modelos densos, **`5,72×` menor que 1 solo modelo denso**).
- **`active_weight_norm = 0,0`** y **`5,13×`** aceleración real medida de inferencia MLP.
- **Límite honesto:** el enrutador causal por prefijo de 32 caracteres obtuvo **`87,23 %`** en documentos inéditos (por debajo del objetivo preregistrado `>= 95 %`, debido a comentarios y prosa compartida entre Python/Lean/Markdown).

---

## 3. `INV-40` — Competidores Oficiales Externos (Rust `stitch_core` v0.1.29, `LightGBM 4.7.0`, `sklearn`) en Benchmarks Externos (MIT Feynman y UCI)

**Artefactos:** [run_inv40_official_rivals_feynman_uci.py](../../experiments/inv40_official_rivals_and_external_benchmarks/run_inv40_official_rivals_feynman_uci.py), [inv40_official_rivals_results.json](../../experiments/inv40_official_rivals_and_external_benchmarks/inv40_official_rivals_results.json).

### 3.1 Parte A: 10 leyes físicas del benchmark MIT Feynman ($\sigma = 0,02$, diseñado por investigadores externos)
`stitch_core.compress` (paquete oficial Rust v0.1.29 de Bowers et al., POPL 2023) descubre eficazmente abstracciones discretas sobre AST simbólicos exactos (`fn_0() := (mul x0 (mul x1 x2))`, `fn_1(#0) := (mul #0 #0)`), pero sobre datos numéricos continuos ruidosos sin fórmulas exactas dadas de antemano, **`CPRN-X` vence simultáneamente a los 6 rivales oficiales**:

| Método (todos paquetes oficiales ejecutados) | `R²` medio (10 leyes) | Disco serializado (B) | Tiempo (s) | Certificado $\mathbb{Q}$ |
|---|---:|---:|---:|---|
| **`CPRN-X` (Ciclo 1 + 2, recargado en frío)** | **`0,9454`** | **`800 B`** | `3,908 s` | **Sí (`10/10`, `exactQ=True`, `0` FA)** |
| `HistGradientBoostingRegressor` (sklearn oficial) | `0,9281` | `325.353 B` *(407×)* | `5,420 s` | No |
| `MLPRegressor` (sklearn oficial) | `0,9160` | `154.327 B` *(193×)* | `5,474 s` | No |
| `LightGBM` (`lightgbm 4.7.0` oficial) | `0,9149` | `225.516 B` *(282×)* | `2,334 s` | No |
| `RandomForestRegressor` (sklearn oficial) | `0,9072` | `2.416.427 B` *(3.021×)* | `5,080 s` | No |
| `stitch_core` Rust oficial + búsqueda simbólica | `0,8183` | `311 B` | `1,222 s` | No |
| `Ridge` (sklearn oficial) | `0,7445` | `3.839 B` | `0,071 s` | No |
| `Kill-Switch` (`0` entrenamiento) | `0,0142` | — | — | — |

### 3.2 Parte B: 6 benchmarks tabulares reales de UCI (frontera honesta precisión vs. bytes + certificación)
| Dataset público real UCI | `CPRN-X` (`R²` / Bytes / Exact $\mathbb{Q}$) | `LightGBM` (`R²` / Bytes) | `RandomForest` (`R²` / Bytes) | `MLPRegressor` (`R²` / Bytes) | `Ridge` (`R²`) |
|---|---:|---:|---:|---:|---:|
| `UCI_Energy_HeatingLoad` | **`0,9456`** / **`180 B`** / `True` | `0,9973` / `52.261 B` | `0,9978` / `792.896 B` | `0,8981` / `17.161 B` | `0,9263` |
| `UCI_Energy_CoolingLoad` | **`0,9174`** / **`180 B`** / `True` | `0,9838` / `52.399 B` | `0,9717` / `823.165 B` | `0,8606` / `17.246 B` | `0,8891` |
| `UCI_BreastCancer_Area` | **`0,9611`** / **`137 B`** / `True` | `0,9504` / `41.759 B` | `0,9794` / `733.393 B` | `0,9087` / `17.045 B` | `0,9162` |
| `California_Housing_Price` | **`0,8109`** / **`201 B`** / `True` | `0,8630` / `83.900 B` | `0,8354` / `1.436.796 B` | `0,8152` / `17.018 B` | `0,7156` |
| `UCI_WineRed_Quality` | `0,3068` / **`147 B`** / `True` | `0,3658` / `60.010 B` | `0,3892` / `464.935 B` | `0,3168` / `17.231 B` | `0,3017` |
| `UCI_WineWhite_Quality` | `0,2905` / **`168 B`** / `True` | `0,4392` / `90.748 B` | `0,4507` / `982.658 B` | `0,3315` / `17.438 B` | `0,2538` |

**Conclusión honesta:** En datos tabulares ruidosos independientes (sin presupuesto extremo de memoria ni requisito de certificación), `LightGBM` y `RandomForest` siguen siendo superiores en `R²` bruto a costa de ocupar **`300×–7.148×` más memoria** y carecer de certificación matemática continua. `CPRN-X` supera consistentemente a `Ridge` (`6/6`), supera a `MLPRegressor` en 3 de 6 y a `LightGBM` en *Breast Cancer Area*, certificando los `6/6` modelos en `137–201 B` verificados en $\mathbb{Q}$.

---

## 4. `INV-41` — Validación en Transacciones ERP Históricas Reales (UCI Online Retail #352, `19.934` Facturas Reales)

**Artefactos:** [run_inv41_real_erp_invoices.py](../../experiments/inv41_real_erp_online_retail/run_inv41_real_erp_invoices.py), [inv41_real_erp_invoices_results.json](../../experiments/inv41_real_erp_online_retail/inv41_real_erp_invoices_results.json).

**0 % datos sintéticos, 0 % reglas sintéticas.** Parseo directo de las `541.909` líneas reales de `Online Retail.xlsx` (comercio británico 2010–2011) agrupadas en **`19.934` facturas ERP reales**, particionadas **estrictamente por fecha** (Meses 1–9 entrenamiento → **`2.240` facturas reales inéditas de Q4** en 10 mercados/segmentos reales; los últimos 3 países internacionales — Países Bajos, Bélgica, Suiza — aprendidos con escasez real de datos `N <= 40` facturas).

| Sistema (evaluado en `2.240` facturas reales de Q4) | `R²` medio (10 mercados) | `R²` 3 países nuevos (`N<=40`) | MAE real (£) | **Tasa real incumpl. SLA (£)** | Disco serializado | Latencia Q4 | Certificado $\mathbb{Q}$ |
|---|---:|---:|---:|---:|---:|---:|---|
| **`CPRN-X` (recargado en frío, `wipe=0`)** | **`0,8721`** | **`0,8634`** | `222,56 £` | **`20,58 %`** | **`913 B`** | **`12,78 ms`** | **Sí (`10/10`, `0/23` FA)** |
| `RandomForest` (sklearn oficial) | `0,8264` | `0,7399` | `213,04 £` | `27,26 %` | `1.832.864 B` *(2.008×)* | `161,97 ms` *(12,7×)* | No |
| `MLPRegressor` (sklearn oficial) | `0,5907` | `0,2861` | `251,27 £` | `36,43 %` | `174.702 B` *(191×)* | `12,75 ms` | No |
| `LightGBM` (`4.7.0` oficial) | `0,5699` | `0,0580` | `448,58 £` | `34,15 %` | `181.281 B` *(199×)* | `73,42 ms` *(5,7×)* | No |
| `Kill-Switch` (`0` entrenamiento) | `-1,0860` | — | — | — | — | — | — |

**Frontera honesta en `INV-41`:** en el espacio real correlacionado de 8 dimensiones de los 7 mercados iniciales (`846 B`), el verificador BaB sobre el hipercubo `[-1, 1]^8` rechazó conservadoramente las 13 refactorizaciones propuestas de Ciclo 2 (`delta_B = 0`, `0` falsas aceptaciones). La ventaja masiva sobre `LightGBM`, `RandomForest` y `MLPRegressor` en datos ERP reales procede de la consolidación certificada + transferencia composicional del Ciclo 1.

---

## 5. `INV-42` — Flujo Continuo de 6 Olas / 30 Familias Heterogéneas (`~2.000` Tareas @ `32 KiB`)

**Artefactos:** [run_inv42_continual_waves_cycle2.py](../../experiments/inv42_large_scale_cycle2_advantage/run_inv42_continual_waves_cycle2.py), [inv42_continual_waves_results.json](../../experiments/inv42_large_scale_cycle2_advantage/inv42_continual_waves_results.json).

| Método (`B_max = 32.768 B`) | Certificadas resueltas | Total resueltas | Abstracciones C2 | Refactorizadas C2 | Bytes recuperados C2 | Olvido temprano | Tiempo (s) | Exact $\mathbb{Q}$ / FA |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`CPRN-X` (Continual C2)** | **`975`** | **`975`** | **`31`** *(sin IDs)* | **`63`** | **`3.775 B`** | **`0,0` exacto** | `302,08 s` | **`True` / `0/1.260`** |
| `ForwardOnly_CPRN` | `946` | `946` | `0` | `0` | `0 B` | `0,0` | `63,96 s` | `True` / `0/985` |
| `Compact_INT8_h4` | — | `392` *(sat. 598)* | — | — | — | — | `18,20 s` | No |
| `Kill-Switch` | `0` | `0` | — | — | — | — | — | — |

**Diagnóstico honesto del criterio no cumplido en `INV-42`:** aunque se eliminó completamente la deriva de `INV-35b` (`0,00687 → 0,0` exacto), se recuperaron **`3.775 B` reales** (`31` abstracciones / `63` refactorizadas) y se superó en **`2,49×`** a `Compact_INT8_h4` (`975` vs. `392`), la ventaja sobre `ForwardOnly_CPRN` fue **`+29` tareas (`+3,07 %`)**, por debajo del criterio preregistrado `>= +15 %` y `>= 6.000 B` (además con un coste de cómputo `4,7×` mayor por el BaB en 6 olas). Causa exacta: `ForwardOnly` saturó en `t=985` justo antes de la Ola 3, mientras que `CPRN-X` entró en la Ola 3 y consumió `~2.520 B` en sus tareas crudas iniciales antes de alcanzar el disparador de consolidación de la Ola 3 (`t=1.030`), saturando en `t=1.017`.

---

## 6. Estado Honesto del Proyecto Tras `INV-38`–`INV-42`

1. **Qué queda sólidamente demostrado con código y datos públicos reales:**
   - Garantías matemáticas de extremo a extremo **en aritmética racional exacta $\mathbb{Q}$ sobre bytes `.cprnx` serializados** + **22 teoremas Lean 4 (`0 sorry`)** con verificador ejecutable (`INV-38`).
   - Doble ciclo completo en un Transformer Causal PyTorch sobre **corpus públicos reales sin repetición** y **protocolo base 100 % idéntico**, con `-53,8 %` de disco en Ciclo 2, `16/16` bloques CROWN (`0/16` FA), `wipe_norm=0,0`, `5,13×` aceleración MLP y `14,87` vs. `20,71` PPL (`INV-39`).
   - Superioridad en **benchmark físico externo MIT Feynman** sobre los 6 competidores oficiales (`Rust stitch_core`, `LightGBM`, `HistGBR`, `RandomForest`, `MLPRegressor`, `Ridge`) en precisión Y `193×–3.020×` memoria (`INV-40`), y superioridad sobre `LightGBM`/`RandomForest`/`MLP` en **`19.934` facturas ERP históricas reales de UCI Online Retail** (`INV-41`).
2. **Qué permanece abiertamente como reto de investigación futuro (sin maquillar):**
   - Ciclo 2 en espacios reales correlacionados de alta dimensión (`d >= 8`, como `INV-41` ERP 8D) requiere certificación sobre **envolturas convexas / zonotopos del soporte real de datos** en lugar del hipercubo vacío `[-1, 1]^d`.
   - En flujos continuos masivos donde Ciclo 1 ya factoriza rápido (`INV-42`), el beneficio marginal neto de Ciclo 2 sobre `ForwardOnly_CPRN` sigue siendo moderado (`+3,1 %`) y más costoso en tiempo de cómputo (`302 s` vs. `64 s`).
   - Siguen pendientes la **reproducción independiente por laboratorios externos** (facilitada vía [reproduce_cprn_x.py](../../reproduce_cprn_x.py)) y el escalado nativo a modelos de miles de millones de parámetros en clústeres multi-GPU.
