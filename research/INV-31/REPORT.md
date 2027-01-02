# Informe Científico `INV-31`: **CPRN-X** — Descubrimiento Autónomo de Abstracciones, Reorganización Retrospectiva Certificada y Coste Marginal Negativo de Memoria ($\Delta B_t < 0$)

> **Aviso, 2027-01-02.** Se sostiene con matices. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Fecha:** 2026-12-30  
**Preregistro previo a ejecución:** [PREREGISTRATION.md](PREREGISTRATION.md)  
**Marco teórico y demostraciones:** [theory/cprn_x_reorganization.md](../../theory/cprn_x_reorganization.md) y [theory/LIMITS.md](../../theory/LIMITS.md)  
**Implementación:** [architecture/cprn_x_engine.py](../../architecture/cprn_x_engine.py) + [architecture/verifier/cprn_x_verifier.py](../../architecture/verifier/cprn_x_verifier.py)  
**Artefactos JSON verificados:** [inv31a_inv30_showdown_results.json](../../experiments/inv31_cprn_x/inv31a_inv30_showdown_results.json) y [inv31b_reverse_order_results.json](../../experiments/inv31_cprn_x/inv31b_reverse_order_results.json)  
**Tests automatizados:** [tests/test_inv31_cprn_x.py](../../tests/test_inv31_cprn_x.py) (`4/4 OK`, sin regresiones en `tests/test_inv30_complete_closure.py` `3/3 OK`).

---

## 1. Arquitectura CPRN-X (Doble Ciclo + 6 Mecanismos Fundamentales)

CPRN-X mantiene el Ciclo 1 de CPRN (`Aprender → Extraer → Certificar → Almacenar → Reciclar → Reutilizar`) e introduce un **Ciclo 2 autónomo de reorganización retrospectiva certificada**:

$$\text{Descubrir abstracciones} \longrightarrow \text{Reinterpretar conocimientos previos} \longrightarrow \text{Unificar mecanismos} \longrightarrow \text{Demostrar equivalencia continua} \longrightarrow \text{Recuperar memoria } (\Delta B_t < 0)$$

| Mecanismo | Implementación verificada en `CPRNXEngine` + `cprn_x_verifier.py` |
|---|---|
| **1. Aprendizaje adaptativo** | Selección interna (split 80/20 / 75/25 sobre `x_tr`, cero fuga de test) entre anchura `h = 0` (afín exacto), descubrimiento a anchura completa + poda Lipschitz *top-4* y residual mixto; formato binario compacto `X1` que usa `fp16` exacto cuando $k \le 2$ e `int8` cuando $k \ge 3$. |
| **2. Descubrimiento de abstracciones** | **100 % neural/biblioteca (Regla 3.7: cero `y_true`, cero `W_true`, cero replay):** evalúa únicamente los programas certificados $P_i \in K_t$ sobre una rejilla sintética del dominio $D = [-1,1]^d$ y aplica SVD funcional + rotación **Varimax sobre sensibilidad de entrada** ($\partial G_k / \partial x_j$) + *Continuous Stitch* sobre hiperplanos ReLU normalizados. |
| **3. Reorganización retrospectiva** | Reescribe habilidades previas hinchadas $P_i^{\text{old}}$ sobre las nuevas abstracciones $\mathcal{A}_t$ o nuevos principios llegados posteriormente, preservando aciclicidad estricta del DAG y propagando cotas a todos los descendientes. |
| **4. Aprendizaje residual** | Toda nueva tarea consulta el espacio unificado $K_t \cup \mathcal{A}_t$ mediante OMP lineal + no lineal en 2 etapas y entrena el núcleo plástico reciclado solo sobre el residuo no explicado. |
| **5. Certificación composicional** | Verificador independiente (`cprn_x_verifier.py`, cero código compartido con el motor): verifica inclusión de dominio (Teorema 11), acumulación recursiva (Teorema 13) y **equivalencia diferencial en dominio continuo** $\sup_{x \in D}|P_i^{\text{old}}(x)-P_i^{\text{new}}(x)| \le \delta_i$ mediante relajación afín **DeepPoly/CROWN + Branch-and-Bound vectorizado**, control negativo obligatorio (`0` FA) y **rollback atómico** ante cualquier violación. |
| **6. Optimización global de memoria** | Persistencia binaria empaquetada `.cprnx` (`os.path.getsize() == disk_bytes_exact()`), compuerta económica estricta (Teorema X.1: solo comitea el Ciclo 2 si $\Delta B_{\text{reorg}} < 0$) y auditoría independiente completa post-recarga desde disco. |

---

## 2. Resultados Verificados — `INV-31a`: Choque de Saturación `INV-30` (349 tareas, `D = 8`, `16 KiB` estrictos, 5 semillas)

*(Hecho verificado experimentalmente sobre las 5 semillas `42, 101, 202, 303, 314159`, usando la **misma reserva de núcleo `724 B`** que `CPRN v28` y verificando `disk_bytes + 724 <= 16.384 B` en 5/5 semillas).*

### 2.1 Comparativa agregada de 5 semillas

| Arquitectura | Presupuesto | Tareas resueltas / 349 (media ± IC95) | Memoria media total | Certificado continuo ($\le 0,35$) | Falsas aceptaciones | Victorias CPRN-X (de 5) |
|---|---:|---:|---:|:---:|:---:|---:|
| **`CPRN-X` (`CERTIFIED-ONLY`)** | **`16 KiB`** | **`266,2 ± 28,37`** | **`14.785 B`** (`14,44 KiB`) | **Sí (100 % post-recarga)** | **`0 / 1.745`** | — |
| **`CPRN-X` (completo c/ fallbacks)** | **`16 KiB`** | **`277,2 ± 24,97`** | **`14.785 B`** (`14,44 KiB`) | **320–339 cert. + 10–29 fb** | **`0 / 1.745`** | — |
| `Compact_INT8_Hybrid (h=12 base, h=4 rec)` *(rival exacto del diagnóstico)* | `16 KiB` | `266,4 ± 31,26` | `14.939 B` (`14,59 KiB`) | No | N/A | `3/5` (CERT) / `3/5` (TOT) |
| `Compact_INT8 (h=4 uniforme)` | `16 KiB` | `185,6 ± 48,28` | `14.482 B` | No | N/A | **`5/5`** (`1,43×`) |
| `CPRN v28` (`CERTIFIED-ONLY`, ref. `inv30a`) | `16 KiB` | `206,2 ± 32,39` | `16.354 B` (`15,97 KiB`) | Sí | `0 / 1.434` | **`5/5`** (`+60,0`, **`1,29×`**) |
| `CPRN v28` (completo, ref. `inv30a`) | `16 KiB` | `218,2 ± 27,71` | `16.354 B` | Parcial | `0 / 1.434` | **`5/5`** (`+59,0`, **`1,27×`**) |
| `CPRN v28` (diagnóstico previo @ `64 KiB`) | `64 KiB` | `253,6` cert / `267,8` tot | `~20–24 KiB` | Sí / Parcial | `0` | Superado en **4× menos presupuesto** |
| `Compact_INT8 (h=12, +res / sin res)` | `16 KiB` | `159,2` / `167,8` | `16.337 B` | No | N/A | **`5/5`** (`1,67×` / `1,59×`) |
| **`CPRN-X` Kill-Switch (`0` pasos)** | `16 KiB` | **`0 / 349`** (`0` cert) | `<= 16 KiB` | Colapso verificado | `0` | — |

### 2.2 Detalle por semilla (`CPRN-X` vs `CPRN v28 @ 16 KiB` vs `Hybrid INT8 h12/h4`)

| Semilla | `CPRN-X` CERT | `CPRN-X` TOT | Almacenadas (cert + fb) | Disco + núcleo (`B`) | Post-recarga `ok` / `max_eps` | `v28 @ 16 KiB` (CERT / TOT) | `Hybrid INT8 (h12/h4)` |
|---:|---:|---:|---|---:|:---:|---:|---:|
| `42` | `253` | `267` | `326 + 23` (349/349) | `14.800 B` | `True` / `0,346` | `236 / 236` | `280` |
| `101` | `217` | `233` | `320 + 29` (349/349) | `15.948 B` | `True` / `0,349` | `155 / 179` | `205` |
| `202` | `273` | `284` | `334 + 15` (349/349) | `14.588 B` | `True` / `0,349` | `207 / 223` | `287` |
| `303` | `293` | `299` | `339 + 10` (349/349) | `14.385 B` | `True` / `0,342` | `187 / 195` | `267` |
| `314159` *(ciega)* | **`295`** | **`303`** | `337 + 12` (349/349) | `14.205 B` | `True` / `0,347` | `246 / 258` | `293` |

**Lectura científica honesta de `INV-31a`:**
1. CPRN-X elimina el cuello de botella de memoria de `INV-30`: las **349/349 tareas caben completas en `14,44 KiB` medios** (`0` saturaciones) frente a las ~280 tareas donde saturaba `CPRN v28`.
2. **`CPRN-X CERTIFIED-ONLY` (`266,2`)** empata estadísticamente (`3/5` victorias, `-0,2` en media, usando **`154 B` menos**) con el rival **no certificado** más fuerte (`Hybrid INT8 h12/h4 = 266,4`), pero aportando **certificación matemática continua en el 100 % de sus `266,2` habilidades (`0` disminuciones de cota tras recarga, `0` desbordamientos `> 0,35`, `0/1.745` FA)**.
3. En modo completo (`277,2`), **CPRN-X supera en `+10,8` tareas al rival INT8 híbrido (`266,4`) y en `+9,4` tareas a `CPRN v28 @ 64 KiB` (`267,8`)** ocupando menos de `15 KiB`.
4. **Matiz transparente:** en `INV-31a` se observó una diferencia máxima tras recarga de `5,96e-8` (1 ULP de `float32` en un respaldo neuronal compacto al reempaquetar columnas activas), y `0,0` exacto en las ejecuciones 100 % certificadas (`INV-31b`). Además, el tiempo de cómputo de `CPRN-X` (~`164 s`/semilla con compilación + certificación continua) sigue siendo mayor que el del rival INT8 no certificado (~`25–35 s`/semilla).

---

## 3. Resultados Verificados — `INV-31b`: La Prueba Definitiva en Orden Inverso y Coste Marginal Negativo ($\Delta B_t < 0$)

### 3.1 Suite A — Transformaciones Económicas en Orden Inverso (*Presupuestos, Devoluciones, Comisiones, Descuentos, Márgenes, Promociones*)

Cifras **medidas en bytes reales de archivo `.cprnx` en disco** (ya no hipotéticas ni ilustrativas), descubriendo las 3 abstracciones económicas latentes **sin acceso a `y_true`, `W_true`, fórmulas ni datos previos**:

| Estado verificado en disco (`.cprnx`) | Habilidades certificadas | Abstracciones descubiertas ($\mathcal{A}_t$) | Memoria en disco (`B`) | Cambio marginal $\Delta B$ | $R^2$ medio (mínimo) | Máx. $\varepsilon$ certificado ($\le 0,35$) |
|---|---:|---:|---:|---:|---:|---:|
| **Fase 1:** 6 habilidades económicas independientes (orden inverso) | `6` | `0` | **`705 B`** | — | `0,9847` | `<= 0,060` |
| **Fase 2:** Llega 7.ª habilidad + **Ciclo 2 autónomo** (refactoriza `7/7`) | `7` | **`3`** | **`374 B`** | **`-331 B` (`-46,95 %`, $\Delta B_t < 0$!)** | `0,982+` (`min 0,9600`) | **`0,3220`** |
| **Fase 3:** +4 habilidades inéditas aprendidas con solo **`N = 25`** ejemplos | **`11`** | **`3`** | **`478 B`** | **`-227 B` vs. las 6 iniciales (`478 B < 705 B`!)** | **`0,9758` en inéditas** *(vs. Scratch `0,7122`, **`+26,36 pp`**)* | **`0,3220`** |

- **Controles de seguridad Suite A:**
  - **Rollback atómico ante refactorización corrupta inyectada:** `VERIFICADO (True)` — rechazada por DeepPoly+BaB, estado y cotas de `T0` intactos al bit.
  - **Controles negativos en verificador:** **`0 / 19`** falsas aceptaciones.
  - **Reinicio en frío desde disco (`wipe_norm = 0,0`):** `reload_max_diff = 0,0`, `disk_written == 478 B`, auditoría independiente `all_passed = True` (`0` ciclos, `0` fallos de dominio, `0` disminuciones de cota, `0` desbordamientos).
  - **Kill-Switch (`0` pasos neuronales):** colapso total a **`R² = -1,7492`**.

### 3.2 Suite B — Benchmark No Lineal en Orden Inverso (5 semillas) frente a 4 Rivales Justos

*(6 tareas compuestas complejas primero → 2 tareas clarificadoras + Ciclo 2 → 6 tareas inéditas a `N = 30`, semillas `42, 101, 202, 303, 314159`).*

| Método | $\Delta B_t < 0$ (semillas) | $\Delta B$ en reorganización (media ± IC95) | Memoria 14 tareas en disco (`B`) | $R^2$ en 6 inéditas (`N=30`) | Violaciones $\varepsilon > 0,35$ en habilidades antiguas | Certificado continuo |
|---|---:|---:|---:|---:|---:|:---:|
| **`CPRN-X` (Ciclo 1 + Ciclo 2)** | **`5 / 5`** | **`-284,2 ± 65,0 B`** | **`572,6 ± 41,0 B`** | **`0,969 ± 0,011`** | **`0 / 40`** | **Sí (`5/5` `all_passed`, `0` FA)** |
| `ForwardOnly_CPRN` *(ablación sin Ciclo 2)* | `0 / 5` | `+211 B` | `993,0 ± 65,3 B` (**`1,73×` mayor**) | `0,978 ± 0,002` | `0 / 40` | Sí |
| `Independent_Compact_INT8` | `0 / 5` | `> 0` | `744,0 B` (**`1,30×` mayor**) | `0,811 ± 0,012` (`-15,8 pp`) | N/A | No |
| `Static_Pruned_INT8` | `0 / 5` | `> 0` | `634,4 ± 12,6 B` (`1,11×` mayor) | `~0,78–0,81` | N/A | No |
| `Unverified_Refactor_Rival` *(reorganiza sin certificar)* | Sí (sin control) | Compresión agresiva | `288,0 B` | `R²_all = 0,786 ± 0,031` | **`13 / 40` violaciones silenciosas!** | **No (daña habilidades previas)** |

### 3.3 Curva de Transferencia Neuronal en Habilidades Inéditas (Media 5 Semillas)

| Ejemplos de entrenamiento `N` | `CPRN-X` (abstracciones descubiertas) | `ForwardOnly_CPRN` | `Scratch MLP-8` | Ventaja `CPRN-X` vs. `Scratch` |
|---:|---:|---:|---:|---:|
| **`N = 15`** | **`0,9587`** | `0,9739` | `0,6208` | **`+33,79 pp`** *(supera a Scratch `N=80` con **5,3× menos datos**)* |
| **`N = 25`** | **`0,9594`** | `0,9730` | `0,7886` | **`+17,08 pp`** |
| **`N = 40`** | **`0,9666`** | `0,9790` | `0,9097` | **`+5,69 pp`** |
| **`N = 80`** | **`0,9681`** | `0,9778` | `0,9539` | `+1,42 pp` |
| **`N = 160`** | **`0,9690`** | `0,9771` | `0,9712` | `-0,22 pp` (techo asintótico) |

*(Observación honesta: `ForwardOnly_CPRN` logra ~`0,01` más de $R^2$ en transferencia a costa de **`+73 %` más bytes** (`993 B` vs `572,6 B`), porque conserva intactas las 8 tareas sin el error de cuantización $\delta_{\text{ref}}$ del Ciclo 2; CPRN-X domina el frente de Pareto memoria-precisión-garantía al recortar `420 B` manteniendo $R^2 \approx 0,97$ certificado).*

### 3.4 Suite C — Control Negativo de Incompresibilidad (Confirmación Empírica del Teorema X.2)

Sobre 6 tareas no lineales funcionalmente independientes y ortogonales (`sin, cos, |·|, tanh, exp, ReLU` en coordenadas disjuntas):
- `disk_before_reorg = 426 B` → `disk_after_reorg = 426 B` (**`ΔB = 0`**, `0` abstracciones espurias, `0` refactorizaciones forzadas, `mean R² = 0,9829`, `all_passed = True`, `0/6` FA).
- Confirma empíricamente el **Teorema X.2**: CPRN-X no inventa compresión donde no existe estructura compartida.

---

## 4. Evaluación Honesta frente a los 8 Criterios del 10/10 y Fronteras Abiertas

| Dimensión | Estado logrado en `INV-31` | Qué falta para cierre absoluto (honestidad científica) |
|---|---|---|
| **Ambición científica** | Doble ciclo completo con demostración teórica y empírica de $\Delta B_t < 0$ bajo garantías formales. | Extender Ciclo 2 a dominios de alta dimensión ($d \ge 64$ / bloques Transformer). |
| **Diseño conceptual** | Los 6 mecanismos unificados + Teoremas X.1–X.4 + límites de imposibilidad en `theory/`. | Formalizar los Teoremas X.1–X.3 también en Lean 4 (`theory/lean/`). |
| **Implementación técnica** | Ciclo autónomo persistente `.cprnx`, reinicio en frío, rollback atómico y tests reproducibles (`4/4 OK`). | Optimizar en C++/CUDA la verificación DeepPoly+BaB para escalar a `D > 8` en tiempo real. |
| **Rigor experimental** | 5 semillas, rivales justos (incl. `Hybrid INT8 266,4` y `Unverified_Refactor`), ablación Ciclo 2, Kill-Switch y control de incompresibilidad. | Reproducción externa por terceros independientes. |
| **Certificación matemática** | DeepPoly/CROWN + BaB en dominio continuo, `0` FA en todas las corridas, `0` disminuciones post-recarga, rollback verificado. | Reducir aún más la holgura de BaB en composiciones no lineales de profundidad `>= 6`. |
| **Transferencia neuronal** | `+33,79 pp` a `N = 15` (`0,9587` vs `0,6208`), `>5×` menos datos que Scratch. | Comparar transferencia en problemas reales secuenciales de gran escala (p. ej., ERP/Odoo multi-año). |
| **Potencial revolucionario** | Demostrado que aprender más puede reducir la memoria total con pruebas matemáticas intactas. | Demostrar ventaja neta en sistemas de producción reales de terceros. |
| **Revolución demostrada** | **Pendiente por definición:** exige reproducción externa independiente, adopción y superioridad sostenida en benchmarks externos no diseñados por nosotros. | Publicar paquete reproducible y someter a auditoría/reproducción externa. |

---

## 5. Referencias Científicas Verificadas vía `literature-search-arxiv`

Todas las citas han sido verificadas contra la API oficial de arXiv (registradas también en [sota/PAPERS.md](../../sota/PAPERS.md)):
1. Schwarz et al. (ICML 2018), *Progress & Compress: A scalable framework for continual learning* — https://arxiv.org/abs/1805.06370
2. Paulsen, Wang & Wang (ICSE 2020), *ReluDiff: Differential Verification of Deep Neural Networks* — https://arxiv.org/abs/2001.03662
3. Bowers et al. (POPL 2023), *Top-Down Synthesis for Library Learning (Stitch)* — https://arxiv.org/abs/2211.16605
4. Pham & Sun (2024), *Certified Continual Learning for Neural Network Regression* — https://arxiv.org/abs/2407.06697
