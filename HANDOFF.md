# HANDOFF.md — Estado actual y siguiente paso

**Última actualización:** 2026-12-29  
**Fase activa:** **PROYECTO COMPLETO v1 + v2 (`INV-00` a `INV-25`, PYTORCH REALES EN GCP, LEAN 4, 6 FIGURAS, LATEX PDF Y CI GITHUB) COMPLETADOS** — **`26/26` pruebas automatizadas pasando + `lake build` (26 jobs, 10 teoremas, 0 `sorry`)** — VM GCP borrada tras ejecución (<10 min de cómputo total).  
**Leer primero:** [AGENTS.md](AGENTS.md)

---

## 1. Estado final verificado (2026-12-29)

1. **`INV-00` COMPLETADA:** 9 PDFs descargados (`data/downloads/papers/`), los 4 más cercanos descompuestos en texto completo (`2602.16823`, `2609.15533`, `2503.12635`, `2306.07856`), 7 repositorios clonados y auditados (`data/downloads/repos/`), 7 familias de patentes + 4 tesis auditadas, y simulación Amdahl+costes (`INV-00.04`).
2. **`INV-01` + LEAN 4 (`theory/lean/`, `leanprover/lean4:v4.37.1`) COMPLETADA:**
   - **10 teoremas formales compilados en Lean 4 con ZERO `sorry` y `#print axioms` auditado** (`lake build` → 26 jobs OK + `cprncheck.exe`): dominancia en $B_{\text{total}}$, contraejemplo incompresible, no-interferencia causal exacta ($\delta_g = 0$), independencia total de $K_t$, contraejemplo de superposición densa, solidez 1-Lipschitz del verificador por unidad, invariante recurrente contractivo para toda longitud $L \in \mathbb{N}$ y conservación de plasticidad.
3. **v2 Verificador Profundo Multicapa + Compilador Algebraico Simbólico + Benchmarks Reales en PyTorch (GCP `n2d-standard-16`, VM borrada al terminar):**
   - **Coupled Differential-CROWN (`architecture/verifier/deep_crown_verifier.py`):** propagación diferencial acoplada (ReluDiff + MVT GELU) + CROWN hacia atrás + descomposición *matched/pruned* para MLPs profundos y Transformers (`0%` falsas aceptaciones).
   - **Compilador Algebraico Simbólico (`architecture/compiler/symbolic_algebra_compiler.py`):** recuperación de fórmulas cerradas SymPy ($\sin, \cos, \exp, \log, /, \sqrt{\cdot}, x^2$) con selección BIC y verificación en dominio continuo.
   - **Permuted-MNIST real en PyTorch (`10` tareas, `28×28 = 784d`):** CPRN v2 obtiene **`90.05%` precisión media**, **`91.25%` en Tarea 10** (PackNet `82.80%`), **`0.00%` olvido**, **`10/10` certificadas CROWN** (`0/10` falsas aceptaciones), **`372 KB`** (**`2.17×` menos memoria que PackNet `809 KB`** y **`2.10×` menos que WSN Huffman `784 KB`**), en `6.36 s` (más rápido que ambos).
   - **Feynman Equations reales en PyTorch (`10` leyes + `2` controles negativos):** **`9/10` fórmulas cerradas SymPy certificadas** (`27–70 B`, `R²_OOD = 0.9995` vs PackNet `-5300.1`), **`2/2` controles negativos rechazados** (`0%` falsas aceptaciones simbólicas), **`0.9093` de `R²` en las 12 tareas mixtas** (superando a regresión simbólica directa `0.8322`).
   - **v3-alpha Native Causal Transformer desde cero (PyTorch, 4 capas, `806K` params, 6 tareas secuenciales):** resuelve el muro *post-hoc* de GPT-2: **`24/24` (`100%`) bloques MLP GELU (`512→64`, `8×` + `int8`) certificados por Coupled Differential-CROWN** (`0/24` falsas aceptaciones), colapsa la cota formal CROWN **`-91.79%`** (`0.2783 → 0.0228`), **`0.00%` olvido** tras borrar los 4 MLPs a cero (`99.5%` en las 4 tareas resueltas; `68.0%` global vs `33.2%` STD), **`6.85×` aceleración real** y **`3.79×` menos memoria total** que adaptadores MLP congelados (`3.63 MB` vs `13.76 MB`).
   - **GPT-2 (124M) real de pesos abiertos (`transformer.h[k].mlp`, `3072 → 256`):** **`14.85×` aceleración real medida** en MLP (`R² = 0.9115`), **`0/4` falsas aceptaciones**, reducción **`-25.3%`** en cota formal CROWN con `SET` (`-31.5%` en L0), y confirmación honesta del límite *post-hoc* en LLMs densos preentrenados (`0/4` bajo $\varepsilon=1.5$).
4. **Fases II–IV + Bloque 4 COMPLETADAS:**
   - **Compilador factorizado SVD + `int8`** ([factorized_compiler.py](architecture/compiler/factorized_compiler.py)): en **$N=100$ tareas**, CPRN resuelve **`100/100`** (`R²=0.9832`, `0.000` olvido) en **`18,115 B`** frente a PackNet **`55,440 B` (`3.06×` menos bytes, `3.92×` más tareas/KB!)** y Soft-WSN **`63,609 B` (`3.51×` menos bytes)**. En la **semilla ciega `7777`** ($N=50$): **`50/50`** (`R²=0.9878`, **`10,313 B` = `2.87×` menos que PackNet**).
   - **Estrés mixto no-consolidable:** 2 tareas incompresibles retenidas en 2 ranuras (`R²=0.996`) mientras las otras 2 ranuras se reciclan sobre las 18 tareas estructuradas (`20/20`, `R²=0.9907`).
   - **Mecanismos con estado / recurrentes (`architecture/stateful/recurrent_cprn.py`):** 4 sistemas dinámicos en 1 sola ranura reciclada, certificados para toda longitud ($\rho = 0.825$), verificados en $L=300$ ($15\times$ entrenamiento) con error empírico $\le 0.00024 <$ cota formal Lean `0.0020–0.0046` y `wipe_diff = 0.0`.
5. **Fase V (`INV-20`–`INV-25`) + 6 Figuras Matplotlib + LaTeX PDF + GitHub CI COMPLETADOS:**
   - `INV-23` IA científica: `12/12` leyes (`R²=0.9901` tras borrar core, `4.00×` menos bytes que PackNet).
   - `INV-22` Robótica en borde: `15/15` habilidades (`R²=0.9785`, `4.72×` menos bytes que PackNet, `11.29×` FLOPs, **`9.46×` aceleración real de reloj**).
   - `INV-24` Odoo auditable: `10/10` reglas certificadas Z3 (`R²=0.9941`), exportadas a [applications/odoo_exported_rules.py](applications/odoo_exported_rules.py) (`max_diff = 4.8e-07`).
   - `INV-20/21` MLP abierto / agentes: `20/20` habilidades (`R²=0.9898`, `13.01×` FLOPs consolidados, frontera Amdahl honesta frente a vLLM $2.2\times$).
   - **6 figuras de publicación (300 DPI)** en `publications/figures/`, manuscrito Markdown en [publications/CPRN_MANUSCRIPT.md](publications/CPRN_MANUSCRIPT.md), artículo LaTeX [publications/cprn_arxiv.tex](publications/cprn_arxiv.tex) + PDF compilado [publications/cprn_arxiv.pdf](publications/cprn_arxiv.pdf), y CI automático en `.github/workflows/ci.yml`.

---

## 2. Lecciones heredadas de `neural-decompilation-lab` (NO repetir)

Para no perder semanas repitiendo callejones ya demostrados en el proyecto hermano (`../neural-decompilation-lab/HANDOFF.md`):

1. **Incompresibilidad universal (`Counting.lean`):** es un teorema que no toda red admite un programa corto en ningún lenguaje. CPRN debe operar en regímenes estructurados/compresibles y conservar en $N_\theta$ lo que no sea consolidable.
2. **Las redes estándar densas resisten la verificación local (`INV-06`, `MOVED.md`):** intentar «mover» una red ordinaria tras entrenarla o penalizar ingenuamente el cierre de bucles en una GRU pierde precisión (p. ej., 0.41 nats) más rápido de lo que facilita la prueba. **Consecuencia:** diseñar representaciones favorables a la consolidación desde el principio (`INV-09`, inspiradas en `Cascade.lean` / *glass networks* + BIMT + entrenamiento consciente de verificación).
3. **Verificación local por unidad funciona si la arquitectura coopera (`INV-04`, `Cascade.lean`):** redes *glass/cascade* lograron 41/54 certificados en Lean con 0 aceptaciones falsas.
4. **Los controles negativos mal construidos engañan (`INV-07`, `INV-08`):** un programa perturbado en un parámetro puede seguir dentro de la tolerancia; todo control negativo debe verificarse primero como genuinamente violador de la especificación.
5. **Distinguir error del problema vs. error de nuestra cota (`INV-05`, `INV-07`):** antes de concluir que una red «no se puede certificar», verificar si la holgura proviene del método de acotación.

---

## 3. Riesgos abiertos (los 4 ataques que podrían matar CPRN)

1. **Contabilidad falsa de memoria:** comparar $N_\theta$ fijo + $K_t$ ilimitado contra rivales de presupuesto fijo sería inválido. Hay que demostrar dividendo neto $\Delta B > 0$ o ganancia composicional contando cada byte.
2. **Dominación por síntesis simbólica directa:** si el benchmark es puramente discreto/DSL, DreamCoder/LILO ganan sin necesitar red neuronal. Hay que elegir tareas donde el descubrimiento por gradiente sea realmente necesario (entrada continua/ruidosa + sub-mecanismos algorítmicos compresibles).
3. **Superposición / enredo causal:** en redes densas sin sesgo modular, retirar un peso rompe tareas no consolidadas. Hay que formalizar la condición de **no interferencia causal** antes de implementar el reciclador.
4. **Coste total de verificación y Ley de Amdahl:** si descubrir + compilar + verificar cuesta $1000\times$ más que entrenar una red mayor, o solo se consolida un porcentaje pequeño del cómputo, no habrá ventaja real.

---

## 4. Siguientes pasos concretos (camino hacia Fase V y manuscrito)

1. **Mejora de compresión compartida en `KnowledgeCompiler` (cerrar la brecha de P-B2 de `1.52×` a $>5\times$):**
   - Factorizar primitivas lineales/proyecciones compartidas en `KnowledgeRegistry` (análogo a `Stitch` sobre direcciones activas) para reducir el coste marginal de `~345 B/tarea` hacia `< 80 B/tarea`.
2. **Extender a mecanismos con estado interno / recurrentes:**
   - Integrar el verificador de invariantes de estado por pasos (conectando con `Cascade.lean` de NDL) para secuencias de tareas recurrentes y de control continuo.
3. **Arrancar Fase V (`INV-23` IA científica y `INV-22` robótica en borde primero):**
   - Seguir la priorización cuantitativa de `INV-00.04`: primero descubrimiento y consolidación certificada de leyes físicas/sistemas dinámicos ($f^* = 30.8\%$), luego políticas de control en borde ($f^* = 38.6\%$), y después `INV-20`–`INV-21` y `INV-24` (Odoo) + redacción del manuscrito en `publications/`.
