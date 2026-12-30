# Certified Plasticity-Recycling Networks (CPRN)

**Redes neuronales de reciclaje certificado de plasticidad.**

> *¿Puede una arquitectura neuronal aumentar progresivamente sus capacidades, manteniendo un presupuesto total comparable, mediante la transformación automática de mecanismos aprendidos en programas independientes y matemáticamente certificados, y reutilizando la capacidad neuronal liberada para aprender nuevos conocimientos?*

---

## Estado del proyecto (2026-12-29)

- **Fase actual:** **v1 + v2 COMPLETADO (`INV-00` a `INV-25`, Benchmarks Reales en PyTorch, Lean 4, LaTeX PDF y CI)** — **`26/26` pruebas pasando** (`0%` falsas aceptaciones en todos los controles negativos) y **`lake build` (26 trabajos, 10 teoremas, 0 `sorry`)**.
- **Resultados verificados más relevantes (2026-12-29):**
  - **Lean 4 (`theory/lean/`):** 10 teoremas formales compilados sin `sorry` + ejecutable `cprncheck.exe` con auditoría `#print axioms`.
  - **v2 PyTorch Visión Continua — 10-Task Permuted-MNIST real (`MNIST 28×28`, $d=784$):** CPRN v2 (Coupled Differential-CROWN + SVD+`int8` en 1 ranura reciclada) obtiene **`90.05%` de precisión media**, **`91.25%` en tarea 10** (vs PackNet `82.80%`), **`0.00%` olvido** tras borrar pesos, **`10/10` certificadas** (`0/10` falsas aceptaciones), usando **`372 KB`** (**`2.17×` menos memoria que PackNet `809 KB`** y **`2.10×` menos que WSN Huffman `784 KB`**, **`2.24×` más precisión/MB**) y ejecutando más rápido (`6.36 s` vs `9.92 s` / `16.43 s`).
  - **v2 PyTorch IA Científica — 10 ecuaciones reales de Feynman + 2 controles negativos:** recupera fórmulas simbólicas SymPy cerradas en **`9/10` leyes** (`27–70 B`, `R²_ID = 0.9964`, `R²_OOD = 0.9995` en extrapolación `1.5×`, frente a PackNet `-5300.1`), rechaza **`2/2` controles negativos** (`0%` falsas aceptaciones simbólicas) y alcanza **`0.9093` de `R²` medio en las 12 tareas mixtas** (superando a regresión simbólica directa `0.8322`).
  - **v5 Respuesta Completa a Auditoría Externa (Solidez + 500 Tareas Sublineales + Enrutador Autónomo sin ID + Odoo 8 Etapas + Transferencia Positiva):**
    - **Solidez blindada (`bcb8a54`, `33/33` tests + Lean 4):** mínimo exacto de `tanh-GELU` (`z* = -0.752461422`) + redondeo conservador hacia fuera en `deep_crown_verifier.py`; control estricto $L_\infty$ (`prop_eps + max_task_residual <= eps_target`) en `composer.py`; disciplina estricta de rechazo en `AutonomousTaskFreeRouter` (`0` programas rechazados ejecutables).
    - **500 Tareas Secuenciales Sublineales (`SharedSubspaceLibrary`):** Gram-Schmidt ortonormal satura en exactamente **`28` átomos compartidos** desde la tarea 50 hasta la 500 (`-75.0%` bytes/tarea: `540.8 → 135.1 B/tarea`), superando al rival de **Especialistas Independientes Comprimidos** por **`2.55×` menos memoria** (`67.5 KB` vs `172.0 KB`) y a PackNet (`64/500`), con **`100.0%` enrutamiento autónomo sin ID de tarea** (`1,000` consultas) y **`100.0%` abstención OOD**.
    - **Demo Empresarial Odoo en 8 Etapas + Pedido Internacional Inédito (`v5_odoo_8stage_transfer.py`):** **`9/9` etapas certificadas** (`1.0000 R²`), borrado total de pesos neuronales + **reinicio en frío desde disco** (`odoo_v5_certified_library.json`, `3,791 B`, `0` pesos en RAM), **`100.0%` de acierto** (`0.00 €` error) y **`100.0%` enrutamiento sin ID**; frente al rival de **Especialistas Independientes Comprimidos**: **`-89.07%` menos ejemplos**, **`-98.13%` menos pasos de cómputo** y **`+42.6` puntos porcentuales** de ventaja en el pedido internacional inédito con igual presupuesto de `25` ejemplos, más **invalidación en cascada automática** de certificados dependientes.
    - **Enrutamiento Autónomo sin ID en 4 Corpus Reales + Subespacio Compartido (`v5_transformer_audit_results.json`):** **`98.49%`** de acierto sin `domain_id` (`100%` abstención OOD, `20.5 KB`) y cruce de memoria frente al modelo 51M (`102.2 MB`) desplazado de **12 dominios (`v4`) a 173 dominios (`v5`, `5.86×` menos memoria a 100 dominios)**.
  - **v4 GPU CUDA Real (`NVIDIA Tesla T4`, `51.08M` parámetros, 8 capas Transformer completas, vocabulario GPT-2 BPE `50,257`, `0` capas congeladas, €0 en Colab):**
    - Colapsa la cota formal de Atención **`-90.01%`** (`31.62 → 3.16`, `10.0×` más ajustada) y la del MLP GELU **`-93.07%`** (`0.333 → 0.0231`, `14.4×` más ajustada), con **`0/64` falsas aceptaciones** en controles negativos.
    - Tras borrar a cero **las 8 capas completas (Atención + MLP)**, conserva **TinyStories en `324.86` PPL** frente a **`839.70` PPL** del LM estándar secuencial (**`-61.3%` mejor**) y **Python en `101.66`** frente a **`139.83`** (`1055.5` vs `1073.4` media global).
    - En inferencia CUDA real sobre Tesla T4: **`1.69×` aceleración real en *prefill*** (`7.21 → 4.26 ms`) y **`4.0×` menos VRAM de KV-cache** (y hallazgo honesto de hardware: en *decode* eager-Python con `lm_head` de `50,257`, el overhead de lanzamiento de kernels domina a `0.95×`, motivando CUDA Graphs / C++ vLLM).
  - **v4 Full-Layer Transformer (`Atención 8→2 + MLP 1024→128`, CERO capas congeladas) + Motor Autoregresivo KV-Cache + SDPA (FlashAttention) / Adaptador vLLM (`architecture/inference/cprn_kv_engine.py`):**
    - Nuevo verificador formal matemático de **Atención Multicabeza** (`verify_attention_equivalence`, `0/32` falsas aceptaciones en controles negativos): colapsa la cota formal de Atención **`-96.08%`** (`37.29 → 1.46`, `25.5×` más ajustada) y la del MLP GELU **`-97.65%`** (`0.624 → 0.0147`, `16/16` certificadas vs `0/4` *post-hoc*).
    - **Cero capas congeladas:** tras borrar a cero **TODA la Atención (`Q,K,V,O`) y TODO el MLP** en las 4 capas, mantiene **`101.36` PPL media** (`0.0` olvido vs `152.44` del Transformer estándar), **`11.72×` compresión de capa completa/dominio** (`2.74×` menos memoria total) y **`4.0×` menos KV-cache**.
    - **Aceleración real *end-to-end* ENCIMA de KV-Cache + PyTorch SDPA (`batch=16, 64→64` tokens):** **`3.53×` prefill**, **`2.16×` KV-decode** y **`2.26×` tokens/s totales** (**`16,204` vs `7,170 tokens/s`**).
  - **v3 Escala Real — Split-CIFAR-100 (`100` clases RGB, `ResNet-18`) y Modelo de Lenguaje Causal de `11.53M` parámetros (`6` capas, 4 corpus reales):**
    - **Split-CIFAR-100:** CPRN v3 gana en **todas las métricas**: **`82.18%`** precisión media (vs WSN `81.55%`, PackNet `78.77%`, Dense `17.91%`, ReDo `17.40%`), **`87.30%`** plasticidad en Tarea 10, **`0.00%` olvido**, **`10/10` certificadas CROWN** (`0/10` falsas aceptaciones), **`343 KB`** (**`2.08×` menos memoria que PackNet** y **`2.02×` menos que WSN**) y más rápido (`3.76 s`).
    - **LM Causal Nativo `11.53M` (`TinyStories`, `WikiText-2`, `Python`, `Científico`):** **`24/24` (`100%`) bloques MLP GELU certificados** (`0/24` falsas aceptaciones), cota CROWN colapsada un **`-92.30%`** (`0.4896 → 0.0377`, **`13.0×` más ajustada**), perplejidad media **`104.00`** tras borrar los 6 MLPs a cero (vs `159.86` del LM secuencial estándar, que se dispara a `351.79` en TinyStories), **`11.94×` compresión MLP/dominio** (**`2.36×` menos bytes totales** `27.82 MB` vs `65.60 MB`) y **`5.88×` aceleración MLP medida**.
  - **v3-alpha Transformer Causal Nativo desde cero (PyTorch, 4 capas, `806K` parámetros, 6 tareas secuenciales):** resuelve directamente el muro *post-hoc* de GPT-2: entrenando desde cero con pérdida CPRN, **Coupled Differential-CROWN certifica `24/24` (`100%`) bloques MLP GELU (`512 → 64`, `8×` + `int8`)** con **`0/24` falsas aceptaciones**, colapsa la cota formal CROWN un **`-91.79%`** (`0.2783 → 0.0228`, `12.2×` más ajustada que el estándar *post-hoc*), logra **`0.00%` olvido** tras borrar a cero los 4 MLPs activos (`99.5%` en las 4 tareas resueltas; `68.0%` global vs `33.2%` Transformer estándar secuencial), **`6.85×` aceleración real medida** y **`3.79×` menos memoria total** que adaptadores MLP congelados (`3.63 MB` vs `13.76 MB`).
  - **v2 PyTorch LLM Abierto — `gpt2` (124M) real (`transformer.h[k].mlp`, `3072 → 256` GELU):** **`14.85×` aceleración real medida** en MLP (`R² = 0.9115`), **`0/4` falsas aceptaciones**, y el entrenamiento consciente de verificación (`SET`) reduce la cota formal CROWN un **`-25.3%`** (`-31.5%` en capa 0), documentando además honestamente el límite de certificación *post-hoc* en LLMs densos preentrenados (`0/4` bajo $\varepsilon=1.5$ sin preentrenamiento orientado a consolidación).
  - **v1 + Bloque 4 SOTA Factorizado (`INV-14`–`INV-19`):** a **100 tareas**, CPRN Factorizado (SVD + `int8`) resuelve **`100/100`** (`R²=0.9832`, `0.000` olvido tras borrar `PlasticCore`) en **`18,115 B`** (**`3.06×` menos bytes que PackNet `55,440 B`**, **`3.92×` más tareas/KB**, **`3.51×` menos bytes que Soft-WSN**). En la **semilla ciega `7777`** ($N=50$): **`50/50`** (`R²=0.9878`, `10,313 B` = `2.87×` menos que PackNet).
  - **Mecanismos con estado (`architecture/stateful/`):** 4 sistemas dinámicos en 1 ranura reciclada, certificados para toda longitud ($\rho = 0.825$, probado en Lean 4) y validados en $L=300$ ($15\times$ entrenamiento) con `wipe_diff = 0.0`.
  - **Fase V (`applications/`):** IA científica (`12/12`, `4.00×` menos bytes), Robótica en borde (`15/15`, `4.72×` menos bytes, `9.46×` aceleración real de reloj), Odoo auditable (`10/10` exportadas a Python puro `odoo_exported_rules.py`) y MLP/Agentes (`20/20`, `13.01×` FLOPs consolidados).
  - **Publicación (`publications/`):** 6 figuras Matplotlib (300 DPI) en `publications/figures/`, manuscrito Markdown [publications/CPRN_MANUSCRIPT.md](publications/CPRN_MANUSCRIPT.md) y artículo maquetado en LaTeX [publications/cprn_arxiv.tex](publications/cprn_arxiv.tex) + PDF compilado [publications/cprn_arxiv.pdf](publications/cprn_arxiv.pdf).

Ver el análisis completo en [sota/NOVELTY_MATRIX.md](sota/NOVELTY_MATRIX.md) y [sota/PAPERS.md](sota/PAPERS.md).

---

## Principio de funcionamiento

En lugar de congelar pesos indefinidamente hasta saturar la red (como PackNet/WSN) o reiniciar solo neuronas inactivas perdiendo conocimiento antiguo (como Continual Backprop/ReDo), CPRN desacopla **plasticidad** y **estabilidad** en dos medios acoplados:

$$M_t = (N_{\theta_t}, K_t)$$

- **$N_{\theta_t}$ (núcleo neuronal plástico):** descubre y aprende nuevas capacidades bajo presupuesto fijo.
- **$K_t$ (memoria algorítmica certificada):** almacena programas independientes $p$ acompañados de dominio certificado $D$, cota de error $\varepsilon$, contrato de interfaz y prueba de no interferencia causal.

```
Experiencias / Tareas
        │
        ▼
[Plastic Core N_theta] ──► [Mechanism Discovery & Interface Learner]
        ▲                                      │
        │                                      ▼
[Plasticity Recycler]                [Knowledge Compiler]
(retira solo pesos                             │
 con sustitución                               ▼
 y no-interferencia                  [Formal Verifier]
 certificadas)                         /            \
        ▲                         Aceptado       Rechazado / Indeterminado
        │                            │                        │
        └───────── [Knowledge Registry K_t]          Conservar en N_theta
                             │
                             ▼
            [Knowledge Router & Economic Controller]
                             │
                             ▼
            [Compositional Learner -> Siguiente etapa]
```

> **Principio crítico:** no todo conocimiento es consolidable (teorema de conteo / incompresibilidad). La arquitectura debe decidir explícitamente qué consolidar y qué conservar en formato neuronal.

---

## Componentes fundamentales

| Componente | Carpeta | Responsabilidad |
|---|---|---|
| **Plastic Core** | `architecture/plastic_core/` | Aprender nuevas capacidades con parámetros modificables y sesgo favorable a la consolidación. |
| **Mechanism Discovery** | `architecture/mechanism_discovery/` | Descubrir circuitos/mecanismos aprendidos y sus dependencias causales. |
| **Interface Learner** | `architecture/interface_learner/` | Identificar entradas, salidas, dominios y estados internos de cada mecanismo. |
| **Knowledge Compiler** | `architecture/compiler/` | Compilar mecanismos descubiertos en programas independientes ejecutables. |
| **Formal Verifier** | `architecture/verifier/` | Certificar equivalencia funcional ($\sup_{x \in D} d(f_\theta(x), p(x)) \le \varepsilon$) y no interferencia causal. |
| **Knowledge Registry** | `architecture/knowledge_registry/` | Almacenar programas, versiones, contratos, dependencias y certificados verificables. |
| **Knowledge Router** | `architecture/router/` | Seleccionar entre ejecución simbólica certificada y ejecución neuronal. |
| **Plasticity Recycler** | `architecture/plasticity_recycler/` | Retirar y reinicializar únicamente los recursos neuronales cuya sustitución esté certificada. |
| **Compositional Learner** | `architecture/compositional_learner/` | Componer capacidades en $K_t$ con el núcleo plástico para aprender nuevas tareas. |
| **Economic Controller** | `architecture/economic_controller/` | Evaluar si consolidar un mecanismo compensa en memoria y cómputo totales. |

---

## Hoja de ruta científica (Fases I–V)

| Fase | Investigaciones | Objetivo principal | Estado |
|---|---|---|---|
| **Fase I. Originalidad y fundamentos** | `INV-00.01`–`INV-00.04`, `INV-01.01`–`INV-01.03` | Revisión sistemática de literatura y patentes, reproducción de rivales, límites matemáticos de consolidación, identificabilidad causal y compresión. | **Completada** (`INV-00` + `INV-01` verificadas con SymPy/Z3) |
| **Fase II. Descubrimiento del mecanismo** | `INV-02`–`INV-08` | Descubrimiento de mecanismos e interfaces, compilación, certificación funcional/causal, liberación y reutilización de capacidad, conservación y composición. | **Completada** (10 módulos en `architecture/`, `5/5` tests Z3 + reciclaje) |
| **Fase III. Invención de la arquitectura** | `INV-09`–`INV-13` | Representación favorable a consolidación, regla de aprendizaje orientada a consolidación, ciclo integrado, estabilidad y primer prototipo completo CPRN. | **Completada** (ablación: `-32.5%` bytes, `-36.6%` tiempo verif., `20/20`) |
| **Fase IV. Demostración científica** | `INV-14`–`INV-19` | Comparativa justa contra SOTA en aprendizaje continuo y síntesis de programas (20/50/100 tareas), generalización composicional, costes totales, ataques adversariales y evaluación ciega. | **Completada** (`100/100`, ciega `50/50`, `17/17` tests; GO condicionado) |
| **Fase V. Aplicaciones reales** | `INV-20`–`INV-25` | Integración con LLMs de pesos abiertos, agentes, robótica, descubrimiento científico, automatización empresarial (Odoo) y publicación científica. | **Completada** (4 benchmarks + código Odoo + 5 figuras + manuscrito) |

---

## Estructura del repositorio

```
plasticity-recycling-networks/
├── AGENTS.md                 # Protocolo epistemológico y reglas operativas
├── HANDOFF.md                # Estado vivo, lecciones heredadas y siguientes pasos
├── README.md                 # Este archivo
├── vision/
│   ├── RESEARCH_QUESTION.md  # Pregunta central y 3 reformulaciones estructurales
│   ├── SUCCESS_CRITERIA.md   # Diseño experimental, métricas y matriz Go/No-Go
│   └── NON_GOALS.md          # Exclusiones explícitas y trampas a evitar
├── sota/
│   ├── PAPERS.md             # Revisión verificada (arXiv + OpenAlex, 2018-2026)
│   ├── PATENTS.md            # Estado de auditoría de patentes y estrategia de búsqueda
│   ├── COMPETITORS.md        # Rivales científicos y productos reales (incl. ley de Amdahl)
│   ├── NOVELTY_MATRIX.md     # Matriz de originalidad en 3 niveles y amenazas adversariales
│   └── REPRODUCTIONS/        # Reproducciones controladas de rivales (INV-00.02)
├── theory/
│   ├── DEFINITIONS.md        # Formalización matemática de CPRN y no-interferencia causal
│   ├── HYPOTHESES.md         # Hipótesis falsables (CPRN-H001 a H005)
│   ├── LIMITS.md             # Límites fundamentales (conteo, superposición, Amdahl)
│   └── proofs/               # Demostraciones formales (Lean / SymPy / Z3)
├── architecture/             # Los 10 módulos arquitectónicos de CPRN
├── research/                 # Investigaciones numeradas (INV-00, INV-01, ...)
├── benchmarks/               # Secuencias de tareas y conjuntos reservados
├── baselines/                # Implementaciones rivales con presupuesto igualado
├── experiments/              # Experimentos preregistrados
├── evaluation/               # Evaluación independiente y ciega
├── applications/             # Integraciones de Fase V
├── tests/                    # Pruebas automatizadas y controles negativos de verificación
└── publications/             # Artículos, figuras y apéndices reproducibles
```

---

## Relación con Neural Decompilation Lab

- **[Neural Decompilation Lab](../neural-decompilation-lab/):** investiga cómo descubrir, descompilar y verificar mecanismos de redes neuronales existentes.
- **CPRN:** investiga cómo convertir la consolidación certificada en un **principio de aprendizaje y recuperación de capacidad neuronal**, diseñando desde el inicio representaciones y reglas de entrenamiento favorables a la consolidación.

---

## Referencias clave de arranque

Empieza por:
1. [AGENTS.md](AGENTS.md)
2. [HANDOFF.md](HANDOFF.md)
3. [vision/RESEARCH_QUESTION.md](vision/RESEARCH_QUESTION.md)
4. [sota/NOVELTY_MATRIX.md](sota/NOVELTY_MATRIX.md)
5. [research/INV-00/README.md](research/INV-00/README.md)
