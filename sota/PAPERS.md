# Revisión Verificada de Literatura Científica — CPRN

**Fecha de verificación:** 2026-12-29  
**Herramientas usadas:** `literature-search-arxiv` (API oficial de arXiv) y `literature-search-openalex` (API oficial de OpenAlex).  
**Política de rigor:** cada referencia aquí listada ha sido verificada contra la API oficial (título, autores, fecha, identificador y resumen). **No** es todavía una revisión sistemática exhaustiva con lectura completa de PDFs (eso se completa en `INV-00.01`), pero sí establece con evidencia directa que los bloques base de CPRN existen y acota con precisión qué sigue abierto.

---

## Pilar 1 — Aprendizaje continuo neurosimbólico, programas neuronales y aprendizaje de bibliotecas

| Paper | Autores y Fecha | Fuente verificada | Qué podemos aprovechar | Qué NO resuelve (brecha respecto a CPRN) |
|---|---|---|---|---|
| **HOUDINI: Lifelong Learning as Program Synthesis** | Lazar Valkov, Dipak Chaudhari, Akash Srivastava, Charles Sutton, Swarat Chaudhuri (2018 / NeurIPS 2018) | [arXiv:1804.00218v2](https://arxiv.org/abs/1804.00218v2) | Síntesis guiada por tipos de programas funcionales diferenciables que componen una biblioteca reutilizable en aprendizaje continuo. | Los componentes de biblioteca siguen siendo **módulos neuronales** (pesos guardados), no programas simbólicos compilados ni certificados; no recicla un núcleo neuronal fijo. |
| **DreamCoder: Growing generalizable, interpretable knowledge with wake-sleep Bayesian program learning** | Kevin Ellis, Catherine Wong, Maxwell Nye et al. (2020 / PLDI 2021) | [arXiv:2006.08381v1](https://arxiv.org/abs/2006.08381v1) | Bucle *wake-sleep* con compresión simbólica de biblioteca y red de reconocimiento que amortiza la búsqueda. | Requiere un DSL simbólico previo; la red neuronal guía la búsqueda pero no aprende mecanismos internos que luego se compilen y reciclen con certificación formal. |
| **Neurocoder: Learning General-Purpose Computation Using Stored Neural Programs** | Hung Le, Svetha Venkatesh (2020 / ICML 2022) | [arXiv:2009.11443v1](https://arxiv.org/abs/2009.11443v1) | Tratar programas modulares como datos almacenados en memoria externa y componerlos dinámicamente según la entrada. | Almacena **pesos neuronales** («neural programs»), no código simbólico verificado; no comprime pesos en programas independientes ni certifica sustitución. |
| **Bayesian Program Learning by Decompiling Amortized Knowledge** | Alessandro B. Palmarini, Christopher G. Lucas, N. Siddharth (2023 / ICML 2024, PMLR 235) | [arXiv:2306.07856v3](https://arxiv.org/abs/2306.07856v3) | Extraer componentes de biblioteca «descompilando» la política de búsqueda neuronal amortizada dentro de DreamCoder (reduce anchura y profundidad de búsqueda). | Opera sobre políticas de búsqueda de un DSL existente; no verifica formalmente equivalencia en dominios continuos ni libera/recicla pesos neuronales activos. |
| **LILO: Learning Interpretable Libraries by Compressing and Documenting Code** | Gabriel Grand, Lionel Wong, Maddy Bowers et al. (2023 / ICLR 2024) | [arXiv:2310.19791v4](https://arxiv.org/abs/2310.19791v4) | Compresión simbólica rápida (`Stitch`) + documentación automática para bibliotecas reutilizables de código. | Sintetiza y refactoriza código con LLMs; no extrae mecanismos de pesos neuronales ni recicla plasticidad neuronal. |
| **Hybrid Learners Do Not Forget: A Brain-Inspired Neuro-Symbolic Approach to Continual Learning (NeSyBiCL)** | Amin Banayeeanzade, Mohammad Rostami (mar 2025) | [arXiv:2503.12635v1](https://arxiv.org/abs/2503.12635v1) | **Rival más cercano en 2025:** acopla un System 1 neuronal (adaptación rápida) con un System 2 simbólico (retención sin olvido) y transferencia simbólico $\to$ neuronal en benchmarks composicionales. | No realiza compilación formal de circuitos neuronales internos a código independiente, no incluye certificador de equivalencia ni no-interferencia causal, ni demuestra reciclaje medido de pesos activos a presupuesto total igualado. |
| **NeSyC: A Neuro-symbolic Continual Learner For Complex Embodied Tasks In Open Domains** | Wonje Choi, Jinwoo Park, Sanghyun Ahn, Daehee Lee, Honguk Woo (mar 2025) | [arXiv:2503.00870v2](https://arxiv.org/abs/2503.00870v2) | Validación contrastiva simbólica y monitoreo de errores en aprendizaje continuo encarnado (ALFWorld, Minecraft, RLBench, robótica). | Opera a nivel de reglas/hipótesis generadas por LLM; no extrae ni recicla capacidad neuronal interna. |
| **Voyager: An Open-Ended Embodied Agent with Large Language Models** | Guanzhi Wang, Yuqi Xie et al. (2023) | [arXiv:2305.16291v2](https://arxiv.org/abs/2305.16291v2) | Biblioteca creciente de habilidades ejecutables en código verificadas empíricamente en entorno abierto. | Es una biblioteca de código sobre un LLM congelado, sin entrenamiento ni reciclaje de plasticidad neuronal. |

---

## Pilar 2 — Capacidad fija, pérdida de plasticidad y reciclaje neuronal en aprendizaje continuo

| Paper | Autores y Fecha | Fuente verificada | Qué podemos aprovechar | Qué NO resuelve (brecha respecto a CPRN) |
|---|---|---|---|---|
| **PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning** | Arun Mallya, Svetlana Lazebnik (2017 / CVPR 2018) | [arXiv:1711.05769v2](https://arxiv.org/abs/1711.05769v2) | Línea base esencial de empaquetado sin olvido en red de tamaño fijo mediante podado y congelación iterativa. | La capacidad disponible **se agota monótonamente** porque cada tarea retiene pesos congelados dentro de la red. |
| **Forget-free Continual Learning with Soft-Winning SubNetworks** | Haeyong Kang, Jaehong Yoon, Sultan Rizky Madjid et al. (2023) | [arXiv:2303.14962v1](https://arxiv.org/abs/2303.14962v1) | Reutilización de subredes ganadoras con compresión de máscaras (escala sublinealmente mejor que PackNet). | Sigue almacenando todo el conocimiento dentro de pesos congelados en la red; no consolida en programas ni libera pesos activos. |
| **Loss of plasticity in deep continual learning** | Shibhansh Dohare, Richard S. Sutton et al. (*Nature*, 2024; 790 citas en OpenAlex) | [DOI:10.1038/s41586-024-07711-7](https://doi.org/10.1038/s41586-024-07711-7) | Demuestra la pérdida progresiva de plasticidad y que *Continual Backpropagation* (reinicializar neuronas de baja utilidad) mantiene plasticidad indefinidamente. | Solo recicla neuronas **de baja utilidad / inactivas**; no conserva conocimiento pasado en una memoria simbólica certificada ni recicla neuronas *activas* útiles. |
| **The Dormant Neuron Phenomenon in Deep Reinforcement Learning (ReDo)** | Ghada Sokar, Rishabh Agarwal, Pablo Samuel Castro et al. (2023 / ICML 2023) | [arXiv:2302.12902v2](https://arxiv.org/abs/2302.12902v2) | Métrica de neuronas dormidas y técnica limpia de reinicialización periódica (reciclaje de plasticidad). | Solo actúa sobre neuronas inactivas; no resuelve retención sin olvido mediante consolidación simbólica. |
| **Self-Normalized Resets for Plasticity in Continual Learning (SNR)** | Vivek F. Farias, Adam D. Jozefiak (oct 2024) | [arXiv:2410.20098v3](https://arxiv.org/abs/2410.20098v3) | Test estadístico auto-normalizado para reiniciar neuronas estancadas con baja sensibilidad a hiperparámetros. | Mismo límite: reinicia unidades muertas/estancadas, no unidades activas sustituidas por programas certificados. |
| **Addressing Loss of Plasticity and Catastrophic Forgetting in Continual Learning** | Mohamed Elsayed, A. Rupam Mahmood (mar 2024; 86 citas en OpenAlex) | [arXiv:2404.00781v2](https://arxiv.org/abs/2404.00781v2) | Evidencia y línea base moderna que ataca simultáneamente olvido y pérdida de plasticidad en el medio neuronal. | Puramente neuronal: sigue sujeto a saturación dentro de un único espacio de parámetros. |
| **Neuron-level Balance between Stability and Plasticity in Deep RL (NBSP)** | Jiahua Lan, Sen Zhang (abr 2025) | [arXiv:2504.08000v1](https://arxiv.org/abs/2504.08000v1) | Identificación de neuronas de habilidad (*skill neurons*) a nivel individual para protegerlas con enmascaramiento de gradiente. | Protege neuronas congelándolas/enmascarándolas (consumiendo plasticidad), en lugar de compilar su habilidad a código y liberarlas. |
| **A Theory of the Effect of Overparameterization on the Loss of Plasticity in Continual Learning** | Hyeong Tae Kim, Mahsa Ghasemi (dic 2026) | [arXiv:2612.25645v1](https://arxiv.org/abs/2612.25645v1) | Marco teórico reciente sobre cómo la sobreparametrización efectiva gobierna la pérdida de plasticidad (útil para `INV-01.03` e `INV-12`). | Analiza dinámicas puramente neuronales sin consolidación simbólica. |
| **Local Redundancy: An Information-Theoretic Measure of Plasticity** | Jiaxuan Cheng (jul 2026) | [arXiv:2607.13432v1](https://arxiv.org/abs/2607.13432v1) | Métrica teórico-informacional de plasticidad y redundancia local potencialmente útil para medir la plasticidad recuperada en `INV-05`/`INV-06`. | No estudia consolidación certificada ni reciclaje tras extracción simbólica. |
| **Formalizing the Generalization-Forgetting Trade-off in Continual Learning** | Krishnan Raghavan, Prasanna Balaprakash (2021) | [arXiv:2109.14035v3](https://arxiv.org/abs/2109.14035v3) | Formalización matemática del compromiso generalización–olvido en aprendizaje continuo. | Limitada a arquitecturas neuronales puras. |

---

## Pilar 3 — Interpretabilidad mecanicista formal y verificación de equivalencia (avances clave 2024–2026)

| Paper | Autores y Fecha | Fuente verificada | Qué podemos aprovechar | Qué NO resuelve (brecha respecto a CPRN) |
|---|---|---|---|---|
| **Formal Mechanistic Interpretability: Automated Circuit Discovery with Provable Guarantees** | Itamar Hadad, Guy Katz, Shahaf Bassan (feb 2026) | [arXiv:2602.16823v1](https://arxiv.org/abs/2602.16823v1) | **Prueba de viabilidad directa para `INV-02` e `INV-04`:** descubrimiento automático de circuitos con garantías formales continuas: (1) robustez en dominio continuo, (2) *robust patching* continuo, (3) minimalidad. | Certifica subcircuitos *dentro* de la red estática sin compilarlos a código independiente, sin aprendizaje continuo y sin retirar ni reciclar pesos. |
| **The Misery of Mechanistic Interpretability: A Formal Perspective** | Tobias Ladner, Matthias Althoff (sep 2026) | [arXiv:2609.15533v1](https://arxiv.org/abs/2609.15533v1) | **Hallazgo doble crucial:** (1) prueba que la fidelidad empírica de redes de reemplazo (IRNs) se rompe con perturbaciones menores en 5 familias de LLMs abiertos (justifica el verificador formal de CPRN); (2) demuestra que el **entrenamiento consciente de verificación** estrecha enormemente la cota formal (valida la viabilidad de `INV-10`). | Certifica IRNs neuronales dispersas para auditoría estática post-hoc; no produce programas simbólicos independientes ni recicla capacidad en aprendizaje continuo. |
| **Vehicle: Bridging the Embedding Gap in the Verification of Neuro-Symbolic Programs** | Matthew L. Daggitt, Wen Kokke et al. (2024) | [arXiv:2401.06379v2](https://arxiv.org/abs/2401.06379v2) | Lenguaje de especificación y compilación que conecta frameworks ML, verificadores neuronales y asistentes de prueba (útil para diseñar los contratos de `Knowledge Registry` y `Formal Verifier`). | Herramienta de verificación estática de especificaciones escritas por humanos; no descubre mecanismos ni recicla plasticidad. |
| **Geometric Path Enumeration for Equivalence Verification of Neural Networks** | Samuel Teuber, Marko Kleine Büning (2021) | [arXiv:2112.06582v1](https://arxiv.org/abs/2112.06582v1) | Técnicas exactas de verificación de equivalencia entre redes/funciones lineales por tramos (útil para `INV-04`). | Enfocado en equivalencia red-a-red estática, no en sustitución red-a-programa ni reciclaje continuo. |

---

## Pilar 4 — Entrenamiento modular y favorable a la consolidación

| Paper | Autores y Fecha | Fuente verificada | Qué podemos aprovechar | Qué NO resuelve (brecha respecto a CPRN) |
|---|---|---|---|---|
| **Seeing is Believing: Brain-Inspired Modular Training for Mechanistic Interpretability (BIMT)** | Ziming Liu, Eric Gan, Max Tegmark (2023) | [arXiv:2305.08746v3](https://arxiv.org/abs/2305.08746v3) | Penalización por localidad geométrica que induce módulos limpios y separables durante el entrenamiento (base directa para `INV-09`/`INV-10`). | Optimiza modularidad visual/interpretabilidad estática, no compilabilidad certificada ni retiro/reciclaje continuo de módulos. |
| **Evaluating Brain-Inspired Modular Training in Automated Circuit Discovery** | Jatin Nainani (ene 2024) | [arXiv:2401.03646v1](https://arxiv.org/abs/2401.03646v1) | Evidencia empírica de que BIMT acelera y mejora drásticamente el descubrimiento automático de circuitos y la escasez frente a redes estándar. | Solo evalúa interpretabilidad post-hoc en estático; no extrae programas certificados ni recicla capacidad. |

---

## Pilar 5 — Abstracción causal, interfaces e identificabilidad

| Paper | Autores y Fecha | Fuente verificada | Qué podemos aprovechar | Qué NO resuelve (brecha respecto a CPRN) |
|---|---|---|---|---|
| **Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations (DAS)** | Atticus Geiger, Zhengxuan Wu, Christopher Potts (2023) | [arXiv:2303.02536v4](https://arxiv.org/abs/2303.02536v4) | Alineamiento causal en subespacios distribuidos mediante intervenciones de intercambio (base teórica para `Mechanism Discovery` e `Interface Learner`). | Requiere proponer el modelo causal de alto nivel; no compila automáticamente ni recicla pesos. |
| **On the Identifiability of Causal Abstractions** | Xiusi Li, Sékou-Oumar Kaba et al. (mar 2025) | [arXiv:2503.10834v1](https://arxiv.org/abs/2503.10834v1) | Condiciones teóricas de identificabilidad de abstracciones causales bajo intervenciones sobre subconjuntos de variables (directo para `INV-01.02`). | Marco teórico de aprendizaje causal; no conectado a compilación ni reciclaje de plasticidad. |
| **Causal and Compositional Abstraction** | Robin Lorenz, Sean Tull (feb 2026) | [arXiv:2602.16612v1](https://arxiv.org/abs/2602.16612v1) | Formalismo matemático que unifica abstracción causal y composicionalidad (directo para `INV-01.02` e `INV-08`). | Teoría estructural sin implementación de reciclaje neuronal. |
| **Unsupervised Causal Abstractions Discovery** | Théo Saulus, Simon Lacoste-Julien (jun 2026) | [arXiv:2606.19594v1](https://arxiv.org/abs/2606.19594v1) | Descubrimiento no supervisado de modelos causales de alto nivel sin que un humano proponga la hipótesis previa (crucial para automatizar `INV-02`). | Enfocado en descubrimiento de SCMs de bajo rango; no realiza compilación certificada de circuitos neuronales ni reciclaje de pesos. |
| **Neural Causal Abstractions** | Kevin Xia, Elias Bareinboim (ene 2024) | [arXiv:2401.02602v2](https://arxiv.org/abs/2401.02602v2) | Teoría de consistencia intervencional para abstracciones causales implementadas en redes neuronales. | No aborda compilación a programas independientes ni recuperación de capacidad. |
| **Continual Causal Abstractions** | Matej Zečević, Moritz Willig et al. (2022) | [arXiv:2212.12575v2](https://arxiv.org/abs/2212.12575v2) | Primer cruce conceptual entre abstracción causal y aprendizaje continuo. | No plantea extracción certificada de código ni liberación/reutilización de parámetros neuronales. |

---

## Pilar 6 — Evidencia interna reutilizable de `neural-decompilation-lab`

- **`Counting.lean` (2026-12-28):** teorema formal en Lean que establece que no toda red admite un programa corto en ningún lenguaje → fija el límite fundamental de CPRN (`theory/LIMITS.md`).
- **`INV-04` y `Cascade.lean` (2026-12-28):** demostración formal y experimental de que arquitecturas diseñadas para verificación local (*glass networks* / cascadas) permiten certificar programas unidad por unidad con 0 aceptaciones falsas (41/54 aceptados en Lean) → prueba de concepto directa para `INV-09`.
- **`INV-06` y `MOVED.md` (2026-12-27–28):** evidencia negativa crítica de que modificar redes estándar post-hoc o imponer penalizaciones ingenuas en la pérdida degrada la precisión más rápido de lo que facilita la prueba → guía el diseño cuidadoso de `INV-10`.

---

## Auditoría en texto completo de los 4 artículos más cercanos (`INV-00.01`, 2026-12-29)

Los 4 PDFs completos han sido descargados en `data/downloads/papers/` y descompuestos con `paper-processing` en `data/downloads/papers/processed/` (junto con otros 5 artículos base: PackNet, HOUDINI, Neurocoder, ReDo y BIMT). Hallazgos clave verificados en texto completo:

1. **Hadad, Katz & Bassan — *Formal Mechanistic Interpretability* (ICLR 2026, `arXiv:2602.16823v1`, 42 págs.):**
   - **Técnica clave aprovechable:** codificación siamesa $G \sqcup C'$ verificada con $\alpha,\beta$-CROWN para certificar simultáneamente robustez en dominio continuo de entrada (Def. 1, p. 3), *patching-robustness* sobre el conjunto alcanzable de activaciones complementarias $H_{\bar{C}}(Z)$ (Def. 2, p. 4) y minimalidad mediante dualidad de conjuntos bloqueantes (MHS, sec. 4 y 5.3, p. 9–10).
   - **Límite verificado:** evalúa exclusivamente subgrafos neuronales *dentro* de redes de visión estáticas (CIFAR-10/ResNet); no compila a código simbólico independiente, no libera pesos y no realiza aprendizaje continuo.
2. **Ladner & Althoff — *The Misery of Mechanistic Interpretability* (sep 2026, `arXiv:2609.15533v1`, 26 págs.):**
   - **Hallazgo empírico clave (Tabla 1, p. 4):** bajo paráfrasis menores (sustitución de un solo sinónimo), el solapamiento top-20 de características (Jaccard $J_{\min}$) cae hasta **$-73\%$** (`0.27` en GPT-2 SAE, `0.37` en Qwen 1.5B SAE), y hasta **$-95\%$** (`0.05` / `0.12`) bajo paráfrasis mayores.
   - **Técnica clave aprovechable (sec. 5, p. 6):** entrenar el reemplazo con **entrenamiento consciente de verificación (`SET`, pérdida de conjunto alcanzable)** reduce la cota formal superior $\bar{\delta}$ en **$\approx -90\%$** y las características activas en **$-81\%$** (13.9 activas en media).
   - **Límite verificado (sec. 8, p. 9):** deja explícitamente abierto diseñar el propio modelo para verificabilidad; solo certifica IRNs neuronales estáticas sin compilación simbólica, aprendizaje continuo ni reciclaje de plasticidad.
3. **Banayeeanzade & Rostami — *NeSyBiCL* (mar 2025, `arXiv:2503.12635v1`, 18 págs.):**
   - **Hallazgo crítico en texto completo (sec. 4.3, p. 6, Algoritmo 1 línea 8):** NeSyBiCL **sí reinicializa** las capas MLP del razonador neuronal ($\theta_n, W, b$) al comenzar cada nueva tarea.
   - **Diferencia fundamental verificada (sec. 4.1–4.4 y Tabla 1, p. 5–8):** la memoria simbólica `KB^(t)` **no** se extrae de la red neuronal $\theta_n$, sino que se construye en paralelo mediante un detector de objetos congelado (Faster R-CNN) y una ontología de grafos dada *a priori*. Al pasar una tarea a antigua, **tira a la basura** el mecanismo neuronal (`90.8%` en CLEVR) y cae a la precisión del grafo simbólico (`68.4%`), sin certificación de equivalencia, sin no-interferencia causal y con `KB^(t)` creciendo sin presupuesto acotado.
4. **Palmarini, Lucas & Siddharth — *Bayesian Program Learning by Decompiling Amortized Knowledge* (ICML 2024, `arXiv:2306.07856v3`, 14 págs. + código `dreamdecompiler.py`):**
   - **Hallazgo crítico verificado (sec. 4–7, p. 4–8):** `DDC-PC` usa la razón de auto-información $C(q, \rho, f) = n^f_\rho \log q(f) / \log q(\rho)$ para seleccionar qué fragmentos de un **DSL tipado preexistente** (Listas, Texto, Torres, Regresión Simbólica, LOGO, Regex) conviene añadir a la biblioteca de DreamCoder.
   - **Límite reconocido explícitamente (sec. 9, p. 9):** no existe aprendizaje continuo del modelo neuronal (*"a new model is trained from scratch—with nothing learnt by the previous model passed on to the next"*), ni descompilación de pesos continuos, ni verificación formal en dominios continuos.

---

## Pilar 7 — Referencias verificadas para CPRN-X (`INV-31`: Reorganización Retrospectiva Certificada, 2026-12-30)

Verificadas vía API oficial de arXiv (`literature-search-arxiv/scripts/search_arxiv.py`):

| Paper | Autores y Fecha | Fuente verificada | Qué aporta | Qué NO resuelve (brecha respecto a CPRN-X) |
|---|---|---|---|---|
| **Progress & Compress: A scalable framework for continual learning** | Jonathan Schwarz, Jelena Luketina, Wojciech M. Czarnecki, Agnieszka Grabska-Barwinska, Yee Whye Teh, Razvan Pascanu, Raia Hadsell (ICML 2018) | [arXiv:1805.06370v2](https://arxiv.org/abs/1805.06370v2) | Ciclo en dos fases (*progress* en columna activa + *compress* por destilación con EWC a una base de conocimiento de tamaño fijo) sin almacenar datos previos. | La base de conocimiento es una red neuronal opaca consolidada por destilación empírica; no extrae programas ni abstracciones explícitas, no certifica conservación $\sup_{x \in D}|f_i(x)-P_i(x)|\le\varepsilon_i$ y no libera memoria mediante refactorización simbólica ($\Delta B_t < 0$). |
| **Top-Down Synthesis for Library Learning (Stitch)** | Matthew Bowers, Theo X. Olausson, Lionel Wong, Gabriel Grand, Joshua B. Tenenbaum, Kevin Ellis, Armando Solar-Lezama (POPL 2023) | [arXiv:2211.16605v2](https://arxiv.org/abs/2211.16605v2) | Algoritmo *top-down* de descubrimiento de abstracciones reutilizables y refactorización de un corpus de programas ($10^3$–$10^4\times$ más rápido que DreamCoder). | Opera exclusivamente sobre ASTs discretos de un DSL simbólico dado *a priori*; no aprende funciones continuas desde datos con gradiente, no maneja pesos neuronales ni certifica equivalencia aproximada en dominios continuos $\mathbb{R}^d$. |
| **ReluDiff: Differential Verification of Deep Neural Networks** | Brandon Paulsen, Jingbo Wang, Chao Wang (ICSE 2020) | [arXiv:2001.03662v2](https://arxiv.org/abs/2001.03662v2) | Verificación diferencial formal entre dos redes neuronales estrechamente relacionadas combinando propagación de intervalos acoplada hacia adelante y refinamiento hacia atrás. | Verifica equivalencia estática entre dos redes dadas (p. ej., red original vs. comprimida); no descubre abstracciones, no realiza aprendizaje continuo ni reorganiza bibliotecas de programas retrospectivamente. |
| **Certified Continual Learning for Neural Network Regression** | Long H. Pham, Jun Sun (jul 2024) | [arXiv:2407.06697v1](https://arxiv.org/abs/2407.06697v1) | Conservación de propiedades formales verificadas de redes de regresión durante el reentrenamiento en aprendizaje continuo. | Protege propiedades en redes neuronales monolíticas durante reentrenamiento; no realiza descubrimiento autónomo de abstracciones, ni refactorización retrospectiva con recuperación de memoria ($\Delta B_t < 0$), ni compilación/reciclaje de plasticidad. |

### Auditoría de Originalidad en 3 Niveles para CPRN-X (`AGENTS.md` Regla 2.5)

- **Conocido:** (1) Aprendizaje continuo en dos fases progreso+compresión (`Progress & Compress`, 2018); (2) descubrimiento de abstracciones y refactorización de corpus en DSLs discretos (`DreamCoder`, 2020; `Stitch`, 2023; `LILO`, 2023); (3) verificación diferencial formal entre dos modelos ReLU (`ReluDiff`, 2020); (4) preservación de propiedades certificadas en aprendizaje continuo de regresión (`Certified Continual Learning`, 2024).
- **Adaptado:** Unificación de `Stitch` continuo (descubrimiento de subespacios afines, hiperplanos ReLU compartidos y subprogramas DAG sobre funciones reales compiladas sin acceso a datos previos ni oráculos) con verificación diferencial DeepPoly/CROWN + Branch-and-Bound sobre artefactos binarios autocontenidos.
- **No encontrado en la literatura revisada (aportación diferencial de CPRN-X):** Una arquitectura de aprendizaje continuo neuronal-compilado capaz de ejecutar un **segundo ciclo de reorganización retrospectiva certificada** sobre habilidades ya almacenadas — descubriendo autónomamente principios compartidos cuando las habilidades llegan en orden inverso, reescribiendo programas antiguos sobre esas abstracciones, demostrando en dominio continuo que la deriva acumulada respeta $\forall i \le t,\ \sup_{x \in D_i}|f_i(x) - P_i(x)| \le \varepsilon_i$, y logrando **coste marginal negativo de memoria ($\Delta B_t = B(K_t) - B(K_{t-1}) < 0$)** junto con transferencia neuronal acelerada hacia tareas inéditas.

## Pilar 8 — Fusión de bibliotecas y bases compartidas (`INV-46b`, verificado 2026-12-31)

Verificadas en la API de arXiv, OpenAlex o PMLR. **Solo se han leído los resúmenes.**

| Paper | Autores y fecha | Fuente | Qué aporta | Diferencia con `INV-46b` |
|---|---|---|---|---|
| **ELLA: An Efficient Lifelong Learning Algorithm** | Paul Ruvolo, Eric Eaton (ICML 2013) | [PMLR v28](https://proceedings.mlr.press/v28/ruvolo13.html) | Base compartida de forma dispersa por todas las tareas, refinada con el tiempo. | El resumen no menciona certificación de equivalencia ni contabilidad de bytes. |
| **Multi-Agent Distributed Lifelong Learning for Collective Knowledge Acquisition (CoLLA)** | Mohammad Rostami, Soheil Kolouri, Kyungnam Kim, Eric Eaton (2017) | [arXiv:1709.05412v2](https://arxiv.org/abs/1709.05412v2) | **El más cercano:** varios agentes comparten conocimiento aprendido sin compartir datos. | Garantías sobre el algoritmo, no equivalencia certificada de cada habilidad fusionada. |
| **babble: Learning Better Abstractions with E-Graphs and Anti-Unification** | David Cao, Rose Kunkel, Chandrakana Nandi, Max Willsey, Zachary Tatlock, Nadia Polikarpova (POPL 2023) | [arXiv:2212.04596v1](https://arxiv.org/abs/2212.04596v1) | Aprendizaje de bibliotecas módulo una teoría ecuacional. | Programas simbólicos, no funciones aprendidas con error acotado. |
| **Task Singular Vectors: Reducing Task Interference in Model Merging** | Antonio Andrea Gargiulo, Donato Crisostomi, Maria Sofia Bucarelli, Simone Scardapane, Fabrizio Silvestri, Emanuele Rodolà (2024) | [arXiv:2412.00081v3](https://arxiv.org/abs/2412.00081v3) | Comprime vectores de tarea al 10 % conservando el 99 % de precisión, y los fusiona. | Validación empírica en espacio de pesos, sin cotas en dominio continuo. |

## Pilar 9 — Cuándo aporta una red frente a métodos directos (`INV-60`, verificado 2026-12-31)

Verificadas en la API de arXiv. **Solo se han leído los resúmenes.**

| Paper | Autores y fecha | Fuente | Qué aporta | Relación con `INV-60` |
|---|---|---|---|---|
| **Breaking the Curse of Dimensionality with Convex Neural Networks** | Francis Bach (2014) | [arXiv:1412.8690v2](https://arxiv.org/abs/1412.8690v2) | Las redes de una capa se adaptan a estructuras lineales ocultas, como una proyección a pocas dimensiones. | Teoría del régimen de direcciones. |
| **Neural Networks can Learn Representations with Gradient Descent** | Alex Damian, Jason D. Lee, Mahdi Soltanolkotabi (2022) | [arXiv:2206.15144v1](https://arxiv.org/abs/2206.15144v1) | Funciones de pocas direcciones que los núcleos no aprenden con eficiencia y una red de dos capas sí; permite transferir. | Explica la ventaja medida; no certifica. |
| **Few-Shot Learning via Learning the Representation, Provably** | Simon S. Du, Wei Hu, Sham M. Kakade, Jason D. Lee, Qi Lei (2020) | [arXiv:2002.09434v2](https://arxiv.org/abs/2002.09434v2) | Una representación común entre tareas reduce las muestras necesarias. | Base teórica de compartir direcciones. |
| **Benefits of depth in neural networks** | Matus Telgarsky (2016) | [arXiv:1602.04485v2](https://arxiv.org/abs/1602.04485v2) | Funciones de redes profundas que las poco profundas no aproximan sin tamaño exponencial. | El motor actual solo entrena una capa oculta. |
| **Why do tree-based models still outperform deep learning on tabular data?** | Léo Grinsztajn, Edouard Oyallon, Gaël Varoquaux (2022) | [arXiv:2207.08815v1](https://arxiv.org/abs/2207.08815v1) | Los árboles siguen por delante en tablas medianas (45 conjuntos). | Rival obligatorio con datos reales. |
| **Neural Certificate Distillation** | William Bailkoski, Filip Cano, Mirco Giacobbe, Thomas Henzinger, Konstantin Kueffner (2026) | [arXiv:2612.21096v1](https://arxiv.org/abs/2612.21096v1) | Aprende un certificado con una red y lo destila a una forma más fácil de verificar. | **El más cercano** al híbrido; se aplica a sistemas dinámicos. |

### INV-60 · Confirmación, fuentes verificadas el 2027-01-01

- **Conocido** · Tianqi Chen y Carlos Guestrin, [XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754v3) (2016). Resumen verificado. Aprendizaje por árboles potenciados, sin garantía de superioridad en estas tablas ni de equivalencia certificada.
- **Adaptado** · De la comparación tabular de Grinsztajn et al. (arriba) se toma el contraste con árboles. Aquí se fija PlasticCore, una rejilla por familia y particiones agrupadas por entradas idénticas. No se reivindica originalidad.
- Fuentes UCI, regresión supervisada de un objetivo por ajuste. Panel nuevo [Concrete](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength), [Airfoil](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) y [Yacht](https://archive.ics.uci.edu/dataset/243/yacht+hydrodynamics). Réplicas [Energy](https://archive.ics.uci.edu/dataset/242/energy+efficiency) y [Wine](https://archive.ics.uci.edu/dataset/186/wine+quality). No ofrecen etiquetas de estructura composicional ni una muestra representativa de todos los problemas físicos. Las dos salidas de Energy comparten entradas.

### INV-61 · Fuentes verificadas el 2027-01-01

- **Adaptado** · [ForestPrune](https://arxiv.org/abs/2206.00128), resumen consultado. Reduce conjuntos de árboles mediante poda de niveles. Aquí se elige entre modelos completos de profundidad y longitud variables, incluida regresión y red, dentro de un único archivo. No se implementó ForestPrune ni se reclama originalidad.
- Fuentes UCI [Auto MPG](https://archive.ics.uci.edu/dataset/9/auto+mpg), [Computer Hardware](https://archive.ics.uci.edu/dataset/29/computer+hardware) y [Real Estate Valuation](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set). Panel pequeño e histórico. Se omiten filas incompletas de MPG. PRP se toma como respuesta de Hardware y se excluye ERP por ser una estimación de rendimiento. Las particiones aleatorias de inmuebles no evalúan extrapolación temporal.

### INV-62 · Fuentes verificadas el 2027-01-01

- **Adaptado** · [PackNet](https://arxiv.org/abs/1711.05769), resumen revisado. Comparte la preocupación por liberar parámetros preservando tareas. INV-62 compara bloques independientes completos frente a exportación cuantizada. No ejecuta la poda iterativa de PackNet ni afirma superarla.
- [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail). Se reutiliza el procesamiento y la selección por variación del precio de INV-59. La selección usa variación en el tramo futuro y excluye productos de precio constante. No generalizar a productos nuevos, a todo el catálogo ni a otros comercios.

### INV-63 · Verificación 2027-01-01

- **Adaptado** · [Few-Shot Learning via Learning the Representation, Provably](https://arxiv.org/abs/2002.09434), resumen revisado. Presupone una representación común útil. Aquí se fija la media de salidas de 15 programas verificados sin demostrar que sea suficiente. No se trasladan sus garantías de complejidad muestral.
- **Conocido** · [Progressive Neural Networks](https://arxiv.org/abs/1606.04671), resumen revisado. Reutiliza conocimiento por conexiones laterales en tareas sucesivas. INV-63 limita el acceso a salidas escalares congeladas y cobra el archivo completo. El antecedente no establece una ventaja con estos topes ni en este panel.


### INV-64L · Verificación 2027-01-01 (diseño, no resultado)

- **Conocido** · [ELLA](https://www.seas.upenn.edu/~eeaton/papers/Ruvolo2013ELLA.pdf), artículo: base latente compartida y transferencia en aprendizaje continuo. No establece aquí equivalencia certificada con la red sustituida.
- **Conocido** · [Provable Meta-Learning of Linear Representations](https://proceedings.mlr.press/v139/tripuraneni21a.html), ICML 2021: garantías de aprendizaje y transferencia bajo modelo lineal de representación compartida y diversidad de tareas. No trasladar sin demostrar supuestos a redes profundas.
- **Conocido** · [DreamCoder](https://arxiv.org/abs/2006.08381), síntesis por programas, aprendizaje de biblioteca y política neural de búsqueda; el ciclo de realimentación no es nuevo por sí mismo. Depende de tareas de síntesis y lenguaje de programas.
- **Conocido** · [Loss of plasticity in deep continual learning](https://www.nature.com/articles/s41586-024-07711-7), 2024: continual backprop con reinicialización de unidades mantiene plasticidad en los escenarios estudiados. No confundir con recuperación de memoria ni extrapolar a todos los flujos.
- **Adaptado** · INV-64L: residual sobre funciones extraídas, transacciones certificadas y contabilidad total; falta demostrar una ventaja conjunta no trivial y ampliar revisión de originalidad.

### INV-64L · Extensión formal comprobada el 2027-01-01

- **Adaptado.** [Zinkevich, Online Convex Programming and Generalized Infinitesimal Gradient Ascent](https://www.martin.zinkevich.org/publications/ICML03.pdf). Se especializa el descenso proyectado online a una mezcla escalar entera con pérdida absoluta, incorporando el archivo verificado. El comparador es una mezcla fija. No se garantiza ganancia estricta.
- **Adaptado.** [Dasgupta, Analysis of a greedy active learning strategy](https://cseweb.ucsd.edu/~dasgupta/papers/greedy.pdf). La búsqueda binaria de un umbral con consultas es conocida. Aquí se incorpora el error de una función previa y el ruido acotado y se demuestra una ambigüedad en la frontera.
- **Conocido.** [Hyafil y Rivest, Constructing optimal binary decision trees is NP-complete](https://people.csail.mit.edu/rivest/pubs/HR76.pdf). Su objetivo es coste esperado. El planificador de esta rama busca factibilidad por hipótesis con profundidad limitada. La completitud no da eficiencia ni traslada automáticamente su resultado de complejidad.

### INV-64L · Validación de la selección (2027-01-01)

- **Conocido.** [Princeton COS 511, Rob Schapire, Lecture 4, notas de Akshay Mittal](https://www.cs.princeton.edu/courses/archive/spring14/cos511/scribe_notes/0213.pdf). En una clase finita, la consistencia con ejemplos independientes permite acotar por unión la selección de una hipótesis de alto error. No cubre reutilizar el lote para generar nuevas candidatas.
- **Adaptado.** [Dasgupta, búsqueda activa](https://cseweb.ucsd.edu/~dasgupta/papers/greedy.pdf) y la cota finita anterior. Antes de buscar el umbral se elimina la incógnita del salto en el extremo derecho y se compara con el archivo. El mecanismo requiere conocer amplitud y familia, y puede abstenerse si las predicciones son próximas. La validación posterior permite rechazo y se formaliza por recuento finito. No se reivindica novedad.

### INV-70 · Verificación 2027-01-01

- **Adaptado.** [Balcan, Blum y Vempala, Efficient Representations for Life-Long Learning and Autoencoding](https://arxiv.org/abs/1411.1490), texto abierto, teorema 1 y corolario 1. Aprende en secuencia una representación común desconocida con menos etiquetas que por separado. Supone marginales log-cóncavas o variables ancla. INV-70 usa un modelo finito sin ruido más simple y añade cota inferior coincidente y prueba mecánica.
- **Conocido.** [Buhrman y de Wolf, Complexity measures and decision tree complexity: a survey](https://homepages.cwi.nl/~rdewolf/publ/qc/dectree.pdf), sección 4.2 consultada. Define la sensibilidad, base del argumento de la cota inferior de INV-70. Trata funciones booleanas.
- **Conocido.** [Obozinski, Wainwright y Jordan, Support union recovery in high-dimensional multivariate regression](https://arxiv.org/abs/0808.0711), resumen revisado. Recupera un soporte común a varias regresiones con ruido y diseño aleatorio. INV-70 no cubre ese caso.
- **Conocido.** [Littlestone, Learning Quickly When Irrelevant Attributes Abound](https://doi.org/10.1007/BF00116827), 1988, metadatos verificados en Crossref, texto completo no abierto. Modelo de aprendizaje con cota de errores. INV-70 lo aplica a un soporte residual compartido entre tareas.
### INV-64 · Resúmenes verificados el 2027-01-01

- **Adaptado** · [Taskonomy: Disentangling Task Transfer Learning](https://arxiv.org/abs/1804.08328) estudia relaciones de transferencia entre tareas visuales. Aquí se ordenan donantes tabulares por error de validación cruzada de un adaptador escalar. El antecedente no prueba esa métrica en precios ni bajo un presupuesto de bytes.
- **Adaptado** · [Few-Shot Learning via Learning the Representation, Provably](https://arxiv.org/abs/2002.09434) supone una representación común útil. Se compara seleccionar tres donantes con una media fija sin asumir identificabilidad de la representación. No se reclaman sus garantías teóricas ni originalidad.

### INV-65 · Verificado el 2027-01-01

- **Adaptado** · [Multi-Target Regression via Input Space Expansion: Treating Targets as Inputs](https://arxiv.org/abs/1211.6581), resumen consultado. Usa predicciones de otras salidas como entradas. INV-65 separa cronológicamente las dos etapas y acota la sustitución en un adaptador cuadrático fijo. No se reclama novedad ni se deducen garantías temporales del antecedente.
- [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). Los recuentos casual y registrado provienen del mismo sistema y calendario, no son muestras independientes. Se excluyen ventanas incompletas.
- [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption). Una vivienda y lecturas por minuto con faltantes. Se promedia solo en horas completas, sin inferir representatividad residencial.
- [UCI Beijing Multi-Site Air Quality](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data). Se usa PM2.5 horario en 12 estaciones de la misma región. Comparten condiciones ambientales y calendario. No es una muestra de 12 ciudades.

### INV-66 · Resúmenes verificados el 2027-01-01

- **Conocido** · [A covariance regression model](https://arxiv.org/abs/1102.5721) modela una matriz de covarianza multivariante mediante una parametrización cuadrática parsimoniosa. Su estructura de factores no se implementa en INV-66. Ajustar productos independientemente no hereda sus propiedades.
- **Adaptado** · [Multivariate Probabilistic Time Series Forecasting with Correlated Errors](https://arxiv.org/abs/2402.01000) estudia errores correlacionados con estructura contemporánea y temporal. INV-66 estima los momentos de cuatro horizontes de una sola serie mediante predictores separados y comprueba la sustitución, sin reproducir el modelo probabilístico del artículo ni reclamar originalidad.
- Se reutilizan las tres fuentes UCI y límites documentados para INV-65. Compartir panel no constituye una réplica independiente.

### INV-67 · Verificado el 2027-01-01

- **Adaptado** · [Probabilistic Forecasting with Generative Networks via Scoring Rule Minimization](https://jmlr.org/papers/v25/23-0038.html). Entrenamiento de generadores con reglas de puntuación. INV-67 usa 16 átomos equiprobables generados de una vez y una cota racional por acoplamiento en la exportación. No se atribuye al antecedente una garantía de transferencia o de calibración en este panel.
- **Conocido** · [Weighted Verification Tools to Evaluate Univariate and Multivariate Probabilistic Forecasts for High-Impact Weather Events](https://journals.ametsoc.org/view/journals/wefo/38/3/WAF-D-22-0161.1.xml) discute las puntuaciones de energía y variograma en evaluación multivariante. Aquí se usan sin pesos de eventos extremos, con seis pares de horas y potencia uno. Un buen promedio no implica que un adaptador fijo pueda resolver más tareas.
- Datos y limitaciones de las tres fuentes UCI documentados en INV-65. La nueva evaluación reutiliza sus fechas de test.

### INV-68 · Resúmenes verificados el 2027-01-01

- **Adaptado** · [Deep Sets](https://arxiv.org/abs/1703.06114). Se toma el principio de transformar elementos con parámetros compartidos y agregar de forma invariante ante permutaciones. Aquí se centran los escenarios, se añade una vía afín de la media y se acota la sustitución. No se asume que doce unidades sean universales.
- **Conocido** · [Learning Theory for Distribution Regression](https://arxiv.org/abs/1411.2066). Regresión sobre medidas mediante representaciones en espacios de núcleos. El problema general tiene antecedentes. Las garantías del análisis de muestreo no se trasladan automáticamente a las dieciséis trayectorias deterministas de este generador.
- Se reutilizan las fuentes UCI y el panel observado de INV-65, con dependencia temporal y geográfica.
## INV-69 · Fuentes primarias verificadas el 2027-01-01

- **Conocido.** [Multi-Target Regression via Input Space Expansion: Treating Targets as Inputs](https://arxiv.org/abs/1211.6581) estudia apilamiento y cadenas de regresión con predicciones auxiliares y la discrepancia entre entrenamiento e inferencia. Aquí cada fase recibe filas nuevas y solo puede consultar predicciones archivadas.
- **Adaptado.** [Progressive Neural Networks](https://arxiv.org/abs/1606.04671) preserva columnas anteriores y conecta representaciones laterales en aprendizaje secuencial. Aquí se reutilizan salidas acotadas con adaptadores ridge, sin replicar esa arquitectura ni inferir de ella ventajas a memoria fija.
- **Adaptado.** [UCI 447](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) aporta ciclos del mismo banco hidráulico. Se construyen dos fases de resúmenes y una de regresión de condiciones ordinales con combinaciones retenidas. Las magnitudes son contemporáneas y no validan diagnóstico operativo.
- **Adaptado.** [UCI 374](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction) mide una vivienda. Se usan sensores interiores y exteriores locales (incluido T6), consumo y luces como objetivos a partir de meteorología. No mide extrapolación a otros edificios.
- **Adaptado.** Respecto a las cadenas de regresión citadas, combinar productos pareados y propagación de cotas de INV-62 es una variante de diseño. Se retuvo el control plano para aislar el aporte de la segunda fase. Sin reivindicación de originalidad.

## Síntesis INV-59 a INV-72 · Resúmenes verificados el 2027-01-02

Comprobados título, autoría y resumen en arXiv, o título y DOI en Crossref. No se ha leído el texto completo.

- **Conocido.** Equivalencia entre una red y su versión comprimida: [ReluDiff](https://arxiv.org/abs/2001.03662), [NeuroDiff](https://arxiv.org/abs/2009.09943) y [Teuber et al.](https://arxiv.org/abs/2410.20207). Parten de una red de referencia ya validada, que es justo la condición que CPRN no cumplía.
- **Conocido.** [VIPER](https://arxiv.org/abs/1805.08328) extrae árboles verificables de una política neuronal.
- **Conocido.** [Rudin](https://arxiv.org/abs/1811.10154) defiende usar modelos interpretables en lugar de explicar cajas negras en decisiones importantes.
- **Conocido.** [McElfresh et al.](https://arxiv.org/abs/2305.02997) estudian cuándo las redes superan a los árboles en tablas. Complementa a [Grinsztajn et al.](https://arxiv.org/abs/2207.08815).
- **Conocido.** [Zeng et al.](https://arxiv.org/abs/2205.13504) cuestionan Transformers de predicción temporal frente a modelos lineales. [GDumb](https://doi.org/10.1007/978-3-030-58536-5_31) hace lo propio en aprendizaje continuo.
- **Conocido.** [Dohare et al.](https://arxiv.org/abs/2306.13812) documentan la pérdida de plasticidad en redes profundas entrenadas de forma continua. INV-62 usa bloques aislados y no la contradice.
- **Conocido.** [Boniol et al.](https://arxiv.org/abs/2604.27008) comprimen de forma exacta las tablas certificadas de ACAS-Xu con diagramas de decisión, sin red.
- **Datos.** [SARCOS](http://www.gaussianprocess.org/gpml/data/): 4.428 de las 4.449 filas de test aparecen en el entrenamiento, comprobado aquí. [OpenML](https://api.openml.org/d/43873) ya advierte de la fuga.
- **Datos.** UCI [471](https://archive.ics.uci.edu/dataset/471), [294](https://archive.ics.uci.edu/dataset/294), [551](https://archive.ics.uci.edu/dataset/551), [464](https://archive.ics.uci.edu/dataset/464) y [265](https://archive.ics.uci.edu/dataset/265).

## INV-75 · Dinámica de aprendizaje, 2027-01-02

- **Adaptado.** [Catapult Dynamics and Phase Transitions in Quadratic Nets](https://arxiv.org/abs/2301.07737) estudia dinámicas cuadráticas de gradiente. Aquí se usa un bloque escalar en enteros con dos modos y adiciones de pares. Se verifica en Lean la equivalencia de trayectorias y la condición de borrado sin alegar novedad del cambio de coordenadas.
- **Conocido.** [Neural Tangent Transfer](https://proceedings.mlr.press/v119/liu20o.html) aproxima dinámicas al podar. Nuestra equivalencia exacta se restringe a una clase mucho más estrecha de actualizaciones.

## INV-76 · Agrupación exacta (2027-01-02)

- **Adaptado.** [Ressi et al., Compressing neural networks via formal methods](https://www.sciencedirect.com/science/article/pii/S0893608024003356). La agrupación para preservar comportamiento tiene antecedentes. Aquí se formalizan dos dinámicas discretas sobre multiplicidades de estados ternarios con una cota fija de anchura. No se reivindica originalidad.

## INV-77 · Representación dispersa (2027-01-02)

- **Adaptado.** [Ressi et al., Compressing neural networks via formal methods](https://www.sciencedirect.com/science/article/pii/S0893608024003356) estudian agrupación formal. Aquí se representan multiplicidades observadas con recarga desde bytes para actualizaciones discretas que no observan identidades. El diccionario directo es un rival equivalente. No se reivindica originalidad.

## INV-78 · Repeticiones en una capa de votos (2027-01-02)

- **Adaptado.** [Ensemble Selection from Libraries of Models](https://www.cs.cornell.edu/~alexn/papers/shotgun.icml04.revised.rev2.pdf). Selección con reemplazo sobre una colección fija. En INV-78 se reemplaza una coordenada de cada vez con votos ternarios y se estudia el coste de sus multiplicidades. No se presupone que una capa de votos supere a una colección directa.
- **Conocido.** [Deep k-Means](https://arxiv.org/abs/1806.09228) explora compartir parámetros durante el entrenamiento. Aquí se penaliza el número de tipos enteros distintos y no se entrena un modelo convolucional.
