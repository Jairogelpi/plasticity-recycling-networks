# INV-00.03 — Formalización Exacta del Problema Científico Abierto

**Fecha:** 2026-12-29  
**Base probatoria:** auditoría en texto completo de los 4 artículos más cercanos (`INV-00.01`), auditoría de 7 repositorios oficiales + benchmark reproducido bajo presupuesto total igualado (`INV-00.02`), y modelado económico Amdahl + costes reales (`INV-00.04`).

---

## 1. Por qué los 4 trabajos más cercanos (2024–2026) dejan el problema abierto

La lectura íntegra de los PDFs descompuestos (`data/downloads/papers/processed/`) y del código clonado confirma con precisión quirúrgica dónde se detiene cada frontera actual:

1. **Palmarini, Lucas & Siddharth (ICML 2024, `arXiv:2306.07856v3`, código `dreamdecompiler.py`):**
   - «Descompila» las probabilidades de una red de reconocimiento dentro de **DreamCoder** para elegir fragmentos candidatos de un **DSL tipado preexistente** (sec. 7, p. 8: *"Our focus here was solely on selection, assuming a readily available set of candidate functions"*).
   - No extrae código de pesos de circuitos continuos, no certifica equivalencia funcional/causal y reconoce explícitamente (sec. 9, p. 9) que reentrena la red desde cero al cambiar la biblioteca sin aprendizaje continuo.
2. **Banayeeanzade & Rostami (mar 2025, `arXiv:2503.12635v1`, NeSyBiCL):**
   - **Hallazgo clave de texto completo (p. 6, Algoritmo 1 línea 8):** NeSyBiCL **sí reinicializa** las capas MLP del razonador neuronal ($\theta_n, W, b$) al inicio de cada nueva tarea.
   - **Por qué NO resuelve CPRN:** no extrae ni compila nada desde los pesos de $\theta_n$. Construye su base simbólica `KB^(t)` en paralelo con un detector de objetos congelado (Faster R-CNN) y una ontología de grafos dada *a priori* (p. 6). Cuando una tarea pasa a ser antigua ($t < T$), **descarta** el mecanismo neuronal (cuya precisión era `90.8%` en CLEVR) y cae al razonador simbólico (`68.4%`, Tabla 1 p. 8), sin equivalencia certificada, sin verificación de no-interferencia causal y sin límite de presupuesto sobre `KB^(t)`.
3. **Hadad, Katz & Bassan (ICLR 2026, `arXiv:2602.16823v1`):**
   - Introduce codificación siamesa + $\alpha,\beta$-CROWN para certificar circuitos con robustez de entrada continua (Def. 1), *robust patching* continuo (Def. 2) y minimalidad (dualidad con conjuntos bloqueantes MHS).
   - **Dónde se detiene:** solo certifica subgrafos *dentro* de una red estática; nunca compila un circuito a código simbólico independiente, nunca retira ni reinicializa pesos, y nunca opera en aprendizaje continuo.
4. **Ladner & Althoff (sep 2026, `arXiv:2609.15533v1`):**
   - Demuestra que las redes de reemplazo empíricas (SAEs/Transcoders) pierden hasta el **73%–95%** de sus características dominantes bajo paráfrasis menores en 5 familias de LLMs abiertos (Tabla 1, p. 4).
   - Demuestra que el **entrenamiento consciente de verificación (`SET`, pérdida de conjunto alcanzable)** reduce la cota formal superior $\bar{\delta}$ en **$\approx -90\%$** y las características activas en **$-81\%$** (sec. 5, p. 6).
   - **Dónde se detiene:** certifica redes neuronales de reemplazo (IRNs) para auditoría estática; deja explícitamente como trabajo futuro (sec. 8, p. 9) diseñar los propios modelos para verificabilidad, y no aborda compilación simbólica, aprendizaje continuo ni reciclaje de plasticidad.

---

## 2. Enunciado formal del problema científico abierto (CPRN)

Dada una secuencia de tareas $T_1, \dots, T_N$ sobre entradas continuas $x \in \mathcal{X} \subseteq \mathbb{R}^d$ que combinan:
1. **Estructura representacional continua desconocida** (donde la síntesis simbólica directa sobre entradas crudas falla, como se midió en `INV-00.02`: $5/20$ tareas), y
2. **Sub-mecanismos algorítmicos compresibles y/o composicionales** (donde existe un programa simbólico corto $p$ con $|p| \ll b_{\text{net}}(S)$),

**Problema abierto:**
> Diseñar una arquitectura acoplada $M_t = (N_{\theta_t}, K_t, R_t)$, una regla de entrenamiento orientada a la consolidación y un ciclo cerrado de **(descubrimiento causal $\to$ compilación simbólica $\to$ certificación formal de equivalencia en $D$ y no-interferencia causal $\to$ reinicialización de pesos activos)** que satisfaga simultáneamente las cuatro propiedades siguientes bajo un **presupuesto total estrictamente contabilizado** $B_{\text{total}} = B(N_{\theta_t}) + B(K_t) + B(R_t)$ y coste acumulado $C_{\text{total}}$:
>
> 1. **Fidelidad certificada (no empírica):** $\sup_{x \in D} d(f_{\theta, S}(x), p(x)) \le \varepsilon$ con $0\%$ de aceptaciones falsas sobre controles negativos reales.
> 2. **No-interferencia causal certificada al reciclar unidades activas:** al sustituir $S$ por $p \in K_t$ y reinicializar $\theta_S \to \theta'_S$, todo mecanismo restante $g \in \mathcal{A}_t \setminus \{f_S\}$ conserva su salida dentro de $\delta_g$ (idealmente $\delta_g = 0$ por modularidad estructural).
> 3. **Dividendo neto de capacidad ($\Delta B > 0$ o amortización composicional):** el reciclaje de pesos activos recupera plasticidad efectiva sin el crecimiento lineal oculto de cabezas/máscaras de PackNet (`14,160 B` en `INV-00.02`) ni el olvido catastrófico de ReDo (`1/20` tareas en `INV-00.02`).
> 4. **Ventaja neta frente a rivales fuertes en el régimen correcto:** superar en capacidades útiles por byte y por FLOP acumulado a PackNet, Soft-WSN, ReDo/CBP, NeSyBiCL y síntesis simbólica directa en secuencias largas ($20, 50, 100$ tareas).

---

## 3. Puente exacto hacia `INV-01` (qué demostrar en teoría antes de programar la arquitectura)

1. **`INV-01.01` (Límites matemáticos de consolidación):** demostrar el **Teorema del Dividendo de Consolidación** (condiciones necesarias y suficientes en términos de razón de compresión $\rho = b_{\text{net}}(S) / (|p| + |\mathcal{I}| + |D| + \Delta B(R))$ y reutilización composicional $r$ para que CPRN domine estrictamente en $B_{\text{total}}$ a PackNet y Soft-WSN).
2. **`INV-01.02` (Condiciones de identificación y no-interferencia causal):** adaptar la codificación siamesa de *patching-robustness* de Hadad et al. (`arXiv:2602.16823v1`, Def. 2) y el aislamiento modular local (`Cascade.lean` + BIMT) para establecer una condición verificable en tiempo polinomial de retiro seguro de pesos activos.
3. **`INV-01.03` (Capacidad y pérdida de plasticidad):** formalizar cuándo reinicializar pesos activos retirados mantiene la capacidad efectiva de aprendizaje acotada inferiormente a lo largo de $N \to \infty$ tareas estructuradas (conectando con Kim & Ghasemi dic 2026 `arXiv:2612.25645v1`).
