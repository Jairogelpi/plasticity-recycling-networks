# INV-01.03 — Límites de Compresión, Memoria y Conservación de Plasticidad

**Estado:** Formalizado y verificado ([theory/proofs/verify_inv01_theorems.py](verify_inv01_theorems.py)).

---

## 1. Conservación de plasticidad efectiva tras $k$ ciclos de reciclaje

Consideremos un núcleo plástico con $K_{\text{slots}}$ ranuras de capacidad efectiva $C_{\text{slot}}$ cada una, inicialmente libres. En una red neuronal con subredes congeladas (PackNet sin reciclaje), tras asignar $t$ tareas sin liberar capacidad, la capacidad plástica libre restante es:
$$C_{\text{libre}}^{\text{PackNet}}(t) = C_0 \cdot (1 - q)^t \xrightarrow[t \to \infty]{} 0$$
donde $q \in (0, 1)$ es la fracción de pesos congelados por tarea (verificado experimentalmente en `INV-00.02`: cayó de `1.000` a `< 0.01` en 20 tareas).

En **CPRN**, cuando una ranura $s$ es certificada, compilada a $K_t$ y reinicializada completamente (pesos entrantes con distribución fresca $\mathcal{D}_{\text{init}}$, sesgos a cero, momentos de Adam reiniciados a cero, siguiendo la higiene de optimizador verificada en `redo/src/redo.py` y `lop/algos/cbp.py`):

**Teorema 6 (Invariancia de la Capacidad Plástica bajo Reciclaje Certificado Completo).**
Sea $M_t = (N_{\theta_t}, K_t, R_t)$ con $K_{\text{slots}}$ ranuras aisladas y codificador compartido $\theta_{\text{enc}}$. Si en cada etapa $t$ una tarea consolidable $T_t$ es aprendida en una ranura libre $s$, certificada ($\pi_t$), migrada a $K_{t+1}$ y reinicializada completamente ($\theta_s \sim \mathcal{D}_{\text{init}}$, estado del optimizador reseteado a $0$):
1. La distribución de estado inicial de la ranura $s$ antes de la tarea $t+1$ es **idéntica** a la distribución de una red fresca en $t = 0$.
2. En consecuencia, para una secuencia arbitrariamente larga de $T$ tareas consolidables, la capacidad plástica disponible permanece acotada inferiormente por una constante estrictamente positiva:
   $$C_{\text{libre}}^{\text{CPRN}}(t) = K_{\text{slots}} \cdot C_{\text{slot}} = \text{const} > 0 \quad \forall\, t \in \{1, \dots, T\}$$
   evitando tanto el agotamiento monótono de PackNet como la acumulación de curvatura patológica o neuronas dormidas descrita por Dohare et al. (*Nature* 2024) y Kim & Ghasemi (`arXiv:2612.25645v1`).

---

## 2. Límite estricto por tareas NO consolidables (cuándo se satura CPRN)

Si una proporción $(1 - \alpha) > 0$ de las tareas **no** supera la verificación formal o **no** cumple la condición económica $b_{\text{eff}} < b_{\text{slot}}$, cada tarea no consolidable ocupa permanentemente una ranura del núcleo plástico. Por tanto, el número máximo de tareas **no consolidables** que el núcleo puede absorber sin olvido es exactamente:
$$T_{\text{no-cons}}^{\max} = K_{\text{slots}}$$
mientras que el número de tareas **consolidables** queda acotado únicamente por el presupuesto total $B_{\text{total}}$:
$$T_{\text{cons}}^{\max}(B_{\text{total}}) = \left\lfloor \frac{B_{\text{total}} - B_{\text{core}} - B_{\text{enc}}}{b_{\text{eff}}} \right\rfloor$$

**Corolario (Techo exacto de capacidad de CPRN vs. PackNet bajo mismo $B_{\text{total}}$):**
Bajo un presupuesto total estrictamente igualado $B_{\text{total}}$:
$$\frac{T_{\text{cons}}^{\max}(\text{CPRN})}{T^{\max}(\text{PackNet})} = \frac{B_{\text{total}} - B_{\text{core}} - B_{\text{enc}}}{B_{\text{total}} - B_{\text{shared}} - B_{\text{mask}}} \cdot \frac{b_{\text{head}}}{b_{\text{eff}}}$$
Para $B_{\text{total}}$ suficientemente grande frente al coste base, la razón de tareas aprendibles bajo igual presupuesto total converge exactamente a la razón de compresión $b_{\text{head}} / b_{\text{eff}}$.

---

## 3. Límite del codificador compartido $\theta_{\text{enc}}$ (riesgo de deriva)

**Advertencia teórica crítica:** el Teorema 6 asume que la interfaz $z = E_{\theta_{\text{enc}}}(x)$ no deriva tras certificar $p_k(z) \in K_t$. Si $\theta_{\text{enc}}$ se modificara libremente en tareas futuras, el dominio certificado $D_k$ sobre $z$ quedaría invalidado (*representational drift*).

**Dos soluciones arquitectónicas formalmente válidas (a evaluar en Fase II y Fase III):**
1. **Codificador congelado o versionado por etapas (*freeze-after-bootstrap*):** una vez descubierta una proyección rica $E_{\theta_{\text{enc}}}(x)$ en una fase inicial (o fijada por bloques), las ranuras plásticas trabajan sobre esa interfaz estable y los certificados en $K_t$ permanecen válidos indefinidamente.
2. **Compilación de extremo a extremo ($x \mapsto p_k(x)$):** el compilador **absorbe** (pliega algebraicamente, *weight folding*) la transformación lineal relevante del codificador dentro de $p_k(x)$ al compilar, haciendo que $p_k$ opere directamente sobre la entrada cruda $x \in [-1, 1]^d$ sin depender en absoluto de $\theta_{\text{enc}}$!
   > **Insight de alto impacto:** en nuestra arquitectura de Fase II implementaremos **compilación con plegado directo sobre $x$** ($x \mapsto p_k(x)$), eliminando por completo el problema de deriva del codificador y logrando **independencia total** de $K_t$ respecto a **todos** los pesos de $N_\theta$!
