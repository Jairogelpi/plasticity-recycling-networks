# INV-01.01 — Teorema del Dividendo de Consolidación y Dominancia en $B_{\text{total}}$

**Estado:** Formalizado y verificado simbólicamente con SymPy + Z3 ([theory/proofs/verify_inv01_theorems.py](verify_inv01_theorems.py)).

---

## 1. Definiciones

Consideremos una secuencia de $T$ tareas en un sistema con presupuesto total estrictamente contabilizado:

- **PackNet / Subredes congeladas con cabeza por tarea** (verificado en `INV-00.02`):
  $$B_{\text{PackNet}}(T) = B_{\text{shared}} + B_{\text{mask}} + T \cdot b_{\text{head}}$$
  donde $B_{\text{shared}}$ son los pesos del backbone compartido, $B_{\text{mask}}$ las máscaras de propiedad y $b_{\text{head}} > 0$ el coste marginal por tarea (cabeza de lectura + sesgos; en `INV-00.02` medimos $b_{\text{head}} = 516\text{ B/tarea}$).

- **CPRN con núcleo plástico fijo de $K_{\text{slots}}$ ranuras y biblioteca certificada $K_T$:**
  Supongamos que una fracción $\alpha \in [0, 1]$ de las $T$ tareas es consolidable mediante programas de tamaño medio $b_{\text{prog}} = |p| + |\mathcal{I}| + |D| + \Delta B(R)$ (compuestos a partir de $m(T) \le \alpha T$ primitivas únicas cuando hay reutilización composicional de factor $r \ge 1$), mientras que las $(1 - \alpha) T$ tareas no consolidables permanecen en el núcleo plástico (limitado por $K_{\text{slots}}$ ranuras de coste $b_{\text{slot}}$). Entonces:
  $$B_{\text{CPRN}}(T) = B_{\text{core}} + B_{\text{enc}} + \frac{\alpha T}{r} \cdot b_{\text{prog}} + \alpha T \cdot b_{\text{call}}$$
  donde $B_{\text{core}} = K_{\text{slots}} \cdot b_{\text{slot}}$ es el núcleo plástico reciclable (constante en $T$), $B_{\text{enc}}$ es la representación compartida (si existe), y $b_{\text{call}}$ es el coste de una referencia/composición en el enrutador (p. ej., $8\text{–}16\text{ B}$).

---

## 2. Teorema 1 (Dividendo Neto de Consolidación y Dominancia Asintótica)

**Enunciado.** Sean $b_{\text{head}} > 0$, $b_{\text{prog}} > 0$, $b_{\text{call}} \ge 0$, $\alpha \in (0, 1]$ y factor de reutilización composicional $r \ge 1$. Definimos el coste marginal amortizado de consolidación por tarea:
$$b_{\text{eff}} := \frac{b_{\text{prog}}}{r} + b_{\text{call}}$$

1. **(Condición necesaria y suficiente de dominancia asintótica en $B_{\text{total}}$ para $\alpha = 1$):**
   $$\exists\, T^* \in \mathbb{N} \text{ tal que } \forall T > T^*,\; B_{\text{CPRN}}(T) < B_{\text{PackNet}}(T) \iff b_{\text{eff}} < b_{\text{head}}$$
   En ese caso, el punto de cruce exacto en número de tareas es:
   $$T^* = \max\!\left(0,\; \frac{(B_{\text{core}} + B_{\text{enc}}) - (B_{\text{shared}} + B_{\text{mask}})}{b_{\text{head}} - b_{\text{eff}}}\right)$$
2. **(Dividendo local por ranura reciclada):** consolidar una sola tarea en una ranura de coste $b_{\text{slot}}$ produce ahorro inmediato de bits ($\Delta B > 0$) si y solo si:
   $$\Delta B = b_{\text{slot}} - b_{\text{eff}} > 0 \iff \rho_{\text{eff}} := \frac{b_{\text{slot}}}{b_{\text{eff}}} > 1$$
3. **(Factor límite de compresión sobre PackNet cuando $T \to \infty$):**
   $$\lim_{T \to \infty} \frac{B_{\text{PackNet}}(T)}{B_{\text{CPRN}}(T)} = \frac{b_{\text{head}}}{b_{\text{eff}}}$$

**Demostración.**
Restando ambas funciones de almacenamiento para $\alpha = 1$:
$$B_{\text{PackNet}}(T) - B_{\text{CPRN}}(T) = \bigl[(B_{\text{shared}} + B_{\text{mask}}) - (B_{\text{core}} + B_{\text{enc}})\bigr] + T \cdot (b_{\text{head}} - b_{\text{eff}})$$
Esta función es lineal en $T$ con pendiente $m = b_{\text{head}} - b_{\text{eff}}$.
- Si $m > 0$, la diferencia tiende a $+\infty$ y se hace estrictamente positiva exactamente para $T > T^*$.
- Si $m \le 0$, o bien es acotada superiormente (si $m = 0$) o diverge a $-\infty$ (si $m < 0$), por lo que CPRN **no** domina asintóticamente a PackNet.
Dividiendo ambos lados por $T$ y tomando $T \to \infty$ se obtiene $\lim_{T\to\infty} B_{\text{PackNet}}(T)/B_{\text{CPRN}}(T) = b_{\text{head}} / b_{\text{eff}}$. $\blacksquare$

---

## 3. Teorema 2 (Contraejemplo / Regla de Rechazo del `Economic Controller`)

**Enunciado (imposibilidad en tareas incompresibles).** Para cualquier lenguaje libre de prefijos $L$ y cualquier familia de $2^M$ funciones arbitrarias (incompresibles en el sentido de Kolmogorov), al menos una fracción $1 - 2^{-c}$ de ellas exige $|p| \ge M - c$ bits. Si $M - c > b_{\text{head}} \cdot 8$ (en bits), entonces $b_{\text{eff}} > b_{\text{head}}$ y **consolidar empeora estrictamente $B_{\text{total}}$**.

**Regla matemática obligatoria del `Economic Controller`:**
$$\text{Aceptar consolidación de } S \to p \iff \Bigl(\text{Certificado}(p, D, \varepsilon) = \text{VALID}\Bigr) \;\land\; \Bigl(\text{NoInterferencia}(S) = \text{VALID}\Bigr) \;\land\; \Bigl(b_{\text{eff}}(p) < b_{\text{slot}}(S)\Bigr)$$
Si falla la tercera condición, el sistema **debe rechazar la consolidación y conservar $S$ en formato neuronal** (a menos que $p$ tenga reutilización composicional verificada $r > b_{\text{prog}} / (b_{\text{slot}} - b_{\text{call}})$).

---

## 4. Calibración con los números reales de `INV-00.02`

En el banco de `INV-00.02`:
- $b_{\text{head}}(\text{PackNet}) = 516\text{ B/tarea}$ ($B_{\text{shared}} + B_{\text{mask}} = 3,840\text{ B}$).
- Si una tarea consolidada en CPRN se compila a un programa disperso exacto de $k = 4$–$6$ neuronas activas o ley simbólica compacta ($b_{\text{prog}} \approx 44\text{–}96\text{ B}$, $b_{\text{call}} = 8\text{ B}$, $r = 1$), entonces $b_{\text{eff}} \approx 52\text{–}104\text{ B} \ll 516\text{ B}$:
  - **Ganancia asintótica predicha:** $5.0\times$ a $9.9\times$ menos almacenamiento total que PackNet.
  - Con reutilización composicional $r = 2$: hasta $10\times$–$17\times$ menos almacenamiento total.
