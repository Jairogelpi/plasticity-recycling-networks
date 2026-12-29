# INV-01.02 — Teorema de No-Interferencia Causal y Barrera de Superposición

**Estado:** Formalizado y verificado con Z3 SMT ([theory/proofs/verify_inv01_theorems.py](verify_inv01_theorems.py)).

---

## 1. Planteamiento del problema de retiro seguro

Sea $N_\theta$ una red con conjunto de parámetros $\theta = (\theta_{\text{enc}}, \theta_{S}, \theta_{\bar{S}})$, donde:
- $\theta_{\text{enc}}$ es un codificador compartido (opcional, congelado o de deriva controlada),
- $\theta_S$ son los parámetros de un mecanismo candidato $f_S$ que queremos compilar a $p \in K_t$ y **retirar/reinicializar** a un valor arbitrario $\theta'_S \in \Theta_S$,
- $\theta_{\bar{S}}$ son los parámetros de los restantes mecanismos activos $g \in \mathcal{A}_t \setminus \{f_S\}$.

**Pregunta:** ¿cuándo es matemáticamente seguro sobrescribir $\theta_S \leftarrow \theta'_S$ (para cualquier $\theta'_S \in \Theta_S$) tras mover $f_S$ a $p \in K_t$?

---

## 2. Teorema 3 (Condición Suficiente de No-Interferencia Causal Exacta por Aislamiento de Ranuras)

**Enunciado.** Supongamos que el núcleo plástico $N_\theta$ tiene arquitectura modular en ranuras (*slot-isolated plastic core*):
1. Cada ranura activa $s \in \{1, \dots, K_{\text{slots}}\}$ posee su propio subconjunto disjunto de parámetros $\theta_s$ ($\theta_s \cap \theta_{s'} = \emptyset$ para $s \neq s'$).
2. La salida de la ranura $s$ lee únicamente una interfaz explícita $z = E_{\theta_{\text{enc}}}(x)$ (sin conexiones laterales hacia parámetros internos de otras ranuras $s' \neq s$).
3. El enrutador $R_t$ desconecta la ranura $s$ de la tarea consolidada $k$ (redirigiendo la tarea $k$ a $p_k(E_{\theta_{\text{enc}}}(x)) \in K_t$, que no referencia $\theta_s$).
4. Ninguna tarea $j \neq k$ en $\mathcal{A}_t$ tiene su salida conectada a la ranura $s$ (verificado estáticamente en el grafo de propiedad $G_{\text{owner}}$).

Entonces, para **toda** reinicialización $\theta'_s \in \Theta_s$ y **toda** entrada $x \in \mathcal{X}$:
1. **(No-interferencia exacta sobre mecanismos activos restantes):**
   $$\forall g \in \mathcal{A}_t \setminus \{f_s\},\quad g_{(\theta'_s, \theta_{\bar{s}})}(x) = g_{(\theta_s, \theta_{\bar{s}})}(x) \quad (\delta_g \equiv 0)$$
2. **(Invariancia exacta de la biblioteca certificada $K_{t+1}$):** si $\theta_{\text{enc}}$ permanece invariante (o si el certificado $\pi_k$ acota la perturbación de $E_{\theta_{\text{enc}}}$ dentro del dominio $D_k$), entonces:
   $$\sup_{x \in D_k} d\bigl(p_k(z),\, f_{\theta_s}(z)\bigr) \le \varepsilon_k \quad \text{se mantiene idéntica tras } \theta_s \leftarrow \theta'_s$$

**Demostración.**
Por (1)–(4), el grafo computacional de cualquier $g \in \mathcal{A}_t \setminus \{f_s\}$ no contiene ningún camino dirigido desde $\theta_s$ hasta la salida de $g$. Por tanto $\frac{\partial g}{\partial \theta_s} \equiv 0$ y, más fuertemente, $g(\theta'_s, \theta_{\bar{s}}; x) = g(\theta_s, \theta_{\bar{s}}; x)$ para todo $\theta'_s \in \Theta_s$ (incluso bajo cambios discontinuos o reinicialización aleatoria completa). Asimismo, $p_k \in K_{t+1}$ es código simbólico puro sin dependencia de $\theta_s$, de modo que su salida es idénticamente invariante ante $\theta_s \leftarrow \theta'_s$. $\blacksquare$

---

## 3. Teorema 4 (Extensión Continua / Codificación Siamesa cuando existe acoplamiento débil)

Cuando existe una conexión residual débil de peso $W_{\text{cross}}$ entre la ranura $s$ y otro mecanismo activo $g$, se adapta la **codificación siamesa de *patching-robustness*** de Hadad, Katz & Bassan (ICLR 2026, `arXiv:2602.16823v1`, Def. 2):
- Si la sustitución reemplaza la salida $h_s(z)$ por $p(z)$ con $\|h_s(z) - p(z)\|_\infty \le \varepsilon$ en $D$, y la subred aguas abajo $g$ es $L_g$-Lipschitz respecto a esa interfaz, entonces la desviación inducida está certificadamente acotada por:
  $$\sup_{x \in D} \bigl\|g(p(z), z) - g(h_s(z), z)\bigr\|_\infty \le L_g \cdot \varepsilon$$
- En el caso particular donde se desconecta totalmente el enlace (ranura aislada), $L_g = 0 \implies \delta_g = 0$.

---

## 4. Proposición 5 (Contraejemplo de la Barrera de Superposición en Redes Densas Estándar)

**Enunciado.** En una red MLP densa estándar de 1 capa oculta con $m$ neuronas compartidas entre dos tareas $T_1, T_2$ (superposición: $y_1 = \sum_i a_i \text{ReLU}(w_i^\top x + b_i)$ y $y_2 = \sum_i c_i \text{ReLU}(w_i^\top x + b_i)$ con $a_i \neq 0$ y $c_i \neq 0$ para algún $i$), retirar y reinicializar la neurona $i$ tras compilar $T_1$ **rompe necesariamente $T_2$** con error arbitrariamente grande $\sup_{x \in D} |y'_2(x) - y_2(x)| > 0$.

**Verificación constructiva (en `verify_inv01_theorems.py`):** Z3 SMT construye explícitamente el contraejemplo $(w_i, a_i, c_i, x^*)$ que demuestra la violación de no-interferencia en redes densas no aisladas.

**Consecuencia arquitectónica obligatoria para Fase II (`INV-02`–`INV-08`) y Fase III (`INV-09`):**
El núcleo plástico de CPRN **debe** estructurarse en ranuras aislables (con una proyección compartida estable + ranuras plásticas desacopladas y reciclables), nunca como un bloque denso monolítico sin fronteras de propiedad.
