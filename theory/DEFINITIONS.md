# Definiciones Matemáticas Iniciales — CPRN

> **Estatus epistémico:** definiciones de trabajo para Fase I (`INV-01`). Ninguna propiedad derivada de estas definiciones debe considerarse demostrada hasta tener prueba auditada en `theory/proofs/`.

---

## 1. Estado del sistema en la etapa $t$

Definimos una **Certified Plasticity-Recycling Network (CPRN)** en la etapa $t \in \mathbb{N}$ como la tupla:

$$M_t = (N_{\theta_t}, K_t, R_t)$$

donde:
- $N_{\theta_t}$ es el **núcleo neuronal plástico** con parámetros $\theta_t \in \Theta$ y presupuesto máximo de almacenamiento $B_{\text{net}}$ (en bits).
- $K_t = \{(p_i, \mathcal{I}_i, D_i, \varepsilon_i, \pi_i)\}_{i=1}^{m_t}$ es la **biblioteca algorítmica certificada**, donde cada entrada contiene:
  - $p_i$: programa simbólico independiente (ejecutable sin acceso a $\theta_t$).
  - $\mathcal{I}_i = (\text{in}_i, \text{out}_i, \text{state}_i)$: contrato de interfaz (entradas, salidas y estado interno si es secuencial).
  - $D_i$: dominio certificado de validez.
  - $\varepsilon_i \ge 0$: cota superior de discrepancia certificada.
  - $\pi_i$: certificado verificable de forma independiente por el verificador formal $V$.
- $R_t$: **enrutador de conocimiento** que, dada una entrada o subcálculo $x$, decide entre ejecutar un programa $p_i \in K_t$ (si $x \in D_i$) o delegar en $N_{\theta_t}$ (o una composición de ambos).

---

## 2. Presupuesto total y dividendo de consolidación

El presupuesto de almacenamiento real en la etapa $t$ es:

$$B_{\text{total}}(M_t) = B(N_{\theta_t}) + B(K_t) + B(R_t)$$

donde $B(K_t) = \sum_{i=1}^{m_t} \bigl(|p_i| + |\mathcal{I}_i| + |D_i| + |\pi_i|\bigr)$ (o sin $|\pi_i|$ en despliegue si los certificados solo se auditan fuera de línea, declarándolo explícitamente).

Sea $S \subseteq \theta_t$ el subconjunto de parámetros neuronales que implementan un mecanismo candidato $f_S$ y que ocupa $b_{\text{net}}(S)$ bits efectivos. Definimos el **dividendo neto de consolidación** al migrar $f_S$ al programa $p$:

$$\Delta B(S \to p) = b_{\text{net}}(S) - \bigl(|p| + |\mathcal{I}| + |D| + \Delta B(R_t)\bigr)$$

- **Condición necesaria de ventaja por compresión pura (sin composición):** $\Delta B(S \to p) > 0$.
- **Condición alternativa por composición:** incluso si $\Delta B(S \to p) \le 0$ para una primitiva aislada, la consolidación puede ser rentable si $p$ se reutiliza en $r > 1$ tareas posteriores ahorrando $\sum_{j=1}^r b_{\text{net}}(S_j) > |p| + |\mathcal{I}| + |D| + \Delta B(R_t)$.

---

## 3. Equivalencia funcional certificada en dominio $D$

Un programa $p$ es una **sustitución funcional $\varepsilon$-certificada** de un mecanismo neuronal $f_{\theta, S}$ sobre el dominio $D$ bajo la métrica $d$ si el verificador independiente $V$ acepta un certificado $\pi_{\text{func}}$ que prueba:

$$\sup_{x \in D} d\bigl(f_{\theta, S}(x),\, p(x)\bigr) \le \varepsilon$$

Para mecanismos con estado interno (secuenciales / recurrentes), la condición se extiende a invariancia sobre trayectorias de cualquier longitud $L \ge 1$ dentro del dominio de entrada $D_{\text{seq}}$, garantizando un invariante de estado $\Phi(h_t, s_t)$ entre el estado neuronal $h_t$ y el estado simbólico $s_t$.

---

## 4. Condición de No Interferencia Causal para el reciclaje seguro

La equivalencia funcional local **no basta** para liberar y reinicializar un subconjunto de parámetros $S \subseteq \theta_t$.

Sea $\theta_t = (\theta_{S}, \theta_{\bar{S}})$ la partición de parámetros entre los candidatos a retiro $S$ y el resto $\bar{S}$, y sea $\mathcal{A}_t$ el conjunto de mecanismos aún activos (no consolidados) en $N_{\theta_t}$.

Decimos que el retiro y reinicialización de $S$ hacia cualquier nuevo valor $\theta'_S \in \Theta_S$ cumple **no interferencia causal certificada** si:

1. **Desconexión de salidas retenidas:** tras sustituir el flujo de salida de $S$ por $p \in K_t$ en el grafo computacional, para todo mecanismo activo $g \in \mathcal{A}_t \setminus \{f_S\}$ y todo $x \in D_g$:
   $$\sup_{\theta'_S \in \Theta_S} d\bigl(g_{(\theta'_S, \theta_{\bar{S}}), K_{t+1}}(x),\, g_{(\theta_S, \theta_{\bar{S}}), K_t}(x)\bigr) \le \delta_g$$
   (en el caso estricto de modularidad estructural / máscara de aislamiento, $\delta_g = 0$ idénticamente).
2. **Independencia de $p$ respecto a $\theta_S$:** la ejecución de $p$ no lee ningún parámetro ni activación interna dependiente de $\theta'_S$.
3. **Conservación de certificados previos:** ningún dominio $D_j$ o invariante de un programa previo $p_j \in K_t$ depende de que $\theta_S$ mantenga su valor anterior.

> **Observación estructural y puente con `INV-00.01`:** en redes densas estándar sin modularidad ni enrutamiento aislado, la condición (1) casi nunca se cumple con $\delta_g$ pequeño debido a la superposición. Por eso la arquitectura del núcleo plástico (`INV-09`) y el aislamiento de interfaces (`INV-02`) son condiciones estructurales del reciclaje. Para certificar (1) en `INV-04`, se puede adaptar directamente la **codificación siamesa de *patching-robustness*** sobre activaciones alcanzables $H_{\bar{C}}(Z)$ introducida por Hadad, Katz & Bassan (ICLR 2026, `arXiv:2602.16823v1`, Def. 2).

---

## 5. Propuesta inicial de función objetivo orientada a la consolidación

Para explorar en `INV-10`, planteamos como punto de partida (refinado con el hallazgo de Ladner & Althoff, `arXiv:2609.15533v1`, sec. 5):

$$\mathcal{L}(\theta) = \mathcal{L}_{\text{tarea}}(\theta) + \lambda_1 C_{\text{ejecución}}(\theta) + \lambda_2 C_{\text{descripción}}(\theta) + \lambda_3 C_{\text{consolidación}}(\theta)$$

donde:
- $\mathcal{L}_{\text{tarea}}$: pérdida supervisada o de refuerzo de la tarea actual.
- $C_{\text{ejecución}}$: coste computacional/energético del subgrafo activo.
- $C_{\text{descripción}}$: presión hacia baja complejidad descriptiva / escasez / localidad geométrica (BIMT, `arXiv:2305.08746v3`, o regularización MDL).
- $C_{\text{consolidación}}$: término de **entrenamiento consciente de verificación** basado en el diámetro del conjunto alcanzable de diferencia (*reachable-set loss* `SET`, que demostró en `arXiv:2609.15533v1` reducir las cotas formales $\bar{\delta}$ en $\approx -90\%$ y las características activas en $-81\%$), acoplado a aislamiento modular de interfaces.

**Problema abierto (`INV-10`):** co-diseñar esta pérdida junto con el núcleo plástico (no solo en un reemplazo post-hoc) sin degradar $\mathcal{L}_{\text{tarea}}$ ni la plasticidad de descubrimiento (teniendo presente el resultado negativo de penalizar ingenuamente el cierre de bucles en NDL `INV-06`).
