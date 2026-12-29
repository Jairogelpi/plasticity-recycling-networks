# Pregunta de Investigación — CPRN

## 1. Formulación principal

> **¿Puede una arquitectura neuronal aumentar progresivamente sus capacidades, manteniendo un presupuesto total comparable, mediante la transformación automática de mecanismos aprendidos en programas independientes y matemáticamente certificados, y la reutilización segura de la capacidad neuronal liberada para aprender nuevos conocimientos?**

El objetivo no es comprimir una red estática ni optimizar el coste de inferencia de un modelo fijo, sino demostrar un principio más profundo: **que consolidar conocimiento aprendido en código certificado permita recuperar recursos neuronales para seguir aprendiendo**.

---

## 2. Tres reformulaciones estructurales (protocolo de abstracción)

Siguiendo el ciclo de abstracción de [AGENTS.md](../AGENTS.md), reformulamos la pregunta desde tres disciplinas distintas para separar las dificultades reales del problema de los detalles de implementación:

### Reformulación A — Teoría de la Información y Longitud Mínima de Descripción (MDL / Kolmogorov)
- **Objeto:** un sistema compuesto $M_t = (N_{\theta_t}, K_t)$ con presupuesto total acotado $B_{\text{total}} = B(N_{\theta_t}) + B(K_t) + B(\text{Router}) + B(\text{Certificados})$.
- **Principio:** una red neuronal entrenada representa funciones estructuradas de forma redundante y distribuida (ocupando $b_{\text{net}}$ bits de capacidad plástica). Por el teorema de conteo (`Counting.lean` en NDL), no existe almacenamiento ilimitado de funciones arbitrarias en memoria finita.
- **Pregunta equivalente:** ¿En qué familias de tareas estructuradas existe un **dividendo neto de descripción** $\Delta b = b_{\text{net}} - b_{\text{prog}} - b_{\text{cert+route}} > 0$ —o una ganancia composicional tal que $O(k)$ primitivas simbólicas cubran $O(k^d)$ tareas— de modo que migrar mecanismos de $N_{\theta_t}$ a $K_t$ amplíe estrictamente el conjunto de funciones realizables bajo el mismo $B_{\text{total}}$?

### Reformulación B — Sistemas de Compilación y Recolección de Basura Certificada (JIT → AOT + GC)
- **Objeto:** el núcleo neuronal $N_{\theta_t}$ actúa como un *heap* mutable de descubrimiento (análogamente a un compilador JIT exploratorio); $K_t$ actúa como una caché de código compilado AOT e inmutable.
- **Principio:** en sistemas de memoria, liberar un bloque del *heap* solo es seguro si un **análisis de escape / referencias vivas** garantiza que ningún consumidor activo conserva un puntero a esa región. En redes neuronales densas con superposición, casi todos los pesos tienen «punteros causales» cruzados, lo que impide la recolección segura.
- **Pregunta equivalente:** ¿Qué estructura modular y qué certificado de **no interferencia causal** permiten realizar «recolección de basura neuronal certificada», retirando y reinicializando pesos activos sin degradar ninguna capacidad no consolidada?

### Reformulación C — Teoría de Control y Dilema Estabilidad–Plasticidad
- **Objeto:** el compromiso clásico entre **estabilidad** (no olvidar tareas pasadas) y **plasticidad** (conservar capacidad para aprender tareas nuevas sin colapso de neuronas ni curvatura patológica).
- **Principio:** los métodos puramente neuronales intentan resolver el dilema dentro de **un único medio dinámico** $\theta_t$: congelar pesos (PackNet, WSN) garantiza estabilidad pero agota la plasticidad monótonamente; reiniciar neuronas (Continual Backprop, ReDo, SNR) mantiene plasticidad pero solo sobre neuronas *dormidas* o a costa de olvidar conocimiento antiguo.
- **Pregunta equivalente:** ¿Puede el acoplamiento entre un medio plástico renovable ($N_{\theta_t}$) y un medio simbólico inmutable y certificado ($K_t$) **desacoplar topológicamente** estabilidad y plasticidad, permitiendo reciclar neuronas *activas y útiles* sin olvidar lo que calculaban?

---

## 3. Subpreguntas científicas clave

1. **Identificabilidad y consolidabilidad (`INV-01`, `INV-02`):** ¿Qué mecanismos aprendidos admiten representación simbólica corta y verificable, y cómo detectar automáticamente sus interfaces causales?
2. **Certificación y no interferencia (`INV-04`):** ¿Cómo certificar simultáneamente equivalencia funcional en $D$ y ausencia de dependencias causales ocultas sobre los pesos que se van a liberar?
3. **Recuperación efectiva de plasticidad (`INV-05`, `INV-06`):** ¿Reinicializar los pesos liberados restaura realmente la capacidad de aprendizaje (sin pérdida de plasticidad ni degradación de tareas consolidadas)?
4. **Entrenamiento orientado a consolidación (`INV-09`, `INV-10`):** ¿Qué arquitectura y regla de aprendizaje favorecen la emergencia de mecanismos extraíbles y certificables sin destruir la precisión ni la capacidad de descubrimiento?
5. **Ventaja neta bajo presupuesto igualado (`INV-14`–`INV-17`):** Incluyendo **todos** los costes (almacenamiento de $K_t$, enrutador, certificados y cómputo de descubrimiento + compilación + verificación), ¿supera CPRN a los mejores rivales en secuencias de 20, 50 y 100 tareas?

---

## 4. Refinamiento tras cerrar `INV-00` (2026-12-29)

La auditoría en texto completo (`INV-00.01`) y las reproducciones controladas (`INV-00.02`) afinan dos requisitos esenciales que deben formar parte de la pregunta principal:
1. **No basta reiniciar una cabeza neuronal desechando lo aprendido** (como hace NeSyBiCL, `arXiv:2503.12635v1`, Alg. 1 L8, que descarta el MLP y delega el pasado a un detector congelado + grafos predefinidos cayendo de `90.8%` a `68.4%`): el programa simbólico debe **extraerse y certificarse** a partir del mecanismo neuronal aprendido.
2. **El régimen de evaluación debe requerir aprendizaje representacional continuo** (como el banco rotado de `INV-00.02`, donde la síntesis simbólica directa sobre entradas crudas solo resolvió `5/20` tareas, ReDo `1/20` y PackNet `18/20` pero disparando el almacenamiento a `14,160 B` frente a los `976 B` del modelo comprimido teórico).

Ver la formalización exacta del problema abierto en [research/INV-00/OPEN_PROBLEM.md](../research/INV-00/OPEN_PROBLEM.md).

---

## 5. Diferencia respecto a Neural Decompilation Lab (NDL)

- **NDL** pregunta: *dada una red ya entrenada*, ¿podemos descubrir, extraer y verificar formalmente sus mecanismos?
- **CPRN** pregunta: *durante el aprendizaje continuo*, ¿podemos diseñar redes, reglas de entrenamiento y ciclos de consolidación certificada para **liberar y reutilizar** la capacidad neuronal de lo ya aprendido?

CPRN se apoya en herramientas y teoremas de NDL, pero **no depende** de poder descompilar redes densas arbitrarias de caja negra: precisamente puede diseñar el núcleo plástico para cooperar con la consolidación certificada.
