# Límites Matemáticos y Tecnológicos que Debemos Aceptar

Este documento registra los límites fundamentales conocidos desde el día cero (`INV-01` deberá formalizar y acotar cada uno en `theory/proofs/`).

---

## 1. Límite de conteo e incompresibilidad (imposibilidad de capacidad infinita)

- **Hecho demostrado (teorema de conteo, `Counting.lean` en `neural-decompilation-lab`):** en ningún lenguaje de programación puede toda red neuronal admitir un programa corto equivalente. Por el principio del palomar / complejidad de Kolmogorov, con un presupuesto total finito $B_{\text{total}}$ solo pueden representarse a lo sumo $2^{B_{\text{total}}}$ funciones distintas.
- **Implicación para CPRN:** el reciclaje de plasticidad **no crea memoria de la nada**. Solo puede ampliar el número de tareas resueltas cuando:
  1. Las tareas pertenecen a una familia estructurada y compresible (descripción simbólica mucho menor que los pesos neuronales necesarios para descubrirla por gradiente), y/o
  2. Las tareas comparten sub-mecanismos reutilizables composicionalmente.
- **Cuándo fallará CPRN por teorema:** en tareas aleatorias, memorización de hechos arbitrarios sin estructura o mapeos de alta entropía sin regularidades compartidas.

---

## 2. Barrera de superposición y enredo causal

- **Problema:** en redes neuronales densas estándar, las características se representan en **superposición** (polisementicidad) y varios mecanismos comparten los mismos pesos y subespacios lineales.
- **Implicación para CPRN:** retirar un subconjunto de neuronas tras extraer un único mecanismo rompería otros mecanismos no consolidados que comparten esos pesos.
- **Evidencia previa:** tanto en `neural-decompilation-lab` (`INV-06`, `MOVED.md`) como en `arXiv:2609.15533v1` (Ladner & Althoff, sep 2026), los modelos densos entrenados de forma estándar ofrecen cotas formales muy holgadas o frágiles.
- **Consecuencia de diseño:** el reciclaje seguro exige **modularidad estructural o aislamiento de interfaces** en el núcleo plástico (`INV-09`) y verificación explícita de **no interferencia causal** (`INV-04`), aceptando que la parte no separable permanecerá en formato neuronal.

---

## 3. Compromiso entre verificabilidad y precisión

- **Evidencia previa en NDL (`INV-06`):** forzar el cierre de un bucle recurrente de una GRU mediante una penalización ingenua en la pérdida deterioró la pérdida del modelo en `0.41 nats`.
- **Evidencia reciente (`arXiv:2609.15533v1`, sep 2026):** el entrenamiento consciente de verificación (*verification-aware training*) logra estrechar drásticamente las cotas formales de redes de reemplazo, pero sigue existiendo una frontera de Pareto entre expresividad, precisión y estrechez de la cota certificable.
- **Implicación:** `INV-10` debe caracterizar esa frontera de Pareto y nunca ocultar degradaciones en $\mathcal{L}_{\text{tarea}}$.

---

## 4. Techo de la Ley de Amdahl y costes ocultos de consolidación

Si una fracción $f \in [0, 1]$ del tiempo de ejecución es consolidable con una aceleración $S > 1$ en los mecanismos consolidados, la aceleración global máxima (incluso con coste cero de enrutamiento y verificación) está acotada por:

$$S_{\text{global}} = \frac{1}{(1 - f) + f / S}$$

| Fracción consolidable $f$ | Aceleración en consolidado $S$ | Aceleración global teórica máx. | Tiempo ahorrado máx. |
|---:|---:|---:|---:|
| 20% | $10\times$ | $1.22\times$ | 18.0% |
| 50% | $10\times$ | $1.82\times$ | 45.0% |
| 80% | $10\times$ | $3.57\times$ | 72.0% |
| 90% | $10\times$ | $5.26\times$ | 81.0% |

En la práctica, hay que restar además el coste de:
- Enrutamiento dinámico (`Knowledge Router`),
- Descubrimiento + compilación + verificación formal amortizados (`Economic Controller`),
- Comparación contra sistemas ya altamente optimizados (caché de prefijos/entradas en APIs LLM, decodificación especulativa y KV-cache optimizada en vLLM).

---

## 5. Fidelidad a la red $\neq$ Verdad respecto al mundo real

Certificar que $\sup_{x \in D} d(f_\theta(x), p(x)) \le \varepsilon$ demuestra únicamente que el programa $p$ reproduce fielmente lo que la red $N_\theta$ calcula dentro de $D$.
- Si $N_\theta$ aprendió un atajo espurio (*shortcut*) o un sesgo de datos, $p$ heredará y congelará ese atajo con $100\%$ de fidelidad.
- Fuera del dominio certificado $D$, el certificado **no** ofrece garantía alguna; por eso el `Knowledge Router` debe devolver el control a $N_\theta$ (o marcar incertidumbre) cuando $x \notin D$.

---

## 6. Coste computacional de la verificación formal

La verificación formal completa de redes neuronales generales (SMT, *Branch-and-Bound*, alcanzabilidad) es NP-difícil en el peor caso respecto al tamaño de la red.
- **Implicación:** CPRN **no** puede depender de verificar monolíticamente redes masivas enteras. Debe basarse en **descomposición modular y verificación local por mecanismo/interfaz** (en la línea de `Cascade.lean` en NDL y las garantías locales de circuitos de `arXiv:2602.16823v1`), apoyada en un `Economic Controller` que aborte intentos cuyo coste de verificación no compense.

---

## 7. Límites matemáticos del coste marginal negativo de memoria ($\Delta B_t < 0$, CPRN-X `INV-31`)

- **Teorema X.1 vs. Teorema X.2 (`theory/cprn_x_reorganization.md`):** la reorganización retrospectiva certificada puede lograr $\Delta B_t = B(K_t) - B(K_{t-1}) < 0$ **únicamente** cuando la biblioteca previa $K_{t-1}$ contiene redundancia algorítmica no factorizada (por ejemplo, cuando habilidades compuestas se aprendieron en orden inverso antes de descubrir sus principios compartidos) y el ahorro neto agregado $\sum_{i \in S}(b_i^{\text{old}} - b_i^{\text{ref}})$ supera estrictamente el coste de la nueva habilidad más las abstracciones añadidas $b_t^{\text{new}} + b(\Delta\mathcal{A}_t)$.
- **Cuándo es imposible $\Delta B_t < 0$ por teorema:** para secuencias de tareas independientes e incompresibles (alta entropía condicional $K(f_t \mid K_{t-1}) \ge L_0$), el principio del palomar prohíbe comprimir por debajo de la información conjunta; en ese régimen $\Delta B_t > 0$ necesariamente, y el controlador económico de CPRN-X debe abstenerse de refactorizar (coste neto cero de reorganización fallida más allá de la inspección acotada).
- **Límite de precisión acumulada en refactorizaciones sucesivas:** cada ronda de refactorización aproximada consume parte del presupuesto de error $\varepsilon_i^{\max}$ (Teorema X.3: $\varepsilon_i^{(0)} + \sum_r \delta_i^{(r)} + \sum_u L_{i,u}\varepsilon_u \le \varepsilon_i^{\max}$). Por tanto, una habilidad no puede refactorizarse indefinidamente con errores no nulos; el verificador debe rechazar y revertir atómicamente cualquier refactorización que agote el margen de error certificado.

## INV-60 · Alcance de la comparación predictiva (2027-01-01)

En el panel preregistrado, PlasticCore pierde frente a XGBoost en 30/30 particiones nuevas, aunque gana 10/10 en composición sintética. Para un rival con R² medio mayor que 0,98, la cota R² ≤ 1 impide una mejora media de 0,02. Esto ocurre en Yacht. Ningún orden por precisión a costes distintos implica el mismo orden bajo presupuesto total fijo. [Informe](../research/INV-60/REPORT.md).

## INV-61 · Selección supervisada sin gradiente (2027-01-01)

Cero pasos de gradiente puede conservar correlación predictiva cuando se selecciona una inicialización por validación. Se reprodujo en tres tablas. La asignación óptima de bytes sobre validación tampoco garantiza mejora en test. [Prueba y contraejemplo](inv61_allocation.md) y [mediciones](../research/INV-61/REPORT.md).

## INV-62 · El reinicio determinista no aporta información (2027-01-01)

Con optimizador vacío, la misma inicialización y sin consultar el pasado al ajustar, reiniciar un bloque y asignar uno nuevo generan el mismo archivo por inducción. La ventaja descriptiva frente a congelar FP32 procede de admitir más registros. El control de cero pasos produjo un acierto. [Demostración](inv62_reset.md) e [informe](../research/INV-62/REPORT.md).

## INV-63 · Fidelidad de sustitución frente a utilidad estadística (2027-01-01)

Una cota continua sobre la media de programas con adaptador afín fijo no garantiza que la media conserve la señal necesaria. A ocho ventas la transferencia lineal resolvió 149 productos frente a 144 de la neuronal. Falló el control con donantes sin entrenar. [Cota](inv63_transfer.md) y [mediciones](../research/INV-63/REPORT.md).

## INV-64L · Identificación, ruido y coste de elegir

Los resultados en [Lean](lean/CPRN/ResidualSearch.lean) separan tres límites. Con comparaciones binarias y 2^d umbrales distinguibles, el peor caso requiere d consultas adaptativas. Con error de archivo E y ruido de etiqueta L, a amplitud 2(E+L) existen dos mundos compatibles que requieren respuestas distintas. Sin estructura, dos funciones pueden coincidir en todas las observaciones y discrepar en otro punto. La cota de error online de [ResidualGate](lean/CPRN/ResidualGate.lean) permite pérdida adicional finita frente al mejor comparador fijo. Una predicción causal única no puede competir con dos extremos distintos con exceso cero para toda etiqueta. Estos límites no prueban separación competitiva frente a otros métodos con idéntico acceso.

### INV-64L · Selección frente a certificación

[Selection](lean/CPRN/Selection.lean) acota el evento conjunto de proponer una candidata con exceso de fallos respecto a etiquetas observables. Incluso un lote perfecto puede omitir un fallo. La cota no es condicional a emitir una propuesta. [Anchor](lean/CPRN/Anchor.lean) identifica la red en una consulta cuando su predicción en el extremo derecho está separada de las demás por más del doble de la incertidumbre. Puede abstenerse ante coincidencias aunque otros puntos las separen. Ambas rutas exigen una política fijada antes de validar y datos nuevos. No autorizan liberar pesos por muestreo.

## INV-70 · Qué ventaja puede demostrarse

[Lifetime](lean/CPRN/Lifetime.lean) fija tres límites. Sin promesa de estructura compartida, todo aprendiz exacto paga las `n` etiquetas en cada tarea, con cualquier memoria. Con la promesa, la biblioteca es óptima en el peor caso por paso, así que un rival con el mismo historial puede empatar pero no mejorarla. Exigir el doble que todo rival con el mismo acceso fuerza utilidad cero. Si la promesa es falsa, el fallo es silencioso. [Informe](../research/INV-70/REPORT.md).

[Online](lean/CPRN/Online.lean) elimina la necesidad de conocer `r` a cambio de recibir el valor real tras responder. Los fallos totales quedan en `|S|` y no pueden bajar de ahí para quien solo aprende de esa retroalimentación. Con ruido de hasta `L`, ninguna respuesta garantiza error menor que `L`. El ruido sin cota conocida queda fuera.

## INV-71 · La cota de fallos no cubre valores que cambian

La garantía de [Online](lean/CPRN/Online.lean) limita las altas, no los fallos repetidos en posiciones ya conocidas cuando el valor cambia dentro de la tarea. En datos reales esos fallos dominan y una regla de «último valor» gana en dos de tres paneles. [Informe](../research/INV-71/REPORT.md).
## INV-64 · Selección supervisada de especialistas (2027-01-01)

Certificar una ruta fija no certifica que sea óptima ni estable ante reselección. Con 32 ventas seleccionar tres redes aporta un acierto sobre la media de quince y pierde tres al contar tareas antiguas frente a transferencia lineal global. Z3 resuelve 55 objetivos. [Prueba](inv64_selection.md) e [informe](../research/INV-64/REPORT.md).

## INV-65 · Medias horarias y variabilidad (2027-01-01)

Las medias condicionales de una trayectoria pueden ser idénticas con picos, rangos y saltos esperados distintos. Ninguna certificación de fidelidad elimina esa ambigüedad. A 32 ejemplos N resuelve 2/30 de variabilidad, igual que XGBoost directo. Falló el control Z. [Prueba](inv65_composition.md) e [informe](../research/INV-65/REPORT.md).

## INV-66 · Coherencia y suficiencia de momentos (2027-01-01)

Ajustar entradas de covarianza por separado no garantiza una matriz semidefinida positiva. En N14 el 97,02 % falla ese requisito. Incluso distribuciones con momentos idénticos hasta orden dos pueden diferir en pico, rango y salto esperados. [Prueba](inv66_moments.md) e [informe](../research/INV-66/REPORT.md).

## INV-67 · Fidelidad conjunta y pérdida de información al adaptar (2027-01-01)

Los escenarios discretos son coherentes y admiten cota W₁ frente al original. Una proyección ReLU que no cambia de región sobre los escenarios solo transmite su media. Existen distribuciones de rango distinto que coinciden en las 38 características usadas. [Prueba](inv67_scenarios.md) y [mediciones](../research/INV-67/REPORT.md).

## INV-68 · Sensibilidad a escenarios y utilidad predictiva (2027-01-01)

El nuevo lector distingue los contraejemplos de INV-67 e INV-66 y cambia al colapsar las trayectorias. No supera al lector ajustado con solo la media en la prueba principal. El control de origen aleatorio con lector supervisado no colapsó según los dos criterios. [Cota](inv68_reader.md) e [informe](../research/INV-68/REPORT.md).
## INV-69 · Transferencia por salidas congeladas

Una cascada estricta conserva las colisiones de su primera representación. Las señales aleatorias pueden permitir ajuste posterior. En INV-69 el control sin entrenamiento neuronal igualó los aciertos finales de la cascada con ambos tamaños. [Prueba y alcance](inv69_chain.md) e [informe](../research/INV-69/REPORT.md).

## Síntesis INV-59 a INV-72 · El certificado no puede mejorar una puntuación predictiva

Si la medida depende solo de las predicciones y hay un tope de memoria, quitar los certificados conserva las predicciones y nunca ocupa más. El mejor sistema sin certificar iguala o supera al mejor certificado. [Demostración y mediciones](../research/SINTESIS_INV59_A_INV72.md).

## INV-75 · Conservar el aprendizaje

[Future.minimal](../research/INV-75/Future.lean) identifica clases de comportamiento, sin fijar bytes. Un paso que solo actualiza el primer par rompe la equivalencia por permutación. Incluso dos estadísticos pueden crecer sin límite en bits. La tasa entera puede producir inestabilidad.

## INV-76 · Límite y simetría

[Fixed.impossible y Fixed.tied](../research/INV-76/Fixed.lean) acotan la compresión exacta y la separación de neuronas bajo actualizaciones comunes. El número de tipos crece exponencialmente con las entradas. El contrato de 27 bytes solo cubre la red cuantizada de dos entradas.

## INV-77 · Tipos presentes

[Sparse.checkpoint](../research/INV-77/Sparse.lean) acota los bytes por tipos observados, para lecturas aditivas y actualizaciones sin identidad privada. Si todas las neuronas son distintas, guardar multiplicidades puede incrementar el espacio. La lista Lean puede requerir trabajo cuadrático al reagrupar.

## INV-78 · Orden y reanudación

[Canonical.futureVote](../research/INV-78/Canonical.lean) requiere ordenar antes de cada ronda en ambas ramas. La equivalencia de inferencia bajo permutación no implica equivalencia del siguiente ajuste secuencial. Un optimizador con momento necesita conservar el estado adicional.
