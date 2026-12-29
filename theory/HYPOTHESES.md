# Hipótesis Científicas Falsables — CPRN

Cada hipótesis aquí listada tiene **predicción comprobable**, **explicación rival** y **condición explícita de refutación**. Ninguna está confirmada todavía.

---

## CPRN-H001 — Dividendo neto de consolidación en tareas estructuradas *(calibrada con `INV-00.02`)*
- **Enunciado:** Existe una familia no trivial de tareas secuenciales (que combinan procesamiento continuo/rotado con sub-mecanismos algorítmicos compresibles, como el régimen de `INV-00.02` donde la síntesis simbólica cruda solo resuelve `5/20` tareas y ReDo `1/20`) en la que la consolidación certificada de mecanismos aprendidos en $K_t$ genera un dividendo neto positivo de capacidad ($\Delta B > 0$ o ganancia composicional amortizada), permitiendo superar en capacidades útiles por byte total a PackNet (`14,160 B` para 18/20 tareas en `INV-00.02`, con crecimiento lineal de `516 B/tarea` en cabezas/sesgos) y Soft-WSN en secuencias de 50–100 tareas.
- **Explicación rival:** Cualquier ganancia aparente se debe a memoria oculta en $K_t$ o en el enrutador, o a elegir tareas tan simples que la síntesis simbólica directa las resuelve sin red neuronal.
- **Condición de refutación:** Con $B_{\text{total}}$ estrictamente igualado y tareas donde la síntesis simbólica directa sobre entradas crudas resuelve $< 50\%$ de las tareas, CPRN no supera de forma estadísticamente consistente a PackNet/Soft-WSN ni a un híbrido sin reciclaje de pesos activos.
- **Investigaciones:** `INV-01.03`, `INV-14`, `INV-15`.

## CPRN-H002 — Recuperación efectiva de plasticidad al reciclar unidades activas certificadas
- **Enunciado:** Reinicializar subconjuntos de pesos **activos** cuya funcionalidad ha sido sustituida por un programa certificado $p \in K_t$ (cumpliendo no interferencia causal) restaura la plasticidad efectiva de la red (tasa de aprendizaje y precisión en tareas futuras $t+1, \dots, t+k$) al nivel de una red fresca de capacidad equivalente, manteniendo $0\%$ de olvido dentro de los dominios certificados $D_i$.
- **Explicación rival:** El reciclaje de neuronas activas deja restos de curvatura/optimizador o acoplamientos en las capas no retiradas (p. ej., capas de entrada/salida o el enrutador) que siguen induciendo pérdida de plasticidad igual que en una red sin reciclaje.
- **Condición de refutación:** Tras reciclar el $\ge 50\%$ de las unidades activas a lo largo de $\ge 20$ tareas, la velocidad o calidad de aprendizaje de tareas nuevas decae igual que en una red saturada o requiere tanta recalibración del resto de la red que anula la ganancia.
- **Investigaciones:** `INV-05`, `INV-06`, `INV-07`, `INV-12`.

## CPRN-H003 — Necesidad y suficiencia de arquitecturas favorables a la consolidación
- **Enunciado:** En redes densas estándar entrenadas solo con $\mathcal{L}_{\text{tarea}}$, la tasa de consolidación certificada con no interferencia causal colapsa rápidamente al crecer el número de tareas (por superposición y cotas explosivas); en cambio, una arquitectura modular con interfaces estructuradas y entrenamiento orientado a consolidación (`INV-09`, `INV-10`) multiplica significativamente la fracción de mecanismos certificables sin pérdidas inaceptables de precisión en la tarea.
- **Explicación rival:** El sesgo modular/de verificación restringe tanto la expresividad del núcleo plástico que empeora la precisión de la tarea más de lo que compensa el reciclaje (como ocurrió con la penalización ingenua de bucles en NDL `INV-06`).
- **Condición de refutación:** Ningún diseño en `INV-09`/`INV-10` logra simultáneamente (a) una tasa útil de consolidación certificada y (b) precisión competitiva frente a una red estándar en la frontera de Pareto de precisión vs. presupuesto.
- **Investigaciones:** `INV-09`, `INV-10`, `INV-11`.

## CPRN-H004 — Aceleración composicional en tareas posteriores
- **Enunciado:** Permitir que el `Compositional Learner` invoque programas certificados ya almacenados en $K_t$ reduce significativamente los datos y FLOPs necesarios para aprender tareas compuestas posteriores frente a rivales puramente neuronales y mejora la generalización fuera de distribución dentro de los dominios compuestos.
- **Explicación rival:** Aprender a enrutar y componer llamadas a programas simbólicos discretos introduce un problema de búsqueda combinatoria o gradientes no diferenciables tan costoso que resulta más lento que aprender la nueva tarea directamente con pesos neuronales o con LLMs/síntesis directa.
- **Condición de refutación:** El coste total (enrutamiento + aprendizaje de composición) supera al coste de aprender la tarea compuesta en una red neuronal estándar o mediante síntesis simbólica directa.
- **Investigaciones:** `INV-08`, `INV-16`, `INV-17`.

## CPRN-H005 — Viabilidad económica bajo Ley de Amdahl y coste total de verificación *(calibrada con `INV-00.04`)*
- **Enunciado:** Con un `Economic Controller` que solo consolida mecanismos recurrentes, compresibles y con alto uso amortizado en dominios por encima del umbral $f^*$ calculado en `INV-00.04` (IA científica $f^* \approx 31\%$, robótica en borde $f^* \approx 39\%$, flujos auditables/Odoo $f^* \approx 55\%$, cargas estructuradas en LLMs abiertos $f^* \approx 62\%$), el coste acumulado de descubrimiento + compilación + verificación se amortiza dentro del horizonte real $N > N^*$, produciendo una ganancia neta real frente a los mejores rivales ya optimizados.
- **Explicación rival:** El coste de verificación formal, el sobrecoste del enrutador $r_{\text{route}}$ o una fracción consolidable real $f < f^*$ impiden amortizar la consolidación en horizontes realistas (como ya quedó demostrado en `INV-00.04` para tráfico generalista en LLMs frontera con *prompt caching* $3\times$, donde $f^* = 79.6\%$).
- **Condición de refutación:** Incluso en los dominios objetivo con $f > f^*$ y horizontes $N > N^*$, $C_{\text{total}}(\text{CPRN}) \ge C_{\text{total}}(\text{mejor rival})$ a igual calidad.
- **Investigaciones:** `INV-00.04` *(completada)*, `INV-17`, `INV-20`–`INV-25`.
