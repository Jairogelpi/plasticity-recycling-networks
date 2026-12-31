# Plan Maestro Definitivo de CPRN-X: Del 8,8 al 10/10 (`INV-43` a `INV-56`)

**Fecha de congelación del plan:** 2026-12-31  
**Punto de partida:** `INV-01` a `INV-42` (commit `30025ea`, valoración externa `8,6–8,8/10`).  
**Principio rector:** No inventar más arquitecturas accesorias ni repetir pruebas ya superadas; convertir cada problema pendiente en hipótesis falsables con criterios de aceptación fijados **antes** de ejecutar los experimentos, demostrando una ventaja conjunta, medible y reproducible.

---

## 1. Mapa de las 14 Investigaciones Vinculantes (`INV-43` → `INV-56`)

| Fase | ID | Investigación | Peso | Estado objetivo |
|---|---|---|---:|---|
| **I. Fundamentos técnicos** | **`INV-43`** | Integridad científica y protocolo experimental externo | 5 % | Fase actual (`INV-43..51`) |
| **I. Fundamentos técnicos** | **`INV-44`** | Certificación matemática integral (cadena completa red → `.cprnx`) | 12 % | Fase actual (`INV-43..51`) |
| **I. Fundamentos técnicos** | **`INV-45`** | Certificación en espacios complejos y alta dimensión (`8D → 1024D`, politopos/zonotopos) | 6 % | Fase actual (`INV-43..51`) |
| **II. Arquitectura diferencial** | **`INV-46`** | Reorganización retrospectiva adaptativa (controlador económico, `>= +25 %`, `<= 1,20×` cómputo) | 13 % | Fase actual (`INV-43..51`) |
| **II. Arquitectura diferencial** | **`INV-47`** | Descubrimiento verdaderamente autónomo de abstracciones (8 regímenes) | 7 % | Fase actual (`INV-43..51`) |
| **II. Arquitectura diferencial** | **`INV-48`** | Aprendizaje progresivamente más eficiente (`-50 %` datos/FLOPs, `-30 %` tiempo) | 9 % | Fase actual (`INV-43..51`) |
| **III. SOTA y escalabilidad** | **`INV-49`** | Comparación definitiva multi-familia contra el estado del arte | 10 % | Fase actual (`INV-43..51`) |
| **III. SOTA y escalabilidad** | **`INV-50`** | Escalabilidad, saturación y límites (`2k → 10k → 100k → 1M` tareas) | 7 % | Fase actual (`INV-43..51`) |
| **IV. IA moderna** | **`INV-51`** | Transformer autónomo y certificado de extremo a extremo (`>= 99 %` router, `>= 1,5×` E2E) | 6 % | Fase actual (`INV-43..51`) |
| **IV. IA moderna** | **`INV-52`** | Escalado a LLMs relevantes (`1M → 100M → 1B → 7B+` parámetros) | 5 % | Fase siguiente (requiere GPU multi-nodo / Colab Pro+) |
| **V. Utilidad real** | **`INV-53`** | Agentes de IA que aprenden continuamente (`-50 %` tokens/llamadas, `-30 %` coste) | 5 % | Fase siguiente |
| **V. Utilidad real** | **`INV-54`** | Validación industrial real (Odoo producción, IA científica, agentes de programación) | 5 % | Fase siguiente |
| **VI. Ciencia y publicación** | **`INV-55`** | Nuevas leyes científicas de CPRN-X (6 leyes con pruebas, contraejemplos y validación independiente) | 6 % | Fase siguiente |
| **VI. Ciencia y publicación** | **`INV-56`** | Auditoría externa, reproducción independiente (`>= 2` equipos) y publicación | 4 % | Fase siguiente (externa) |

---

## 2. Reglas Vinculantes de Aprobación y Falsación

Cada investigación termina obligatoriamente en uno de estos cuatro estados:
- **`APROBADO`**: todos los criterios primarios preregistrados se cumplen.
- **`PARCIAL`**: resultados positivos relevantes, pero falta al menos un criterio primario.
- **`FALSIFICADO`**: se demuestra que la hipótesis no se cumple en el régimen definido.
- **`INDETERMINADO`**: evidencia estadística o recursos insuficientes para decidir.

Reglas inviolables:
1. Un experimento fallido **nunca** se sustituye retrospectivamente por otro; todo fallo queda registrado en `research/FAILED_EXPERIMENTS_LEDGER.md`.
2. Una mejora de ingeniería no se declara automáticamente conocimiento científico nuevo.
3. Un ahorro de memoria no cuenta como ventaja global si dispara el coste computacional.
4. Una equivalencia certificada respecto a una red no garantiza que la red original sea exacta respecto al mundo real.
5. Superar únicamente a competidores débiles no demuestra superioridad frente al SOTA.
6. Todos los resultados principales incluyen incertidumbre estadística (IC95 / múltiples semillas).
7. Los casos de éxito se separan explícitamente de los límites fundamentales de aplicabilidad.
8. **Orden obligatorio de ejecución:** no escalar a modelos masivos sin haber cerrado antes los fundamentos matemáticos (`INV-43`–`INV-45`) y la rentabilidad computacional del Ciclo 2 (`INV-46`–`INV-48`).
9. Ninguna nota ponderada agregada puede compensar un fallo crítico de certificación, originalidad o superioridad experimental.

---

## 3. Criterios Detallados por Investigación (`INV-43` a `INV-56`)

### Fase I — Fundamentos técnicos
- **`INV-43` (Integridad científica):** evaluador externo separado del motor CPRN-X; splits train/val/blind-test con `0` fugas; registro inmutable con hash criptográfico; contabilidad común de memoria/RAM/cómputo; mínimo 10 semillas en experimentos principales; registro permanente de fallos; reproducción automatizada.
- **`INV-44` (Certificación matemática integral):** cerrar la cadena de confianza completa desde los pesos neuronales originales hasta los bytes ejecutables `.cprnx` sin confiar en cotas directas no verificadas del motor; aritmética exacta $\mathbb{Q}$ de equivalencia directa; `>= 10.000` casos adversariales con `0` falsas aceptaciones; `1.000` reorganizaciones sucesivas sin violaciones; `100 %` de certificados manipulados rechazados; verificación independiente desde disco.
- **`INV-45` (Certificación multidimensional):** certificación sobre politopos y zonotopos adaptados estrictamente a datos de entrenamiento (sin tocar test), detector de entradas fuera de dominio (OOD) con abstención (`0` certificaciones fuera de $Z$), reducción `>= 50 %` de holgura de cotas, reorganización de `>= 80 %` de casos reorganizables según referencia exacta, **ahorro neto de memoria en Digits 8D y ERP 8D (UCI Online Retail)** frente a CPRN sin Ciclo 2, y validación en `8D`, `32D`, `128D`, `768D` y `1024D`.

### Fase II — Arquitectura diferencial
- **`INV-46` (Reorganización retrospectiva adaptativa):** controlador económico autónomo (`0` disparadores dependientes del benchmark) que balancea memoria recuperable, coste de descubrimiento/certificación, riesgo de saturación y valor futuro: **`>= +25 %`** más tareas certificadas que `ForwardOnly`, **`>= 6.000 B`** recuperados en `INV-42`, coste computacional relativo **`<= 1,20×`**, pérdida media antigua **`<= 0,002`**, beneficio en `>= 90 %` de corridas con estructura compartida.
- **`INV-47` (Descubrimiento autónomo de abstracciones):** 8 regímenes (lineales, no lineales, dinámicos con memoria, algoritmos condicionales/bucles, composiciones heterogéneas, abstracciones latentes desconocidas, aleatorios incompresibles, redes entrenadas independientemente): `>= 90 %` abstracciones recuperadas por equivalencia funcional, `<= 5 %` espurias, `>= 50 %` reducción almacenamiento, `>= 90 %` composiciones inéditas, `0` acceso a fórmulas, ablación causal positiva.
- **`INV-48` (Aprendizaje progresivamente más eficiente):** `>= 50 %` menos ejemplos a igual precisión, `>= 50 %` menos FLOPs, `>= 30 %` menos tiempo total, transferencia positiva estadísticamente significativa (10 semillas), detección y acotación de transferencia negativa, `>= 20 %` ahorro frente a reutilizar sin reorganización, `0` incumplimientos de contratos.

### Fase III — SOTA y escalabilidad
- **`INV-49` (Competición definitiva contra el SOTA):** familias completas (PackNet, Continual Backprop, Experience Replay, WSN, MoCL, Stitch oficial, regresión simbólica, INT8/INT4/Poda/SVD, LightGBM, RandomForest, MLP) con igualdad de presupuesto y contabilidad total: `>= 2×` capacidades a igual presupuesto, `>= 2×` menos memoria a igual rendimiento, `>= 30 %` menos coste de ciclo de vida, `>= 1,5×` velocidad de aprendizaje, calidad igual o superior, intervalos de confianza.
- **`INV-50` (Escalabilidad y saturación):** `2.000 → 10.000 → 100.000 → 1.000.000` tareas midiendo disco, RAM pico, coste aprendizaje, coste certificación/habilidad, latencia reorganización/inferencia, saturación, recuperación y comportamiento en tareas incompresibles; mantener `>= +50 %` capacidades/recurso en regímenes escalables sin explosión de enrutamiento ni certificación.

### Fase IV — IA moderna
- **`INV-51` (Transformer autónomo y certificado):** enrutador integrado en inferencia (`>= 99 %` en dominios objetivo, `<= 1 %` FA OOD), degradación PPL `<= 1 %`, retención `>= 99 %`, memoria total (incl. atención, MLP, embeddings, enrutador, certificados, respaldos) `>= 2×` menos que el rival, aceleración extremo a extremo `>= 1,5×` (incl. enrutador + atención + KV-cache + decodificación), `100 %` verificación en proceso limpio desde disco, dominio manual excluido.
- **`INV-52` (LLM a escala relevante):** escalera `1M → 100M → 1B → 7B+` en benchmarks externos con `-30 %` coste adaptación continua y `-50 %` almacenamiento incremental.

### Fases V y VI — Industria, leyes y publicación externa
- **`INV-53` (Agentes continuos):** `-50 %` tokens y llamadas en tareas reutilizables, `-30 %` coste y latencia, `0` regresiones.
- **`INV-54` (Validación industrial real):** Odoo real, IA científica y agentes de programación.
- **`INV-55` (Leyes científicas):** 6 leyes matemáticas con predicciones falsables, experimentos independientes y contraejemplos.
- **`INV-56` (Reproducción externa y publicación):** auditoría matemática y confirmación por `>= 2` equipos externos independientes.
