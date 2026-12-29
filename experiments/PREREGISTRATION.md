# Preregistro Experimental — Fase III (`INV-09`–`INV-13`) y Fase IV (`INV-14`–`INV-19`)

**Fecha de congelación del preregistro:** 2026-12-29 *(escrito ANTES de ejecutar los experimentos de Fase III y Fase IV, cumpliendo la Regla 9 de [AGENTS.md](../AGENTS.md))*.

---

## 1. Experimento A — Ablación de Fase III (`INV-09`–`INV-12`)

**Pregunta:** ¿Aporta ventaja medible el entrenamiento orientado a consolidación (`INV-10`: group-L1 + L1 en pesos + suavidad de intervalo) y el reciclaje activo (`INV-05`–`INV-07`) frente a sus ablaciones?

**Condiciones comparadas (20 tareas secuenciales, semilla de desarrollo `seed=42`, `n_slots=4`, `hidden_dim_per_slot=12`, `eps_cert=0.10`):**
1. `CPRN_Full`: entrenamiento orientado a consolidación ON + reciclaje certificado ON.
2. `CPRN_NoReg`: entrenamiento estándar sin regularización de consolidación + reciclaje certificado ON.
3. `CPRN_NoRecycle`: entrenamiento orientado a consolidación ON + reciclaje OFF (4 ranuras congeladas).

**Predicciones preregistradas (falsables):**
- **P-A1:** `CPRN_NoRecycle` se satura exactamente en 4 tareas resueltas (`4/20`), mientras `CPRN_Full` supera `18/20` tareas con las mismas 4 ranuras físicas.
- **P-A2:** `CPRN_Full` produce programas compilados estrictamente más pequeños en bytes medios que `CPRN_NoReg` (reducción $\ge 15\%$ en bytes de $K_t$) sin perder más de `0.03` de $R^2$ medio.
- **P-A3:** En `CPRN_Full`, tras poner a cero todos los pesos de `PlasticCore`, las tareas consolidadas mantienen `0.000` de olvido.

---

## 2. Experimento B — Comparativa Principal contra SOTA (`INV-14`–`INV-17`)

**Escalas:** 20, 50 y 100 tareas secuenciales ($x \in [-1, 1]^{12}$), donde:
- El $70\%$ de las tareas son leyes algorítmicas primitivas nuevas detrás de una proyección ortogonal continua desconocida $z = R x$ (requieren descubrimiento neuronal).
- El $30\%$ de las tareas (a partir de la tarea 5) son composiciones afines completamente nuevas de tareas previas (evalúan generalización composicional `INV-16`).

**Sistemas competidores (contabilidad estricta en bytes reales $B_{\text{total}}$ y pasos/tiempo real $C_{\text{total}}$):**
1. `Dense_Sequential_Adam`
2. `ReDo_Dormant_Recycling`
3. `PackNet_Frozen_Subnetworks` (backbone compartido + máscaras + cabezas/sesgos por tarea)
4. `SoftWSN_Compressed_Masks` (subredes ganadoras compartidas + compresión tipo Huffman de máscaras + cabezas por tarea)
5. `Direct_Symbolic_Raw_OMP` (síntesis directa sobre entrada cruda $x$ sin descubrimiento neuronal)
6. `CPRN` (`n_slots=4`, `hidden_dim_per_slot=12`, compilador binario exacto + verificador formal + reciclador + aprendiz composicional)

**Predicciones preregistradas (falsables):**
- **P-B1 (Capacidad y olvido a 100 tareas):** `CPRN` resuelve $\ge 90/100$ tareas con `0.000` de olvido en las consolidadas, superando drásticamente a `Dense` ($\le 5/100$), `ReDo` ($\le 5/100$) y `Direct_Symbolic_Raw` ($\le 40/100$).
- **P-B2 (Eficiencia de almacenamiento total $B_{\text{total}}$ a 100 tareas):** `CPRN` requiere **al menos $2\times$ menos bytes totales** que `PackNet` y `SoftWSN` manteniendo $R^2$ final comparable o superior ($R^2 \ge 0.85$), demostrando ventaja real por unidad de recurso total.
- **P-B3 (Generalización composicional y aceleración de aprendizaje):** en el subconjunto de tareas compuestas ($30\%$ de la secuencia), `CPRN` logra $R^2 \ge 0.95$ con reducción significativa de pasos de gradiente totales ($\ge 25\%$ menos pasos que aprender todas desde cero).
- **P-B4 (Aceleración en inferencia sobre lo consolidado):** los programas compilados ejecutan menos FLOPs por evaluación que una pasada densa completa equivalente (reportando la razón exacta de FLOPs y el tiempo de verificación acumulado).

---

## 3. Experimento C — Pruebas Adversariales y Evaluación Ciega (`INV-18` e `INV-19`)

- **P-C1 (Controles negativos del verificador):** $0\%$ de aceptaciones falsas en toda la batería adversarial de programas corruptos genuinos.
- **P-C2 (Ventaja sobre destilación empírica sin verificar):** frente a perturbaciones adversariales de esquina en $[-1, 1]^d$, un control de destilación empírica no verificada excede $\varepsilon$ mientras los programas aceptados por `CPRN` respetan $\sup_{x \in D} |f_S(x) - p(x)| \le \varepsilon$ en el $100\%$ de los casos.
- **P-C3 (Honestidad ante tareas no consolidables):** ante una tarea de alta entropía/no compresible (o exigencia económica inviable), `CPRN` rechaza la consolidación y conserva la tarea en `PlasticCore` sin destruirla.
- **P-C4 (Evaluación ciega independiente, `INV-19`):** congelado el código, ejecutar en una semilla ciega no vista (`seed=7777`, 50 tareas) y verificar que se mantienen P-B1, P-B2 y P-B3 sin ajustar ningún hiperparámetro.

> **Compromiso de honestidad:** cualquier predicción que falle se conservará intacta y se documentará con su causa general.
