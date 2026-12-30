# Preregistro Experimental — `INV-31`: CPRN-X (Reorganización Retrospectiva Certificada y Coste Marginal Negativo $\Delta B_t < 0$)

**Fecha de preregistro:** 2026-12-30 (redactado **antes** de implementar CPRN-X y ejecutar cualquier experimento, conforme a `AGENTS.md` Regla 2.9).  
**Relación con teoría:** [theory/cprn_x_reorganization.md](../../theory/cprn_x_reorganization.md) y [theory/LIMITS.md](../../theory/LIMITS.md).

---

## 1. Hipótesis Centrales

- **H1 (Superación real en saturación a `16 KiB` — `INV-31a` sobre el benchmark `INV-30` de 349 tareas):**
  Combinar aprendizaje adaptativo ($h \in \{0, 2, 4, 8\}$), codificación unificada compacta (`.cprnx`), descubrimiento de abstracciones compartidas y reorganización retrospectiva certificada permite a **CPRN-X (`CERTIFIED-ONLY`)** superar simultáneamente a `CPRN v28` (`206,2` certificadas @ `16 KiB`), a `Compact_Recursive_INT8` de 12 neuronas (`159,2–167,8`) y al rival **`Compact_Recursive_INT8` de 4 neuronas** (`~266` @ `16 KiB`, sin certificar), manteniendo `100 %` de verificación post-recarga, `0` falsas aceptaciones y `disk_bytes + core_bytes <= 16.384 B`.
- **H2 (Prueba definitiva en orden inverso y coste marginal negativo $\Delta B_t < 0$ — `INV-31b`):**
  Cuando una red aprende primero habilidades compuestas complejas sin conocer sus principios comunes (Suite A: 6 transformaciones económicas — *presupuestos, devoluciones, comisiones, descuentos, márgenes, promociones* — más 4 habilidades inéditas; y Suite B: benchmark no lineal por tramos multi-semilla con 5 semillas), y posteriormente recibe experiencias que exponen los principios subyacentes:
  1. CPRN-X descubre autónomamente las abstracciones compartidas **sin acceso a `y_true`, `W_true` ni datos previos** (inspeccionando únicamente programas certificados $P_i \in K_t$).
  2. Reorganiza retrospectivamente las habilidades antiguas sobre esas abstracciones y logra **coste marginal negativo medido en disco ($\Delta B_t < 0$)**, llegando a almacenar **más habilidades en menos bytes totales** que antes de aprender las nuevas experiencias.
  3. El verificador diferencial independiente en dominio continuo (DeepPoly/CROWN + Branch-and-Bound) certifica $\forall i \le t,\ \sup_{x \in D_i}|f_i(x) - P_i(x)| \le \varepsilon_i^{\max}$ con **`0` falsas aceptaciones** en controles negativos y **rollback atómico verificado** cuando se inyecta una refactorización inválida.
  4. Al incorporar habilidades inéditas posteriores, CPRN-X demuestra **transferencia neuronal superior** (menos ejemplos $N$ y menor error que entrenar desde cero y que rivales sin reorganización retrospectiva).
- **H3 (Control negativo de incompresibilidad — confirmación del Teorema X.2):**
  Sobre una secuencia de habilidades funcionalmente independientes e incompresibles, CPRN-X **NO** produce $\Delta B_t < 0$ espurio ni acepta refactorizaciones inválidas: rechaza refactorizaciones sin ahorro neto o con error $> \varepsilon_i^{\max}$ y conserva todas las garantías previas.

---

## 2. Criterios Cuantitativos de Éxito y Falsación

| Experimento | Criterio de Éxito | Criterio de Falsación (si ocurre, reportar abiertamente) |
|---|---|---|
| **`INV-31a` (INV-30 349 tareas @ 16 KiB, 5 semillas)** | `CPRN-X CERTIFIED-ONLY` > `CPRN v28` (`206,2`) en `5/5` semillas, supera o iguala al rival `Compact_Recursive_INT8 (h=4)` (`~266`) en memoria igualada `<= 16.384 B`, `0` FA, `0` drift post-recarga, Kill-Switch `= 0`. | Si `CPRN-X CERTIFIED-ONLY` queda por debajo de `240` o por debajo de `Compact_INT8 (h=4)` en la mayoría de semillas, o incumple `<= 16.384 B` en disco. |
| **`INV-31b-A` (Suite Económica en Orden Inverso, 6 + 3 + 4 habilidades)** | Reorganización retrospectiva reduce $B_{\text{total}}$ en disco con **$\Delta B_t < 0$** (al menos `-25 %` de bytes tras descubrir principios comunes), `10/10` (y `13/13` tras 4 habilidades inéditas) resueltas ($R^2 \ge 0,90$) en **menos bytes totales que las 6 habilidades iniciales independientes**, `0` violaciones de $\varepsilon_i^{\max}$, `0` FA en controles negativos, Kill-Switch colapsa ($R^2 < 0,05$). | Si $\Delta B_t \ge 0$, si alguna habilidad antigua pierde garantía o $R^2$ cae por debajo de `0,85`, o si la abstracción solo funciona usando oráculos. |
| **`INV-31b-B` (Suite No Lineal Multi-Semilla en Orden Inverso, 5 semillas)** | $\Delta B_t < 0$ verificado en **`5/5` semillas**, `0` violaciones de certificación continua, ventaja en memoria total y eficiencia muestral ($N \in \{15, 25, 40, 80\}$) sobre: (1) `Indep_INT8`, (2) `ForwardOnly_CPRN` (sin Ciclo 2), (3) `Compressed_INT8_Pruned` (compresión estática sin abstracción) y (4) `Unverified_Refactor_Rival` (refactorización sin certificación formal). | Si `ForwardOnly_CPRN` o `Compressed_INT8_Pruned` igualan o superan a CPRN-X en bytes y transferencia, o si `Unverified_Refactor_Rival` no sufre deriva/fallos frente a CPRN-X. |
| **`INV-31b-C` (Control de Incompresibilidad, Teorema X.2)** | Sobre 6 tareas independientes aleatorias, `0` refactorizaciones aceptadas que degraden $\varepsilon_i^{\max}$ y $\Delta B_{\text{total}} > 0$ (sin ganancias falsas). | Si se aceptan refactorizaciones inválidas o se reportan ahorros falsos. |

---

## 3. Variables Igualadas y Salvaguardas Anti-Atajos (Regla 3.7)

1. **Barrera neural-only estricta:** ni el compilador ni el motor de descubrimiento de abstracciones (Ciclo 2) reciben `y_true`, `W_true`, fórmulas ni identificadores de dominio. Ciclo 2 solo lee bytes binarios certificados de $K_t$ y los evalúa sobre puntos sintéticos del dominio $D = [-1, 1]^d$.
2. **Contabilidad total exacta ($B_{\text{total}}$):** cada byte de disco (cabecera, pool de abstracciones, tabla de habilidades, IDs de referencia, cotas, certificados y fallbacks) más el núcleo plástico activo `core_bytes` se mide con `os.path.getsize()` real y se exige `actual_disk_bytes + core_bytes <= B_max`.
3. **Contabilidad de cómputo ($C_{\text{total}}$):** se reportan pasos de gradiente, tiempo de entrenamiento, tiempo de compilación/verificación y tiempo de descubrimiento/reorganización por separado.
4. **Kill-Switch obligatorio (`enable_neural_training=False`):** debe colapsar a `0` habilidades resueltas o $R^2 < 0,05$ en todas las suites.
5. **Controles negativos obligatorios en el verificador:** cada verificación de compilación y cada verificación diferencial de reorganización inyecta una corrupción garantizada $> 2\varepsilon_{\max}$ y exige `0` falsas aceptaciones (`0/N`).
6. **Reinicio en frío desde disco:** al final de cada experimento se ponen a cero todos los pesos neuronales activos (`wipe_norm == 0.0`), se guarda el estado a `.cprnx`, se recarga en una instancia virgen y se ejecuta re-verificación independiente completa (`0` disminuciones de cota, `0` desbordamientos de $\varepsilon_{\max}$, `reload_max_diff == 0.0`).
