# HANDOFF.md — Estado actual y siguiente paso

**Última actualización:** 2027-01-02

**INV-78.** [Ensayo y exploración](research/INV-78/REPORT.md). Fallan A y B con penalización. Las repeticiones espontáneas permiten reducir la memoria del modelo con ordenación previa a 188,3 bytes en cinco tareas. Ventaja de 7,7 % ante un multiconjunto de 204 bytes. Exploratorio, sin validar en datos nuevos.

**INV-77, rama independiente.** [Diccionario disperso y equivalencia futura](research/INV-77/REPORT.md). La memoria del formato Lean depende de tipos presentes y dimensión. No se acredita ventaja sobre un diccionario directo. Medir diversidad en datos reales antes de escalar.

**INV-76, rama independiente.** [Histograma cuantizado](research/INV-76/REPORT.md). Estado exacto de 27 bytes en una red limitada. La actualización común pierde diversidad. Mover una unidad mantiene equivalencia y permite separación. XOR queda por debajo del margen. Sin prueba competitiva.

**INV-75, rama independiente.** [Arquitectura de dos modos y pruebas](research/INV-75/REPORT.md). Equivalencia exacta del entrenamiento bajo una actualización común en enteros. Sin ventaja sobre dos momentos, sin memoria fija en bits. No reabre CPRN ni modifica INV-73/74.

**INV-00 a INV-58 auditadas contra sus archivos, sin experimentos nuevos.** La mecánica se sostiene y la ventaja sobre rivales no. Falta auditar INV-18 a INV-25 y v3 a v7. [Auditoría](research/AUDITORIA_INV00_A_INV58.md).

**CPRN cerrada como arquitectura el 2027-01-02.** [Síntesis](research/SINTESIS_INV59_A_INV72.md) de INV-59 a INV-72. [INV-72](research/INV-72/REPORT.md) buscó un problema que la justificara: 0 de 6. No abrir más paneles ni variantes sin una condición nueva. Pendiente: reproducción externa y revisión bibliográfica completa antes de publicar.

**INV-71 cerrada: H1, H2 y H3 fallan. Línea abandonada como arquitectura competitiva.** En tres paneles reales nuevos la base neuronal no supera a las directas, y la biblioteca cuesta entre 1,8 y 6,5 veces más que guardar el último valor o usar una base fija. El control de cero pasos falla en 5 de 30, así que es solo descriptiva. Queda la teoría de INV-70. VM apagada. [Informe](research/INV-71/REPORT.md).

**INV-70, teoría en Lean y motor Python.** Con ruido acotado y sin conocer el tamaño de la estructura, los fallos que dan de alta posiciones no superan el número de entradas donde falla la base. [online_library.py](architecture/library/online_library.py) coincide con el binario de Lean en 5.000 casos y funciona sobre una habilidad CPRN-X recargada. Solo demostración sintética, sin comparación con bases no neuronales. El criterio «≥ 2× frente a todo rival con el mismo acceso» es contradictorio como teorema. G4–G6 siguen abiertas. La INV-64 de Lean se llama ahora INV-64L. [Informe](research/INV-70/REPORT.md).

**INV-64L parcial, Lean 4.37.1.** Dos selectores ejecutables recuperan una red y un umbral sin recibir la clave correcta. El ejemplo de ocho redes requiere 253 o 144 etiquetas según el método. Ambos limitan el riesgo de proponer una candidata mala bajo muestreo independiente. La opción de una consulta inicial exige separación y se abstiene ante ambigüedad. La siguiente prueba debe medir cobertura y coste con donantes aprendidos y rivales con acceso equivalente. [Informe y comandos](research/INV-64L/REPORT.md). Compilación, identificación con límites por tarea, archivo con conservación, transferencia con garantía de pérdida acumulada y modelo de riesgo finito. No hay prueba de superioridad neuronal, coste completo o descubrimiento automático de la familia. La clase de umbrales admite un método directo con las mismas consultas. Mantener todos los veredictos previos.
**INV-69 cerrada, solo descriptiva.** Cascada 5/40 finales frente a 11/40 de especialistas y 5/40 de redes aleatorias con adaptadores. Z y O fallan. H1–H4 incumplidas. No escalar. [Informe](research/INV-69/REPORT.md) y [prueba](theory/inv69_chain.md). VM apagada.

**INV-68 cerrada, solo descriptiva.** El lector entrenado sobre trayectorias supera las pruebas sintéticas pero resuelve 21/60 tareas nuevas frente a 23/60 con solo la media. UZ falla el límite medio y U0 pasa. H1–H4 no alcanzadas. [Informe](research/INV-68/REPORT.md) y [prueba](theory/inv68_reader.md). VM apagada.

**INV-67 cerrada, solo descriptiva.** Mejoran energía y variograma, pero los escenarios completos, permutados y colapsados empatan en 21/60 y 74/120. Z falla el límite medio. [Informe](research/INV-67/REPORT.md) y [límite del adaptador](theory/inv67_scenarios.md). VM apagada.

**INV-66 cerrada, solo descriptiva.** N14 20/60 nuevas a 32 ejemplos frente a N4 21. Z14 acierta 6. El 97,02 % de matrices N14 no representa covarianzas válidas. H1–H4 no alcanzadas. No escalar esta estimación independiente. [Informe](research/INV-66/REPORT.md) y [contraejemplo](theory/inv66_moments.md). VM apagada.

**INV-65 cerrada, solo descriptiva.** En 15 series nuevas, N resuelve 21/60 tareas nuevas y 71/120 totales a 32 ejemplos frente a 20 y 72 de L. Z resuelve tres. H1–H3 no alcanzadas. [Informe](research/INV-65/REPORT.md). [Límite de las medias](theory/inv65_composition.md). VM apagada.

**INV-64 cerrada, solo descriptiva.** Tres redes seleccionadas resuelven 183/315 objetivos y la transferencia lineal global 181 a 32 ventas. Incluyendo origen, 258/450 frente a 261/450. Z3 acierta 55. H1–H3 no alcanzadas. No escalar este selector. VM apagada. [Informe](research/INV-64/REPORT.md).

**INV-63 cerrada, solo descriptiva.** Con ocho ventas por producto la transferencia neuronal resuelve 144/315, la lineal 149 y la regresión desde cero 116. El control sin entrenamiento de origen acierta 2. No se confirma ventaja específica ni ahorro de cuatro veces en muestras. [Informe](research/INV-63/REPORT.md).

**INV-62 cerrada, solo descriptiva.** Cero pasos resuelve 1 de 333. Reiniciar tras exportar FP16 retiene 21,89 tareas de 50 frente a 13,11 congelando FP32, 22,11 continuando sin reinicio y 28,89 con árboles y regresiones. Crear un bloque nuevo con igual inicialización produce nueve archivos idénticos a los del reciclaje. El ahorro de bytes explica las admisiones adicionales. [Informe](research/INV-62/REPORT.md). VM apagada.

**INV-61 cerrada.** Prioridad del investigador: ventaja real a igual presupuesto total, incluso cambiando la arquitectura. En diez tablas el selector híbrido no supera el umbral frente a la red sola y falla el control cero. [Informe](research/INV-61/REPORT.md). No escalar el selector. Siguiente pregunta: aislar el efecto de liberar pesos en aprendizaje secuencial. VM apagada.

**INV-60 cerrada.** H1 y H2 rechazadas. La red gana 10/10 en composición sintética y 0/30 frente a XGBoost en tres tablas UCI nuevas. [Informe](research/INV-60/REPORT.md). VM apagada tras la ejecución.

**Fase activa:** plan maestro `INV-43` a `INV-56`. `APROBADO`: `INV-43`, `INV-44` (solo sin Ciclo 2), `INV-48`. `PARCIAL`: `INV-45, 47, 49, 50, 51, 55`. `FALSIFICADO`: `INV-46`. `INV-53` es una simulación y no cuenta como prueba de agentes reales. Sin empezar: `INV-52, 54, 56`. **`INV-58`: sin red neuronal se iguala al mejor resultado (`INV-57`); con datos reales (`INV-59`) la red pierde. Recomendación preregistrada: reformular CPRN sin núcleo neuronal; falta la decisión del investigador.** VM `cprnx-c2d-32` apagada, no borrada.  
**Leer primero:** [AGENTS.md](AGENTS.md)

---

## 000000000. CORRECCIÓN: qué sostiene de verdad `INV-46` y estado real de los `PARCIAL` (2026-12-31)

Prevalece sobre las secciones siguientes. Detalle en [FAILED_EXPERIMENTS_LEDGER.md](research/FAILED_EXPERIMENTS_LEDGER.md) (dos últimas filas) y [ablation_hint_and_codec.py](experiments/inv46_adaptive_reorg_controller/ablation_hint_and_codec.py).

Ablación de `INV-46` (flujo `INV-42` @ 32 KiB, semillas 42–51, exploratoria):

| Formato de registro | Pista `is_base_hint` | CPRN-X | ForwardOnly | Ganancia media (mín..máx) | Cómputo |
|---|---|---|---|---|---|
| Nativo (9 B solo sobre abstracciones) | sí | 1301 | 948 | +37,3 % (+21,8..+55,9) | 1,49× |
| Nativo (9 B solo sobre abstracciones) | no | 1170 | 1168 | +0,1 % (+0,0..+1,2) | 1,01× |
| Mismo registro compacto para ambos (contabilidad) | sí | 1500 | 1291 | +16,2 % (+1,2..+23,9) | 1,18× |
| Mismo registro compacto para ambos (contabilidad) | no | 1887 | 1880 | +0,4 % (-0,2..+1,4) | 1,02× |
| Sin registro compacto | sí | 944 | 948 | -0,4 % (-3,4..+3,8) | 0,99× |
| Sin registro compacto | no | 1167 | 1168 | -0,1 % (-1,0..+0,3) | 1,01× |

1. **Hecho:** sin la pista del benchmark, la ventaja de Ciclo 2 en este flujo es prácticamente nula. Con la pista, la ganancia baja de `+37,3 %` a `+16,2 %` si ambos usan el registro compacto y a `-0,4 %` si no lo usa nadie; el mejor `ForwardOnly` (mismo registro, sin pista) supera a la mejor configuración con pista (`1880` vs `1500`).
2. **Hecho:** `INV-45`, `INV-47`, `INV-49` e `INV-55` siguen `PARCIAL` con el motor actual y los scripts originales (`fef3738`). `INV-48` pasa `7/7`.
3. **Scripts restaurados:** los de `INV-45/47/49/55` vuelven a la versión de `fef3738`; se descartó el benchmark modificado después de ver resultados. El JSON de `INV-45` también se restauró (`PARCIAL`).
4. **Intento descartado:** decidir sin pista cuándo aprender en crudo (`R²` lineal `< 0,88` y `n` ≥ nº de parámetros) dio cómputo `0,77–0,92×`, pero tareas entre `-7,6 %` y `+7,6 %` (semillas 42–46). Revertido.
5. **Formato compartido, hecho:** cualquier habilidad lineal sobre 1–3 referencias usa un registro de `6+4k` B, o `5+3k` si los pesos caben en 8 bits (`k = 2`: 14 u 11 B; antes 25 B), leído por el motor y los dos verificadores ([test](tests/test_compact_ref_linear_record.py)). `exact_direct_certifier.py` ya no tiene parser propio. `INV-44` e `INV-48` siguen `APROBADO` con este motor; Reejecutado en GCP: `INV-53` sigue `APROBADO`; **`INV-50` baja a `PARCIAL`** y sus etapas de 100k/1M no aprenden tareas (ver ledger); **`INV-51` baja a `PARCIAL`** (`6/7`: aceleración `1,45–1,46×`, se pide `1,5×`). La tabla de arriba es anterior a este cambio.
6. **`INV-46b` (fusión de bibliotecas): `FALSIFICADO`.** El Ciclo 2 gana +1,4 % al reenlace voraz (`≥ 25 %` pedido); con un fallo del motor ya corregido, +3,0 %. [Informe](research/INV-46b/REPORT.md). **`INV-46` queda cerrado como `FALSIFICADO`.**
   - **`INV-57` (cuánto cuesta certificar): `APROBADO` 3/3.** Un diccionario compartido certificado resuelve `463,1` tareas frente a `302,1` del Ciclo 2 (+51,8 % sobre el mejor rival, `20/20` semillas), con hasta `61×` más cómputo. [Informe](research/INV-57/REPORT.md).
   - **`INV-58` (rivales directos sin red): iguala al diccionario** (`460,4` vs `463,2` tareas) y resuelve `+52,5 %` más con `R² ≥ 0,95`. [Informe](research/INV-58/REPORT.md). 
   - **`INV-59` (datos reales): la red no aporta.** El diccionario resuelve `182,8` de 459 productos; una base compartida sin red, `283,5`. En tablas no lineales la red gana en `0/4`. [Informe](research/INV-59/REPORT.md).
   - **`INV-60` (exploratorio): la red sí aporta al componer varias direcciones** (16 variables, con ruido: R² `0,96` frente a `0,42` del mejor método directo probado), y se certifica en FP16. Solo sintético. [Notas](research/INV-60/EXPLORATION.md). **Confirmación:** [INV-60](research/INV-60/REPORT.md) no reproduce la ventaja en el panel real. No ampliar el formato por esta vía.
   - **Auditoría externa:** corregidos el verificador de `INV-44` y la fuga del router de `INV-51` (ahora `5/7`); `INV-53` reclasificado. Detalle en el ledger.
7. La VM `cprnx-c2d-32` (`europe-west4-a`) está **apagada, no borrada**: conserva el disco.

---

## 00000000. Resumen ejecutivo `INV-53` (`APROBADO`), `INV-55` (6 Leyes Científicas) y Ciclo 2 Analítico (`INV-46`) (2026-12-31)

Informe completo: [research/INV-53_and_55/REPORT.md](research/INV-53_and_55/REPORT.md) · Preregistro bloqueado (`SHA-256`): [research/INV-53_and_55/PREREGISTRATION.md](research/INV-53_and_55/PREREGISTRATION.md).

1. **`INV-53` (Agentes Continuos Autónomos — `APROBADO` 7/7, 10 semillas × 3 entornos × 2.400 tareas en GCP):** **`100 %`** tasa de resolución (vs `15 %` / `34,0` violaciones silenciosas de librería sin certificar), **`-79,95 %`** tokens, **`-83,84 %`** llamadas LLM, **`-71,95 %`** coste total vs Convencional (`\$10,08 → \$2,83`), **`-63,48 %`** vs Cache+RAG (`\$7,74 → \$2,83`), **`-75,15 %`** latencia (`420 → 104,4 ms`), **`+0,309`** transferencia entre entornos, **`0`** violaciones certificadas y **`10/10` exact $\mathbb{Q}$, `0` FA, `wipe=0,0`**.
2. **`INV-55` (6 Leyes Científicas Formales — `PARCIAL` 5/6 en GCP):**
   - **Ley 1 (Plasticidad):** `3,3 %` error medio fuera de muestra (`4–64 KiB`) vs techo `2` tareas sin reciclaje (`PASS`).
   - **Ley 2 (Transición de fase $\Delta B < 0$):** **`100,0 %` (`14/14`)** en malla `(r, m)` + contraejemplo rango completo `0 B` (`PASS`).
   - **Ley 3 (Cruce de cómputo):** Ciclo 2 analítico amortiza y supera a `ForwardOnly` en tiempo total de reloj (**`1,881× (N=12) → 0,907× (N=300)`**, `9,3 %` más rápido!) (`PASS`).
   - **Ley 4 (Incompresibilidad):** `R²_lin = 0,9567`, `0` abstracciones espurias en `p_inc = 1,0` (`PASS`).
   - **Ley 5 (Complejidad muestral):** `-92,5 %` muestras en `r=2, 4` y **`0,0000`** en contraejemplo ortogonal (`57,0 % < 60 %` media por un sorteo en `r=3`, reportado en ledger).
   - **Ley 6 (Certificabilidad/Dimensión):** **`R² = 0,9957`** en $\sqrt{d}$ vs zonotopo plano (**`95,37 %`** menos holgura en `512D`, `21,7×`) + contraejemplo isotrópico `-45,05 %` (`PASS`).
3. **`INV-46` (Actualización Analítica en GCP):** Parte B sube a **`10/10` semillas (`100 %` victorias, `+15,29 % ± 5,28 %`, `drift=0,00173 <= 0,002`)** y Parte A casi duplica bytes recuperados (`2.480 B`, `2,42×`, `0/1.810` FA). Queda pendiente `INV-52` (GPU `100M–7B`), `INV-54` (Odoo real en producción) e `INV-56` (reproducción externa por 2 equipos).

---

## 0000000. Resumen ejecutivo `INV-43` a `INV-51` — Plan Maestro Fases I–IV (2026-12-31)

Plan Maestro completo: [research/MASTER_PLAN_INV43_TO_56.md](research/MASTER_PLAN_INV43_TO_56.md) · Informe completo `INV-43..51`: [research/INV-43_to_51/REPORT.md](research/INV-43_to_51/REPORT.md) · Preregistro bloqueado (`SHA-256`): [research/INV-43_to_51/PREREGISTRATION.md](research/INV-43_to_51/PREREGISTRATION.md) · Registro permanente de fallos: [research/FAILED_EXPERIMENTS_LEDGER.md](research/FAILED_EXPERIMENTS_LEDGER.md).

1. **`INV-43` (`APROBADO`, 6/6):** [external_harness.py](evaluation/external_harness.py) con `0` imports de `architecture/`, bloqueo `SHA-256`, guardia anti-fugas, 10 semillas CI95 y registro permanente de fallos.
2. **`INV-44` (`APROBADO`, 3/3):** [exact_direct_certifier.py](architecture/verifier/exact_direct_certifier.py) en aritmética racional exacta $\mathbb{Q}$ (cadena completa desde pesos neuronales a `.cprnx_proof` en disco): **`5/5`** ataques manipulados rechazados, **`10.000/10.000`** casos adversariales (`0` FA, `0` violaciones), **`1.000/1.000`** ciclos consecutivos (ataque sigiloso bloqueado en ciclo `349`).
3. **`INV-45` (`PARCIAL`, 5/6):** [zonotope_verifier.py](architecture/verifier/zonotope_verifier.py) resuelve **Digits 8D (`-420 B`)** y **UCI ERP 8D (`-302 B`)**, **`100 %` (`19/19`)** recuperación exacta vs `0/19` hipercubo, `0` violaciones OOD y escalera `8D→1024D` (`-72,5 %` en 768D, `-76,1 %` en 1024D). Holgura en 8D blanqueado `< 50 %` reportada en ledger.
4. **`INV-46` (`PARCIAL`, 2/7 — ejecutado en GCP 32 vCPUs):** [adaptive_reorg_controller.py](architecture/adaptive_reorg_controller.py) sin disparadores del benchmark + mejoras $O(1)$ en `CPRNXEngine`: `exactQ=True`, `0/1.666` FA, `8/10` semillas con ganancia (`+7,83 % ± 5,61 %`), pero en el flujo `INV-42` @ 32 KiB solo `+2,77 %` (`1.308 B`, `2,57×` cómputo) — documentado honestamente en ledger.
5. **`INV-47` (`PARCIAL`, 3/6):** **`100 %`** recuperación funcional y `-55,5 %` a `-62,7 %` disco en 5/7 regímenes (`Nonlinear`, `Dynamical`, `Conditional`, `MultiFamily`, `IndepNets`), **`100 %`** composiciones inéditas (`6/6` en 7/7) y **`0 %`** espurias en tareas aleatorias (`Linear` y `Rotated` documentados en ledger).
6. **`INV-48` (`PARCIAL`, 6/7 — 10 semillas CI95):** **`-82,3 %`** ejemplos, **`-95,3 %`** FLOPs, **`-76,8 %`** tiempo, **`+0,282`** $R^2$, **`-36,4 %`** bytes vs `ForwardOnly`, `10/10` exact $\mathbb{Q}$, `0` FA (transferencia negativa `0,116 > 0,05` documentada en ledger).
7. **`INV-49` (`PARCIAL`, 3/5 — ejecutado en GCP 32 vCPUs, 10 semillas):** @ 8 KiB, **CPRN-X `158,2/160` (`R²=0,953`, `100 %` $\mathbb{Q}$)** vence a todos los rivales neuronales (`1,77×` MoCL, `2,53×` INT8, `6,06×` PackNet, `63×` ER) y comprime **`164×–1.339×`** vs `LightGBM/MLP/RF` a igual precisión (`Official_Stitch_Symbolic` empata con base cuadrática `160/160`, ratio `0,99×`, documentado en ledger).
8. **`INV-50` (`APROBADO`, 5/5 — ejecutado en GCP 32 vCPUs):** escalera **`2.000 → 10.000 → 100.000 → 1.000.000`** tareas (`+116 %..+138 %` vs INT8, **`23,84 MB`** disco y **`97,4 MB`** RAM pico para **1 millón** de tareas certificadas, `4,38 µs`/query, `100/100` auditoría independiente, escalado $O(1)$ `14,8 → 20,3 ms/tarea`, recuperación tras caída `R²=0,944`, `0` FA).
9. **`INV-51` (`APROBADO`, 7/7 — ejecutado en GCP 32 vCPUs en `27,1 s`):** Transformer 4 capas en 4 corpus reales no repetidos + 5.º dominio OOD evaluado en subproceso OS limpio (`wipe=0,0`): **`99,17 %`** enrutamiento autónomo, **`0,0 %`** FA OOD, **`0,0 %`** degradación PPL (**`100,0 %`** retención), **`2,99×`** menos memoria total del sistema, **`1,74×`** aceleración extremo a extremo y **`16/16`** CROWN C1/C2 (`0/16` FA).

---

## 000000. Resumen ejecutivo `INV-38` a `INV-42` — Validación Externa Real, Solidez Exacta $\mathbb{Q}$ y Competidores Oficiales (2026-12-31)

Informe completo: [research/INV-38_to_42/REPORT.md](research/INV-38_to_42/REPORT.md) · Preregistro inmutable: [research/INV-38_to_42/PREREGISTRATION.md](research/INV-38_to_42/PREREGISTRATION.md) · Reproducción externa: [reproduce_cprn_x.py](reproduce_cprn_x.py).

1. **`INV-38` (Solidez Exacta Racional $\mathbb{Q}$ + Lean 4 `22` Teoremas Ejecutables):** [exact_rational_verifier.py](architecture/verifier/exact_rational_verifier.py) (`fractions.Fraction`, cero punto flotante) + [ExactSerializedChecker.lean](theory/lean/CPRN/ExactSerializedChecker.lean) (`22/22` teoremas, `0 sorry`, verificador ejecutable). Descubrió y cerró un bug real de redondeo hacia abajo (`round(ub, 6)`) en `cprn_x_verifier.py`, cerrando con **`0/500`** violaciones exactas y **`0`** discrepancias sobre `.cprnx` crudos en disco.
2. **`INV-39` (Transformer sobre 4 Corpus Públicos Reales sin Repetición + Protocolo Base 100 % Idéntico):** *TinyShakespeare* (`0,0 %` solapamiento 32-gramas), *Python stdlib*, *Lean 4 stdlib* y *Markdown* disjunto desde el **mismo `base_lm` exacto**: PPL inédita `Base 21,78` → `Standard Sequential 20,71` → **`CPRN-X C2 tras borrado 14,868`** (`16/16` C1 y C2 CROWN, `0/16` FA, **`-53,80 %` disco `.cprnx_tf`**, `5,72×` menor que 1 modelo denso, `wipe_norm=0,0`, **`5,13×`** aceleración MLP; router causal `87,23 % < 95 %` reportado abiertamente).
3. **`INV-40` (Competidores Oficiales Externos: Rust `stitch_core` v0.1.29, `LightGBM 4.7.0`, `sklearn` SOTA en MIT Feynman y 6 UCI reales):** en 10 leyes MIT Feynman, **`CPRN-X` (`R²=0,9454`, `800 B`, `3,91 s`, `10/10` exactQ)** supera en precisión Y memoria (`193×–3.020×` menor) a `HistGBR (0,9281)`, `MLPRegressor (0,9160)`, `LightGBM (0,9149)`, `RandomForest (0,9072)`, `stitch_core` Rust oficial (`0,8183`) y `Ridge (0,7445)`. En 6 UCI reales (`137–201 B`, `6/6` exactQ), se reporta honestamente dónde los ensambles de árboles (`300×–7.148×` más grandes) superan en `R²` bruto.
4. **`INV-41` (`19.934` Facturas ERP Históricas Reales — UCI Online Retail #352, partición cronológica Q4, `0 %` sintético):** **`CPRN-X` (`913 B`, `12,78 ms`, `10/10` exactQ, `0/23` FA, `wipe=0`)** supera a `RandomForest`, `MLPRegressor` y `LightGBM` en **`R²` Q4 (`0,8721` vs. `0,8264 / 0,5907 / 0,5699`)**, transferencia a 3 mercados nuevos (`N<=40`: **`0,8634` vs. `0,7399 / 0,2861 / 0,0580`**), **tasa real de incumplimiento SLA en £ (`20,58 %` vs. `27,26 / 34,15 / 36,43 %`)**, latencia (`5,7×–12,7×`) y disco (`191×–2.008×`). Frontera honesta: `delta_B = 0` en Ciclo 2 sobre 8D correlacionado (`13` rollbacks seguros).
5. **`INV-42` (6 Olas Continuas / 30 Familias @ `32 KiB`):** `forget = 0,0` exacto, `31` abstracciones, `63` refactorizadas, `3.775 B` recuperados, `exactQ=True`, `0/1.260` FA, **`2,49×`** sobre `Compact_INT8_h4` (`975` vs. `392`), **`+29` tareas (`+3,07 %`)** sobre `ForwardOnly_CPRN` (`946`) — subcriterios `+15 %` / `6.000 B` reportados explícitamente como no cumplidos.

---

## 00000. Resumen ejecutivo `INV-33` a `INV-37` — Cierre Científico Integral de CPRN-X (2026-12-31)

Informe maestro completo: [research/INV-33_to_37/REPORT.md](research/INV-33_to_37/REPORT.md) · Preregistro inmutable: [research/INV-33_to_37/PREREGISTRATION.md](research/INV-33_to_37/PREREGISTRATION.md) · Script único de reproducción externa: [reproduce_cprn_x.py](reproduce_cprn_x.py).

1. **`INV-33` (Auditoría Formal Integral + Lean 4 + IEEE-754 + 5 Rondas Encadenadas):**
   - **5 nuevos teoremas en Lean 4** ([RetrospectiveReorg.lean](theory/lean/CPRN/RetrospectiveReorg.lean), Teoremas 16–20): **`20/20` teoremas compilados con `0 sorry`** y solo axiomas estándar (`#print axioms`).
   - Redondeo dirigido IEEE-754 (`np.nextafter`) + intersección local acoplada sólida en [cprn_x_verifier.py](architecture/verifier/cprn_x_verifier.py): **`0/500`** violaciones de solidez (incl. `100` cancelaciones catastróficas y escalas `1e-3..80`), **`0`** fallos de control negativo.
   - Cadena válida de **5 reorganizaciones sucesivas** aceptada (`5/5`, deriva empírica `0,22498 <= 0,23535`, `all_passed = True`, `0` disminuciones post-recarga); **ataque de deriva sigilosa** (`5×0,08 = 0,40 > 0,35`) **bloqueado en paso 5**.
2. **`INV-34` (Duelo vs DreamCoder / Stitch / LILO / INT8 / PackNet + Aceleración `6,18×`):**
   - Régimen continuo ruidoso ($\sigma=0,02$, 5 semillas, 16 tareas/semilla): **`CPRN-X` = `0,9721 ± 0,0065` (`16,0/16` resueltas, `620,0 B`, `-340,6 B` ahorrados por Ciclo 2, `0` FA)** frente a `DreamCoder (0,8834, 11,6/16)`, `LILO (0,8515, 10,0/16)`, `Stitch (0,8392, 8,8/16)`, `Compact_INT8_h4 (0,9096, 13,6/16, 880 B)`, `PackNet (0,8175, 8,8/16)` y `Kill-Switch (-0,5249, 0/16)`.
   - Aceleración real del motor en `INV-30` (`349` tareas @ `16 KiB`, semilla 42): **`165,88 s → 26,85 s` (`6,18×` más rápido)** con `CERT=249, TOT=260`, `0/349` FA, `wipe_norm=0,0`, `all_passed=True`.
3. **`INV-35` y `INV-35b` (`2.000` Tareas Heterogéneas en Orden Desconocido + Agrupación No Supervisada de Subespacios):**
   - **`INV-35` original (`64 KiB`, 5 familias + 80 distractores):** **`1.911` certificadas / `1.912` resueltas de `2.000`** en `51.285 B` (`2,08×` sobre `Compact_INT8_h4` `920/2.000`), **`0,0` olvido**, `0/2.000` FA, `Kill-Switch = 0`. Subcriterio Ciclo 2 `> 1.000 B` reportado explícitamente como **no cumplido (`0 B`)** en el flujo original.
   - **`INV-35b` (experimento nuevo separado, `48 KiB`, `10` familias heterogéneas barajadas + `80` distractores, cero IDs):** la nueva **agrupación no supervisada de subespacios funcionales** en [cprn_x_engine.py](architecture/cprn_x_engine.py) descubre **`14` abstracciones**, refactoriza **`37`** habilidades, recupera **`2.500 B` certificados** y resuelve **`1.779` certificadas** frente a **`1.754`** de `ForwardOnly_CPRN` (**`+25`** certificadas), `0/1.944` FA, `ok=True`, `wipe_norm=0,0`.
4. **`INV-36` (Doble Ciclo Completo CPRN-X en Transformer Causal PyTorch 4 Capas, 6 Dominios Reales):**
   - **`24/24`** bloques MLP GELU certificados en Ciclo 1 (`max=0,00654`, `598.368 B`) y **`24/24`** re-certificados tras Ciclo 2 autónomo (`4,53 s`, cero *replay* de textos, `max=0,1106 <= 0,45`, **`0/24` FA**).
   - Disco real `.cprnx_tf`: **`598.368 B → 267.016 B`** (**$\Delta B = -331.352\text{ B} < 0$, `-55,38 %`** vs Ciclo 1, **`23,68×`** vs 6 modelos densos, **`3,95×` menor que 1 solo modelo denso**), `active_weight_norm = 0,0`, **`100 %`** enrutamiento causal solo por prefijo, **`1,17`** PPL media (vs **`5.979,76`** olvido secuencial) y **`4,07×`** aceleración real MLP.
5. **`INV-37` (Agente Operacional Empresarial Real sobre `10.000` Transacciones Vivas):**
   - Ciclo 2 sobre 8 flujos: disco `-47,71 %` (`895 → 468 B`), MACs `-70,23 %` (`309 → 92`), latencia **`6,33×`** más rápida (`30,15 → 4,76 ms`).
   - 12 flujos × 10.000 txns (recargado en frío, `wipe_norm=0,0`, `0/20` FA): **`560 B`** (`22,54×` menor que MLP monolítico `12.624 B`), **`98` vs `2.760` MACs (`28,16×`)**, **`7,58` vs `26,03 ms` (`3,43×`, `1,32M txns/s`)**, **`R² = 0,9730` vs `0,9439`**, 4 flujos nuevos @ `N=25` **`0,9545` vs `0,8519`** (`-91,67 %` etiquetas) y **`0` violaciones SLA** frente a **`6/8` rupturas silenciosas** del agente refactorizado sin certificar.

---

## 0000. Resumen ejecutivo `INV-32` — Cierre Total de Auditoría Externa de `530bdbe` (2026-12-30)

1. **Solidez formal del verificador blindada (`tests/test_inv32_verifier_soundness_and_audit_closure.py`, `5/5 OK`):**
   - Corregido `_sound_diff_bound_bab` (`max_certified_ub` acumulado sobre toda subcaja descargada): el contraejemplo exacto 1D del auditor (`0,265625 + 0,234375 = 0,50 > 0,35`) es **rechazado**.
   - Corregido `_pass_pool_shared_relu_atoms` con verificador diferencial local $O(k)$ (`indep_verify_local_x1_diff`), guarda monótona de inclusión de dominio (Teorema 11) y propagación topológica obligatoria a todos los descendientes con rollback atómico → **`0` inconsistencias de cotas**.
   - Validación de solidez adversarial: **`180/180`** pruebas aleatorias (`120` BaB + `60` local-box, 3.000–4.096 puntos adversarios/caso) con **`0` violaciones de solidez y `0` FA**.
2. **Prueba epistémica estricta (`INV-32d`, Teorema X.1 `m = 3 → m = 4`, 5 semillas):** `Reorg-ANTES` ahorra **`0 B` en `5/5` semillas** (`433,8 B`); al llegar **una sola habilidad nueva (`T3`)**, Ciclo 2 descubre `3` abstracciones, refactoriza `4/4` y reduce a **`335,6 B`** (**$\Delta B_{\text{epistemic}} = -98,2 \pm 64,4\text{ B} < 0$ en `5/5`**, `0/95` FA, `5/5` `all_passed = True`). Bajo presupuesto ajustado (`10` tareas): `CPRN-X` resuelve **`10/10` (`R²_new = 0,9716`)** vs `ForwardOnly` **`3,6/10` (`R²_new = 0,0659`)**.
3. **Suite económica exacta de `13` habilidades (`INV-32a`):** `13` certificadas en **`586 B < 705 B` iniciales** (`R² = 0,9853`, `0/22` FA, `all_passed = True`, `Reorg-ANTES = 418 B` reportado abiertamente).
4. **Generalización al mundo real (`INV-32c` — UCI Wisconsin Breast Cancer, `569` biopsias reales, `9` objetivos físicos medidos, 5 particiones):** **`5/5`** particiones ahorran bytes con Ciclo 2 (`-101,4 ± 19,8 B`), **`5/5`** almacenan `9` objetivos reales en **`506,0 ± 45,3 B < 534,6 B`** de los 6 iniciales (vs `ForwardOnly 606,0 B`), `R²_new@N=35 = 0,940`, `0/70` FA, `5/5` `all_passed = True`, Kill-Switch `0,0485`. Frontera honesta en *Digits* 8D (`97,45 %` acc, `0/12` FA, `0` refactorizadas por esquinas vacías de `[-1,1]^8`).
5. **Escala (`INV-32b` & `INV-32e`):** `Hybrid_INT8 (h12/h4)` integrado directamente en [run_inv32b_scale349_reorg_and_hybrid.py](experiments/inv32_audit_closure/run_inv32b_scale349_reorg_and_hybrid.py) (`12 KiB`: `CPRN-X CERT 210,8 / TOT 218,4` vs `Hybrid_INT8 209,6`; `16 KiB`: `266,2 / 277,2` vs `266,4`, `5/5` `all_passed = True`, `0` FA); y en **`120` tareas multidominio (`INV-32e`)**, Ciclo 2 descubre **`12` abstracciones**, refactoriza **`16`**, recupera **`508 B` certificados** y resuelve **`120/120` en `3.738 B`** vs `4.162 B` de `ForwardOnly` (`0/139` FA, `all_passed = True`).

---

## 000. Resumen ejecutivo `INV-31` — **CPRN-X** (Ciclo 2: Descubrimiento de Abstracciones + Reorganización Retrospectiva Certificada, 2026-12-30)

1. **Arquitectura de Doble Ciclo (`architecture/cprn_x_engine.py` + `architecture/verifier/cprn_x_verifier.py`):** incorpora los 6 mecanismos fundamentales (aprendizaje adaptativo, descubrimiento autónomo de abstracciones vía SVD + Varimax de sensibilidad de entrada + *Continuous Stitch* sin acceso a `y_true`/`W_true`/datos previos, reorganización retrospectiva con preservación de aciclicidad, aprendizaje residual sobre $K_t \cup \mathcal{A}_t$, certificación composicional diferencial en dominio continuo DeepPoly/CROWN + Branch-and-Bound con rollback atómico y `0` FA, y optimización global `.cprnx`).
2. **Prueba definitiva en orden inverso y $\Delta B_t < 0$ verificado en disco (`INV-31b`, [REPORT.md](research/INV-31/REPORT.md)):**
   - **Suite A (Transformaciones económicas — Presupuestos..Promociones):** `6` habilidades independientes = **`705 B`** → llega la 7.ª + Ciclo 2 autónomo = **`374 B`** (**$\Delta B = -331\text{ B}$, `-46,95 %`**, `3` abstracciones, `7/7` refactorizadas, `min R² = 0,960`, `max eps = 0,322 <= 0,35`) → +4 habilidades inéditas con `N = 25` (`R² = 0,9758` vs Scratch `0,7122`, `+26,36 pp`) = **`11` habilidades certificadas en `478 B < 705 B` iniciales!** Rollback atómico verificado (`True`), `0/19` FA, `reload_max_diff = 0,0`, Kill-Switch `-1,7492`.
   - **Suite B (5 semillas vs 4 rivales):** $\Delta B_t < 0$ en **`5/5` semillas** (`-284,2 ± 65,0 B`), 14 habilidades en **`572,6 ± 41,0 B`** vs `ForwardOnly_CPRN` **`993,0 B` (`1,73×`)**, `Independent_INT8` `744,0 B`, `Static_Pruned_INT8` `634,4 B` y `Unverified_Refactor_Rival` (`288 B` pero **`13/40` violaciones silenciosas $\varepsilon > 0,35$** y `R² = 0,786`). Transferencia a `N = 15`: **`0,9587`** vs Scratch **`0,6208`** (`+33,79 pp`).
   - **Suite C (Control de incompresibilidad, Teorema X.2):** `426 B → 426 B` (`ΔB = 0`, `0` abstracciones espurias, `0/6` FA).
3. **Choque `INV-30` 349 tareas @ `16 KiB` (`INV-31a`, 5 semillas, misma reserva `724 B`):** **`CPRN-X CERTIFIED-ONLY = 266,2 ± 28,4`** (`277,2 ± 25,0` total, **349/349 alojadas en `14,44 KiB` medios**, `0/1.745` FA, `5/5` `all_passed = True`, Kill-Switch `0`) frente a `CPRN v28 @ 16 KiB` (`206,2 / 218,2`, **`5/5` victorias, `1,29×`**), `CPRN v28 @ 64 KiB` (`253,6 / 267,8`) y el rival híbrido no certificado `Compact_INT8 (h=12 base, h=4 rec)` (`266,4 ± 31,3`, `3/5` victorias de CPRN-X).
4. **Teoría, Literatura y Tests:** Teoremas X.1–X.4 + límites de imposibilidad en `theory/cprn_x_reorganization.md` y `theory/LIMITS.md` (Sección 7), 4 citas verificadas vía API oficial de arXiv en `sota/PAPERS.md` (Pilar 7 + auditoría de originalidad en 3 niveles), preregistro en `research/INV-31/PREREGISTRATION.md`, y `tests/test_inv31_cprn_x.py` (`4/4 OK`).

---

## 00. Resumen ejecutivo `INV-30a/30b/30c` (Cierre de las 8 prioridades de auditoría `4cb3fe1`, 2026-12-30)

1. **Superación 5/5 en `CERTIFIED-ONLY` frente al rival `Compact_Recursive_INT8` del auditor (`INV-30a` Part 3, `D=8, N=349`, `16 KiB` disco):** `CPRN CERTIFIED-ONLY = 206,2 ± 32,4` (`218,2 ± 27,7` total, `<= 15,38 KiB` disco) vs `Compact_Recursive_INT8 (+724 B reserva) = 159,2 ± 10,2` (**`1,30×`**, `5/5`), `Compact_Recursive_INT8 (sin reserva) = 167,8 ± 10,3` (**`1,23×`**, `5/5`) y `Recursive_Cert_Ridge (IBP sin recortar) = 19,6 ± 5,6` (**`10,52×`**).
2. **Garantías matemáticas post-serialización (`16/16` corridas `all_passed = True`):** `_fp16_ceil` + `verify_loaded_state_independent(0.35)` → **`0` disminuciones de cota tras recarga**, **`0` desbordamientos `> 0,35`**, **`0` fallos de dominio**, **`0` habilidades perdidas**, y separación estricta de `CERTIFIED-ONLY` vs `con respaldos` (y separación honesta del generador no contractivo original `D = 4`: `CompactINT8 34,8` vs `CPRN CERT 15,6` bajo saturación).
3. **Reducción real del coste de aprendizaje (`INV-30a` Part 4):** `R² = 0,8257 >= 0,80` en **`N = 40` ejemplos y `180` pasos** vs Scratch (`> 350` ejemplos, `320` pasos; `0,0388` en `N = 40` → **`>= 88,6 %` menos ejemplos y `43,8 %` menos pasos**).
4. **Datos reales públicos frente a especialistas (`INV-30b`):** California Housing real **`R² = 0,7173` en `251 B`** (`eps = 0,0076`) superando a `Ridge (0,6446)` y `RandomForest (0,6624, 701 KB = 2.795× más grande)`; Wine `98,11 %` vs `LogReg 90,57 %`; Digits `55t @ 4 KiB` `32` certificadas (`97,64 %` acc, `0` fallbacks, `3.287 B`).
5. **Transformer PyTorch 4 capas (`INV-30c`):** **`12/12` MLPs GELU certificados CROWN** (`max_bound = 0,00787`, `0` disminuciones post-recarga, `active_norm = 0,0`, `100 %` enrutamiento causal prefijo-16), **`1,82` vs `730,16` PPL (`401×`)** y **`2,39×` compresión en disco**.

---

## 0A. Resumen ejecutivo `INV-29a` & `INV-29b` (Cierre completo de auditoría `0cad78c`, 2026-12-30)

1. **Lean 4 (`15` teoremas, `0 sorry`):** Teorema 14 (`contractive_depth_error_bound`) + Teorema 15 (`enforced_global_eps_sound`) compilados y auditados con `#print axioms` en `theory/lean/CPRN/CompositionDomain.lean`.
2. **Los 4 fallos de auditoría cerrados y cubiertos por tests (`tests/test_inv29_audit_closure.py`):**
   - **Bug A (archivo real `<= B_max`):** formato binario `.cprn` empaquetado (`10.037 B` en semilla 42 `D=4` vs `22.646 B` previos; `3.627–15.541 B <= 16.384 B` en todos los experimentos).
   - **Bug B (`0` habilidades perdidas):** serialización completa de `neural_fallbacks` (`lost = 0`, `reload_max_diff = 0,0` en todas las ejecuciones, incluida la tarea 57 de semilla 42).
   - **Bug C (`CertRidge` con prueba matemática real):** `verify_ridge_ibp_formal` en dominio continuo con control negativo (`0` FA).
   - **Bug D (`max_total_eps = 0,35` estricto):** **100 %** de certificados aceptados en `D = 1..32` y 5 semillas verifican `accumulated_cert_bound <= 0,350` (`0` FA).
3. **Composición profunda estable (`D = 1..32` @ `16 KiB` disco) + Rivales Recursivos Equivalentes (`INV-29a`):**
   - `D = 16`: **`CPRN = 41/60` (`R²=0,761`)** vs `RecINT8 = 21/60` (`1,95×`), `RecFP16 = 0`, `RecCertRidge = 0`.
   - `D = 32`: **`CPRN = 13/60` (`R²=0,723`, `102` tot)** vs **`RecINT8 = 0/60`**, `RecFP16 = 0`, `RecCertRidge = 1`.
   - **5 semillas alta saturación (`D=8, N=249` @ `16 KiB` disco):** **`CPRN = 117,0 ± 22,5`** (`5/5` victorias) frente a **`Recursive_Frozen_INT8 = 64,8 ± 3,8` (`1,81×`, hasta `2,34×`)**, `RecFP16 = 39,2 ± 2,9` (`2,98×`), `RecCertRidge = 15,4 ± 3,7` (`7,60×`).
4. **Datasets reales públicos (`INV-29b`):** Handwritten Digits (`32` resueltas, `97,64 %` acc, `3.274 B` disco vs `RecINT8 19` = **`1,68×`**), California Housing Norte→Sur (`R² = 0,6265` precio real, `+21,98 pp` sobre Scratch, Kill-Switch `-0,1572`), Breast Cancer (`96,45 %`) + Diabetes (`458 B`, `<= 0,35`, `0` FA).

---

## 0. Resumen ejecutivo `INV-28` & `INV-28b` (2026-12-30)

1. **Certificación Matemática End-to-End (cierre total del contraejemplo `2,825 > 2,7`):**
   - **3 nuevos teoremas en Lean 4 (`0 sorry`, total `13` teoremas, `29` jobs `lake build`)** en `theory/lean/CPRN/CompositionDomain.lean`: `compositional_domain_inclusion` (0 axiomas), `recursive_error_accumulation` y `multi_channel_error_accumulation`.
   - **Códec binario adaptativo por canal `C2`** + **verificador binario 100 % independiente sin código compartido** (`architecture/verifier/independent_binary_verifier.py`) + prueba de regresión permanente `tests/test_inv28_soundness_and_domain_inclusion.py` (**`0`** FA, **`0`** escapes de dominio, discrepancia de ejecución `<= 2,7e-7`).
2. **Refutación Adversarial `INV-28` (`8/16/32/64 KiB`, hasta `4.096` tareas, 12 métodos reales ejecutados):**
   - **Regime A (lineal plano @ `16 KiB`):** `INT8+Ridge = 688` (sin certificar) > `Cert_Ridge = 398` > `CPRN = 352` (certificado) — frontera honesta delimitada.
   - **Regime B (recursivo no lineal Profundidad-4):** `CPRN` vence consistentemente en todos los presupuestos a todos los rivales certificados y modulares: **`8 KiB` `96` vs `78/49/54`** (`1,23×` Ridge, `1,96×` CertRidge, `1,78×` MoCL), **`16 KiB` `178` vs `152/94/86`** (`1,17× / 1,89× / 2,07×`; 3 semillas `174,7 ± 11,3` vs `148,0 ± 39,4`; ciega `314159`: `159` vs `161` empate), **`32 KiB` `335` vs `210/173/160`** (`1,60× / 1,94× / 2,09×`), **`64 KiB` (`4.096` tareas) `645` vs `551/336/312`** (`1,17× / 1,92× / 2,07×`; `33,9×` Indep; `58,6×` PackNet; `Kill0 = 0`).
   - **Regime C (generador desconocido barajado @ `16 KiB`, ciega `314159`):** `INT8+Ridge = 302` > `CPRN = 230` > `MoCL = 133` > `Indep = 78`.
   - **Subproceso OS limpio (`clean_process_reboot_worker.py`):** `100` habilidades desde disco (`2,392 MB` RAM), `active_norm = 0,0`, `cold_reboot_max_diff = 0,0`, aprende `10` tareas nuevas post-reinicio (`R² = 0,9280`) con **`0,0` olvido**.
   - **Aceleración progresiva:** `+30,58 pp` en `N = 40` (`0,6544` vs `0,3486`), superando con `N = 40` el rendimiento de `N = 120` desde cero (`0,6454`).
   - **Odoo Empresa A → B (neural-only):** `+7,68 pp` (`0,7400` vs `0,6632`, `0/4` FA) y colapso Kill-Switch a `-0,7618`.
3. **Ley de Escala en Profundidad Composicional `INV-28b` (`D = 1, 2, 4, 8, 16, 32` @ `16 KiB` + Control Justo `Equal_Budget_Frozen_NoRec` sin límite de 2 ranuras):**
   - `D=1`: `CPRN 59/60` vs `Ridge 60/60`, `FairNoRec 35/60`.
   - `D=2`: **`CPRN 39/60 (R²=0,787, 51 tot)`** vs `MoCL 21/60 (33)`, `Ridge 16/60 (24)`, `FairNoRec 7/60 (17, 3,00×)`.
   - **`D=4`:** **`CPRN 23/60 (R²=0,703, 40 tot)` frente a `0/60` en TODOS los rivales** (`Ridge 0,306`, `MoCL 0,371`, `FairNoRec 0`; **`3,08×` MoCL, `5,00×` Ridge/CertRidge, `3,33×` FairNoRec**).
   - **`D=8 → 16 → 32`:** ventaja sostenida de `+0,30..+0,42 R²` sobre rivales (que colapsan a `-0,15`), pero degradación de `CPRN` (`0,563 → 0,260 → 0,177`) al crecer la cota Lipschitz del Teorema 13 (`0,65 → 63,1 → 106,2`) — límite teórico-experimental abierto para futura investigación en composiciones contractivas ($L < 1$).
4. **Frentes abiertos reales:** (a) composiciones estrictamente contractivas ($L < 1$) para mantener `R² > 0,85` a `D >= 16`; (b) reproducciones externas por terceros independientes (`>= 2`).

---

## 1. Estado final verificado (2026-12-29)

1. **`INV-00` COMPLETADA:** 9 PDFs descargados (`data/downloads/papers/`), los 4 más cercanos descompuestos en texto completo (`2602.16823`, `2609.15533`, `2503.12635`, `2306.07856`), 7 repositorios clonados y auditados (`data/downloads/repos/`), 7 familias de patentes + 4 tesis auditadas, y simulación Amdahl+costes (`INV-00.04`).
2. **`INV-01` + LEAN 4 (`theory/lean/`, `leanprover/lean4:v4.37.1`) COMPLETADA:**
   - **10 teoremas formales compilados en Lean 4 con ZERO `sorry` y `#print axioms` auditado** (`lake build` → 26 jobs OK + `cprncheck.exe`): dominancia en $B_{\text{total}}$, contraejemplo incompresible, no-interferencia causal exacta ($\delta_g = 0$), independencia total de $K_t$, contraejemplo de superposición densa, solidez 1-Lipschitz del verificador por unidad, invariante recurrente contractivo para toda longitud $L \in \mathbb{N}$ y conservación de plasticidad.
3. **v2 Verificador Profundo Multicapa + Compilador Algebraico Simbólico + Benchmarks Reales en PyTorch (GCP `n2d-standard-16`, VM borrada al terminar):**
   - **Coupled Differential-CROWN (`architecture/verifier/deep_crown_verifier.py`):** propagación diferencial acoplada (ReluDiff + MVT GELU) + CROWN hacia atrás + descomposición *matched/pruned* para MLPs profundos y Transformers (`0%` falsas aceptaciones).
   - **Compilador Algebraico Simbólico (`architecture/compiler/symbolic_algebra_compiler.py`):** recuperación de fórmulas cerradas SymPy ($\sin, \cos, \exp, \log, /, \sqrt{\cdot}, x^2$) con selección BIC y verificación en dominio continuo.
   - **Permuted-MNIST real en PyTorch (`10` tareas, `28×28 = 784d`):** CPRN v2 obtiene **`90.05%` precisión media**, **`91.25%` en Tarea 10** (PackNet `82.80%`), **`0.00%` olvido**, **`10/10` certificadas CROWN** (`0/10` falsas aceptaciones), **`372 KB`** (**`2.17×` menos memoria que PackNet `809 KB`** y **`2.10×` menos que WSN Huffman `784 KB`**), en `6.36 s` (más rápido que ambos).
   - **Feynman Equations reales en PyTorch (`10` leyes + `2` controles negativos):** **`9/10` fórmulas cerradas SymPy certificadas** (`27–70 B`, `R²_OOD = 0.9995` vs PackNet `-5300.1`), **`2/2` controles negativos rechazados** (`0%` falsas aceptaciones simbólicas), **`0.9093` de `R²` en las 12 tareas mixtas** (superando a regresión simbólica directa `0.8322`).
   - **v3-alpha Native Causal Transformer desde cero (PyTorch, 4 capas, `806K` params, 6 tareas secuenciales):** resuelve el muro *post-hoc* de GPT-2: **`24/24` (`100%`) bloques MLP GELU (`512→64`, `8×` + `int8`) certificados por Coupled Differential-CROWN** (`0/24` falsas aceptaciones), colapsa la cota formal CROWN **`-91.79%`** (`0.2783 → 0.0228`), **`0.00%` olvido** tras borrar los 4 MLPs a cero (`99.5%` en las 4 tareas resueltas; `68.0%` global vs `33.2%` STD), **`6.85×` aceleración real** y **`3.79×` menos memoria total** que adaptadores MLP congelados (`3.63 MB` vs `13.76 MB`).
   - **GPT-2 (124M) real de pesos abiertos (`transformer.h[k].mlp`, `3072 → 256`):** **`14.85×` aceleración real medida** en MLP (`R² = 0.9115`), **`0/4` falsas aceptaciones**, reducción **`-25.3%`** en cota formal CROWN con `SET` (`-31.5%` en L0), y confirmación honesta del límite *post-hoc* en LLMs densos preentrenados (`0/4` bajo $\varepsilon=1.5$).
4. **Fases II–IV + Bloque 4 COMPLETADAS:**
   - **Compilador factorizado SVD + `int8`** ([factorized_compiler.py](architecture/compiler/factorized_compiler.py)): en **$N=100$ tareas**, CPRN resuelve **`100/100`** (`R²=0.9832`, `0.000` olvido) en **`18,115 B`** frente a PackNet **`55,440 B` (`3.06×` menos bytes, `3.92×` más tareas/KB!)** y Soft-WSN **`63,609 B` (`3.51×` menos bytes)**. En la **semilla ciega `7777`** ($N=50$): **`50/50`** (`R²=0.9878`, **`10,313 B` = `2.87×` menos que PackNet**).
   - **Estrés mixto no-consolidable:** 2 tareas incompresibles retenidas en 2 ranuras (`R²=0.996`) mientras las otras 2 ranuras se reciclan sobre las 18 tareas estructuradas (`20/20`, `R²=0.9907`).
   - **Mecanismos con estado / recurrentes (`architecture/stateful/recurrent_cprn.py`):** 4 sistemas dinámicos en 1 sola ranura reciclada, certificados para toda longitud ($\rho = 0.825$), verificados en $L=300$ ($15\times$ entrenamiento) con error empírico $\le 0.00024 <$ cota formal Lean `0.0020–0.0046` y `wipe_diff = 0.0`.
5. **Fase V (`INV-20`–`INV-25`) + 6 Figuras Matplotlib + LaTeX PDF + GitHub CI COMPLETADOS:**
   - `INV-23` IA científica: `12/12` leyes (`R²=0.9901` tras borrar core, `4.00×` menos bytes que PackNet).
   - `INV-22` Robótica en borde: `15/15` habilidades (`R²=0.9785`, `4.72×` menos bytes que PackNet, `11.29×` FLOPs, **`9.46×` aceleración real de reloj**).
   - `INV-24` Odoo auditable: `10/10` reglas certificadas Z3 (`R²=0.9941`), exportadas a [applications/odoo_exported_rules.py](applications/odoo_exported_rules.py) (`max_diff = 4.8e-07`).
   - `INV-20/21` MLP abierto / agentes: `20/20` habilidades (`R²=0.9898`, `13.01×` FLOPs consolidados, frontera Amdahl honesta frente a vLLM $2.2\times$).
   - **10 figuras de publicación (300 DPI)** en `publications/figures/` (`fig1`..`fig10`), manuscrito Markdown en [publications/CPRN_MANUSCRIPT.md](publications/CPRN_MANUSCRIPT.md), artículo LaTeX [publications/cprn_arxiv.tex](publications/cprn_arxiv.tex) + PDF [publications/cprn_arxiv.pdf](publications/cprn_arxiv.pdf), y CI automático en `.github/workflows/ci.yml`.
6. **v3 + v4 (Escala 100-clases, LM 11.53M, Full-Layer 0 Capas Congeladas, KV-Cache SDPA y GPU NVIDIA Tesla T4 51.08M):**
   - **Split-CIFAR-100 real (100 clases RGB, ResNet-18):** **`82.18%`** media, **`87.30%`** Tarea 10, `0.00%` olvido, **`10/10` CROWN** (`0/10` FA), **`2.08×` menos memoria** que PackNet.
   - **Causal LM 11.53M (6 capas, 4 corpus reales):** **`24/24` (`100%`) MLP certificados**, colapso **`-92.30%`** en cota CROWN, **`104.00` vs `159.86` PPL**, **`5.88×` aceleración MLP**.
   - **v4 Full-Layer (Atención + MLP, `0` capas congeladas) + KV-Cache SDPA (`cprn_kv_engine.py`):** **`-96.08%`** Atención / **`-97.65%`** MLP, **`2.26×` tok/s** reales sobre KV-Cache + SDPA, **`4.0×` menos KV-Cache**. En **NVIDIA Tesla T4 (`51.08M` params, vocab `50,257`)**: **`-90.01%`** Atención / **`-93.07%`** MLP, `0/64` FA, **`-61.3%` PPL en TinyStories** (`324.9` vs `839.7`), **`1.69×` prefill CUDA** y hallazgo honesto `0.95×` decode eager-Python.
7. **v5 Respuesta a la Auditoría Adversarial Externa (5 hallazgos graves cerrados + rival «Especialistas Independientes» + Demo Odoo 8 etapas):**
   - **Solidez formal blindada (`bcb8a54`):** corregido el mínimo exacto de `tanh`-GELU (`[-0.7525, -0.7524]`, redondeo saliente IEEE-754 `1e-11`, `ceil`) en `deep_crown_verifier.py` y el contrato $L_\infty$ `prop_eps + max_task_residual <= eps_target` en `composer.py` + `tests/test_audit_soundness_regressions.py`.
   - **500 tareas secuenciales con biblioteca compartida sublineal (`v5_sublinear_500_tasks.py`):** **`500/500` certificadas** (`0/50` FA, **`484/500` reutilización pura** con 0 átomos nuevos, saturación exacta en `28` átomos), **`-75.02%` bytes/tarea**, **`67,534 B`** frente a **Especialistas Independientes Comprimidos `172,000 B` (`2.55×` menos memoria)** y PackNet (`64/500` saturado), **`100.0%`** enrutamiento autónomo sin `task_id` + **`100.0%`** abstención OOD.
   - **Demo Odoo 8 etapas + Pedido Internacional inédito + Reinicio en frío con 0 pesos (`v5_odoo_8stage_transfer.py`):** **`9/9` etapas certificadas** (`R²=1.0000`, `0.00 €` error máx., **`100.0%`** decisión en 500 pedidos inéditos tras borrar todos los pesos a cero y recargar desde disco `3,791 B`), **`-89.07%` menos ejemplos** (`295` vs `2,700`), **`-98.13%` menos pasos** (`17,700` vs `945,000`) y **`+42.6 pp`** sobre Especialistas Independientes; invalidación en cascada verificada (`5/5` dependientes al cambiar `S2_discounts`).
   - **Enrutamiento autónomo por flujo de tokens + Subespacio compartido en Transformer (`v5_transformer_autonomous_router_and_shared_lib.py`):** **`98.49%`** sin `domain_id` (`100%` Stories/Lean/LaTeX, `96.06%` Python), **`100.0%` abstención OOD**, bloqueo estricto de programas `REJECTED`, y cruce frente a los `102.17 MB` del Transformer 51M empujado de **12 dominios (v4 lineal) a 173 dominios (v5 compartido, `5.86×` menor a 100 dominios)**.
   - **Frontera abierta honestamente para v6:** preentrenamiento GPU `100M+` con subespacio compartido + fusión CUDA-Graph / C++ vLLM para llevar el decode GPU de `0.95×` a `>= 2×`, y reproducciones independientes externas (`>= 2`).
8. **`INV-26` (Endurecida Sin Atajos) + `v6` Real `123,85M` GPU NVIDIA Tesla T4 (Kaggle `0 €`, 2026-12-30):**
   - **Regla 3.7 fijada en `AGENTS.md`:** barrera estricta neural-only, prueba Kill-Switch obligatoria (`0` pasos neuronales), rivales ejecutados realmente, enrutamiento 100 % dentro de $D$ y certificación continua Z3 obligatoria (`composer.py` ya prohíbe emitir `ACCEPTED` desde muestras finitas y verifica composiciones en dominio continuo con Z3 QF_LRA).
   - **`INV-26` (`experiments/inv26_causal_plasticity_recycling/run_inv26.py`):** núcleo único unificado de 2 ranuras sobre 14 tareas suaves no-ReLU (incl. 2 distractoras en $K_t$): **`14/14` Z3**, **`0/14` FA**, Kill-Switch superado en los 3 ejes (`0,9887 -> -1,0826`, `0,8568 -> -2,0175`, `0,9870 -> -2,8514`), **`+12,57 pp`** y **`50,0 %` menos ejemplos** vs. Especialistas Independientes reales, **`14/14`** vs. PackNet real (`2/14`, `6/14`), y **`900/900`** consultas de extremo a extremo estrictamente dentro de `[-1,1]^8` (`100 %` enrutamiento, `R² = 0,9870`).
   - **`v6` Real `123,85M` Tesla T4 (`experiments/v6_gpu_native_shared/v6_124m_gpu_results.json`):** **`99,81 %`** enrutamiento autónomo sin `domain_id` (`100 %` OOD), **`783,90` vs. `3.818,00` PPL** (`4,87×` mejor tras borrar las 12 capas a cero), **`34/48` MLPs** certificados (`0/96` FA), y **`1,17×–1,20×` decode real en CUDA Graphs** (superando el `0,95×` eager de `v4`). Hallazgo abierto honesto: **`0/48` Atención** certificada a `d_model = 768` bajo `int8` de bajo rango (`mean_attn_upper = 26,27 > 1,5`), activando correctamente el respaldo neuronal FP16 (`62` fallbacks, `90,37 MB/dom`, `KV 1,0×`), lo que señala el próximo reto técnico concreto (`Q/K` activos en FP16 o relajación bilineal α,β-CROWN).
9. **`INV-27` (Choque de Saturación en `16 KB` + `v7` `123,85M` GPU FP16-QK Causal sin *Lookahead*, 2026-12-30):**
   - **Códec binario neural-only con máscara de bits + plegado lineal exacto + núcleo residual (`architecture/compiler/bitmask_binary_codec.py`, `use_skip=True` + umbral proximal group-L1):** reduce artefactos certificados a **`47,9–52,3 B/tarea`** (incluyendo cabecera, interfaz y certificado `16 B`) con **`0/2.959` falsas aceptaciones** en 10 ejecuciones.
   - **`INV-27` (`experiments/inv27_saturation_showdown/inv27_saturation_results.json`, `B_max = 16.384 B`, 5 semillas + semilla ciega `9999`):**
     - `scientific_physics`: **CPRN `254,4 ± 36,6`** vs **Frozen INT8+Transfer `69,6` (`3,66×`)**, Direct Symbolic `131,0` (`1,94×`), Frozen INT8 `36,0`, FP16 `23,8`, PackNet real `22,2`, FP32 `14,0`, ER `8,0` (ciega `9999`: `208` vs `72` = `2,89×`; Kill-Switch `0/60`; transferencia `+36,93 pp`).
     - `enterprise_odoo`: **CPRN `252,8 ± 32,4`** vs **Frozen INT8+Transfer `70,4 ± 3,0` (`3,59×`)**, Direct Symbolic `70,2` (`3,60×`), Frozen INT8 `30,4`, FP16 `19,4`, PackNet real `18,4`, FP32 `14,2`, ER `6,8` (ciega `9999`: `255` vs `74` = `3,45×`; Kill-Switch `0/60`; transferencia `+36,61 pp`).
   - **`v7` GPU Real `123,85M` Tesla T4 (`experiments/v6_gpu_native_shared/v7_124m_gpu_results.json`):** `Q/K` FP16 en subespacio compartido desbloquea **`42/48` Atención certificada** (`mean_attn_upper: 26,27 -> 1,051`, `-96,0 %`, `12/12` en Wikipedia) + **`37/48` MLPs** (`0/96` FA), baja el tamaño real de los 4 dominios a **`226,91 MB` (`< 247,70 MB` modelo original!)**, logra **`99,41 %`** en enrutamiento estrictamente causal (solo prefijo de 32 tokens, 0 *lookahead*) con **`809,83` vs `4.310,22` PPL (`5,32×`)**, **`2,0×` menos KV-cache VRAM** y **`1,56×` *end-to-end* (`1,67×` cuerpo)** en CUDA Graphs.
   - **Único frente pendiente por terceros:** reproducciones externas independientes (`>= 2`) mediante `reproduce_all.py` y `Dockerfile`.

---

## 2. Lecciones heredadas de `neural-decompilation-lab` (NO repetir)

Para no perder semanas repitiendo callejones ya demostrados en el proyecto hermano (`../neural-decompilation-lab/HANDOFF.md`):

1. **Incompresibilidad universal (`Counting.lean`):** es un teorema que no toda red admite un programa corto en ningún lenguaje. CPRN debe operar en regímenes estructurados/compresibles y conservar en $N_\theta$ lo que no sea consolidable.
2. **Las redes estándar densas resisten la verificación local (`INV-06`, `MOVED.md`):** intentar «mover» una red ordinaria tras entrenarla o penalizar ingenuamente el cierre de bucles en una GRU pierde precisión (p. ej., 0.41 nats) más rápido de lo que facilita la prueba. **Consecuencia:** diseñar representaciones favorables a la consolidación desde el principio (`INV-09`, inspiradas en `Cascade.lean` / *glass networks* + BIMT + entrenamiento consciente de verificación).
3. **Verificación local por unidad funciona si la arquitectura coopera (`INV-04`, `Cascade.lean`):** redes *glass/cascade* lograron 41/54 certificados en Lean con 0 aceptaciones falsas.
4. **Los controles negativos mal construidos engañan (`INV-07`, `INV-08`):** un programa perturbado en un parámetro puede seguir dentro de la tolerancia; todo control negativo debe verificarse primero como genuinamente violador de la especificación.
5. **Distinguir error del problema vs. error de nuestra cota (`INV-05`, `INV-07`):** antes de concluir que una red «no se puede certificar», verificar si la holgura proviene del método de acotación.

---

## 3. Riesgos abiertos (los 4 ataques que podrían matar CPRN)

1. **Contabilidad falsa de memoria:** comparar $N_\theta$ fijo + $K_t$ ilimitado contra rivales de presupuesto fijo sería inválido. Hay que demostrar dividendo neto $\Delta B > 0$ o ganancia composicional contando cada byte.
2. **Dominación por síntesis simbólica directa:** si el benchmark es puramente discreto/DSL, DreamCoder/LILO ganan sin necesitar red neuronal. Hay que elegir tareas donde el descubrimiento por gradiente sea realmente necesario (entrada continua/ruidosa + sub-mecanismos algorítmicos compresibles).
3. **Superposición / enredo causal:** en redes densas sin sesgo modular, retirar un peso rompe tareas no consolidadas. Hay que formalizar la condición de **no interferencia causal** antes de implementar el reciclador.
4. **Coste total de verificación y Ley de Amdahl:** si descubrir + compilar + verificar cuesta $1000\times$ más que entrenar una red mayor, o solo se consolida un porcentaje pequeño del cómputo, no habrá ventaja real.

---

## 4. Siguientes pasos concretos (camino hacia Fase V y manuscrito)

1. **Mejora de compresión compartida en `KnowledgeCompiler` (cerrar la brecha de P-B2 de `1.52×` a $>5\times$):**
   - Factorizar primitivas lineales/proyecciones compartidas en `KnowledgeRegistry` (análogo a `Stitch` sobre direcciones activas) para reducir el coste marginal de `~345 B/tarea` hacia `< 80 B/tarea`.
2. **Extender a mecanismos con estado interno / recurrentes:**
   - Integrar el verificador de invariantes de estado por pasos (conectando con `Cascade.lean` de NDL) para secuencias de tareas recurrentes y de control continuo.
3. **Arrancar Fase V (`INV-23` IA científica y `INV-22` robótica en borde primero):**
   - Seguir la priorización cuantitativa de `INV-00.04`: primero descubrimiento y consolidación certificada de leyes físicas/sistemas dinámicos ($f^* = 30.8\%$), luego políticas de control en borde ($f^* = 38.6\%$), y después `INV-20`–`INV-21` y `INV-24` (Odoo) + redacción del manuscrito en `publications/`.
