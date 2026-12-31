# Preregistro Inmutable — `INV-53` (Agentes Continuos Autónomos) e `INV-55` (6 Leyes Científicas de CPRN-X)

**Fecha de congelación (anterior a ejecución):** 2026-12-31  
**Plan Maestro de referencia:** `research/MASTER_PLAN_INV43_TO_56.md`  
**Reglas aplicables:** las 9 reglas vinculantes de aprobación y falsación (`APROBADO | PARCIAL | FALSIFICADO | INDETERMINADO`). Prohibido alterar criterios tras ejecutar.

---

## `INV-53` — Agentes que Aprenden Continuamente (10 Semillas, 3 Entornos Independientes, 2.400 Tareas/Semilla)

### Protocolo
- Evaluar 5 agentes bajo contabilidad común de recursos (`tokens`, llamadas al modelo, latencia extremo a extremo, coste operativo total incluyendo consolidación + verificación, tasa de resolución y cumplimiento estricto de contratos):
  1. `Conventional_LLM_Agent` (resolución completa por llamada al modelo en cada tarea)
  2. `Cache_RAG_Agent` (caché exacto + recuperación por vecinos más cercanos + prompt *few-shot*)
  3. `ToolLibrary_Unverified_Agent` (extrae herramientas heurísticas sin verificación formal)
  4. `ForwardOnly_CPRN_Agent` (solo Ciclo 1, sin reorganización de abstracciones)
  5. `CPRN_X_Autonomous_Agent` (Ciclo 1 + Ciclo 2 autónomo + certificación exacta $\mathbb{Q}$ + transferencia entre entornos)
- 3 entornos independientes (`EnvA_PricingCode`, `EnvB_OpsSLA`, `EnvC_ScientificControl`) con 800 tareas cada uno (`2.400` tareas totales por semilla × `10` semillas = `24.000` ejecuciones de agente), incluyendo tareas inéditas y tareas aleatorias incompresibles.

### Criterios primarios vinculantes (`INV-53`)
1. `resolution_rate_ge_conventional`: tasa de resolución media $\ge$ `Conventional_LLM_Agent` (dentro de margen `0.005`).
2. `tokens_reduction_reusable_ge_50pct`: reducción de tokens en tareas relacionadas reutilizables $\ge 50\ \%$ (CI95 inferior $> 50\ \%$).
3. `model_calls_reduction_reusable_ge_50pct`: reducción de llamadas al modelo en tareas reutilizables $\ge 50\ \%$.
4. `total_operational_cost_reduction_ge_30pct`: reducción del coste operativo total del ciclo de vida (incluyendo consolidación y verificación formal) $\ge 30\ \%$ frente a `Conventional_LLM_Agent` y `Cache_RAG_Agent`.
5. `mean_latency_reduction_ge_30pct`: reducción de latencia media extremo a extremo $\ge 30\ \%$.
6. `positive_cross_env_transfer`: transferencia positiva estadísticamente significativa (CI95 $> 0$) al transferir mecanismos consolidados entre entornos independientes.
7. `zero_certified_skill_degradation_and_exact_Q`: `0` incumplimientos de contratos certificados (vs violaciones silenciosas en `ToolLibrary_Unverified_Agent`), `exact_Q = True` en `10/10` semillas, `0` falsas aceptaciones y `wipe_norm = 0.0`.

---

## `INV-55` — Seis Leyes Científicas Formales de CPRN-X (Predicciones Falsables + Contraejemplos + Datos Independientes)

Cada una de las 6 leyes se formula matemáticamente **antes** de evaluar en conjuntos independientes (nunca usados para calibrar constantes), y exige:
- Fórmula cuantitativa predictiva falsable;
- Validación fuera de muestra (error de predicción acotado o $R^2_{\text{pred}} \ge 0,90$);
- Al menos **un contraejemplo explícito** que demuestre el límite de aplicabilidad.

### Criterios primarios vinculantes (`INV-55`)
1. `law1_plasticity_recovery_verified`: predicción de capacidad $N(B) = \lfloor (B - B_{\text{core}})/\bar{b} \rfloor$ en presupuestos inéditos $B \in \{4, 8, 16, 32, 64\}\text{ KiB}$ con error relativo medio $\le 10\ \%$ + contraejemplo de saturación de PackNet.
2. `law2_retrospective_reorg_phase_law_verified`: predicción exacta de la frontera de fase $\Delta B_{\text{C2}} < 0 \iff m > m^*(r)$ con precisión de clasificación de signo $\ge 90\ \%$ en una malla independiente $(m, r)$ + contraejemplos $m \le m^*$ y rango completo $r = m$.
3. `law3_cumulative_efficiency_crossover_verified`: caracterización cuantitativa del horizonte de cruce $T^*$ donde Ciclo 2 analítico amortiza su coste de consolidación + contraejemplo $T < T^*$ donde `ForwardOnly` es más rápido.
4. `law4_saturation_incompressibility_verified`: escalado lineal $\Omega(K_{\text{inc}})$ en mezclas incompresibles $p_{\text{inc}} \in \{0, 0.25, 0.5, 0.75, 1.0\}$ con $R^2_{\text{lin}} \ge 0,95$ y `0 %` abstracciones espurias en $p_{\text{inc}} = 1,0$.
5. `law5_compositional_transfer_sample_law_verified`: colapso de complejidad muestral $N_{\text{comp}} \ll N_{\text{raw}}$ verificado en rangos inéditos $r \in \{1, 2, 3, 4\}$ con reducción de muestras $\ge 60\ \%$ + contraejemplo ortogonal (sin degradación por guarda de validación).
6. `law6_certifiability_dimensionality_law_verified`: ley $\text{Slack}_{\text{box}}(d) \propto \sqrt{d}$ frente a $\text{Slack}_{\text{zono}}(d, k_{\text{eff}}) \propto \sqrt{k_{\text{eff}}}$ verificada en $d \in \{8, 16, 32, 64, 128, 256, 512\}$ ($R^2 \ge 0,92$) + contraejemplo isotrópico $k_{\text{eff}} = d$.
