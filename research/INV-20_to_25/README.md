# Fase V (`INV-20` a `INV-25`) — Aplicaciones Reales, Formalización Lean 4 y Manuscrito Científico

> **Aviso, 2027-01-02.** Estas afirmaciones **no se han auditado**. No citarlas como revisadas. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Estado:** **COMPLETADA** (2026-12-29)

## 1. Aplicaciones reales implementadas y medidas (`applications/`)

| ID | Dominio | Script y resultados | Resultado tras borrar `PlasticCore` a cero | Comparativa frente a rivales |
|---|---|---|---|---|
| **INV-23** | **IA científica (12 leyes físicas)** | [inv23_scientific_laws.py](../../applications/inv23_scientific_laws.py) · [JSON](../../applications/inv23_scientific_laws_results.json) | **`12/12`**, $R^2 = 0.9901$, `4/4` compuestas | **`1,526 B`** (**`4.00×` menos que PackNet `6,096 B`**); supera a síntesis simbólica directa (`9/12`, `0.9179`). |
| **INV-22** | **Robótica en borde (15 políticas de control)** | [inv22_edge_robotics.py](../../applications/inv22_edge_robotics.py) · [JSON](../../applications/inv22_edge_robotics_results.json) | **`15/15`**, $R^2 = 0.9785$, `11` compuestas, cota seguridad $\le 0.0488$ | **`1,539 B`** (**`4.72×` menos que PackNet `7,260 B`**); **`11.29×` menos FLOPs** y **`9.46×` aceleración real de reloj** (`0.732 ms` vs. `6.928 ms` en 10.000 pasos). |
| **INV-24** | **Odoo auditable (10 reglas ERP)** | [inv24_odoo_auditable.py](../../applications/inv24_odoo_auditable.py) · [odoo_exported_rules.py](../../applications/odoo_exported_rules.py) · [JSON](../../applications/inv24_odoo_results.json) | **`10/10` certificadas Z3**, $R^2 = 0.9941$ | Exportadas a código Python puro auditable con contrato de dominio $D$ (`max_diff = 4.8e-07`, `1,523 B` totales). |
| **INV-20 / 21** | **Sub-bloques MLP de modelos abiertos y agentes (20 habilidades)** | [inv20_21_llm_agents.py](../../applications/inv20_21_llm_agents.py) · [JSON](../../applications/inv20_21_llm_agents_results.json) | **`20/20`**, $R^2 = 0.9898$, `5` compuestas | **`13.01×` menos FLOPs** en el sub-bloque consolidado; análisis Amdahl honesto frente a vLLM $2.2\times$: pierde en chat general ($f=0.40$), gana a partir de $f \ge 0.65$ (**`1.85×`** más rápido que vLLM en agentes estructurados con $f=0.85$). |

## 2. Formalización Lean 4 (`theory/lean/`, `v4.37.1`)
- **10 teoremas formales compilados con `lake build` (26 trabajos, ZERO `sorry`, solo axiomas estándar):**
  - `CPRN/Dividend.lean` (`consolidation_dominates_packnet`, `incompressible_counterexample`, `economic_controller_sound`)
  - `CPRN/NonInterference.lean` (`slot_isolated_non_interference`, `registry_total_independence`, `dense_superposition_counterexample`)
  - `CPRN/VerifierSoundness.lean` (`reluInt_one_lipschitz`, `list_discrepancy_sound`, `decomposed_verifier_sound`)
  - `CPRN/Stateful.lean` (`contractive_all_length_bound`, por inducción para toda longitud $L \in \mathbb{N}$)
  - `CPRN/Plasticity.lean` (`cprn_plasticity_conserved`, `non_consolidable_capacity_bound`)
  - Ejecutable compilado `cprncheck.exe` con auditoría `#print axioms`.

## 3. Figuras de publicación (`publications/figures/`, 300 DPI) y Manuscrito (`INV-25`)
- [publications/generate_figures.py](../../publications/generate_figures.py): 5 figuras generadas directamente desde los JSON verificados (`fig1`–`fig5`).
- [publications/CPRN_MANUSCRIPT.md](../../publications/CPRN_MANUSCRIPT.md): manuscrito científico completo integrando teoría Lean 4, arquitectura, ablación, comparativa 20/50/100 tareas, evaluación ciega, suite adversarial, mecanismos con estado, aplicaciones Fase V y límites honestos.
