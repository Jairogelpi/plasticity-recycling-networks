# Fase II (`INV-02` a `INV-08`) — Descubrimiento del Mecanismo y Prototipo Mínimo Falsador

> **Aviso, 2027-01-02.** El certificado compara el programa con la red, no con la verdad. La composición figura hoy como empírica. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Estado:** **COMPLETADA** (2026-12-29; `5/5` pruebas formales y funcionales en [tests/test_inv02_to_08_cprn_core.py](../../tests/test_inv02_to_08_cprn_core.py) pasando en `8.76 s`).

---

## Módulos implementados y verificados

| Investigación | Módulo implementado | Mecanismo verificado | Prueba asociada |
|---|---|---|---|
| **INV-02** | [mechanism_discovery/discovery.py](../../architecture/mechanism_discovery/discovery.py), [interface_learner/interface.py](../../architecture/interface_learner/interface.py) | Ranking exacto por contribución máxima en dominio continuo $[-1, 1]^d$ + extracción de interfaz mínima activa $(I_{\text{in}}, D)$. | `test_z3_exact_certification_...` |
| **INV-03** | [compiler/compiler.py](../../architecture/compiler/compiler.py) | Compilación a programa simbólico `SymbolicProgram` independiente (formato binario `struct.pack` en `float16` + índices dispersos, cero referencias a pesos de `PlasticCore`). | `test_active_weight_wiping_...` |
| **INV-04** | [verifier/formal_verifier.py](../../architecture/verifier/formal_verifier.py) | Verificador formal dual: (a) cota analítica 1-Lipschitz sobre $[-1, 1]^d$, (b) **Z3 SMT `QF_LRA` exacto por unidad** (2 ReLUs $\to$ 4 regiones lineales, principio local de `Cascade.lean`) + búsqueda de contraejemplos + chequeo estático de **no-interferencia causal** (Teorema 3). | `test_z3_exact_certification_...` (**0% aceptaciones falsas** sobre controles negativos verificados) + `test_causal_non_interference_blocks_unsafe_recycle` |
| **INV-05 / 06 / 07** | [plasticity_recycler/recycler.py](../../architecture/plasticity_recycler/recycler.py), [economic_controller/controller.py](../../architecture/economic_controller/controller.py) | Compromiso atómico en `KnowledgeRegistry` + `KnowledgeRouter`, seguido de borrado físico y reinicialización Kaiming de la ranura activa. Prueba con 6 tareas en solo 2 ranuras físicas seguida de poner a cero **todo** `PlasticCore`: `0.000` de olvido. Control económico rechaza consolidaciones no rentables y conserva la tarea en `PlasticCore`. | `test_active_weight_wiping_...`, `test_economic_controller_retains_non_consolidable_task` |
| **INV-08** | [compositional_learner/composer.py](../../architecture/compositional_learner/composer.py) | Composición dispersa sobre programas ya certificados en $K_t$ con propagación de cota de error. Tarea compuesta aprendida con **0 pasos de gradiente**, $\le 40\text{ B}$ y $R^2 \ge 0.99$. | `test_compositional_learner_reuses_certified_programs_zero_steps` |
