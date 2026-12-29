# Arquitectura CPRN (10 Componentes Implementados)

Todos los componentes descritos en el diseño fundacional están implementados y verificados por pruebas automatizadas en `tests/`:

| Componente | Archivo | Responsabilidad |
|---|---|---|
| **Plastic Core** | [plastic_core/core.py](plastic_core/core.py) | Núcleo modular en ranuras aisladas ($K_{\text{slots}}$) + entrenamiento orientado a consolidación (`INV-09`/`INV-10`). |
| **Mechanism Discovery** | [mechanism_discovery/discovery.py](mechanism_discovery/discovery.py) | Descubrimiento exacto por contribución máxima en dominio continuo $[-1, 1]^d$ (`INV-02`). |
| **Interface Learner** | [interface_learner/interface.py](interface_learner/interface.py) | Extracción de interfaz activa mínima y contrato de dominio caja $D = [l, u]^d$ (`INV-02`). |
| **Knowledge Compiler** | [compiler/compiler.py](compiler/compiler.py) | Compilación a programa simbólico `SymbolicProgram` independiente con serialización binaria exacta `struct.pack` (`INV-03`). |
| **Formal Verifier** | [verifier/formal_verifier.py](verifier/formal_verifier.py) | Cota analítica 1-Lipschitz + **Z3 SMT `QF_LRA` exacto por unidad** + chequeo de no-interferencia causal + búsqueda de contraejemplos (`INV-04`). |
| **Knowledge Registry** | [knowledge_registry/registry.py](knowledge_registry/registry.py) | Almacén inmutable $K_t$ de programas certificados, contratos y certificados $\pi$. |
| **Knowledge Router** | [router/router.py](router/router.py) | Enrutador $R_t$ con guarda de dominio $x \in D$ y contabilidad de `8 B/ruta`. |
| **Economic Controller** | [economic_controller/controller.py](economic_controller/controller.py) | Aplica Teoremas 1–2 (`INV-01.01`): rechaza consolidaciones sin dividendo neto de bytes y conserva la tarea en `PlasticCore`. |
| **Plasticity Recycler** | [plasticity_recycler/recycler.py](plasticity_recycler/recycler.py) | Compromiso atómico en $K_t$/$R_t$ + borrado físico y reinicialización Kaiming de ranuras activas (`INV-05`–`INV-07`). |
| **Compositional Learner** | [compositional_learner/composer.py](compositional_learner/composer.py) | Composición dispersa sobre programas ya certificados en $K_t$ con propagación de cotas (`INV-08`). |
| **Orquestador CPRN** | [cprn.py](cprn.py) | Bucle cerrado completo $M_t = (N_{\theta_t}, K_t, R_t)$ (`INV-11`/`INV-13`). |
