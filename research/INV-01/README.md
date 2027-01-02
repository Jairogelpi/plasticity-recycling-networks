# INV-01 — Fundamentos Matemáticos de Consolidación, No-Interferencia y Capacidad

> **Aviso, 2027-01-02.** Parte de las comprobaciones automáticas son triviales por construcción. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Fase:** Fase I — Originalidad y fundamentos  
**Estado:** **COMPLETADA** (2026-12-29; verificada simbólicamente con SymPy y Z3 SMT)

---

## Subinvestigaciones completadas

| ID | Objetivo | Demostración formal | Verificación automática |
|---|---|---|---|
| **INV-01.01** | Límites matemáticos de la consolidación (Teorema del Dividendo $\Delta B$ + contraejemplo incompresible) | [INV01_01_CONSOLIDATION_DIVIDEND.md](../../theory/proofs/INV01_01_CONSOLIDATION_DIVIDEND.md) | `verify_inv01_theorems.py` (SymPy + Z3) |
| **INV-01.02** | Condiciones de identificación y No-Interferencia Causal (ranuras aisladas + cota siamesa + contraejemplo de superposición densa) | [INV01_02_CAUSAL_NONINTERFERENCE.md](../../theory/proofs/INV01_02_CAUSAL_NONINTERFERENCE.md) | `verify_inv01_theorems.py` (Z3 `UNSAT` / `SAT`) |
| **INV-01.03** | Límites de compresión, memoria y conservación de plasticidad + solución de plegado directo contra deriva del codificador | [INV01_03_CAPACITY_PLASTICITY_LIMITS.md](../../theory/proofs/INV01_03_CAPACITY_PLASTICITY_LIMITS.md) | `verify_inv01_theorems.py` (SymPy) |

---

## Decisiones de arquitectura impuestas por los teoremas de `INV-01` (para Fase II y Fase III)

1. **Aislamiento de ranuras obligatorio (Teorema 3 + Proposición 5):** el núcleo plástico debe dividirse en ranuras con parámetros disjuntos (`Plastic Core`) para garantizar $\delta_g \equiv 0$ al reciclar pesos activos.
2. **Compilación con plegado directo sobre $x$ (`INV-01.03` sec. 3):** cada programa certificado $p_k(x)$ debe absorber cualquier transformación lineal relevante para ejecutarse con **cero dependencia** de los pesos de $N_\theta$ (eliminando la deriva representacional).
3. **Regla estricta del `Economic Controller` (Teoremas 1–2):** aceptar consolidación únicamente si (a) el verificador formal Z3 prueba $\sup_{x \in D} |f_{\theta, S}(x) - p(x)| \le \varepsilon$ (`UNSAT`), (b) la no-interferencia causal es válida, y (c) el coste efectivo amortizado cumple $b_{\text{eff}}(p) < b_{\text{slot}}(S)$. En caso contrario, conservar la tarea en formato neuronal.
