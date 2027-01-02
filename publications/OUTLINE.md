# Esquema de Artículo Científico — CPRN (`publications/`)

> **Aviso, 2027-01-02.** Esquema histórico. Sus conclusiones de ventaja no se sostienen. Ver la [auditoría](../research/AUDITORIA_INV00_A_INV58.md).

**Título provisional:** *Certified Plasticity-Recycling Networks: Reclaiming Active Neural Capacity via Formal Program Compilation and Causal Non-Interference*

> **Nota de rigor:** este documento es un esquema de trabajo para Fase IV–V. Solo se redactará un manuscrito enviando a revisión si el experimento principal de Fase IV y la evaluación ciega (`INV-19`) cumplen todos los criterios de [vision/SUCCESS_CRITERIA.md](../vision/SUCCESS_CRITERIA.md).

## Estructura propuesta

1. **Introduction**
   - El dilema estabilidad–plasticidad dentro de un único medio neuronal: congelar pesos satura (PackNet, Soft-WSN), reiniciar neuronas dormidas olvida el pasado (Continual Backprop, ReDo, SNR), y reiniciar cabezas descartando lo aprendido (NeSyBiCL) sacrifica precisión y no extrae código certificado.
   - Pregunta central y aportación: desacoplamiento topológico $M_t = (N_{\theta_t}, K_t, R_t)$ con compilación simbólica certificada y reciclaje de unidades **activas**.
2. **Related Work & Formal Novelty Boundary (`INV-00.01`, `INV-00.02`)**
   - Subredes congeladas y plasticidad (PackNet, Soft-WSN, Dohare et al. *Nature* 2024, ReDo, SNR, Kim & Ghasemi 2026).
   - Aprendizaje continuo neurosimbólico y bibliotecas (HOUDINI, DreamCoder, Neurocoder, LILO, Palmarini et al. ICML 2024, NeSyBiCL 2025, NeSyC 2025).
   - Interpretabilidad mecanicista formal y entrenamiento modular (BIMT, Hadad et al. ICLR 2026, Ladner & Althoff sep 2026).
3. **Theoretical Foundations (`INV-01`)**
   - Teorema 1 (Dividendo Neto de Consolidación y dominancia asintótica en $B_{\text{total}}$) y Teorema 2 (contraejemplo incompresible / regla del `Economic Controller`).
   - Teorema 3 (No-Interferencia Causal Exacta por aislamiento de ranuras), Teorema 4 (cota siamesa con acoplamiento débil) y Proposición 5 (barrera de superposición en redes densas).
   - Teorema 6 (Conservación de capacidad plástica bajo reciclaje certificado).
4. **Architecture & Consolidation-Oriented Learning (`INV-02`–`INV-13`)**
   - Los 10 módulos de CPRN.
   - Verificador formal dual (cota 1-Lipschitz + Z3 SMT `QF_LRA` por unidad) con controles negativos de $0\%$ de aceptaciones falsas.
   - Regla de aprendizaje orientada a consolidación ($\mathcal{L}_{\text{tarea}} + \lambda_1 C_{\text{ejecución}} + \lambda_2 C_{\text{descripción}} + \lambda_3 C_{\text{consolidación}}$).
5. **Experiments (`INV-14`–`INV-19`)**
   - Ablación de Fase III (`CPRN_Full` vs. `CPRN_NoReg` vs. `CPRN_NoRecycle`).
   - Comparativa justa a 20, 50 y 100 tareas bajo $B_{\text{total}}$ y $C_{\text{total}}$ estrictos.
   - Generalización composicional (`INV-16`), pruebas adversariales y controles negativos (`INV-18`), y evaluación ciega (`INV-19`).
6. **Limitations, Amdahl Economics & Practical Scope (`INV-00.04`)**
   - Límites de incompresibilidad, barrera de superposición, análisis económico frente a *prompt caching* y vLLM, y dominios viables (IA científica, robótica en borde, automatización auditable).
