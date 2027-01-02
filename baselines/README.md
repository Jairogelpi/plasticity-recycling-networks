# Líneas Base Reproducidas (`INV-00.02`, `INV-14`, `INV-15`)

> **Aviso, 2027-01-02.** Son reimplementaciones propias, no software oficial. La de Soft-WSN borra pesos de tareas anteriores, así que no sirve como rival. Ver la [auditoría](../research/AUDITORIA_INV00_A_INV58.md).

Todas las líneas base compiten bajo las mismas tareas, las mismas semillas y contabilidad estricta de bytes reales ($B_{\text{total}}$) y pasos de entrenamiento ($C_{\text{total}}$):

1. **Dense Sequential MLP (Adam)** — `sota/REPRODUCTIONS/run_rivals_benchmark.py` (`run_dense_sequential`).
2. **ReDo / Continual Backprop (reciclaje de neuronas dormidas)** — `run_redo_continual` (implementación fiel al criterio $s_i^\ell \le \tau$ de `timoklein/redo` y reinicialización de momentos).
3. **PackNet (subredes congeladas + cabezas/sesgos por tarea)** — `run_packnet` (implementación fiel a `arunmallya/packnet` con contabilidad exacta de `W1`, máscara y cabezas por tarea).
4. **Soft-WSN (subredes ganadoras compartidas + compresión de máscaras Huffman)** — `experiments/run_fase4_sota_benchmark.py` (`run_soft_wsn`, fiel a `ihaeyong/WSN`).
5. **Síntesis simbólica directa (OMP sobre entrada cruda $x$)** — `run_direct_symbolic_raw` (sin descubrimiento representacional neuronal).
6. **Control de destilación empírica no verificada (`INV-18`)** — `run_adversarial_suite_inv18` (demuestra por qué la fidelidad empírica falla ante perturbaciones adversariales de esquina en $[-1, 1]^d$).
