# Reproducciones de Rivales Principales (`INV-00.02`)

Esta carpeta contendrá las reproducciones controladas y auditables de los rivales fundamentales de CPRN bajo **presupuesto total igualado ($B_{\text{total}}$, $C_{\text{total}}$)** antes de construir el prototipo propio:

1. **PackNet** (`arXiv:1711.05769v2`) — línea base de subredes congeladas y saturación de capacidad.
2. **Soft-WSN** (`arXiv:2303.14962v1`) — línea base moderna de subredes ganadoras con compresión de máscaras.
3. **Continual Backprop / ReDo / SNR** (*Nature* 2024, `arXiv:2302.12902v2`, `arXiv:2410.20098v3`) — línea base de reciclaje de plasticidad de neuronas inactivas.
4. **Aprendiz de biblioteca simbólica / Neurosimbólico** (estilo DreamCoder / Stitch / Palmarini `arXiv:2306.07856v3` y NeSyBiCL `arXiv:2503.12635v1`) — línea base neurosimbólica y de síntesis directa.

## Reglas de reproducción
- Fijar semillas, conjuntos de datos y presupuesto exacto en bytes antes de correr cada línea base.
- Registrar tiempos, memoria real (pesos + máscaras + biblioteca + metadatos) y curvas de capacidad por tarea $t = 1 \dots N$.
- Verificar que nuestras reproducciones igualan o se acercan a los comportamientos reportados en sus artículos originales antes de usarlas como controles.
