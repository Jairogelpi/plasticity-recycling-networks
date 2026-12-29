# Resultados de Reproducción de Rivales (`INV-00.02`)

**Fecha:** 2026-12-29  
**Código reproducible:** [run_rivals_benchmark.py](run_rivals_benchmark.py)  
**Datos crudos:** [reproduction_results.json](reproduction_results.json)  
**Auditoría de repositorios clonados:** [REPO_AUDIT.md](REPO_AUDIT.md)  
**Pruebas automatizadas:** `tests/test_inv00_reproductions.py` (**3/3 PASSED** junto con `tests/test_inv00_economics.py`, **8/8 PASSED** en total).

---

## 1. Diseño del banco de pruebas controlado (20 tareas secuenciales)

Para evaluar de forma justa los cuatro paradigmas rivales bajo contabilidad exacta por byte ($B_{\text{total}} = B_{\text{weights}} + B_{\text{masks/heads}} + B_{\text{library}}$), construimos un flujo de $T = 20$ tareas continuas ($x \in [-1, 1]^{12}$, semilla `42`):
- Cada entrada pasa por una proyección latente ortogonal desconocida $z = R x$ (modelando representación perceptiva/continua no entregada al sintetizador).
- Sobre $z$, cada tarea $t$ implementa una ley algorítmica compacta y compresible (combinación por tramos ReLU/lineal de 3 coordenadas latentes).
- **Referencia teórica de compresión (límite superior analítico, NO reclamado como CPRN):** almacenar la proyección compartida $R$ ($12 \times 12 \times 4 = 576\text{ B}$) más las 20 leyes exactas ($20 \times 20 = 400\text{ B}$) ocupa solo **`976 bytes`** en total para 20/20 tareas con $R^2 = 1.000$.
- Criterio de tarea resuelta: $R^2_{\text{test}} \ge 0.80$.

---

## 2. Tabla de resultados medidos (semilla `42`, `hidden_dim = 64`)

| Método reproducido | Tareas resueltas al final ($R^2 \ge 0.80$) | $R^2$ medio final | $R^2$ inmediato (plasticidad media) | $R^2$ inmediato últimas 5 tareas | Olvido medio ($R^2$) | Olvido máx. ($R^2$) | Memoria total exacta ($B_{\text{total}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Dense Sequential MLP (Adam)** | 1 / 20 | $-1.346$ | $0.961$ | $0.948$ | $2.307$ | $3.658$ | `3,588 B` |
| **ReDo (Reciclaje neuronas dormidas, $\tau=0.10$)** | 1 / 20 | $-1.316$ | **$0.967$** | **$0.958$** | $2.283$ | $3.449$ | `3,588 B` |
| **PackNet (Subredes congeladas + máscaras/cabezas)** | **18 / 20** | **$0.870$** | $0.870$ | $0.869$ | **$0.000$** | **$0.000$** | **`14,160 B`** |
| **Síntesis simbólica directa (OMP sobre entrada cruda $x$)** | 5 / 20 | $0.746$ | $0.746$ | $0.747$ | **$0.000$** | **$0.000$** | **`880 B`** |
| *Referencia teórica (leyes exactas + $R$ compartida)* | *20 / 20* | *1.000* | *1.000* | *1.000* | *0.000* | *0.000* | *`976 B`* |

---

## 3. Tres hallazgos empíricos críticos para el diseño de CPRN

### Hallazgo 1 — PackNet es un rival fuerte en precisión, pero oculta un crecimiento lineal de memoria por tarea
- La fracción de pesos libres del backbone compartido `W1` de PackNet cayó monótonamente desde `1.000` (tarea 1) hasta `< 0.01` (tarea 20), verificando la saturación del backbone compartido.
- Sin embargo, al implementar fielmente el diseño real de `arunmallya/packnet` (backbone compartido congelado + sesgos/cabeza lineal por tarea), PackNet mantuvo **`0.000` de olvido** y resolvió **18/20 tareas** ($R^2 = 0.870$), **a costa de disparar su memoria total hasta `14,160 B`** (`3,072 B` de `W1` + `768 B` de máscara + `10,320 B` en cabezas/sesgos por tarea = **`516 B/tarea`**).
- **Consecuencia para `INV-00.03` y Fase IV:** cuando se escala a 100 tareas, PackNet consume `~55,440 B` solo en cabezas/sesgos, mientras una biblioteca simbólica sobre representación compartida requiere **`~2,576 B`** (**$>21\times$ menos almacenamiento**). Esto confirma cuantitativamente por qué la contabilidad estricta de $B_{\text{total}}$ (y no el tamaño nominal de `W1`) es la métrica científica correcta.

### Hallazgo 2 — ReDo mejora la plasticidad inmediata, pero sin consolidación simbólica sigue olvidando el pasado
- Comparado con Adam estándar, ReDo mejoró ligeramente la plasticidad inmediata (`0.967` vs. `0.961` global; `0.958` vs. `0.948` en las últimas 5 tareas) usando exactamente los mismos `3,588 B`.
- Sin embargo, terminó resolviendo solo **1/20 tareas** (la última) con un olvido medio de `2.283`, confirmando que reciclar neuronas dormidas **sin** extraer y certificar las neuronas activas no resuelve la acumulación de conocimiento.

### Hallazgo 3 — La síntesis simbólica directa fracasa cuando la representación latente no viene dada
- La regresión simbólica dispersa (OMP) sobre entradas crudas $x$ obtuvo **`0.000` de olvido** en solo **`880 B`**, pero únicamente resolvió **5/20 tareas** ($R^2 = 0.746$), frente al $R^2 = 0.967$ inmediato de la red neuronal.
- **Consecuencia clave:** esto demuestra empíricamente el régimen exacto donde el núcleo neuronal plástico es **necesario** (descubrir representaciones/proyecciones continuas que la síntesis simbólica directa sobre entradas crudas no captura), evitando la trampa de evaluar CPRN en benchmarks puramente discretos donde la síntesis directa ya gana.
