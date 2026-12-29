# Auditoría de Repositorios Oficiales de Rivales (`INV-00.02`)

**Fecha:** 2026-12-29  
**Ubicación local de los clones (ignorados por git en `data/downloads/repos/`):**  
`data/downloads/repos/{packnet, loss-of-plasticity, redo, dreamdecompiler, WSN, BIMT, houdini}`

Esta auditoría se ha realizado **inspeccionando directamente el código fuente clonado** (sin depender solo de los resúmenes de los artículos).

---

## Resumen comparativo a nivel de código

| Repositorio | URL verificada | Archivo clave inspeccionado | Mecanismo real verificado en código | Limitación estructural exacta frente a CPRN |
|---|---|---|---|---|
| **PackNet** (`arunmallya/packnet`) | https://github.com/arunmallya/packnet | `src/prune.py` (`SparsePruner`, L12–L120) | Mantiene `previous_masks` por capa asignando un `dataset_idx` entero a cada peso; `make_grads_zero()` anula gradientes de todo peso con `mask != current_dataset_idx`; `apply_mask(dataset_idx)` pone a cero todo peso con `mask > dataset_idx`. | **Saturación irreversible:** no existe operación para liberar o devolver pesos comprometidos (`mask > 0`) al estado libre (`mask == 0`). Cada tarea consume definitivamente `1 - prune_perc` de la capacidad restante. |
| **Loss of Plasticity / CBP** (`shibhansh/loss-of-plasticity`) | https://github.com/shibhansh/loss-of-plasticity | `lop/algos/cbp.py` (`ContinualBackprop`, L7–L85) | Tras cada paso de gradiente (`opt.step()`), invoca `GnT.gen_and_test(features)` que evalúa la utilidad de contribución de neuronas maduras (`maturity_threshold=100`) y reinicializa una fracción pequeña (`replacement_rate=0.001`) de las menos útiles. | **Sin conservación de capacidades previas:** solo recicla neuronas de baja utilidad/inactivas; nunca compila mecanismos activos a código simbólico ni protege tareas anteriores frente al olvido. |
| **ReDo** (`timoklein/redo`) | https://github.com/timoklein/redo | `src/redo.py` (`_get_redo_masks`, `_reset_dormant_neurons`, L67–L120) | Calcula el índice normalizado de activación $s_i^\ell = \mathbb{E}|h_i^\ell| / (\frac{1}{H^\ell}\sum_k \mathbb{E}|h_k^\ell|)$ y reinicializa (Kaiming/LeCun en entrada, cero en salida) únicamente neuronas con $s_i^\ell \le \tau$. | **Restringido a neuronas dormidas:** las neuronas activas que implementan habilidades aprendidas no pueden liberarse sin destruir la habilidad. |
| **DreamDecompiler** (`abpalmarini/dreamdecompiler`) | https://github.com/abpalmarini/dreamdecompiler | `dreamcoder/dreamdecompiler.py` (`DreamDecompiler`, L19–L140) | Fork de `dreamcoder`. Recibe `recognitionModel` y `allFrontiers`, consulta `recognitionModel.grammarOfTask(task).untorch()` y puntúa fragmentos candidatos mediante unificación de tipos polimórficos sobre la gramática DSL predefinida (`self.generativeModel.productions`). | **Confirmación directa por código:** *no* descompila circuitos/pesos neuronales arbitrarios en código independiente; selecciona fragmentos de un DSL tipado existente usando las probabilidades de salida del modelo de reconocimiento, y (como reconoce la p. 9 del paper) reentrena el modelo de reconocimiento desde cero al cambiar la biblioteca. |
| **WSN** (`ihaeyong/WSN`) | https://github.com/ihaeyong/WSN | `utils_huffman.py` (`Huffman_Encoding`, `Total_Gain`, L70–L118) | Aprende máscaras binarias de subredes ganadoras reutilizando pesos congelados entre tareas y comprime las máscaras con codificación de Huffman para lograr crecimiento sublineal de memoria de máscaras. | **Todo permanece en el medio neuronal:** no extrae programas simbólicos independientes, no verifica equivalencia formal en dominio continuo ni libera pesos activos para reutilización plástica. |
| **BIMT** (`KindXiaoming/BIMT`) | https://github.com/KindXiaoming/BIMT | `symbolic_formulas_3.1.ipynb`, `modular_addition_3.3.ipynb`, `README.md` | Embebe neuronas en espacio geométrico y penaliza la longitud de las conexiones + intercambio espacial de neuronas durante el entrenamiento para inducir módulos separables. | **Bloque muy aprovechable para `INV-09`/`INV-10`**, pero diseñado solo para interpretabilidad estática: no realiza extracción certificada, ni enrutamiento simbólico, ni reciclaje continuo. |
| **HOUDINI** (`trishullab/houdini`) | https://github.com/trishullab/houdini | `NeuralProgramming.py`, `HOUDINI/`, `Baselines/` | Sintetiza programas funcionales tipados con combinadores de orden superior que componen módulos neuronales entrenados con SGD (código original en PyTorch 0.3.1; fork actualizado citado en README). | Los módulos de la biblioteca son **redes neuronales congeladas**, no programas simbólicos compilados/certificados; no libera capacidad de un núcleo neuronal fijo. |

---

## Conclusiones de ingeniería para el diseño de CPRN

1. **Qué patrones de código debemos reutilizar directamente:**
   - La contabilidad exacta de máscaras y estados de propiedad por peso de `packnet/src/prune.py` (para nuestras líneas base y trazabilidad de propiedad en `Plasticity Recycler`).
   - La reinicialización limpia de momentos del optimizador + pesos entrantes (Kaiming) / salientes (cero) de `redo/src/redo.py` y `lop/algos/cbp.py` al reciclar unidades liberadas.
   - La compresión de máscaras de `WSN/utils_huffman.py` como rival fuerte de referencia en `B_total`.
   - El sesgo de localidad/modularidad de `BIMT` combinado con la pérdida de conjunto alcanzable (`SET`) de Ladner & Althoff (`arXiv:2609.15533v1`) para `INV-09`/`INV-10`.
2. **Qué queda confirmado como ausente en todos los repositorios auditados:**
   - Ninguno implementa el ciclo **descubrimiento de circuito activo → compilación a programa independiente → verificación formal en $D$ + no-interferencia causal → reinicialización segura de esos pesos activos → reutilización de plasticidad bajo presupuesto total igualado**.
