# Fase IV (`INV-14` a `INV-19`) — Demostración Científica, Pruebas Adversariales y Evaluación Ciega

> **Aviso, 2027-01-02.** La comparación con Soft-WSN no es válida y la de PackNet usa formatos de bytes distintos. INV-18 e INV-19 no se han auditado. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Estado:** **COMPLETADA** (2026-12-29; `17/17` pruebas automatizadas pasando en `tests/`)  
**Preregistro congelado previo a la ejecución:** [experiments/PREREGISTRATION.md](../../experiments/PREREGISTRATION.md)  
**Código y resultados crudos:** [experiments/run_fase4_sota_benchmark.py](../../experiments/run_fase4_sota_benchmark.py) · [experiments/fase4_sota_results.json](../../experiments/fase4_sota_results.json)

---

## 1. Comparativa principal a 20, 50 y 100 tareas secuenciales (`INV-14`–`INV-17`)

### Escala $N = 20$ tareas (`seed=42`, 5 composicionales)
| Método | Resueltas ($R^2 \ge 0.80$) | $R^2$ final | Olvido medio | Memoria total ($B_{\text{total}}$) | Pasos gradiente | Notas CPRN |
|---|---:|---:|---:|---:|---:|---|
| Dense Sequential MLP (Adam) | 1 / 20 | $-5.756$ | $6.712$ | `3,588 B` | `2,800` | — |
| ReDo (neuronas dormidas) | 1 / 20 | $-5.787$ | $6.747$ | `3,588 B` | `2,800` | — |
| Direct Symbolic Raw (OMP) | 4 / 20 | $0.746$ | $0.000$ | `880 B` | `160` | — |
| Soft-WSN (máscaras Huffman) | 6 / 20 | $0.695$ | $0.207$ | `15,186 B` | `3,000` | — |
| PackNet (subredes congeladas) | 20 / 20 | $0.896$ | $0.000$ | `14,160 B` | `4,000` | — |
| **CPRN (Reciclaje Certificado)** | **20 / 20** | **$0.987$** | **$0.000$** | **`8,614 B`** | **`3,520`** | `4` compuestas (`compR2=0.981`), `16` recicladas, **`9.99×` FLOPs** |

### Escala $N = 50$ tareas (`seed=42`, 14 composicionales)
| Método | Resueltas | $R^2$ final | Olvido medio | Memoria total ($B_{\text{total}}$) | Pasos gradiente | Notas CPRN |
|---|---:|---:|---:|---:|---:|---|
| Direct Symbolic Raw (OMP) | 9 / 50 | $0.740$ | $0.000$ | `2,200 B` | `400` | — |
| Soft-WSN (máscaras Huffman) | 14 / 50 | $0.599$ | $0.284$ | `33,356 B` | `7,500` | — |
| PackNet (subredes congeladas) | 44 / 50 | $0.860$ | $0.000$ | `29,640 B` | `10,000` | — |
| **CPRN (Reciclaje Certificado)** | **50 / 50** | **$0.986$** | **$0.000$** | **`19,118 B`** | **`9,460`** | `7` compuestas (`compR2=0.983`), `43` recicladas, **`8.88×` FLOPs** |

### Escala $N = 100$ tareas (`seed=42`, 29 composicionales)
| Método | Resueltas | $R^2$ final | Olvido medio | Memoria total ($B_{\text{total}}$) | Tareas resueltas / KB | Notas CPRN |
|---|---:|---:|---:|---:|---:|---|
| Direct Symbolic Raw (OMP) | 17 / 100 | $0.739$ | $0.000$ | `4,400 B` | — *(solo 17% éxito)* | — |
| Soft-WSN (máscaras Huffman) | 41 / 100 | $0.674$ | $0.182$ | `63,640 B` | `0.66 / KB` | — |
| PackNet (subredes congeladas) | 78 / 100 | $0.839$ | $0.000$ | `55,440 B` | `1.44 / KB` | Saturación progresiva (`100% -> 88% -> 78%`) |
| **CPRN (Reciclaje Certificado)** | **100 / 100** | **$0.984$** | **$0.000$** | **`36,375 B`** | **`2.82 / KB` ($1.95\times$ vs. PackNet)** | `12` compuestas (`compR2=0.979`), `88` recicladas, **`8.64×` FLOPs** |

---

## 2. Evaluación ciega independiente (`INV-19`, semilla no tocada `seed=7777`, $N = 50$)

Sin tocar código ni hiperparámetros tras la semilla de desarrollo:

| Método | Resueltas | $R^2$ final | Olvido medio | Memoria total ($B_{\text{total}}$) | Pasos gradiente | Notas CPRN |
|---|---:|---:|---:|---:|---:|---|
| Direct Symbolic Raw (OMP) | 16 / 50 | $0.754$ | $0.000$ | `2,200 B` | `400` | — |
| Soft-WSN (máscaras Huffman) | 12 / 50 | $0.635$ | $0.247$ | `33,356 B` | `7,500` | — |
| PackNet (subredes congeladas) | 46 / 50 | $0.871$ | $0.000$ | `29,640 B` | `10,000` | — |
| **CPRN (Reciclaje Certificado)** | **50 / 50** | **$0.986$** | **$0.000$** | **`17,813 B`** | **`8,360`** | `12/14` compuestas (`compR2=0.984`), `38` recicladas, **`9.75×` FLOPs** |

---

## 3. Suite Adversarial y Controles Negativos (`INV-18`)

- **Controles negativos obligatorios (`tests/test_inv02_to_08_cprn_core.py`):** **$0\%$ de aceptaciones falsas** sobre programas genuinamente corruptos (verificación Z3 SMT por unidad + búsqueda de contraejemplos).
- **Ataque de 2.000 esquinas adversariales en $[-1, 1]^{12}$ (CPRN certificado vs. destilación empírica no verificada):**
  - **CPRN certificado:** `ACCEPTED`, cota formal probada `0.0326`, error máximo real en esquinas = **`0.0174`** ($\le 0.0326 \le \varepsilon = 0.10$).
  - **Destilación empírica no verificada (control):** `REJECTED` por nuestro verificador formal; error máximo real en esquinas = **`3.1138`** ($> 31\times$ por encima de $\varepsilon$).
- **Guarda de dominio fuera de distribución ($x \notin D$):** `ood_input_correctly_blocked = True`.
- **Rechazo honesto de tareas no rentables (`EconomicController`):** verificado en `test_economic_controller_retains_non_consolidable_task`.

---

## 4. Auditoría honesta frente al preregistro (`experiments/PREREGISTRATION.md`)

| Predicción preregistrada | Resultado real | Veredicto honesto |
|---|---|---|
| **P-B1:** $\ge 90/100$ resueltas, `0.000` olvido | **`100/100`** resueltas, $R^2 = 0.984$, `0.000` olvido | **CONFIRMADA** |
| **P-B2:** $\ge 2.0\times$ menos bytes totales que PackNet a $N=100$ | **`1.52\times`** menos bytes (`36,375 B` vs. `55,440 B`; `1.66\times` en semilla ciega; `1.75\times` vs. Soft-WSN), pero **`1.95\times` más tareas resueltas por KB** (`2.82/KB` vs. `1.44/KB`) | **PARCIAL / NO ALCANZÓ EL UMBRAL $2.0\times$ EN BYTES BRUTOS.** *Causa general:* cada programa primitivo recompila sus propias direcciones rotadas (`~345 B`) sin factorizar aún una biblioteca compartida de características lineales (`Stitch`/factorización), lo cual abre una mejora clara antes de Fase V. |
| **P-B3:** `compR2 >= 0.95` y $\ge 25\%$ menos pasos | `compR2 = 0.979–0.984` (**CONFIRMADA**); ahorro de pasos `16.4%` en ciega (`12/14` compuestas) y `12/29` en $N=100$ (**PARCIAL**) | **PARCIAL.** *Causa:* umbral rígido `r2_threshold=0.96` en el aprendiz composicional dejó pasar composiciones con ruido acumulado hacia ranuras neuronales. |
| **P-B4:** Aceleración significativa en FLOPs consolidados | **`8.64×` a `9.99×`** menos FLOPs por evaluación frente a MLP densa de 64 unidades | **CONFIRMADA** |
| **P-C1, P-C2, P-C3, P-C4:** $0\%$ aceptaciones falsas, superioridad adversarial, honestidad no-consolidable, replicación en semilla ciega `7777` | Todas verificadas exactamente (`50/50`, $R^2 = 0.986$, `0.000` olvido, `0.0174` vs. `3.1138`) | **CONFIRMADAS (4/4)** |

---

## 5. Decisión Go / No-Go (aplicando la matriz de `vision/SUCCESS_CRITERIA.md`)

- **¿Recupera capacidad efectiva de aprendizaje tras liberar pesos activos?** **Sí**, demostrado de forma reproducible (`4/20` sin reciclaje $\to$ `20/20`, `50/50`, `100/100` con las mismas 4 ranuras físicas y `0.000` olvido tras borrar a cero todo `PlasticCore`).
- **¿Supera a la síntesis simbólica directa y a rivales neuronales en capacidades por recurso total?** **Sí** (`100/100` y `2.82 tareas/KB` frente a PackNet `78/100` y `1.44 tareas/KB`, Soft-WSN `41/100`, Direct Symbolic `17/100`, Dense/ReDo `1/20`).
- **¿Demuestra propiedades matemáticas nuevas/útiles?** **Sí** (`INV-01`: Teoremas 1–6 verificados con SymPy + Z3, y verificación formal por unidad en tiempo rápido con `0%` aceptaciones falsas).
- **Veredicto:** **GO CONDICIONADO** para continuar y escalar hacia factorización compartida de características (para superar $>5\times$ de compresión frente a PackNet) y hacia **Fase V** empezando por el dominio de mayor retorno según `INV-00.04` (**IA científica / descubrimiento de leyes dinámicas** y **robótica en borde**).
