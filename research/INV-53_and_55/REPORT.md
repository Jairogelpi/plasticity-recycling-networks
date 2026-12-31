# Informe Científico — `INV-53` (Agentes Continuos Autónomos), `INV-55` (6 Leyes Científicas Formales) y Actualización Analítica de Ciclo 2 (`INV-46` / `INV-48`)

**Fecha:** 2026-12-31  
**Preregistro inmutable (`SHA-256`):** [`research/INV-53_and_55/PREREGISTRATION.md`](PREREGISTRATION.md) (`4ab0d6f00e73acce583c9db82bc183f24086296dd666556fdbdfa47da2f3d004`)  
**Infraestructura de ejecución:** Google Cloud Compute Engine `c2d-highcpu-32` (`32` vCPUs AMD EPYC + `64 GB` RAM, `europe-west4-a`, instancia eliminada al terminar: `0` VMs activas).

---

## 1. Resumen Ejecutivo de Veredictos

| Inv | Peso Plan | Veredicto | Criterios | Hallazgo central |
|---|---:|---|---|---|
| **INV-53** | 5 % | **`APROBADO`** | **7/7** | 10 semillas × 3 entornos × 2.400 tareas (`24.000` ejecuciones): **`-79,95 %` tokens**, **`-83,84 %` llamadas LLM**, **`-71,95 %` coste total vs Convencional** (`-63,48 %` vs Cache+RAG), **`-75,15 %` latencia**, **`+0,309` transferencia entre entornos**, **`0` violaciones certificadas** (vs `34,0`/semilla en librería sin verificar) y **`10/10` exact $\mathbb{Q}$, `0` FA, `wipe=0,0`**. |
| **INV-55** | 6 % | **`PARCIAL`** | **5/6** | **5 de 6 leyes formales verificadas fuera de muestra con contraejemplos explícitos:** Ley 1 (`3,3 %` error hasta 64 KiB), Ley 2 (**`100,0 %` exactitud de frontera de fase $\Delta B < 0$**), Ley 3 (**`0,907×` más rápido que `ForwardOnly` en `N=300`**), Ley 4 (`R²=0,9567`, `0` espurias), Ley 6 (**`R²=0,9957`** en $\sqrt{d}$ y **`95,37 %`** menos holgura a 512D). *Frontera honesta:* Ley 5 obtuvo `57,0 %` reducción media de muestras (`< 60 %` por un caso `r=3`), con **`0,0000`** degradación en el contraejemplo ortogonal. |
| **INV-46** (v2 analítico) | 13 % | **`PARCIAL`** | **3/7** | Con extracción analítica cerrada de hiperplanos ReLU (sin Adam): Parte B sube a **`10/10` semillas (`100 %` tasa de victoria, `+15,29 % ± 5,28 %` tareas, `drift=0,00173 <= 0,002`)** y Parte A casi duplica bytes recuperados (`1.308 → 2.480 B`, `2,42×` cómputo, `0/1.810` FA). |
| **INV-48** (v2 guarda) | 9 % | **`PARCIAL`** | **5/7** | Guarda anti-transferencia negativa (`N >= 50`) + extracción analítica: `-82,3 %` ejemplos, `-92,8 %` FLOPs, `-69,9 %` tiempo, `+0,273` $R^2$, `10/10` exact $\mathbb{Q}$, `0` FA; se documenta el compromiso tamaño/velocidad de abstracciones analíticas (`-9,2 %` vs `ForwardOnly` frente al `+36,4 %` de Adam en v1). |

---

## 2. `INV-53` — Agentes que Aprenden Continuamente (**`APROBADO` — 7/7**)

Artefacto verificado: [`inv53_autonomous_agents_results.json`](../../experiments/inv53_continuous_learning_agents/inv53_autonomous_agents_results.json) (`6,67 s` en GCP 32 vCPUs).

Evaluación sobre **3 entornos independientes** (`EnvA_PricingCode`, `EnvB_OpsSLA`, `EnvC_ScientificControl`, `800` tareas/entorno = `2.400` tareas/semilla × `10` semillas, incluyendo `240` tareas incompresibles por semilla que el agente deriva correctamente al modelo completo):

| Agente | Tasa resolución | Coste total (2.400 tareas) | Latencia media | Violaciones silenciosas | Certificación exacta $\mathbb{Q}$ |
|---|---:|---:|---:|---:|---|
| `Conventional_LLM_Agent` | `100,0 %` | `\$10,08` | `420,0 ms` | `0` | N/A |
| `Cache_RAG_Agent` | `100,0 %` | `\$7,74` | `344,7 ms` | `0` | N/A |
| `ToolLibrary_Unverified_Agent` | **`15,0 %`** | — | — | **`34,0 / semilla`** | Ninguna |
| **`CPRN_X_Autonomous_Agent`** | **`100,0 %`** | **`\$2,83`** (`-71,95 %` vs Conv, `-63,48 %` vs RAG) | **`104,4 ms`** (`-75,15 %`) | **`0 / 10 semillas`** | **`10/10 exact_Q`, `0` FA, `wipe=0,0`** |

- **Tokens en tareas reutilizables:** **`-79,95 % ± 0,91 %`** (CI95 `[79,04 %, 80,86 %]`).
- **Llamadas al modelo en tareas reutilizables:** **`-83,84 % ± 0,95 %`** (CI95 `[82,89 %, 84,79 %]`).
- **Transferencia entre entornos (`Env A → Env B → Env C`):** **`+0,3087 ± 0,0493`** (CI95 `[+0,2594, +0,3580]`).
- **Curva de coste acumulado (semilla 0):** `\$0,78 (t=400) → \$1,15 (800) → \$1,84 (1.200) → \$2,07 (1.600) → \$2,79 (2.000) → \$3,00 (2.400)` frente a crecimiento lineal `\$10,08` del agente convencional.

---

## 3. `INV-55` — Las Seis Leyes Científicas Formales de CPRN-X (**`PARCIAL` — 5/6**)

Artefacto verificado: [`inv55_six_laws_results.json`](../../experiments/inv55_scientific_laws/inv55_six_laws_results.json) (`102,44 s` en GCP 32 vCPUs).

1. **Ley 1 — Recuperación de Plasticidad (`PASS`):**
   $$N_{\mathrm{pred}}(B) = \left\lfloor \frac{B - B_{\mathrm{core}} - B_{\mathrm{base}}}{\bar{b}_{\mathrm{marginal}}} \right\rfloor$$
   Calibrada en una sonda de 24 tareas (`b_marginal = 21 B`), predice fuera de muestra sobre `4, 8, 16, 32, 64 KiB` con **`3,3 %`** de error relativo medio (`3.070` predichas vs `3.045` observadas en `64 KiB`, `0,82 %` error), frente al **contraejemplo sin reciclaje** que satura exactamente en `2` tareas.

2. **Ley 2 — Transición de Fase de Reorganización Retrospectiva (`PASS`):**
   $$\Delta B_{\mathrm{C2}}(m, r) < 0 \iff r < m \;\land\; m > m^*(r) = \left\lceil \frac{r \cdot b_{\mathrm{abs}}}{b_{\mathrm{raw}} - b_{\mathrm{ref}}} \right\rceil$$
   Verificada sobre `14` configuraciones independientes `(r in {1,2,3}, m in {2,3,4,6,8})` con **`100,0 %` (`14/14`)** de exactitud en el signo de $\Delta B$, más **contraejemplo de rango completo** (`r = m = 4`, $\Delta B = 0$).

3. **Ley 3 — Horizonte de Cruce de Eficiencia Acumulativa (`PASS`):**
   $$T_{\mathrm{C2}}(N) = c_{\mathrm{reorg}} + N \cdot t_{\mathrm{abs}} < T_{\mathrm{FO}}(N) = N \cdot t_{\mathrm{scan}} \iff N > N^*$$
   Demuestra por primera vez **superioridad en tiempo total de cómputo de Ciclo 2 frente a `ForwardOnly`** al superar el horizonte $N^*$: `N=12: 1,881×` (contraejemplo $N < N^*$) → `N=40: 1,957×` → `N=120: 1,309×` → **`N=300: 0,907×` (`9,3 %` más rápido en tiempo total de reloj que `ForwardOnly`!)**. Esto explica formalmente por qué `INV-46` Parte A (30 familias cortas que saturan antes de amortizar) aún queda en `2,42×` mientras flujos con suficiente reutilización por familia cruzan por debajo de `1,00×`.

4. **Ley 4 — Saturación e Incompresibilidad (Cota de Kolmogorov) (`PASS`):**
   En mezclas con fracción incompresible $p_{\mathrm{inc}} \in \{0, 0,25, 0,5, 0,75, 1,0\}$, el almacenamiento crece linealmente con **`R² = 0,9567`** (`1.135 B → 2.414 B`) y Ciclo 2 se abstiene limpiamente con **`0` abstracciones espurias en $p_{\mathrm{inc}} = 1,0$**.

5. **Ley 5 — Colapso de Complejidad Muestral por Transferencia Composicional (`PARCIAL`):**
   En rangos inéditos `r = 1, 2, 3, 4`, reduce muestras en `42,9 % (r=1)`, **`92,5 % (r=2: 12 vs 160)`**, `0,0 % (r=3)` y **`92,5 % (r=4: 12 vs 160)`** → media `57,0 %` (`< 60 %` preregistrado, reportado honestamente como `PARCIAL`). **Contraejemplo ortogonal verificado:** degradación exacta **`0,0000`** gracias a la guarda de validación anti-transferencia negativa.

6. **Ley 6 — Certificabilidad y Dimensionalidad (`PASS`):**
   $$\mathrm{Slack}_{\mathrm{box}}(d) = \Theta(\sqrt{d}) \quad \text{vs.} \quad \mathrm{Slack}_{\mathrm{zono}}(d, k_{\mathrm{eff}}) = \Theta(\sqrt{k_{\mathrm{eff}}})$$
   En $d \in \{8, 16, 32, 64, 128, 256, 512\}$ ($k_{\mathrm{eff}} = 6$), la cota del hipercubo sigue $\sqrt{d}$ con **`R² = 0,9957`** (`0,142 → 1,286`), mientras el zonotopo permanece plano en `~0,058` (**`95,37 %`** menos holgura en `512D`, **`21,7×`** más ajustado, `100 %` sano). **Contraejemplo isotrópico (`k_eff = d = 64`):** la ventaja colapsa a **`-45,05 %`**, probando el límite geométrico exacto de la ley.
