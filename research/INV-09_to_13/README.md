# Fase III (`INV-09` a `INV-13`) — Arquitectura y Regla de Aprendizaje Orientada a Consolidación

> **Aviso, 2027-01-02.** Cifras correctas, pero el 4/20 sale por construcción y los presupuestos no son iguales. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Estado:** **COMPLETADA** (2026-12-29)  
**Preregistro:** [experiments/PREREGISTRATION.md](../../experiments/PREREGISTRATION.md) (Experimento A)  
**Código y resultados crudos:** [experiments/run_fase3_ablation.py](../../experiments/run_fase3_ablation.py) · [experiments/fase3_ablation_results.json](../../experiments/fase3_ablation_results.json)

---

## Diseño co-diseñado (`INV-09`–`INV-13`)

- **Representación (`INV-09`):** núcleo plástico modular en ranuras aisladas (`PlasticCore`, `n_slots=4`, `hidden_dim_per_slot=12`, total `2,736 B` para todo el núcleo neuronal) que garantiza $\delta_g \equiv 0$ (Teorema 3).
- **Regla de aprendizaje orientada a consolidación (`INV-10`):** rampa suave tras la fase inicial de descubrimiento (evitando la caída de precisión observada en NDL `INV-06`) combinando:
  $$\mathcal{L} = \mathcal{L}_{\text{tarea}} + \lambda_1 C_{\text{ejecución}}(\text{group-L1 por neurona}) + \lambda_2 C_{\text{descripción}}(\text{L1 dispersión } W_1) + \lambda_3 C_{\text{consolidación}}(\text{sensibilidad de intervalo})$$
- **Ciclo integrado (`INV-11`–`INV-13`):** [architecture/cprn.py](../../architecture/cprn.py).

---

## Resultados de la ablación preregistrada (20 tareas, `seed=42`, sin composición para aislar efectos)

| Variante | Tareas resueltas ($R^2 \ge 0.80$) | $R^2$ medio (20 tareas) | Consolidadas y recicladas | Bytes medios / programa | Neuronas activas medias | Memoria total $B_{\text{total}}$ | Olvido tras borrar `PlasticCore` a cero |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`CPRN_Full` (Reg ON + Reciclaje ON)** | **20 / 20** | **$0.988$** | **20 / 20** | **$345.2\text{ B}$** | **$8.05$** | **`9,769 B`** | **`0.000`** |
| `CPRN_NoReg` (Reg OFF + Reciclaje ON) | 20 / 20 | $0.986$ | 20 / 20 | $511.7\text{ B}$ | $11.85$ | `13,098 B` | `0.000` |
| `CPRN_NoRecycle` (Reg ON + Reciclaje OFF) | 4 / 20 | $-0.601$ | 0 / 20 | — | — | `2,736 B` | `0.000` |

### Veredicto frente al preregistro (Experimento A)
- **P-A1 (CONFIRMADA):** sin reciclaje, 4 ranuras físicas se saturan exactamente en `4/20` tareas; con reciclaje certificado resuelven `20/20` ($5\times$ más capacidades con las mismas 4 ranuras).
- **P-A2 (CONFIRMADA con holgura):** la regla de aprendizaje orientada a consolidación reduce el tamaño medio de los programas compilados en **$-32.5\%$** (`345.2 B` frente a `511.7 B`, bajando de `11.85` a `8.05` neuronas activas por programa) y reduce $B_{\text{total}}$ en **`3,329 B`** sin perder precisión (`0.988` vs. `0.986`).
- **P-A3 (CONFIRMADA):** borrar a cero todos los pesos de `PlasticCore` produce exactamente **`0.000`** de olvido sobre las 20 tareas consolidadas.
