# INV-00.04 — Evaluación Cuantitativa de Utilidad frente a Productos Reales

> **Aviso, 2027-01-02.** Las entradas son constantes supuestas. Ninguna cifra de ahorro de este texto es una medición. Ver la [auditoría](../../research/AUDITORIA_INV00_A_INV58.md).

**Fecha:** 2026-12-29  
**Código ejecutable y reproducible:** [amdahl_cost_model.py](amdahl_cost_model.py)  
**Resultados generados:** [utility_simulation.json](utility_simulation.json)  
**Pruebas automatizadas:** [tests/test_inv00_economics.py](../../tests/test_inv00_economics.py)

---

## 1. Modelo económico realista (más allá de Amdahl ideal)

La Ley de Amdahl ideal $S_{\text{ideal}} = \frac{1}{(1-f) + f / S_c}$ sobreestima sistemáticamente el beneficio real porque ignora tres costes obligatorios:
1. **Sobrecoste de enrutamiento** $r_{\text{route}}$ (coste del `Knowledge Router` expresado como fracción de una inferencia base):
   $$T_{\text{CPRN}} = (1 - f) + \frac{f}{S_c} + r_{\text{route}}, \qquad S_{\text{real}} = \frac{1}{T_{\text{CPRN}}}$$
2. **Coste único amortizado de consolidación** $C_{\text{consolidate}}$ (descubrimiento + compilación + verificación formal, expresado en unidades de inferencias base).
3. **Optimizaciones que YA existen en los rivales de producción** ($S_{\text{rival}}$: *prompt caching*, decodificación especulativa en vLLM, cuantización INT4/FP8, TensorRT, modelos pequeños especializados).

Para que CPRN supere en coste total a un rival ya optimizado tras $N$ invocaciones, deben cumplirse **dos condiciones simultáneas**:
- **Umbral mínimo de fracción consolidable (condición asintótica):**
  $$f > f^* = \frac{1 + r_{\text{route}} - 1 / S_{\text{rival}}}{1 - 1 / S_c}$$
- **Horizonte mínimo de amortización (punto de equilibrio):**
  $$N > N^* = \frac{C_{\text{consolidate}}}{1 / S_{\text{rival}} - T_{\text{CPRN}}}$$

Si $f \le f^*$, CPRN **nunca** amortiza en cómputo puro ($N^* = \infty$), independientemente de cuántos millones de llamadas se ejecuten.

---

## 2. Resultados numéricos por dominio real (simulación ejecutada)

| Escenario / Producto real | $f$ | $S_c$ | $r_{\text{route}}$ | $S_{\text{rival}}$ ya existente | $S_{\text{ideal}}$ | $S_{\text{real}}$ CPRN | $f^*$ mínimo para empatar | $N^*$ equilibrio (llamadas) | Ratio coste total @ horizonte $H$ | Veredicto honesto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **LLM Frontera (ChatGPT/Claude + Prompt Caching $3\times$)** | 40% | $10\times$ | 5% | $3.0\times$ | $1.56\times$ | $1.45\times$ | **79.6%** | **Nunca** ($\infty$) | $2.22\times$ (más caro) | **NO VIABLE en coste puro:** el *prompt caching* ya gana asintóticamente salvo que $f > 80\%$. |
| **LLM Abierto + vLLM (Prefix Cache + SpecDec $2.2\times$) — Conservador** | 50% | $10\times$ | 4% | $2.2\times$ | $1.82\times$ | $1.69\times$ | **65.1%** | **Nunca** ($\infty$) | $1.34\times$ (más caro) | **NO VIABLE en coste puro:** requiere consolidar $> 65\%$ del tiempo solo para empatar a vLLM. |
| **LLM Abierto + vLLM ($2.2\times$) — Carga estructurada** | 80% | $15\times$ | 3% | $2.2\times$ | $3.95\times$ | $3.53\times$ | **61.7%** | **1.17M** | **$0.67\times$ ($-33.3\%$)** | **VIABLE** solo en cargas altamente estructuradas/repetitivas con millones de llamadas. |
| **Robótica autónoma en borde (TensorRT $1.5\times$)** | 75% | $12\times$ | 2% | $1.5\times$ | $3.20\times$ | $3.01\times$ | **38.6%** | **1.50M** | **$0.51\times$ ($-48.6\%$)** | **FUERTE CANDIDATO:** bucles de control a 50–100 Hz alcanzan $50\text{M}$ pasos rápido + valor añadido de reciclaje embarcado. |
| **Automatización empresarial (Odoo, flujos auditables)** | 85% | $20\times$ | 2% | $2.0\times$ | $5.19\times$ | $4.71\times$ | **54.7%** | **348K** | **$0.53\times$ ($-47.5\%$)** | **VIABLE condicionalmente:** solo compensa si las reglas se descubren de datos cambiantes y exigen contrato formal (si se pueden programar a mano, el código directo gana siempre). |
| **IA científica (leyes físicas / sistemas dinámicos)** | 85% | $25\times$ | 1% | $1.4\times$ | $5.43\times$ | $5.15\times$ | **30.8%** | **96K** | **$0.29\times$ ($-71.4\%$)** | **MEJOR PLAYA DE DESEMBARCO:** menor $f^*$ ($30.8\%$), amortización más rápida ($96\text{K}$ evals), altísima compresión $\Delta B \gg 0$ y valor intrínseco del certificado matemático. |

---

## 3. Conclusión estratégica de `INV-00.04`

1. **Error que hemos evitado a tiempo:** intentar justificar CPRN principalmente como «forma de ahorrar dinero en llamadas genéricas a ChatGPT/Claude o vLLM» **pierde matemáticamente** frente al *prompt caching* y la decodificación especulativa cuando $f < 65\%$–$80\%$.
2. **Dónde tiene CPRN ventaja real e insustituible frente a productos existentes:**
   - **Capacidad de aprendizaje continuo bajo hardware/presupuesto fijo** (reciclaje de plasticidad sin olvido certificado), que ni *prompt caching* ni vLLM resuelven.
   - **Garantías formales auditables** sobre sub-mecanismos extraídos ($\sup_{x \in D} d(f_\theta, p) \le \varepsilon$).
   - **Dominios con alta fracción consolidable y alto volumen amortizado:** primero **IA científica / sistemas dinámicos** ($f^* = 30.8\%$) y **robótica en borde** ($f^* = 38.6\%$), después **automatizaciones empresariales auditables** y **cargas estructuradas en modelos abiertos**.
