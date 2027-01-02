# Rivales Científicos y Productos Reales (COMPETITORS)

> **Aviso, 2027-01-02.** Los umbrales de rentabilidad de la sección 3 salen de constantes supuestas, no de mediciones. Ver la [auditoría](../research/AUDITORIA_INV00_A_INV58.md).

CPRN debe evaluarse contra **dos frentes**: los mejores métodos académicos de aprendizaje continuo / neurosimbólico (`INV-14`–`INV-15`) y los sistemas/optimizaciones de producción reales (`INV-00.04` y Fase V). Nunca competir contra líneas base débiles.

---

## 1. Rivales científicos principales (para `INV-00.02`, `INV-14` y `INV-15`)

| Familia | Sistema rival | Referencia verificada | Mecanismo central | Punto fuerte frente a CPRN | Punto débil donde CPRN busca ventaja |
|---|---|---|---|---|---|
| **Subredes congeladas** | PackNet | [`arXiv:1711.05769v2`](https://arxiv.org/abs/1711.05769v2) | Podado iterativo + congelación de pesos por tarea. | Simple, $0\%$ de olvido, sin coste de síntesis/verificación. | Capacidad disponible cae monótonamente hasta saturarse. |
| **Subredes compartidas** | Soft-WSN / WSN | [`arXiv:2303.14962v1`](https://arxiv.org/abs/2303.14962v1) | Subredes ganadoras compartidas + compresión de máscaras. | Escala sublinealmente en memoria; muy fuerte en benchmarks estándar. | Todo conocimiento sigue en pesos neuronales; sin aceleración simbólica ni composición programática certificada. |
| **Reciclaje de plasticidad** | Continual Backprop / ReDo / SNR | [`10.1038/s41586-024-07711-7`](https://doi.org/10.1038/s41586-024-07711-7), [`2302.12902v2`](https://arxiv.org/abs/2302.12902v2), [`2410.20098v3`](https://arxiv.org/abs/2410.20098v3) | Reinicializa neuronas dormidas o de baja utilidad. | Mantiene plasticidad indefinidamente con sobrecoste mínimo. | No evita olvido de tareas pasadas ni recicla unidades activas útiles mediante consolidación simbólica. |
| **Programas neuronales almacenados** | Neurocoder | [`arXiv:2009.11443v1`](https://arxiv.org/abs/2009.11443v1) | Banco externo de módulos neuronales compuestos dinámicamente. | Flexible en datos continuos; buena composición neuronal. | Almacena pesos neuronales (costosos y opacos), sin código independiente ni garantías formales. |
| **Síntesis y bibliotecas** | DreamCoder / LILO / Palmarini 2024 | [`2006.08381v1`](https://arxiv.org/abs/2006.08381v1), [`2310.19791v4`](https://arxiv.org/abs/2310.19791v4), [`2306.07856v3`](https://arxiv.org/abs/2306.07856v3) | *Wake-sleep*, compresión de biblioteca (`Stitch`), descompilación de política de búsqueda. | Altísima compresión y composición exacta en dominios simbólicos con DSL. | Depende de un DSL previo y sufre en descubrimiento perceptivo/continuo de alta dimensión. |
| **Aprendizaje continuo neurosimbólico** | HOUDINI / NeSyBiCL / NeSyC | [`1804.00218v2`](https://arxiv.org/abs/1804.00218v2), [`2503.12635v1`](https://arxiv.org/abs/2503.12635v1), [`2503.00870v2`](https://arxiv.org/abs/2503.00870v2) | Híbridos System 1 neuronal + System 2 simbólico o módulos neuronales tipados. | Fuerte mitigación de olvido y buena transferencia composicional. | Sin certificación formal de sustitución red-a-código ni liberación/reciclaje medido de pesos activos a presupuesto total igualado. |

---

## 2. Productos y tecnologías reales (análisis honesto para `INV-00.04` y Fase V)

| Producto / Tecnología | Optimización existente que NO debemos subestimar | Qué podría aportar CPRN que merezca investigarse | Riesgo de irrelevancia |
|---|---|---|---|
| **ChatGPT / Claude (APIs frontera)** | *Prompt caching* con fuertes descuentos de entrada, enrutamiento a modelos pequeños (*routing*), *tool calling* y generación de código bajo demanda. | Base futura de capacidades consolidadas con garantías explícitas que no requieran invocar siempre el modelo completo. | Si solo ahorra tokens en prompts repetitivos, el *prompt caching* y el *code execution* ya cubren gran parte del caso sin nueva arquitectura. |
| **Qwen / Llama (pesos abiertos)** | Cuantización (FP8/INT4), LoRA/MoE, poda estructurada. | Sustitución certificada de mecanismos internos específicos en modelos de pesos abiertos y aprendizaje continuo modular sin degradación. | Alto riesgo por superposición en modelos densos ya preentrenados (`arXiv:2609.15533v1`). Más viable en modelos entrenados con sesgo modular. |
| **vLLM / SGLang** | *PagedAttention*, *prefix caching*, decodificación especulativa, *continuous batching*. | Evitar parte del cálculo neuronal sustituyéndolo por código exacto/certificado, en lugar de limitarse a acelerar multiplicaciones de matrices. | Techo de la Ley de Amdahl: si solo se consolida un $20\%$ del tiempo, incluso un $10\times$ ahí solo da $1.22\times$ global (y puede perder frente a decodificación especulativa). |
| **Sistemas de agentes (Voyager, SkillOpt, etc.)** | Bibliotecas de herramientas y optimización automática de prompts/skills. | Extraer mecanismos aprendidos desde pesos neuronales con contratos formales $(D, \varepsilon)$, más allá de prompts textuales sin garantía. | Si la aplicación solo necesita scripts Python escritos por un LLM con tests unitarios, no requiere reciclaje de plasticidad neuronal. |
| **Sistemas empresariales (p. ej., Odoo)** | Flujos deterministas, reglas de negocio explícitas, copilotos con herramientas. | Automatizaciones descubiertas por aprendizaje sobre patrones reales y consolidadas en programas auditables bajo contratos definidos. | Solo compensa cuando las reglas no son triviales de programar a mano y cambian continuamente con necesidad de auditoría formal. |
| **Robótica autónoma** | Políticas *visuomotor* compactas, control híbrido MPC + RL, bibliotecas de *skills* motoras. | Consolidar habilidades aprendidas en controladores ligeros y certificados (bajo hardware limitado en el borde) liberando la red embarcada para seguir aprendiendo. | Exige dominios continuos con perturbaciones físicas: las cotas de seguridad deben ser realistas y rápidas en tiempo real. |
| **IA científica** | Regresión simbólica (PySR), *Neural ODEs*, *PINNs* y descubrimiento de ecuaciones. | Descubrir, certificar, reutilizar y componer leyes físicas/matemáticas aprendidas en secuencias de sistemas relacionados. | Dominio natural muy prometedor porque existen leyes cortas, compresibles y reutilizables ($\Delta B \gg 0$). |

---

## 3. Resultados cuantitativos de `INV-00.04` (simulación de Amdahl + costes reales)

El análisis cuantitativo completo y reproducible está en [research/INV-00/UTILITY_ANALYSIS.md](../research/INV-00/UTILITY_ANALYSIS.md) y [research/INV-00/amdahl_cost_model.py](../research/INV-00/amdahl_cost_model.py) (verificado por `tests/test_inv00_economics.py`). Hallazgos clave:

- **LLM frontera con *prompt caching* ($3\times$) y carga general ($f=40\%$):** **no viable por cómputo puro** ($f^* = 79.6\%$, $N^* = \infty$). CPRN no debe venderse como sustituto del *prompt caching* en tráfico genérico.
- **vLLM optimizado ($2.2\times$) en carga mixta ($f=50\%$):** **no viable por cómputo puro** ($f^* = 65.1\%$, $N^* = \infty$). Solo pasa a ahorro neto ($-33.3\%$) en cargas altamente estructuradas ($f \ge 80\%$, $N^* \approx 1.17\text{M}$ llamadas).
- **Dominios donde CPRN sí presenta ventaja clara:** **IA científica** ($f^* = 30.8\%$, $N^* \approx 96\text{K}$, ahorro neto hasta $71.4\%$), **robótica en borde** ($f^* = 38.6\%$, $N^* \approx 1.5\text{M}$ pasos, ahorro neto $48.6\%$ + reciclaje de capacidad embarcada) y **flujos empresariales auditables** descubiertos de datos ($f^* = 54.7\%$, $N^* \approx 348\text{K}$).
