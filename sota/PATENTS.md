# Auditoría Sistemática de Patentes y Tesis — CPRN (`INV-00.01`)

**Fecha de ejecución:** 2026-12-29  
**Alcance:** barrido sistemático en Google Patents (`patents.google.com`) y repositorios de tesis doctorales (2022–2026) sobre los 4 ejes de CPRN (extracción simbólica/reglas, aprendizaje continuo sin olvido mediante subredes/poda, reciclaje de plasticidad, verificación formal de equivalencia).

> **Advertencia legal honesta:** esta auditoría técnica descarta colisiones evidentes con patentes públicas recuperadas en el barrido `INV-00.01`, pero **no sustituye un informe legal de libertad de operación (FTO) ni una búsqueda oficial de examinador de patentes** antes de una explotación comercial.

---

## 1. Registro de patentes cercanas verificadas

| Publicación | Titular | Título / Enfoque técnico | Nivel (`Conocido`/`Adaptado`/`Distinto`) | Diferencia técnica frente a CPRN |
|---|---|---|---|---|
| **US20240119291A1** | NVIDIA Corporation | *Dynamic neural network model sparsification* — generación de subredes mediante podado/eliminación iterativa de parámetros en aprendizaje continuo. | **Conocido (poda/subredes)** | Aísla subredes dentro de la red neuronal (estilo PackNet/sparsification); no compila mecanismos a código simbólico independiente ni libera pesos activos mediante certificación formal. |
| **US20240202538A1** | SRI International Inc. | *System design for an integrated lifelong machine learning agent* — arquitectura de agente de aprendizaje continuo/permanente con gestión de representaciones y compromiso estabilidad–plasticidad. | **Conocido (arquitectura lifelong)** | Diseña gestión de memoria y adaptación neuronal/modular, pero no sustituye circuitos neuronales activos por programas simbólicos formalmente certificados para reciclar esos pesos. |
| **US12682215B2** | *(Concedida)* | *Flexible machine learning* — equivalentes dispersos de redes densas, conectividad de modos y rutas de subredes para aprendizaje continuo sin olvido. | **Conocido (subredes dispersas)** | Conserva todo el conocimiento en pesos/subredes neuronales; la capacidad sigue limitada al medio neuronal sin extracción certificada a código. |
| **US20250036962A1** | *(Publicada 2025)* | *Model augmentation framework for domain assisted continual learning in deep learning* — subredes extensoras *plug-and-play* para retener clases previas al añadir dominios nuevos. | **Conocido (expansión modular)** | Expande el modelo añadiendo subredes en lugar de reciclar capacidad neuronal fija mediante consolidación simbólica certificada. |
| **US20250094810A1** | *(Publicada 2025)* | *Adaptable and continually learning neural network architecture* — enrutamiento dinámico a adaptadores/reconfiguradores para cambios de distribución. | **Conocido (enrutamiento adaptativo)** | Enruta entre adaptadores neuronales; no compila ni certifica equivalencia funcional/causal de circuitos retirados. |
| **US12260328 (IBM LNN)** | IBM | *Logical Neural Networks* — neuronas diferenciables asociadas a conectivas lógicas reales; permite entrenar y extraer reglas simbólicas de alto peso. | **Conocido (extracción neurosimbólica)** | Exige estructurar la red como lógica proposicional/FO diferenciable desde el inicio y no realiza reciclaje certificado de plasticidad de neuronas activas en aprendizaje continuo. |
| **US11645526 / US12197861** | IBM | Aprendizaje neurosimbólico de reglas multi-salto sobre texto y actualización conjunta de diccionarios/reglas mediante retroalimentación neuronal. | **Conocido (reglas neurosimbólicas)** | Enfocado en razonamiento sobre grafos/texto con reglas lógicas; no certifica sustitución de circuitos continuos ($\sup_{x \in D} d(f_\theta, p) \le \varepsilon$) ni no-interferencia causal para reinicializar pesos. |

### Conclusión del barrido de patentes (`INV-00.01`)
Ninguna patente localizada cubre el mecanismo integrado de CPRN: *(i) compilación de mecanismos neuronales activos a programas independientes, (ii) certificación formal de equivalencia en $D$ y no-interferencia causal, y (iii) retiro/reinicialización de esos pesos activos para reciclar plasticidad bajo presupuesto total comparable*.

---

## 2. Registro de tesis doctorales relevantes (2023–2026)

| Autor / Institución | Año | Título | Qué aprovechamos | Brecha frente a CPRN |
|---|---|---|---|---|
| **Shibhansh Dohare** (Univ. of Alberta) | 2025 | *Learning Forever using Artificial Neural Networks* | Marco completo sobre pérdida de plasticidad y *Continual Backpropagation*. | Solo reinicializa unidades de baja utilidad/inactivas; no conserva capacidades pasadas mediante compilación simbólica certificada. |
| **Federico Adolfi** (Univ. of Bristol) | 2023/2024 | *The Computational Complexity of Circuit Discovery for Inner Interpretability* | Límites de complejidad parametrizada del descubrimiento de circuitos (guía para `INV-01.02` e `INV-09`: sin sesgo modular, el descubrimiento es intratable). | Analiza complejidad en redes estáticas; no aborda aprendizaje continuo ni reciclaje. |
| **Emile van Krieken** (VU Amsterdam) | 2024 | *Optimisation in Neurosymbolic Learning Systems* | Lecciones sobre cuellos de botella de optimización diferenciable neurosimbólica (guía para `INV-10`). | No trata certificación formal de reemplazos ni reciclaje de capacidad neuronal. |
| **Shraddha Govind Barke** (UC San Diego) | 2024 | *Neuro-Symbolic Program Synthesis for Data-Efficient Learning* | Patrones de interacción neural–simbólica eficientes en datos para síntesis de programas. | Síntesis de programas asistida por redes, no descompilación certificada de mecanismos internos para liberar plasticidad. |

---

## 3. Consultas de seguimiento registradas (para re-auditoría antes de publicación)
- **Q1 (CPC `G06N3/08`, `G06N5/02`):** `("neural network") AND ("symbolic program" OR "executable code") AND ("free weights" OR "reclaim capacity" OR "reset neurons" OR "plasticity") AND ("continual learning" OR "lifelong learning")`
- **Q2:** `("continual learning" OR "catastrophic forgetting") AND ("subnetwork" OR "circuit") AND ("compile" OR "decompile" OR "distill into code") AND ("formal verification" OR "equivalence")`
- **Q3:** `("interpretable replacement" OR "circuit discovery") AND ("formal verification" OR "reachability") AND ("continual learning")`
