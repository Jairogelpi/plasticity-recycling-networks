# Matriz de Originalidad y Veredicto de Factibilidad — CPRN

> **Aviso, 2027-01-02.** «No encontrado» no equivale a original, y la ventaja que justificaba la aportación no se demostró. Ver la [auditoría](../research/AUDITORIA_INV00_A_INV58.md).

**Fecha:** 2026-12-29 *(actualizada tras lectura completa de los 4 artículos más cercanos, auditoría de 7 repositorios clonados y barrido de patentes/tesis en `INV-00.01`–`INV-00.02`)*  
**Escala obligatoria (`AGENTS.md`):**
- **Conocido:** ya existe publicado bajo supuestos equivalentes → **reutilizar como bloque, no vender como aportación original**.
- **Adaptado:** extensión directa de resultados existentes → **declarar con honestidad la adaptación**.
- **No encontrado:** no localizado en la revisión sistemática de `INV-00.01` (arXiv, OpenAlex, Google Patents, tesis 2022–2026 y texto completo de los 4 artículos más cercanos) → **candidato sólido a investigación original**.

---

## 1. Matriz de originalidad por capacidad

| Capacidad / Componente | Nivel | Trabajo más cercano verificado | Diferencia en una sola frase |
|---|---|---|---|
| Descubrimiento automático de circuitos con garantías formales continuas | **Conocido** | Hadad, Katz & Bassan (feb 2026, [`arXiv:2602.16823v1`](https://arxiv.org/abs/2602.16823v1)) | Certifica subcircuitos y *robust patching* dentro de una red estática, sin compilar a código independiente ni liberar pesos. |
| Entrenamiento consciente de verificación para redes de reemplazo | **Conocido / Adaptado** | Ladner & Althoff (sep 2026, [`arXiv:2609.15533v1`](https://arxiv.org/abs/2609.15533v1)); BIMT ([`arXiv:2305.08746v3`](https://arxiv.org/abs/2305.08746v3)) | Entrena redes de reemplazo neuronales (IRNs) para auditoría estática o módulos visuales, no mecanismos diseñados para compilación simbólica y retiro de pesos en aprendizaje continuo. |
| Descubrimiento e identificabilidad de abstracciones causales | **Conocido** | Saulus & Lacoste-Julien (jun 2026, [`arXiv:2606.19594v1`](https://arxiv.org/abs/2606.19594v1)); Lorenz & Tull (feb 2026, [`arXiv:2602.16612v1`](https://arxiv.org/abs/2602.16612v1)); Geiger et al. ([`arXiv:2303.02536v4`](https://arxiv.org/abs/2303.02536v4)) | Identifica modelos causales abstractos de sistemas observados, pero no los convierte en sustituciones certificadas que liberen capacidad neuronal. |
| Extraer primitivas simbólicas aprovechando conocimiento neuronal amortizado | **Conocido** | Palmarini, Lucas & Siddharth (ICML 2024, [`arXiv:2306.07856v3`](https://arxiv.org/abs/2306.07856v3)) | Descompila una política de búsqueda de DreamCoder dentro de un DSL predefinido, sin verificación formal sobre dominios continuos ni reciclaje de parámetros. |
| Aprendizaje continuo neurosimbólico (System 1 neuronal + System 2 simbólico, incluyendo reinicio de cabeza neuronal) | **Conocido** | NeSyBiCL (mar 2025, [`arXiv:2503.12635v1`](https://arxiv.org/abs/2503.12635v1), Alg. 1 L8); NeSyC ([`arXiv:2503.00870v2`](https://arxiv.org/abs/2503.00870v2)); HOUDINI ([`arXiv:1804.00218v2`](https://arxiv.org/abs/1804.00218v2)) | NeSyBiCL reinicia el MLP tras cada tarea **descartando** lo aprendido por la red y delegando tareas pasadas a un detector de objetos congelado + grafos predefinidos (`90.8% -> 68.4%`), sin extraer código de los pesos, sin certificar equivalencia ni acotar `KB^(t)`. |
| Almacenar y componer programas modulares en memoria externa | **Conocido** | Neurocoder (ICML 2022, [`arXiv:2009.11443v1`](https://arxiv.org/abs/2009.11443v1)); LILO ([`arXiv:2310.19791v4`](https://arxiv.org/abs/2310.19791v4)) | Neurocoder guarda pesos neuronales (sin código simbólico ni certificados); LILO refactoriza código generado por LLMs (sin descompilar pesos ni reciclar plasticidad). |
| Reinicializar/reciclar neuronas para mantener plasticidad en aprendizaje continuo | **Conocido** | Continual Backprop (Dohare et al., *Nature* 2024, [`10.1038/s41586-024-07711-7`](https://doi.org/10.1038/s41586-024-07711-7)); ReDo ([`arXiv:2302.12902v2`](https://arxiv.org/abs/2302.12902v2)); SNR ([`arXiv:2410.20098v3`](https://arxiv.org/abs/2410.20098v3)) | Solo recicla neuronas **dormidas, muertas o de baja utilidad** (o destruye tareas antiguas); nunca retira neuronas **activas y útiles** tras certificar su migración a código simbólico. |
| Empaquetar múltiples tareas en una red fija sin olvido | **Conocido** | PackNet ([`arXiv:1711.05769v2`](https://arxiv.org/abs/1711.05769v2)); Soft-WSN ([`arXiv:2303.14962v1`](https://arxiv.org/abs/2303.14962v1)) | Congela subredes dentro del medio neuronal, por lo que la capacidad disponible se satura progresivamente. |
| **Regla de aprendizaje y arquitectura co-diseñadas para compilación simbólica certificada y retiro seguro de pesos** | **Adaptado / Parcial** | BIMT ([`arXiv:2305.08746v3`](https://arxiv.org/abs/2305.08746v3)) + Verification-Aware IRN ([`arXiv:2609.15533v1`](https://arxiv.org/abs/2609.15533v1)) + NDL `Cascade.lean` | Existen antecedentes parciales de modularidad y entrenamiento consciente de verificación, pero no formulados para maximizar el dividendo de consolidación $\Delta B$ y la no-interferencia causal en un ciclo continuo. |
| **Reciclaje certificado de plasticidad de neuronas activas con prueba de no-interferencia causal y reutilización en bucle cerrado** | **No encontrado** *(candidato a investigación original)* | Frontera más cercana: intersección vacía de NeSyBiCL ([`2503.12635`](https://arxiv.org/abs/2503.12635v1)) + Formal MI ([`2602.16823`](https://arxiv.org/abs/2602.16823v1)) + Continual Backprop (*Nature* 2024) | No se ha encontrado ningún sistema que transforme un mecanismo neuronal **activo** en código independiente certificado (equivalencia en $D$ + no-interferencia causal), libere y reinicialice sus pesos para recuperar plasticidad, y componga $K_t$ en nuevas tareas. |
| **Demostración de ventaja acumulativa neta bajo presupuesto total igualado (red + $K_t$ + enrutador + costes de verificación)** | **Pendiente de demostrar** *(brecha empírica y teórica abierta)* | Ningún antecedente encontrado compara bajo contabilidad estricta $B_{\text{total}}$ y $C_{\text{total}}$ contra PackNet/Soft-WSN + NeSyBiCL + síntesis directa | Exige demostrar tanto el régimen teórico donde $\Delta B > 0$ (o ganancia composicional) como ventaja experimental reproducible en 20/50/100 tareas. |

---

## 2. Veredicto fundamentado sobre las 3 preguntas de arranque

### A. ¿Se puede hacer? (Factibilidad)
**Sí, de forma condicional — no sobre redes densas arbitrarias, sino sobre arquitecturas favorables a la consolidación y familias de tareas estructuradas.**
- Cada subproblema técnico crítico (descubrimiento formal de circuitos continuos `2602.16823`, entrenamiento consciente de verificación `2609.15533`, modularidad aprendida `2305.08746` + `2401.03646`, verificación local en cascadas `Cascade.lean`, recuperación de plasticidad mediante reinicialización *Nature* 2024 / `2302.12902` / `2410.20098`) cuenta ya con demostraciones científicas sólidas entre 2023 y 2026.
- El riesgo técnico principal **no** es que los bloques sean imposibles por separado, sino la **eficiencia del cierre del bucle**: conseguir no-interferencia causal limpia, dividendo neto $\Delta B > 0$ (o composición amortizada) y costes de verificación asumibles.

### B. ¿Hay conocimiento anterior aprovechable?
**Sí, abundante y de altísimo nivel (incluyendo 2025–2026):**
- No hay que reinventar el verificador formal desde cero (aprovechar ideas de `2602.16823`, `2609.15533`, `2401.06379` y `Cascade.lean` de NDL).
- No hay que reinventar el entrenamiento modular ni las métricas de plasticidad (aprovechar BIMT `2305.08746`, ReDo `2302.12902`, SNR `2410.20098`, redundancia local `2607.13432`).
- No hay que reinventar las líneas base (comparar directamente contra PackNet, Soft-WSN, Continual Backprop, NeSyBiCL, DreamCoder/LILO y Palmarini 2024).

### C. ¿Estamos haciendo algo ya resuelto o hay aportación científica real?
**No está resuelto, siempre que mantengamos el listón donde está la verdadera brecha.**
- Si CPRN se redujera a «guardar programas simbólicos junto a una red neuronal» → **ya está resuelto** (HOUDINI, DreamCoder, LILO, NeSyBiCL, NeSyC).
- Si CPRN se redujera a «reiniciar neuronas inactivas para no perder plasticidad» → **ya está resuelto** (Continual Backprop, ReDo, SNR).
- Si CPRN se redujera a «descubrir circuitos con garantías formales en un modelo estático» → **ya está resuelto** (`2602.16823`, `2609.15533`).
- **Dónde reside la aportación genuinamente abierta:** en el **principio acoplado de reciclaje certificado de plasticidad de unidades activas** (con condiciones formales de no-interferencia causal, entrenamiento orientado a consolidabilidad y prueba teórica + experimental de que reciclar mecanismos certificados supera en capacidad/recurso total a congelar pesos, reiniciar neuronas muertas o sintetizar simbólicamente desde cero).

---

## 3. Las 4 amenazas adversariales que deben guiar `INV-00` e `INV-01`

1. **Amenaza de la memoria oculta:** si $K_t$ consume tantos bytes como los pesos retirados, no hay ventaja frente a PackNet/Soft-WSN.
2. **Amenaza de la síntesis directa:** si la tarea tiene un DSL limpio y no necesita aprendizaje representacional, DreamCoder/LILO ganan sin núcleo neuronal.
3. **Amenaza de la superposición:** si los pesos activos no se pueden aislar causalmente, el reciclaje rompe tareas no consolidadas.
4. **Amenaza económica (Amdahl + verificación):** si el coste de descubrimiento/verificación no se amortiza o la fracción consolidable $f$ es pequeña, el ahorro global desaparece.
