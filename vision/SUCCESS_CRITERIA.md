# Criterios de Éxito, Diseño Experimental y Decisión Go / No-Go

> **Regla de preregistro:** ningún objetivo cuantitativo aquí listado es un resultado obtenido. Todos los criterios deben calibrarse y congelarse **antes** de abrir los conjuntos de evaluación reservados (`evaluation/`).

---

## 1. Experimento principal (demostración científica central)

No basta con que CPRN funcione en aislamiento: debe demostrar algo que los mejores métodos actuales **no puedan conseguir con el mismo presupuesto total**.

### Configuración del experimento
- **Secuencias de tareas:** 20, 50 y 100 tareas secuenciales que combinen descubrimiento representacional/continuo (donde el aprendizaje por gradiente aporte valor real frente a búsqueda simbólica ciega) con sub-mecanismos algorítmicos y composicionales consolidables.
- **Sistemas en competición:**
  1. **Control 1:** Transformer / RNN convencional (entrenamiento secuencial estándar).
  2. **Control 2:** Aprendizaje continuo de subredes congeladas y plasticidad — PackNet (`arXiv:1711.05769`), Soft-WSN (`arXiv:2303.14962`) y Continual Backprop (*Nature* 2024) / ReDo (`arXiv:2302.12902`) / SNR (`arXiv:2410.20098`).
  3. **Control 3:** Aprendizaje continuo neurosimbólico / de biblioteca — DreamCoder (`arXiv:2006.08381`), HOUDINI (`arXiv:1804.00218`), LILO (`arXiv:2310.19791`), Palmarini et al. (`arXiv:2306.07856`) y NeSyBiCL (`arXiv:2503.12635`).
  4. **Control 4:** Síntesis simbólica directa (sin núcleo neuronal plástico para el aprendizaje de tareas).
  5. **Control 5:** Destilación y consolidación externas post-hoc (sin entrenamiento orientado a consolidación ni reciclaje certificado de pesos activos).
  6. **Experimental:** Arquitectura **CPRN**.

### Variables estrictamente igualadas
1. **Presupuesto total de almacenamiento ($B_{\text{total}}$):** suma exacta en bytes de pesos neuronales, máscaras, biblioteca $K_t$, enrutador, metadatos y certificados.
2. **Presupuesto computacional total ($C_{\text{total}}$):** FLOPs / tiempo de entrenamiento + descubrimiento + compilación + verificación + enrutamiento + inferencia.
3. **Datos de entrenamiento y dificultad de tareas:** mismo flujo de experiencias, mismas semillas y conjuntos de evaluación ciegos.
4. **Protocolo de verificación independiente:** todos los certificados se re-verifican con un comprobador externo congelado y baterías de controles negativos reales.

---

## 2. Objetivos finales orientativos (a calibrar antes de evaluación reservada)

| Propiedad | Objetivo final orientativo | Condición de medida |
|---|---|---|
| **Conocimiento acumulado** | Al menos $2\times$ más capacidades útiles que el mejor rival de presupuesto total equivalente. | Tasa de tareas resueltas por encima del umbral en 50–100 tareas a igual $B_{\text{total}}$ y $C_{\text{total}}$. |
| **Olvido en lo certificado** | $0\%$ de degradación dentro de los contratos certificados $(D, \varepsilon)$. | Comprobación exhaustiva / formal en el dominio $D$ tras nuevas etapas de aprendizaje. |
| **Independencia ejecutiva** | $100\%$ de las capacidades consolidadas ejecutables sin los pesos neuronales retirados. | Ejecución aislada de $K_t$ con pesos retirados puestos a cero o aleatorios. |
| **Generalización composicional** | Superar al mejor rival en composiciones completamente nuevas no vistas durante el entrenamiento. | Conjunto reservado de tareas compuestas a partir de mecanismos previos. |
| **Aceleración en lo consolidado** | Hasta $10\times$ de reducción de coste en las operaciones consolidadas (reportando siempre la aceleración global real bajo la Ley de Amdahl). | FLOPs / latencia reales incluyendo coste del `Knowledge Router`. |
| **Eficiencia de aprendizaje futuro** | Requerir menos pasos/datos que los controles para adquirir capacidades posteriores que compongan mecanismos ya consolidados. | Curva de muestras/FLOPs por tarea $t = 1 \dots 100$. |
| **Solidez del verificador** | $100\%$ de certificados aceptados validados por verificador independiente y $0\%$ de aceptaciones falsas sobre controles negativos reales. | Batería adversarial de programas erróneos con violación verificada de $\sup_{x \in D} d(f_\theta, p) > \varepsilon$. |

---

## 3. Matriz de decisión Go / No-Go (aprobar, reformular o abandonar)

| Resultado observado | Decisión obligatoria |
|---|---|
| Solo combina mecanismos existentes sin principio propio ni ventaja neta | **Abandonar** la pretensión de originalidad científica. |
| Solo ahorra tokens o llamadas a LLM sin reciclaje real de capacidad neuronal | Reclasificar como ingeniería/optimización de agentes, **no** como nueva arquitectura neuronal. |
| No supera a la síntesis simbólica directa en el dominio evaluado | **Reformular** el tipo de tarea o cuestionar la necesidad del núcleo neuronal. |
| Liberar pesos no recupera capacidad efectiva de aprendizaje (o rompe mecanismos restantes) | **Revisar en raíz o abandonar** la hipótesis central de reciclaje de plasticidad. |
| Demuestra una propiedad matemática nueva y útil (p. ej., condiciones necesarias/suficientes de reciclaje certificado o no interferencia causal) | **Publicación científica potencial** (teórica). |
| Aumenta de forma reproducible las capacidades útiles por unidad de recurso total frente al SOTA | **Continuar y escalar** a Fase IV–V. |
| Demuestra ventajas reproducibles frente a productos/optimizaciones reales (incluyendo caché, decodificación especulativa, vLLM) | Desarrollar como tecnología aplicable (Fase V). |
