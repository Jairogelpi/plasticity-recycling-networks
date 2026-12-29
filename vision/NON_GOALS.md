# No-Objetivos y Trampas a Evitar (NON_GOALS)

Este documento delimita explícitamente lo que **CPRN NO es**, para evitar derivas hacia problemas ya resueltos, victorias artificiales o reclamaciones infladas.

---

## 1. Lo que CPRN NO pretende ser

1. **No es un proyecto de compresión estática de modelos** (cuantización, podado post-hoc, destilación red-a-red). El objetivo no es encoger un modelo ya entrenado para una tarea fija, sino recuperar plasticidad para seguir aprendiendo en un flujo continuo.
2. **No es un optimizador de prompts, memoria textual de agentes ni caché de respuestas LLM.** Aunque puede inspirar aplicaciones de agentes en Fase V, ahorrar tokens con caché o guardar *snippets* generados por un LLM sin extraer ni reciclar mecanismos neuronales internos **no** valida CPRN.
3. **No es un intento de descompilar completamente cualquier red arbitraria de caja negra.** Ese problema general es matemáticamente imposible en su forma irrestricta (teorema de conteo en `Counting.lean`) y el estudio post-hoc de redes arbitrarias pertenece a `neural-decompilation-lab`. CPRN diseña arquitecturas y reglas de aprendizaje que cooperen con la consolidación y sabe **cuándo conservar** un mecanismo en formato neuronal.
4. **No es un sustituto universal de la síntesis simbólica pura.** En problemas puramente discretos con un DSL completo conocido de antemano, la síntesis simbólica directa puede ser más adecuada; CPRN solo tiene sentido donde el núcleo neuronal aporta descubrimiento o representación que la síntesis pura no obtiene sola.
5. **No es un sistema que prometa almacenamiento infinito en memoria finita.** Ninguna arquitectura puede violar los límites de compresión de Shannon/Kolmogorov: las ganancias solo aparecen cuando existen regularidades, compresión neta o reutilización composicional.
6. **No es un verificador de «verdad sobre el mundo real».** Certificar que $\sup_{x \in D} d(f_\theta(x), p(x)) \le \varepsilon$ garantiza fidelidad al mecanismo neuronal dentro de $D$, **no** que la red neuronal original haya aprendido la ley verdadera del mundo físico ni que generalice fuera de $D$.

---

## 2. Trampas metodológicas prohibidas

- **Trampa de la memoria oculta:** comparar un $N_\theta$ fijo con un $K_t$ que crece sin límite frente a un rival de presupuesto fijo.
- **Trampa del coste oculto de compilación/verificación:** omitir del presupuesto computacional el tiempo empleado en descubrir, sintetizar y verificar programas.
- **Trampa del rival débil:** comparar contra un Transformer/RNN ingenuo sin replays, sin PackNet/WSN, sin Continual Backprop/ReDo y sin síntesis simbólica directa; o en aplicaciones LLM, comparar sin considerar *prompt caching* ni decodificación especulativa.
- **Trampa de la equivalencia meramente empírica:** declarar «sustitución certificada» basándose solo en precisión sobre un conjunto de prueba finito sin cotas formales ni controles negativos (como demostró `arXiv:2609.15533v1`, la fidelidad empírica se rompe fácilmente ante perturbaciones menores).
- **Trampa del etiquetado nuevo para ideas viejas:** reempaquetar un bucle System-1/System-2 o un aprendiz de bibliotecas existente con nombres nuevos sin demostrar el reciclaje certificado de pesos activos.
