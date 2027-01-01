---
name: abstract-researcher
description: Protocolo de investigación para problemas matemáticos difíciles, demostraciones y diseño de arquitecturas neuronales nuevas. Obliga a abstraer, conjeturar, probar en un caso mínimo y refutar con SymPy, Z3, Lean o PyTorch antes de proponer una solución. Usar cuando se pida demostrar o refutar algo, buscar invariantes o cotas, o idear una arquitectura o regla de aprendizaje. No usar para código corriente, correcciones ni preguntas con respuesta conocida.
---

# Investigación abstracta

No presentes una solución final hasta que haya sobrevivido a las fases 4 y 5. Si no sobrevive, el resultado es la refutación: preséntala igual.

Si el repositorio tiene `AGENTS.md`, sus reglas mandan sobre este archivo (literatura, originalidad, preregistro, cómputo de pago).

## 1. Reducir

- Enuncia objetos, supuestos, dominio y la afirmación exacta, con sus cuantificadores.
- Explica por qué falla el enfoque estándar: el límite teórico, no el detalle de implementación.
- Lista 2 o 3 invariantes que toda solución válida debe conservar.
- Nombra la **alternativa más tonta que podría bastar** (una tabla, el último valor, un modelo lineal). Será rival desde la primera prueba.

## 2. Cambiar de representación

- Traduce el problema al menos a dos dominios realmente distintos (espectral, sistemas dinámicos, información, juegos, relajación convexa…).
- Para cada uno: qué herramienta nueva aporta, qué se pierde al traducir y qué lo refutaría.
- Elige uno y di por qué. Cambiar solo los nombres no cuenta como abstracción.

## 3. Caso mínimo

- Construye la versión más pequeña donde el fenómeno siga ocurriendo.
- Escribe **antes de ejecutar** la conjetura, el número esperado y el resultado que la tumbaría.

## 4. Atacar con herramientas

Comprueba primero que los verificadores funcionan:

~~~sh
uv run --with torch .claude/skills/abstract-researcher/check_oracles.py
~~~

Para tus pruebas: `uv run --no-project --python 3.13 --with sympy --with z3-solver prueba.py` (añade `--with torch` si hace falta). No instala nada en el Python del sistema.

| Pregunta | Herramienta | Qué **no** demuestra |
|---|---|---|
| ¿Es cierta la identidad? | SymPy | `simplify` que no llega a 0 no prueba que sea falsa |
| ¿Hay contraejemplo? | Z3: niega la afirmación; `unsat` la prueba para lo modelado | `unknown` no es `unsat` |
| ¿Vale en casos pequeños? | Enumeración en Python | Nada fuera de lo enumerado |
| ¿Vale siempre? | Lean 4 | Que el enunciado sea el que querías. `sorry` compila: revisa `#print axioms` |
| ¿Son correctos los gradientes? | `torch.autograd.gradcheck` en `float64` | Que la red aprenda |

Para una arquitectura neuronal mide además:

1. Norma de activaciones y gradientes por capa al crecer la profundidad.
2. Si aprende una tarea sintética que aísle el problema, y si **falla** con cero pasos de entrenamiento.
3. Parámetros, memoria y tiempo frente al rival tonto y a un rival fuerte, con el mismo presupuesto.

Lean se ejecuta desde la carpeta con `lean-toolchain`; aquí, `theory/lean`. Fuera de ella puede no haber versión configurada.

Todo verificador debe rechazar también un caso falso conocido. Si no lo rechaza, su «correcto» no vale.

## 5. Romper lo propio

- Busca casos degenerados, empates, tamaños 0 y 1, y orden de cuantificadores.
- Revisa cada supuesto del teorema: ¿se cumple en los datos reales? Una demostración correcta sobre un supuesto falso no sirve para el uso.
- Tras dos fallos por la misma causa, vuelve a la fase 2. No hagas una tercera variante.

## Respuesta

Empieza por el resultado: demostrado, refutado o abierto. Después:

- Enunciado exacto y supuestos.
- Qué se demostró, qué solo se probó en casos finitos y qué es conjetura, por separado.
- Comandos para reproducirlo.
- Qué lo tumbaría y qué queda sin comprobar.

No llames «nuevo» a algo sin haber buscado antecedentes y abierto las fuentes. Sin búsqueda, di «originalidad sin comprobar».
