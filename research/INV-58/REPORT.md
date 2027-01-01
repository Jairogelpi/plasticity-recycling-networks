# INV-58 — ¿Hace falta el núcleo neuronal? Informe

**Veredicto:** H1 y H2 confirmadas (semillas 300–319, una sola ejecución, preregistro `db0cca6f…`).
**Consecuencia:** en este benchmark, la ventaja de `INV-57` no justifica el núcleo neuronal. Se activa el criterio de `AGENTS.md` 3.6: «si no supera a la síntesis simbólica directa, reformular o rechazar el papel del núcleo neuronal».

Todos usan 8 KiB por semilla, y los rivales directos ajustan las mismas 150 muestras por tarea.

| Método | Tareas con R² ≥ 0,75 | Frente al diccionario (IC95) | Con R² ≥ 0,95 (IC95) |
|---|---:|---|---|
| Diccionario certificado (`INV-57`) | 463,2 | referencia | referencia |
| `shared`: base lineal compartida, sin red | 460,4 | -0,4 % (-2,6 a +2,0) | +52,5 % (+42,1 a +63,3) |
| `quadratic`: regresión cuadrática por tarea | 424,0 | -8,2 % (-10,3 a -6,1) | +50,6 % (+41,7 a +60,0) |
| `hinge`: bisagras por tarea | 183,8 | -60,2 % (-61,2 a -59,2) | -28,6 % (-32,9 a -24,0) |

Los tres rivales directos juntos tardan 4,6 s por semilla en un PC. `INV-57` tardó 1.318 s de media en la VM con todas sus variantes; no es una comparación de cómputo controlada.

## Límites

- Tareas sintéticas. La base de bisagras se parece a las funciones del generador; `quadratic`, que es genérica, resuelve menos tareas pero también gana en precisión alta.
- Los rivales directos necesitan las etiquetas; el diccionario solo necesita los programas ya aprendidos. No llevan certificado, aunque tampoco hay una red que sustituir.
- **No hecho:** datos reales y abaratar el diccionario, que formaban parte de la idea inicial de `INV-58` y quedaron fuera del preregistro. La prueba de viabilidad con UCI Online Retail se paró por falta de `sklearn` en el PC.

Código: [direct_rivals.py](../../experiments/inv58_direct_rivals/direct_rivals.py). Datos: [direct_rivals_confirm.json](../../experiments/inv58_direct_rivals/direct_rivals_confirm.json).
