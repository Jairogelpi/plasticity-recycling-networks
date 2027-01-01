# INV-58 — ¿Hace falta el núcleo neuronal? Rivales directos (Preregistro, BLOQUEADO antes de la confirmación)

**Fecha:** 2026-12-31. Huella en `PREREGISTRATION.sha256`.

## Pregunta

`INV-57` comparó el diccionario certificado solo con métodos que parten de las mismas redes. `AGENTS.md` 3.6 exige además superar a la síntesis directa. Aquí se ajustan modelos simples **a las mismas 150 muestras por tarea, sin red neuronal**, con el mismo presupuesto (8 KiB) y todos los bytes contados:

- `quadratic`: regresión por tarea sobre `(1, x, x²)` con pesos de 8 bits.
- `hinge`: igual, sobre bisagras aditivas por variable.
- `shared`: bisagras con **una base lineal compartida** (SVD truncada) y códigos de 8 bits por tarea. El rango se elige por ajuste en entrenamiento.

## Hipótesis (semillas 300–319, emparejadas con los resultados ya guardados de `INV-57`)

- **H1:** `shared` no resuelve menos tareas que el diccionario certificado (`R² ≥ 0,75`): IC95 inferior `≥ −5 %`.
- **H2:** con `R² ≥ 0,95`, `shared` resuelve `≥ 25 %` más, con IC95 inferior `> 0`.

**Consecuencia:** si se cumple H1, la ventaja de `INV-57` **no justifica el núcleo neuronal** en este benchmark, y solo queda como ventaja frente a métodos que parten de redes ya entrenadas.

## Ya sabido (desarrollo, semillas 42–51 y 101–106)

`shared` 459,2 tareas (311,8 con `R² ≥ 0,95`); `quadratic` 423,1 (299,9); diccionario certificado 458,9. Los resultados del diccionario en 300–319 ya se conocen; los de los rivales directos no. **Predicción:** se cumplen H1 y H2.

## Límites

- La base de bisagras se parece a las funciones del generador; por eso se informa también `quadratic`, que es genérica.
- Los rivales directos necesitan las etiquetas. El diccionario solo necesita los programas ya aprendidos.
- Los rivales directos no llevan certificado de equivalencia, pero tampoco tienen una red que sustituir.
