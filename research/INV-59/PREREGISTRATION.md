# INV-59 — Con datos reales, ¿aporta algo la red neuronal? (Preregistro, BLOQUEADO antes de la confirmación)

**Fecha:** 2026-12-31. Huella en `PREREGISTRATION.sha256`. Código: `experiments/inv59_real_data/run_inv59.py`.

## Pregunta

En tareas sintéticas (`INV-58`), una regresión directa sin red iguala al diccionario certificado. ¿Ocurre también con datos reales?

## Datos

- **Productos:** UCI Online Retail. Una tarea por producto con ≥ 250 ventas: predecir el logaritmo del precio unitario a partir de cantidad, cliente identificado, Reino Unido, hora, día de la semana y día del año. Se entrena con 150 ventas del primer 70 % del historial y se evalúa en el 30 % final. Los productos se reparten por hash: 160 de desarrollo y **459 reservados, sin mirar sus resultados**. Se excluyen los de precio constante en alguno de los dos tramos.
- **Tablas no lineales:** UCI Energy Efficiency (calefacción, refrigeración) y Wine Quality (tinto, blanco), 70/30. Aquí la red tiene más oportunidad.

## Métodos

- **Diccionario certificado** (`INV-57`, ε = 0,30) sin cambiar el algoritmo; tamaños 5–70. Tiene 4.096 B más 428 B gratis por el coste fijo del motor.
- **Directos sin red:** `linear`, `quadratic` y `shared` (base compartida), 4.096 B, 8 bits.
- **Sin límite de bytes ni certificado:** redes de 4 y 8 neuronas frente a regresiones, por producto.
- **Tablas:** red INT8 (1–16 neuronas) frente a regresión directa INT8 con los mismos bytes; cada lado elige con validación interna.

## Hipótesis (semillas 400–409; IC95 remuestreando productos)

- **H1, no hay señal que solo vea la red:** `R²(red de 8) − R²(lineal)` tiene IC95 superior `< 0,02` (R² de cada producto acotado por abajo en −1).
- **H2, el diccionario pierde frente a `shared`:** la diferencia en % de productos resueltos (`R² ≥ 0,75`) tiene IC95 superior `< 0`.
- **H3, la red aporta en datos no lineales:** a 256 B gana `≥ 0,01` de `R²` medio en al menos 2 de las 4 tablas.

**Validez:** 0 falsas aceptaciones, auditoría exacta y recarga correctas, presupuesto respetado y 0 tareas resueltas sin entrenar la red (Kill-Switch, 3 semillas). Si falla algo, H2 no se evalúa.

**Decisión fijada de antemano:** con H1 y H2 confirmadas y H3 rechazada, se recomienda reformular CPRN sin núcleo neuronal. Si H3 se cumple, la red conserva un papel solo en datos no lineales. Si H1 o H2 fallan, se mantiene y se investiga dónde ayuda.

## Ya sabido (desarrollo: 160 productos, semillas 1–3)

Resueltas: `shared` 81,7; `linear` 66,7; diccionario 59,0 con tamaños 5–50. Red de 8 menos lineal: −0,009 (−0,021 a +0,004). A 256 B la red gana `≥ 0,01` en 1 de 4 tablas (vino tinto). **Predicción:** H1 y H2 se cumplen, H3 no.

Tras la primera prueba de desarrollo se añadieron tamaños pequeños al diccionario (a favor de la red) y un modelo directo más rico en las tablas (en contra).

## Límites

- El precio por producto es casi lineal en estas variables: un caso difícil para que una red destaque.
- 4.096 B permiten a `shared` guardar todos los productos, así que su ventaja podría ser mayor con menos memoria.
- Las tablas de H3 son las mismas que en desarrollo, con otras particiones: H3 no es una confirmación con datos nuevos.
- Los rivales directos necesitan las etiquetas y no llevan certificado.
