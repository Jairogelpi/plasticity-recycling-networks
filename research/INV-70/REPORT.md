# INV-70 · Coste de toda la vida de una biblioteca frente a cualquier aprendiz

Fecha: 2027-01-01. Base: `2c8d1ec`. Estado: **teoría verificada en Lean; no es evidencia empírica y no completa el 10/10.**

Código: [Lifetime.lean](../../theory/lean/CPRN/Lifetime.lean) · [Online.lean](../../theory/lean/CPRN/Online.lean) · [motor Python](../../architecture/library/online_library.py) · [pruebas](../../tests/test_online_library.py) · [enumeración](../../experiments/inv70_lifetime/) · [auditoría](AUDIT.txt).

## Parte A · Modelo sin ruido, con `r` conocido

Una tarea es una función sobre `n` entradas igual a una base común `b` más un residual. Las entradas donde hay residual están en un conjunto oculto `S`, `|S| ≤ r`, común a todas las tareas. Una etiqueta revela `f(i)` sin ruido. La biblioteca mide todo hasta haber descubierto `r` posiciones; después mide solo esas.

Un rival es cualquier árbol de decisión adaptativo. Como el árbol puede depender del historial, los teoremas cubren memoria y cómputo ilimitados.

## Qué queda demostrado

| Teorema | Contenido |
|---|---|
| `retained` | Tras cualquier secuencia, toda tarea aprendida se recupera exacta desde la biblioteca final y su fila. |
| `spent` | Etiquetas totales ≤ `warm·n + rest·r`, descubrimiento incluido. |
| `memory` | Índices y valores guardados ≤ `r + T·r` celdas, más `n` de la base común. |
| `half` | Si `warm` tareas revelan `S`, `4r ≤ n` y siguen al menos `4·warm` tareas con menos de `r` residuales: como máximo la mitad de etiquetas que cualquier aprendiz exacto **sin memoria entre tareas**. |
| `optimal` | En cada paso, ningún aprendiz exacto con el mismo historial y la misma promesa tiene mejor peor caso. |
| `shortfall` | Con menos etiquetas de las necesarias, el número de tareas vecinas falladas es al menos el déficit. |
| `no_free_transfer` | Sin la promesa `\|S\| ≤ r`, todo aprendiz exacto paga `n` en todas las tareas. |
| `no_double` | «≥ 2× frente a todo rival con el mismo acceso» obliga a utilidad cero si el rival puede ejecutar la misma política. |
| `broken_promise` | Con la promesa falsa, el archivo falla en silencio (control negativo). |

## Parte B · Con ruido, sin conocer `r` ni `n`

Cambia el protocolo: el sistema responde, después recibe el valor real de lo que respondió y corrige si falla. Consultas y observaciones se desvían de la verdad como mucho `L`, con ruido distinto en cada medida.

| Teorema | Contenido |
|---|---|
| `mistakes_bounded` | Los fallos **que dan de alta una posición** en toda la vida son ≤ `\|S\|`, sin depender del número de tareas, de respuestas ni del dominio. |
| `online_spec` | Etiquetas y valores guardados ≤ `T·\|S\|`. Toda entrada servida se recupera con error ≤ `2L`, o ≤ `L` si los residuales superan `2L`. |
| `approximate_base` | La base puede ser aproximada: `S` son solo las entradas donde falla en más de `E`. Error ≤ `2L + 3E`. |
| `unavoidable` | A todo predictor que solo aprenda de la retroalimentación se le pueden forzar `\|S\|` fallos: la cota es ajustada. |
| `noise_floor` | Ninguna respuesta puede garantizar error menor que `L`. |
| `noise_violation` | Si el ruido supera `L`, se archiva una posición falsa (control negativo). |

Alternativa descartada: auditar entradas al azar para no necesitar `r`. Su garantía solo limita tener `m` o más errores, y con `|S| < m` la base sola ya la cumple.

## Parte C · Conexión con el motor Python

`OnlineResidualLibrary` usa como base una habilidad del motor CPRN-X guardada en `.cprnx` y recargada.

- **Correspondencia:** 5.000 casos aleatorios dan el mismo resultado que el binario compilado desde la definición de Lean. Un mutante con la tolerancia desplazada en uno se detecta. Es contraste por pruebas, no demostración del código Python.
- **Demostración con una habilidad entrenada** (sintética, una semilla, 300 entradas, 12 tareas, 12 entradas alteradas): `|S| = 12`, 12 fallos en total, 132 etiquetas, error máximo 61 milésimas, 1.268 bytes sin contar la base.
- **Control de cero pasos:** la base sin entrenar da `|S| = 217` y 217 fallos. La calidad de la base entra en la teoría como `|S|`. No se ha comparado con bases no neuronales, así que **no demuestra ventaja de la red**.

## Consecuencia para el 10/10

El criterio «≥ 2× que el mejor rival a presupuesto equivalente» **no puede ser un teorema** si «rival» incluye a quien copie la política. Solo tiene sentido contra una lista cerrada de rivales ejecutados, y entonces es una medición, no una demostración. Lo máximo que se puede pedir a Lean es optimalidad, y es lo que demuestra `optimal` en esta familia.

## Límites

- **En los teoremas no interviene ninguna red neuronal.** La ventaja viene de recordar la estructura. No apoya la hipótesis de reciclaje de plasticidad; es coherente con INV-58 e INV-59, donde los métodos directos igualan o superan a la red.
- La ventaja de `half` es contra rivales sin memoria. Un rival con memoria puede empatar.
- Parte A: `r` y `b` son conocidos, no hay ruido y `S` no cambia. `full` exige que el historial revele las `r` posiciones; si nunca ocurre, no hay ahorro.
- `optimal` es peor caso por paso. En una tarea favorable, otra política podría parar antes.
- **Corrección tras INV-71:** la cota cuenta la primera vez que falla cada posición. Si el ruido está acotado por `L`, en las ya conocidas el error no pasa de `2L`. Si el valor cambia dentro de la tarea, esas posiciones pueden fallar sin límite y el teorema no lo cubre. [INV-71](../INV-71/REPORT.md) muestra que eso ocurre con datos reales y que la biblioteca pierde frente a guardar el último valor.
- Parte B: exige conocer una cota `L` del ruido y recibir el valor real después de responder. No cubre ruido sin cota, como el gaussiano. Solo garantiza las entradas ya servidas.
- Sin retroalimentación ni promesa no hay solución exacta barata: lo impide `no_free_transfer`.
- `unavoidable` cubre predictores que no hacen consultas. La biblioteca sí consulta las posiciones conocidas en cada tarea.
- Las celdas de los teoremas no son bytes. No se miden FLOPs, tiempo ni RAM pico.
- El dominio es un catálogo finito de entradas con índice, no un espacio continuo.

## Comprobaciones

- Enumeración exacta: el mejor árbol adaptativo cuesta lo mismo que la política en 110 historiales (`n ≤ 4` binario, `n ≤ 3` ternario); 3.540 secuencias recuperadas exactas.
- Parte B: 39.414 mundos pequeños enumerados con ruido. El error entre `L` y `2L` ocurre de verdad, así que la cota no es holgada por comodidad.
- `audit64.py`: compilación, `leanchecker` y `nanoda`, solo `propext`, `Classical.choice` y `Quot.sound`. 120 enunciados y 5.029 declaraciones.
- Control negativo: una copia con `sorry` en `no_double` hace fallar la auditoría.

## Originalidad

**Adaptado.** El más cercano es Balcan, Blum y Vempala (arXiv:1411.1490): aprenden en secuencia una representación común inicialmente desconocida y gastan menos etiquetas que por separado. La diferencia es que aquí el modelo es más simple, sin ruido, con cota inferior coincidente y comprobación mecánica. La cota inferior es el argumento estándar de sensibilidad en árboles de decisión. La cota de fallos de la parte B pertenece al modelo clásico de aprendizaje con cota de errores (Littlestone, 1988, doi:10.1007/BF00116827). No se reivindica novedad.

## Numeración

Había dos investigaciones llamadas INV-64. La de Lean pasa a ser **INV-64L** en esta rama; la experimental conserva su número. Los enlaces a commits ya publicados siguen funcionando. Cuatro registros compartidos usan ahora `merge=union` en `.gitattributes`. Un ensayo de fusión con la otra rama, incluidos sus cambios de INV-69 sin commit, termina sin conflictos ni líneas perdidas. La fusión debe hacerse con git en local: no se ha comprobado que el botón de GitHub respete esa regla.
