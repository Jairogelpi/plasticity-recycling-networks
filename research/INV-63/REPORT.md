# INV-63 · Transferencia a productos con pocas ventas

**2027-01-01. Resultado descriptivo.** Falló el control con donantes sin entrenamiento. El [preregistro local](PREREGISTRATION.md) y su huella se fijaron antes del entrenamiento. No tiene sello de tiempo externo.

## Medición

315 productos objetivo en nueve bloques disjuntos. Cada bloque conserva los 15 programas con testigo de INV-62 y añade 35 predictores. Cada columna de aciertos corresponde a un ajuste independiente con un prefijo de ventas del mismo muestreo. El umbral es R² ≥ 0,75 en el 30 % posterior de cada historial. Las columnas no son réplicas independientes.

| Método | 8 ventas | 32 ventas | 128 ventas | Máximo B | CPU adicional a 8, s por bloque |
|---|---:|---:|---:|---:|---:|
| N · media de programas neuronales y ajuste afín | 144 | 182 | 195 | 4779 | 0,108 |
| B · media de regresiones y ajuste afín | 149 | 181 | 190 | 4527 | 0,049 |
| L · lineal desde cero | 116 | 163 | 187 | 5199 | 0,047 |
| D · cuadrática desde cero | 91 | 128 | 171 | 8139 | 0,063 |
| S · red desde cero | 90 | 138 | 179 | 7385 | 6,491 |
| Z · donantes sin entrenar y ajuste afín | 2 | 3 | 3 | 5669 | 0,111 |

## Decisiones frente a las predicciones previas

- **H1 alcanza el umbral numérico, sin confirmación.** Con ocho ventas N aventaja a L en 28 productos, 8,89 puntos porcentuales. N gana en los nueve bloques a cada rival entrenado desde cero.
- **H2 falla.** N con ocho ventas resuelve 144 frente a 163 de L con 32. No se acredita un ahorro de cuatro veces en etiquetas.
- **H3 falla.** Con ocho ventas N pierde por cinco productos frente a B y solo gana un bloque. Con 128 la diferencia cambia de signo, comparación secundaria que no rescata H3.
- **H4 falla.** N aprende dos parámetros por producto frente a siete de L, pero requiere más CPU incremental. Ambos conservan la misma biblioteca inicial. Cada registro N añade 8 B de ruta, 8 de parámetros y 8 de cota. En B cada registro añade 16 B y el bloque comparte 28 B de coeficientes.
- **Falsación.** El adaptador de Z sí recibe etiquetas del objetivo. A ocho ventas Z alcanza 0,78566 y 0,78338 de R² en dos productos. Su mayor media de bloque es 0,226, superior al máximo permitido de 0,05. Una [reconstrucción posterior independiente](../../experiments/inv63_transfer/check_zero.py) reprodujo las 945 puntuaciones de Z desde las semillas y los datos. Los ocho aciertos entre tamaños corresponden a cuatro productos distintos. Se conserva la invalidación de la atribución neural. Estos resultados no establecen que los donantes entrenados carezcan de valor.

## Verificación y costes

Los 135 programas originales se comprobaron de nuevo en cada ejecución pertinente con las dos cotas exactas y controles negativos de INV-62. Se recargaron 162 archivos, se reprodujeron 5670 puntuaciones objetivo y se comprobó la igualdad de 2430 consultas por tarea antigua, contando repeticiones. Máxima cota de sustitución 0,002735 en log precio, redondeada hacia arriba. Protege al mismo adaptador frente al cambio de FP32 a FP16 de los donantes. No certifica el R² ni la exactitud de los precios. [Demostración](../../theory/inv63_transfer.md).

Cada ejecución pagó la biblioteca inicial de 3931 B y su adquisición histórica, 1,018 s de CPU de media de INV-62. El máximo incluyendo ese coste fue 8,134 s redondeado hacia arriba, bajo el tope de 30 s. Máximo 8139 de 8192 B. El coste histórico se midió en Google Cloud y el incremental localmente en Windows con Python 3.14.10 y NumPy 2.5.5. La suma sirve para la contabilidad fijada, no equivale a una medida en hardware uniforme. El reloj de CPU local es grueso para fases cortas. Los [resultados](results.json) desglosan reverificación, preparación, ajuste con compilación e inferencia con ruta. Se excluyen memoria temporal, carga, auditoría y escritura de evidencias. No se igualó RAM pico.

El panel de INV-59 y 62 se había observado y está condicionado por variación del precio futuro. B dispone de las 150 ventas de cada donante al construir su resumen y paga su ajuste. N solo necesita los programas anteriores. Este escenario mide el valor de reutilización condicionado a mantener A. No prueba ventaja de ciclo completo desde un estado vacío. No hay prueba de superioridad general frente a otros métodos ni de aprendizaje continuo ilimitado.

**Decisión.** Conservar la transferencia lineal como control fuerte. No escalar la media neuronal como arquitectura superior. Una pregunta pendiente es si la transferencia conserva su ventaja cuando los datos históricos de origen ya no están disponibles para ningún método y cada uno prepara su resumen durante la adquisición.

## Reproducción desde la raíz

Con la caché preparada de INV-62, ejecutar los dos últimos comandos para auditar lo guardado. El primero vuelve a entrenar y escribe los archivos, por lo que debe ejecutarse en una copia separada. El último devuelve código 1 por el fallo científico esperado de Z, después de la recarga.

~~~sh
python experiments/inv63_transfer/run63.py
python experiments/inv63_transfer/check_zero.py
python experiments/inv63_transfer/audit.py
~~~

SHA-256 del JSON original c146a628035f5cb49b1484df2e508d7b3d6429b3436b980b3cb68862c415bb0d.
