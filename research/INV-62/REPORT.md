# INV-62 · El archivo compacto conserva más tareas que FP32. Reiniciar no aporta una ventaja demostrada

**2027-01-01. Resultado descriptivo. Falló el control a cero pasos.** El [preregistro](PREREGISTRATION.md) local se fijó antes del entrenamiento con SHA-256 fab6c14fd7506d984cf136743550e18169bb371f4e3a256ff454d687c0200694, sin sello de tiempo externo. Se conserva el umbral original.

## Observaciones

Nueve secuencias disjuntas de 50 productos UCI Online Retail. Por tarea, 150 ventas de entrenamiento del primer 70 % y evaluación en el 30 % posterior. Acierto con R² ≥ 0,75 en log precio. Una consulta identifica explícitamente el producto. Las columnas de aciertos son medias sobre secuencias, no porcentajes. El máximo de bytes incluye estado activo durante la exportación.

| Método | Guardadas | Aciertos a 20 | Aciertos a 50 | Nuevos tras 20 | Máx. B | CPU media s |
|---|---:|---:|---:|---:|---:|---:|
| R, exportar y reiniciar | 37 | 11,33 | 21,89 | 10,56 | 4057 | 3,244 |
| W, exportar y continuar | 37 | 11,00 | 22,11 | 11,11 | 4057 | 3,412 |
| F, especialista nuevo con exportación idéntica | 37 | 11,33 | 21,89 | 10,56 | 4057 | 3,415 |
| P, congelar FP32 | 23 | 11,33 | 13,11 | 1,78 | 4041 | 1,583 |
| Q, especialista FP16 sin certificado | 40 | 11,33 | 23,22 | 11,89 | 4052 | 2,427 |
| A, conservar además testigo FP32 | 15 | 8,33 | 8,33 | 0 | 4087 | 1,018 |
| Z, cero pasos | 37 | 0,11 | 0,11 | 0 | 4057 | 0,075 |
| TD, regresiones y XGBoost | 50 | 11,11 | 28,89 | 17,78 | 3308 | 0,246 |

### Contrastes congelados

- **H1, solo descriptiva.** R obtiene 197 aciertos frente a 118 de P, +66,95 % y 9/9 victorias. Se alcanzan los umbrales numéricos. En las 207 posiciones comunes hay cero cambios de acierto y los 79 adicionales proceden de las posiciones 24–37. Este desglose posterior distingue espacio liberado de mejora al entrenar.
- **H2, sin apoyo.** R obtiene 197 frente a 199 de W, −1,01 % y 3/9 victorias. Los nueve archivos R y F son idénticos byte a byte. A igual inicialización y estado, la asignación física no altera lo aprendido. [Prueba y cotas](../../theory/inv62_reset.md).
- **H3, sin apoyo.** R pierde 9/9 frente a Q y frente a TD, −5,74 % y −24,23 % respectivamente. Q reproduce los mismos pesos FP16 de R en los 333 registros comunes y admite tres más por secuencia. TD no ofrece equivalencia con una red. Es un rival de utilidad predictiva.
- **Coste de auditoría autónoma.** R, W, F y Z conservan una cota escalar de 8 B tras comprobar la equivalencia en línea. No permite repetir la prueba por sí sola. A incluye los 156 B de pesos originales por tarea y cae a 75 aciertos totales. No hay un programa simbólico más sencillo, se preserva la estructura de la red cuantizada.

### Falsación y verificaciones

Z logró 1 acierto de 333, semilla 6201, posición 16, R² = 0,7584781068361375. Todas sus medias por secuencia fueron negativas. El criterio exigía también cero aciertos. La [reproducción independiente posterior](../../experiments/inv62_recycling/reproduce_zero.py) reconstruyó esa red desde su semilla y las escalas de entrenamiento y obtuvo 0,7584781068361374 en 77 ventas. No importa el entrenador ni los registros de salida. No hay selección de anchura por validación. Este hecho no demuestra una fuga ni invalida las cotas matemáticas, pero impide la conclusión confirmatoria prevista.

Se comprobaron 1467 sustituciones con dos cálculos racionales sobre toda la caja, máximo 0,022363 redondeado hacia arriba frente a ε = 0,30 en unidades estandarizadas. Cero rechazos de candidatos, cero falsas aceptaciones en 1467 controles con violación comprobada en el origen. Prueba separada con 25 redes y 50 controles, incluidos 25 errores de salto detectables fuera del origen. No se usa R² como certificado. Se borró el slot final cuando seguía activo y no cambió ninguna salida archivada al reconsultar. Auditoría local de 72 archivos y 2484 puntuaciones, más reverificación de las 135 parejas con testigo de A. La auditoría devuelve deliberadamente error por el fallo de Z.

### Recursos y alcance

Mismo techo de 4096 B lógicos y 30 s de CPU por método y flujo, distinto consumo. Máximo 3,473 s. Google Compute Engine c2d-highcpu-32 con 30 procesos, un hilo por proceso. Cálculo de los 72 casos en 7,203 s de pared, sin arranque, preparación ni transferencia. Cada fila de [results.json](results.json) detalla tiempo total, ajuste y búsqueda, codificación y verificación, enrutamiento e inferencia. Las trazas del evaluador no se usan al aprender. Los límites excluyen RAM transitoria, carga inicial y escritura de trazas. No se igualó RAM pico ni se midió el rendimiento tras gastar exactamente los 30 s. La VM se apagó tras recuperar los datos.

Es una cohorte ya utilizada en INV-59 y filtrada por variación del precio incluso en test. No se ensayaron redes densas con pesos compartidos ni todos los rivales de aprendizaje continuo. No generalizar a otros dominios. **Decisión** no atribuir al reinicio ni al reciclaje físico una mejora de plasticidad. Una futura prueba debe distinguir expresamente retención por compresión de mejora de aprendizaje en tareas posteriores y fijar cualquier nueva regla de control antes de usar datos nuevos.

## Reproducción

Desde la raíz, usar Python 3.10.12 y las [versiones de INV-60](../INV-60/versions.txt). Se necesita la caché original de INV-59 cuya huella comprueba prepare.py. Solo se trasladaron claves de producto resumidas y matrices numéricas del conjunto público. Para repetir el entrenamiento ejecutar run.py tras prepare.py en una copia separada, ya que se sobrescriben los resultados. Para auditar los guardados basta ejecutar lo siguiente.

~~~sh
python experiments/inv62_recycling/prepare.py
python experiments/inv62_recycling/bounds.py
python experiments/inv62_recycling/reproduce_zero.py
python experiments/inv62_recycling/audit.py
~~~

El último comando debe terminar con INVALID por el control cero. SHA-256 del JSON de resultados 6ce3d086491144d9455d5e6dc7d9e118f049d6b224203464d6410f24b930672d. Los tiempos variarán en nuevas ejecuciones.
