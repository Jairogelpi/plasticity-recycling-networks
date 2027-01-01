# INV-64 · Tres especialistas no superan el criterio frente a transferencia lineal

**2027-01-01. Solo descriptivo.** Falló el control con donantes sin entrenamiento. Tampoco se alcanzó ninguno de los tres umbrales de ventaja del [preregistro](PREREGISTRATION.md). Huella SHA-256 local 58f0382fc303c4ba3ae93e843135c6cbfd5302a3a4d2dbe132cb0f03a672d01f, fijada antes de entrenar, sin sello de tiempo externo.

## Hechos observados

Aciertos con R² ≥ 0,75 en el tramo futuro. Cada bloque conserva los 15 donantes y añade 35 productos. Son nueve bloques disjuntos, con prefijos anidados de ventas del mismo panel de INV-63. Las tres columnas de objetivos no son independientes. El panel ya se había observado y excluye productos de precio constante en el tramo futuro.

| Método | 8 ventas /315 | 32 ventas /315 | 128 ventas /315 | Origen /135 | Total a 32 /450 | Estado B | CPU media a 32 por bloque, s |
|---|---:|---:|---:|---:|---:|---:|---:|
| N3 · tres redes seleccionadas | 148 | 183 | 197 | 75 | 258 | 4886 | 1,08937 |
| N15 · media de quince redes | 144 | 182 | 195 | 75 | 257 | 4781 | 1,26450 |
| L3 · tres regresiones seleccionadas | 135 | 179 | 194 | 80 | 259 | 1396 | 0,02135 |
| L15 · media de quince regresiones | 149 | 181 | 190 | 80 | 261 | 1291 | 0,01444 |
| P3 · redes con índices desplazados | 116 | 143 | 157 | 75 | 218 | 4886 | 1,15649 |
| Z3 · redes de origen sin entrenar | 27 | 55 | 62 | 0 | 55 | 4886 | 0,06276 |

## Decisiones congeladas a 32 ventas

- **H1 falla.** N3 gana dos objetivos sobre L15, +0,63 puntos porcentuales frente a los cinco exigidos. Supera a L15 en 4/9 bloques y a L3 en 4/9. Se exigían siete frente a cada uno.
- **H2 falla.** Frente a los índices desplazados, N3 añade 40 aciertos y gana 7/9 bloques. Frente a la media de quince redes solo añade uno, +0,32 puntos y 4/9. El control desplazado puede degradar una selección sin que esa selección mejore sustancialmente la media global.
- **H3 falla.** El saldo de N3 frente a L15 es −3/450, −0,67 puntos. La diferencia de +2 en objetivos no compensa −5 en origen.
- **Falsación.** Z3 resuelve 55/315 y su mayor R² medio de bloque llega a 0,6084. El selector y el ajuste afín sí usan etiquetas del objetivo. Una [reconstrucción posterior independiente](../../experiments/inv64_specialists/check_zero.py) generó los pesos a partir de las semillas, reajustó cada regresión omitiendo explícitamente una fila y reprodujo los 945 resultados de Z3 y todos los subconjuntos elegidos. Esto muestra que la selección puede aprovechar funciones aleatorias. No implica que todo el rendimiento neural proceda del azar.

**Decisión.** No escalar este selector como mejora sobre la transferencia lineal. La relación se define por error predictivo en los datos de ajuste, no por una taxonomía externa de productos. La prueba no descarta otras relaciones o regímenes. El resultado previo de L15 a 32 coincide con el de la transferencia lineal de INV-63, aunque aquí se cobra construir una biblioteca lineal propia.

## Recursos y solidez

Google Compute Engine c2d-highcpu-32, 30 procesos, un hilo por ajuste, Python 3.10.12 y NumPy 2.2.6. Se entrenaron las seis alternativas independientemente, sin reutilizar modelos de corridas anteriores. Un primer intento se interrumpió al leer coeficientes lineales FP32 con el lector FP16 de INV-62. Se corrigió el lector y se apartaron las salidas parciales en la VM. Sin cambiar datos, umbrales o modelos se repitió la matriz completa. La ejecución válida para mediciones tardó 4,402 s de pared, sin arranque, preparación, intento interrumpido, transferencia ni auditoría.

Mismos topes de 8192 B y 30 s CPU por bloque, método y tamaño. Máximo observado 4886 B y 1,460 s. No se igualó consumo efectivo ni RAM transitoria. A 32, N3 usó unas 3,8 veces los bytes y 75 veces la CPU de L15. Los tiempos dependen de la concurrencia. Cada [registro](results.json) desglosa CPU en adquisición, compilación y verificación de origen, selección y ajuste con empaquetado, e inferencia con ruta. Se excluyen carga, escritura y auditoría posterior. Las consultas nombran explícitamente el producto. L15 conserva los 15 modelos y calcula el vector medio al consultar.

La [auditoría](../../experiments/inv64_specialists/audit.py) recargó 162 archivos, reprodujo 8100 puntuaciones y verificó las rutas. Comprobó 1620 registros neuronales de origen con testigo, incluyendo repeticiones, y sus controles negativos con violación demostrada. Cero falsas aceptaciones. La mayor cota de sustitución fue 0,006637 en log precio, redondeada al alza. Se garantiza la fidelidad de la ruta almacenada con su adaptador fijo. No se garantiza que volver a seleccionar sobre FP32 elija los mismos índices ni que el precio predicho sea correcto. [Demostración](../../theory/inv64_selection.md).

## Reproducción desde la raíz

Con la caché numérica de INV-62 preparada y NumPy, ejecutar lo siguiente. El entrenamiento escribe el JSON y los modelos, por lo que conviene ejecutarlo en una copia separada. Se puede omitir la segunda línea para auditar lo guardado.

~~~sh
python experiments/inv64_specialists/check_loo.py
python experiments/inv64_specialists/run64.py
python experiments/inv64_specialists/check_zero.py
python experiments/inv64_specialists/audit.py
~~~

El último comando termina deliberadamente con INVALID tras la auditoría porque falló Z3. SHA-256 del JSON c22fcc65611d8d95f91106cc4a545eea6e200d2983520535360efcd81affb0e8. La copia descargada coincidió con la huella del paquete remoto. La VM quedó apagada.
