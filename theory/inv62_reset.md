# INV-62 · Qué conserva y qué puede mejorar un reinicio

## Igualdad funcional de R y F

**Deducción bajo supuestos.** Sea A la actualización determinista de un bloque de parámetros, con optimizador inicialmente vacío, I la inicialización dependiente solo de la semilla y posición, y C la compilación determinista de los pesos. Cada bloque tiene la misma forma. La biblioteca inmutable de tareas pasadas no se consulta al entrenar. Admitir depende solo del espacio restante y del tamaño fijo del registro.

1. Inicialmente ambas bibliotecas están vacías, tienen la misma cabecera y el mismo presupuesto de trabajo.
2. Si los prefijos son iguales, se toma la misma decisión de admisión. Si se omite la tarea no cambia ninguno.
3. En caso de admisión, escribir I en el bloque viejo y asignar uno nuevo con I produce los mismos valores. A recibe datos y estado idénticos. C y las comprobaciones obtienen el mismo registro. Añadirlo mantiene la igualdad del prefijo.
4. Por inducción, mientras ambos entren dentro del límite de CPU, la dirección física de los pesos no puede mejorar la puntuación. El resultado no cubre aprendizaje que reutilice representaciones previas, optimizadores con estado persistente o asignación con costes que crucen el límite.

**No interferencia.** Las rutas son claves distintas en un archivo de bytes inmutable. La consulta lee el registro correspondiente y su escala, nunca el slot. Al añadir una tarea solo cambia el contador y se concatena un registro sin modificar los anteriores. El nuevo contador no cambia la primera coincidencia previa. El núcleo tiene un único slot, sin otro consumidor de sus pesos, y los momentos de Adam se descartan tras cada ajuste. Sobrescribir los arrays no altera ninguna función publicada. W deliberadamente conserva los pesos como inicialización de la siguiente tarea. Esta prueba protege las consultas consolidadas, no afirma que W sea independiente del historial.

## Cota de sustitución

**Adaptado**, especialización al bloque aislado de los argumentos de error directo de CPRN. Para x en [-1,1]^6, concatenar un 1 a x da u con norma infinito 1. Sean aᵢ las columnas de entrada con sesgo, vᵢ sus pesos de salida y s el vector de salto con sesgo final. La red es la suma de s·u y vᵢ ReLU(aᵢ·u). Primas indican parámetros del archivo.

1. El error lineal está acotado por ‖s−s′‖₁.
2. Sumar y restar v′ᵢ ReLU(aᵢ·u) acota el error de una neurona por |vᵢ−v′ᵢ| ‖aᵢ‖₁ + |v′ᵢ| ‖aᵢ−a′ᵢ‖₁, por desigualdad triangular y Lipschitz 1 de ReLU.
3. Sumar y restar vᵢ ReLU(a′ᵢ·u) da otra cota, |vᵢ| ‖aᵢ−a′ᵢ‖₁ + |vᵢ−v′ᵢ| max(0,b′ᵢ + ‖W′ᵢ‖₁), donde b es el sesgo y W excluye el sesgo.
4. Se suma sobre las cuatro neuronas en cada cálculo y se añade el término lineal. La primera implementación opera con fracciones y la segunda con enteros en unidades de 2⁻¹⁴⁹. El máximo de las dos cotas se redondea hacia arriba y se vuelve a comparar como racional con 3/10. Las escalas de salida idénticas multiplican la cota por la desviación almacenada en unidades originales. No se cubren los redondeos de las multiplicaciones del intérprete.

## Presupuesto lógico

La cabecera ocupa 16 B. Cada registro paga 8 B de clave, 1 B de formato, 2 B de longitud y 8 B de escala. El bloque activo tiene 39 parámetros de 4 B. Para P el bloque pasa a ser el registro congelado. En R, F, W, A, Z y Q se cuentan 156 B durante la exportación además del archivo. En TD se contabiliza el predictor final, sin convertir candidatos temporales en estado persistente. Se excluyen memoria temporal de entrenamiento, duplicaciones transitorias de serialización y trazas del evaluador. No es una cota de RAM física.

| Método | Bytes por registro | Capacidad por conteo |
|---|---:|---:|
| P | 19 + 156 | ⌊4080/175⌋ = 23 |
| R, W, F, Z | 19 + 78 + 8 | ⌊3924/105⌋ = 37 |
| Q | 19 + 78 | ⌊3924/97⌋ = 40 |
| A | 19 + 78 + 8 + 156 | ⌊3924/261⌋ = 15 |

La cota escalar no basta para auditar desde cero la correspondencia con los pesos originales. Solo A conserva ese testigo. El conteo predice registros, nunca aciertos. [Mediciones](../research/INV-62/REPORT.md).
