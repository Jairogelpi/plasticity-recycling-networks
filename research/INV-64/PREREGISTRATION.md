# INV-64 · Preregistro local del 2027-01-01

## Pregunta y alternativas

¿Supera reutilizar tres mecanismos neuronales relacionados a la transferencia lineal bajo un presupuesto total común? Tres enfoques previos a revisar antecedentes: proximidad de distribuciones de entradas, afinidad predictiva por validación cruzada y mezcla regularizada de todas las funciones. Se fija la segunda para evitar identificar proximidad de precios con capacidad de transferencia. La hipótesis adversaria es que seleccionar con pocos datos añade ruido o explota inicializaciones aleatorias. Una relación será predictiva en la muestra de ajuste, no una categoría semántica conocida ni una etiqueta del test.

## Datos y análisis

Misma caché INV-62 (SHA-256 574cb7148032088c8acb166b6965bd52b1dcdf7653c30ad8e17752b6d2245386), función stream de INV-63. Nueve bloques disjuntos 6201–6209 de 50 productos UCI Online Retail. Los 15 primeros aportan 150 ventas cada uno y los 35 siguientes aportan prefijos de n=8,32,128 ventas del primer 70 %. Test único en 30 % posterior, R² sin truncar sobre log precio y acierto si R² ≥0,75. Las fechas y el filtrado por variación en ambos tramos son heredados. Panel conocido, no evidencia ciega independiente. No elegir subconjuntos favorables tras el test. Principal n=32 para equilibrar escasez y estabilidad al seleccionar. Las otras dos curvas son secundarias.

## Brazos independientes, entrenados de nuevo en la misma máquina

- N3 y N15. PlasticCore con skip, seis entradas, cuatro ocultas, Adam 400 pasos, lr 0,02 y semilla 100 por semilla de bloque más índice desde cero como INV-62. Solo pesos al compilador. FP16 con testigo FP32, doble cota racional y control falso por origen conforme a INV-62. N3 selecciona tres y N15 usa los quince.
- L3 y L15. Ridge lineal lambda 0,1 de INV-63 por donante con la misma estandarización de y. Se guardan los siete coeficientes FP32 por origen para atender consultas antiguas. L3 usa idéntica selección a N3. L15 usa la media de coeficientes como B de INV-63.
- P3, control de relación. Igual a N3 hasta obtener los tres índices, luego desplazar cada índice siete posiciones módulo 15 y reajustar el adaptador. No se garantiza disyunción. Z3, misma ruta N3 con cero pasos en origen. El adaptador de destino sigue entrenándose.
- Para cada donante, ajustar un adaptador afín de su salida estandarizada a log precio con ridge 0,1 e intercepto libre, dejando fuera una venta cada vez entre las n. Ordenar por error cuadrático medio fuera de ajuste, desempate por posición. Usar la media de las tres salidas elegidas y ajustar un único adaptador afín FP32 sobre n, igual que con la media global. La ruta se guarda una vez, sin elegir según las ventas de test.

## Presupuesto y controles

Máximo 8192 B de estado por bloque, método y n, incluidos núcleo activo en adquisición, metadatos, rutas de productos y selección, programas, escalas, coeficientes, cotas y testigos. Mantener las 15 tareas originales. No guardar etiquetas ni historial. Máximo 30 s de CPU de proceso a un hilo por ejecución, desde entrenamiento de origen hasta inferencia en las 50 tareas con selección, compilación, verificación y ruta. Topes comunes, no forzar consumos idénticos. Excluir preparación compartida, intérprete, RAM transitoria, escritura de trazas y auditoría posterior. Reportar uso efectivo y aciertos de origen y totales además de objetivos.

Comparar la media con el mismo adaptador y la misma ruta frente a pesos originales en D=[-1,1]^6. Cota de sustitución ≤0,30 en log precio, sin certificar generalización. Rechazar cualquier falsa aceptación comprobando antes violación en el origen, divergencia al recargar, cota excedida o fuga de presupuesto. Z3 debe resolver cero objetivos y R² medio sin truncar <0,05 en cada bloque y n. Si falla solo se publican contrastes descriptivos sin atribución neuronal. No alterar criterios tras revisar resultados.

## Decisión congelada

H1 principal, N3 supera al mejor de L3 y L15 en al menos cinco puntos porcentuales sobre los 315 objetivos a 32 ventas y vence en ≥7 de 9 bloques a cada uno. H2 de especialización, a 32 N3 supera por ≥3 puntos y ≥7 bloques a cada uno de N15 y P3. H3 de utilidad acumulada, N3 supera por ≥3 puntos sobre los 450 productos al mejor lineal a 32. Para recomendar escalar se requieren H1, H2, H3 y controles válidos. No se sustituirán los rivales lineales por el más débil ni se elegirá otro n a posteriori.
