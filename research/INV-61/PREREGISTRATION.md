# INV-61 · Preregistro local del 2027-01-01

## Pregunta y alternativas previas

¿Mejora la predicción de diez tareas reales si una biblioteca reparte un único presupuesto entre representaciones? Tres enfoques. Compresión por cuantización de cada predictor. Selección estadística por validación de la familia. Asignación discreta de bytes entre tareas mediante mochila de elección múltiple. Alternativas de diseño previas a consultar ForestPrune: poda por prefijos de árboles, redes de anchura variable y regresión sobre bases fijas. El híbrido podría perder por seleccionar ruido o porque una sola familia domine. Se conserva un rival híbrido sin red.

## Panel y dominio

Diez problemas de regresión UCI. Tres nuevos, Real Estate (X1–X6, sin identificador), Auto MPG (siete variables numéricas en su orden original, sin nombre, omitir filas con ?), Computer Hardware (MYCT a CHMAX para PRP, excluir ERP, marca y modelo). Siete ya observados en INV-60, mismo procesamiento inicial. Semillas 700–709, partición por grupos de entradas idénticas 60/20/20 de INV-60. Ajuste solo en 60 %, validación 20 % para selección sin reajuste, test 20 % una vez. Escala min y rango FP32 por entrada, saturación a [-1,1], media y desviación de y FP32. Test en unidades originales. Las consultas nombran explícitamente la tabla, sin identificador oculto en entradas. Sin equivalencia certificada, ε no aplica.

## Competición y límites

Cada brazo entrena desde cero sus propios candidatos con 1 hilo y tope acumulado de 30 segundos CPU por semilla para las diez tablas, desde preprocesamiento tras partición hasta inferencia y evaluación, incluyendo búsqueda, codificación, mochila, carga y ruta. Si se excede el tope o hay valores no finitos se declara inconcluso. Mismo intérprete, datos y biblioteca numérica. Presupuesto persistente 4096 B en un único archivo por brazo y semilla. Cada tabla tiene un predictor. Incluye cabecera, nombres, longitudes, parámetros de escala, estructura y pesos. Sin otros estados persistentes ni certificados. RAM temporal y código común de ejecución excluidos, sin afirmar igualdad del pico de RAM. Sin memoria auxiliar en inferencia aparte del archivo y espacio temporal del intérprete.

- N, PlasticCore con skip y configuración de INV-60, h=2,4,8,16, 400 y 1200 pasos por h, pesos FP16. Control paralelo idéntico con cero pasos sin seleccionar por test.
- T, XGBoost hist con base 0 sobre objetivo estandarizado, eta 0,25, profundidades 1,2,3,5 y 4,12,32,96 árboles por profundidad. Codificación compacta en preorden, etiqueta de nodo, umbral u hoja FP16. Se evalúa únicamente el modelo recargado.
- D, regresión ridge lineal, hinge, cross y combinación de hinge y términos de segundo grado, lambda 0,01, 0,1, 1, 10. Coeficientes FP16.
- TD combina T y D. H combina N, T y D. Cada brazo usa la misma optimización exacta para maximizar suma de R² de validación truncados por abajo en −1, desempate por menor tamaño y orden de enumeración. No se comparten cálculos pagados entre brazos.

## Predicción y falsación

Puntuación por semilla = media por tabla de R² de test truncado por abajo en −1. H1 exige que H supere en ≥0,02 de media al rival de mejor media entre N,T,D,TD y gane en ≥8/10 semillas contra cada rival. H2 exige además mejora media ≥0,02 frente a TD sobre las tres tablas nuevas y control cero con media R² sin truncar <0,05 en cada tabla. Medida secundaria, número de tablas con R² ≥0,75. Publicar todos los costes y resultados aun si falla. No son diez réplicas independientes. Si no pasa H1 no escalar este selector como solución. Si supera H1 y H2, exigir réplica independiente antes de trasladarlo a aprendizaje secuencial. Esta prueba estática no mide reciclaje ni demuestra superioridad frente al estado del arte completo.
