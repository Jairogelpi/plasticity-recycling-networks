# INV-76 · Aprendizaje exacto con memoria persistente acotada

2 de enero de 2027. Línea independiente de CPRN. Resultado formal para una arquitectura cuantizada. Controles de ingeniería y exploración sin preregistro, sin evidencia competitiva.

## Cambio de contrato

En INV-75 se pueden añadir n pares (1,1) y observar 4n. Fixed.impossible demuestra que ningún codificador y lector con un conjunto finito de códigos reproduce todas esas salidas. Se trata de un argumento sobre salidas distinguibles. No obliga a que toda red tenga memoria infinita.

Se consideró recortar los estadísticos antiguos, rechazar pasos grandes o cambiar la referencia. Recortar modifica la trayectoria y rechazar pasos modifica la tarea. Aquí se define primero la red cuantizada de referencia. Se conservan exactamente sus trayectorias. No se conserva el entrenamiento de INV-75.

## Modelo

Tres vistas del estado son una lista ordenada de neuronas, un multiconjunto de tipos y un vector de frecuencias. Se admiten hasta 255 unidades de 27 tipos. Cada tipo codifica dos pesos y un sesgo ternarios. La activación es la suma ponderada con sesgo desplazada en uno y saturada entre 0 y 2. La salida suma las activaciones. La primera política actualiza conjuntamente según el signo del error y satura cada parámetro. Las unidades con preactivación fuera de [−1,1] se congelan en ese paso. No hay momento, aleatoriedad privada ni salida por índice.

Fixed.future conserva cualquier lectura aditiva natural tras cualquier lista finita de ejemplos con una regla local común que recibe el ejemplo, la salida agregada y el tipo. Fixed.nonlinear la instancia para esa red. El histograma es una lista de 27 UInt8. Son 27 bytes de contenido serializable, sin contar la estructura de la lista Lean, código, buffers, datos ni RAM temporal. El paso formal recorre hasta 27 × 27 entradas, de modo que no se deduce aceleración. Fixed.limitExceeded muestra una colisión al ignorar la cota de anchura. El llamante debe validar dicha cota antes de empaquetar.

## Diversidad y corrección

Fixed.tied prueba que con la primera política dos unidades iguales permanecerán iguales. Es una propiedad de la red de referencia. La compresión reproduce también este defecto. En check.py se alternan bloques de 100 ejemplos AND y XOR para 255 neuronas. Los tipos ocupados bajan de 27 a 2. Al final de los bloques XOR todas las entradas dan 50. Los 1 000 estados guardados por Trace.lean coinciden con Python expandido y comprimido. No se certifica el intérprete Python.

La segunda política propone un par de tipos a partir del histograma y mueve una sola unidad. Las propuestas inválidas se ignoran. Fixed.splitForever verifica el mismo histograma que quitar la primera unidad de ese tipo y añadir la nueva en la lista, para cualquier secuencia de selectores puros. Permite separar unidades idénticas. Es una nueva regla de aprendizaje aplicada por igual a ambas representaciones.

En split.py se eligió después de observar el colapso una búsqueda voraz por lotes de los cambios que minimizan la suma de déficits de margen al cuadrado. Se parte de 255 unidades idénticas, se alternan diez tablas completas AND y XOR y se conceden hasta 256 pasos por tabla. La predicción se centra restando 255. Signos correctos en las cuatro filas al final de cada ronda. Margen mínimo 10 en AND y 9 en XOR, donde falla el objetivo de 10 en las cinco rondas. Se usaron distintas inicializaciones y reglas respecto al primer control. No es una comparación causal, no prueba retención simultánea ni generalización. Una tabla de cuatro bits puede resolver cada tarea conocida. El selector conoce las etiquetas de entrenamiento y realiza búsqueda explícita.

## Coste y límites

Para 255 unidades, guardar cada tipo en cinco bits requiere 160 bytes con relleno final. El histograma requiere 27. Un rival directo que cuenta unidades usa esos mismos 27. Con el total fijado en 255 hay C(281,26) histogramas. Su índice combinatorio ocupa 16 bytes en el prototipo Python. Se probaron 1 000 recargas y 27 concentraciones extremas. El índice de 16 bytes no está formalizado en Lean y se expande para actualizarse. No se prueba que los histogramas sean las clases mínimas de aprendizaje futuro. Con d entradas ternarias de peso y un sesgo hay 3^(d+1) tipos potenciales. El formato denso empeora rápidamente. No se justifica escalarlo.

## Reproducción

En esta carpeta con Lean 4.37.1 y los binarios oficiales en PATH y Python 3, ejecutar en orden:

~~~sh
python3 audit.py
python3 check.py
python3 split.py
~~~

El primer comando genera Fixed.olean para Trace.lean y verifica 22 teoremas, incluidos auxiliares y controles. Salidas guardadas en audit.txt, checks.txt y split.txt. No se requiere GPU.
