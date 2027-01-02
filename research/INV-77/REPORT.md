# INV-77 · Memoria según la diversidad observada

2 de enero de 2027. Extensión de [INV-76](../INV-76/REPORT.md). Resultado formal sobre representación. Sin afirmación de superioridad competitiva, novedad ni aprendizaje útil en datos externos.

## Contrato

Se puede mirar la población como una lista ordenada de N neuronas, como una función que suma observaciones aditivas o como un multiconjunto de U tipos presentes. Un tipo contiene todos los parámetros locales relevantes. En la instancia ternaria son d pesos y un sesgo. El orden, la identidad y los datos privados de una neurona no son observables. Se conoce el esquema de antemano.

Consideramos tres alternativas. El histograma denso de INV-76 requiere 3^(d+1) contadores. El vector individual empaquetado paga por cada neurona. El diccionario disperso almacena cada tipo presente con su multiplicidad. La igualdad de comportamiento se demuestra para el tercero frente al segundo, independientemente de los tamaños relativos.

## Demostración

[Sparse.lean](Sparse.lean) permite controladores puros que observan sumas naturales de funciones del tipo. Pueden aplicar una transformación común o mover una copia entre tipos. Cada decisión usa el estado actual. No se da al controlador la posición en una lista. Las transformaciones pueden fusionar grupos, el traslado individual puede separarlos y las claves con cero copias desaparecen.

- **forever** conserva la igualdad de todas las lecturas aditivas para cualquier secuencia finita de controladores. **support** y **size** prueban que hay exactamente una entrada por tipo presente y nunca más entradas que neuronas.
- **checkpoint** combina entrenamiento, tamaño exacto y recuperación desde bytes. Para tipos menores que 3^(d+1), transformaciones que respeten ese límite y N < 256^m, la carga útil es U × (⌈(d+1)/4⌉ + m) bytes. Los campos se escriben en orden little-endian. Se conoce d y m, y el número de registros se deduce de la longitud. El teorema presupone bytes generados por el codificador. No valida entradas externas arbitrarias.
- **Coste.** Cada clave tiene longitud lineal en d y cada contador ocupa O(log(N+1)) bytes con el ancho mínimo. No se materializa el conjunto de tipos posibles. La inserción lineal en listas de Lean puede requerir O(U²) comparaciones al reagrupar. Un controlador arbitrario podría ser costoso o enumerar tipos por su cuenta. El límite es de almacenamiento persistente, sin RAM temporal, modelo de ejecución ni aceleración garantizada.

## Comparación y controles

[codec.py](codec.py) elige la carga más corta de cuatro formatos y añade un byte de identificación. Compara registros dispersos de Lean, neuronas individuales por bits, histograma denso y diccionario empaquetado por bits. Elige antes de reservar. Solo el primer formato tiene prueba Lean de ida y vuelta. El selector Python requiere d y N conocidos externamente y conserva un multiconjunto, no un orden. En particular, el selector puede gastar un byte más que el formato individual. No se afirma que la codificación sea mínima.

| Entradas | Neuronas | Tipos | Individual por bits | Disperso Lean | Python con marca |
|---:|---:|---:|---:|---:|---:|
| 2 | 255 | 27 | 160 | 54 | 28 |
| 2 | 255 | 2 | 160 | 4 | 5 |
| 8 | 512 | 512 | 960 | 2 560 | 961 |
| 32 | 4 096 | 32 | 27 136 | 352 | 265 |
| 128 | 4 096 | 32 | 104 960 | 1 120 | 873 |
| 128 | 4 096 | 4 096 | 104 960 | 143 360 | 104 961 |

Estos tamaños corresponden a poblaciones construidas, con diversidad elegida de antemano. El tamaño individual es el cálculo exacto de N códigos de ancho fijo en bits. Guardar directamente el mismo diccionario por bits iguala la carga del selector y evita la marca. La mejora depende de la repetición. Con pesos distintos el diccionario puede perder. La compresión no corrige el colapso observado en INV-76.

[check.py](check.py) incluye 1 000 transiciones sintéticas con traslados y transformaciones en cuatro dimensiones, 400 pruebas de recarga y ocho entradas malformadas. [Trace.lean](Trace.lean) recarga el estado en cada transición y emite bytes contrastados con Python expandido y comprimido. Otra serie de 1 000 pasos reproduce el controlador de INV-76 y termina con dos tipos. Son controles de ingeniería, sin preregistro de rendimiento predictivo. No hay prueba de ahorro frente a un rival que ya explote multiplicidades. Falta medir diversidad y coste total en redes entrenadas sin duplicados impuestos.

## Reproducción

Desde research/INV-77 con Lean 4.37.1, sus binarios en PATH y Python 3, ejecutar primero python3 audit.py y después python3 check.py. Debe estar presente ../INV-76/check.py. La auditoría compila, revisa axiomas, reproduce el módulo con leanchecker y exporta los 21 enunciados con sus dependencias a Nanoda. Registros en [audit.txt](audit.txt) y [checks.txt](checks.txt).
