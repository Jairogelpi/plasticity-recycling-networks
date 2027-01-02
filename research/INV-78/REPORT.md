# INV-78 · Repeticiones espontáneas y continuidad del entrenamiento

2 de enero de 2027. La hipótesis preregistrada **no supera A ni B**. La variante que ordena antes de cada ronda es exploratoria. Se conservan ambos resultados.

## Ensayo registrado

[Protocolo](PREREGISTRATION.md) en 139b2c0 antes de evaluar. [Script](run.py) y [resultados](results.json). Diez semillas por cinco tareas binarias de dígitos, 364 ejemplos de prueba por semilla. Cero exclusiones. La misma partición se reutiliza por semilla. La precisión es la media de las 50 precisiones por modelo, no una estimación con 50 conjuntos independientes. Los tamaños medios incluyen cinco cabezas, semilla, cabecera y rutas. Se conoce la tarea. Las cabezas previas se congelan, sin transferencia. No hay un aprendizaje de representaciones profundas. Se optimizan las elecciones de 64 neuronas de un banco aleatorio fijo de 512 vectores ternarios distintos. El banco introduce una restricción que favorece las coincidencias.

| Método | Precisión | Tipos por cabeza | Bytes |
|---|---:|---:|---:|
| Sin entrenar | 50,12 % | 64 | 4109 |
| Entrenado sin repeticiones | 95,24 % | 64 | 4109 |
| Ajuste libre | 94,32 % | 39,18 | 2700,4 |
| Selección con penalización | 93,07 % | 20,54 | 1430,8 |
| Misma selección con índices y semilla | 93,07 % | 20,54 | 384 |
| Diferencia de medias | 93,91 % | — | 1324 |

- A falla. Ahorro de 47,02 % contra el 50 % exigido en el mismo formato.
- B falla. Pérdida media de 1,25 puntos y de 4,08 en 8 frente a 9. Se permitían 1 y 3.
- C pasa. Se conserva el 99,82 % del desacuerdo entre votos, una medida limitada de diversidad.
- D y control pasan. Las altas no modificaron las puntuaciones antiguas, las cuatro tareas posteriores superaron el 85 % y se superó ampliamente al inicio aleatorio. La selección consumió 12,66 s locales incluyendo preparación frente a 2,17 s de ajuste, guardado y validación del libre sin preparación. No son mediciones comparables de velocidad global.

## Exploración posterior al resultado

[explore.py](explore.py) repite solo los ajustes libres y comprueba su coincidencia con el informe original. La referencia de 384 bytes puede representar también estos modelos. [ranks.py](ranks.py) ofrece tres alternativas. Los cuatro formatos necesitan reproducir exactamente el mismo banco a partir de la semilla. El esquema y el software son externos. La cabecera común y las rutas suman 24 bytes. El modo de lectura se fija fuera del archivo para cada serie.

| Representación del mismo ajuste libre | Bytes medios | Recuperación |
|---|---:|---|
| Índices ordenados según el optimizador, 9 bits por posición | 384 | Orden original |
| Multiconjunto con longitud fija | 204 | Votos |
| Subconjunto y multiplicidades | 188,9 | Votos |
| Subconjunto, multiplicidades y rango de permutación | 348,2 | Orden original |

Para el formato fijo, se suma a cada índice ordenado su posición para obtener un subconjunto de 64 elementos de 575. Para U tipos, se guardan U y un rango entre C(512,U) × C(63,U−1) posibilidades. La segunda combinación describe dónde separar las 64 copias en grupos positivos. Se incluye el orden cuando se necesita, codificando la permutación sin distinguir copias iguales. Se probaron 1 920 recargas y el rechazo de 1 920 truncamientos. Cada formato reprodujo los 3 640 resultados. La igualdad del multiconjunto implica igualdad de la suma de votos para cualquier entrada con el mismo banco.

El orden es relevante para continuar el ajuste original. Tras una ronda adicional desde el estado ordenado, 25 de las 50 cabezas cambiaron sus puntuaciones de prueba respecto a conservar el orden. La versión que guarda la permutación reprodujo exactamente la siguiente ronda en las 50.

## Variante canónica

[canonical.py](canonical.py) ordena antes de cada pasada desde la inicialización, en las dos ramas. Modifica el optimizador. Tanto el modelo expandido como el que recarga el estado compacto eligen exactamente los mismos índices en 400 pasadas comparadas. Se miden precisión y almacenamiento tras la cuarta, sin escoger la mejor ronda. Los [resultados](canonical.json) coinciden tras repetir la ejecución. Son 188,3 bytes medios (181–192), precisión 94,35 %, desacuerdo 0,4018 y 39,04 tipos. Frente a los mismos índices individuales se ahorra el 50,96 %. Frente a codificar directamente el multiconjunto en 204 bytes, la mejora se reduce al 7,70 %. No hay evidencia de ventaja predictiva con esa diferencia de precisión.

Los diez [archivos](archives.json) están en hexadecimal. Los tamaños informados corresponden a los bytes binarios tras decodificar el texto. Ejecutar reload.py para comprobar las métricas sin entrenar. Ni el tamaño de NumPy, ni los datos, ni el código, ni la RAM temporal para reconstruir el banco se contabilizan como parámetros. No se garantiza compatibilidad si cambia el generador de números aleatorios. Los archivos son internos de investigación, no un formato robusto ante corrupción.

## Alcance formal

[Canonical.lean](Canonical.lean) demuestra igualdad de votos por permutación, conservación para cualquier secuencia finita de rondas deterministas con ordenación previa si el guardado conserva el multiconjunto, y la cota e inversa del rango combinatorio de subconjuntos mediante la recurrencia de Pascal. Son diez enunciados con auxiliares. [Auditoría](audit.txt) con leanchecker y Nanoda. El puente entre la especificación y el código binario Python, las permutaciones con multiplicidad y NumPy se comprueban empíricamente. La equivalencia presupone el mismo banco, ejemplos, desempates y ausencia de estado oculto entre rondas.

No se reivindica originalidad de la selección con reemplazo ni del código combinatorio. Las explicaciones sencillas siguen en pie. La referencia sin repeticiones predice mejor y el código sin orden ya captura gran parte del ahorro. Una prueba independiente requeriría tareas inéditas, una referencia de selección con reemplazo equivalente y contabilidad de tiempo y memoria temporal.

## Reproducción

Desde research/INV-78 con Python 3.12, NumPy 2.3.5, scikit-learn 1.8.0, ../INV-77/codec.py y binarios de Lean 4.37.1 en PATH. Los scripts de entrenamiento regeneran los JSON. No usar Python con aserciones desactivadas.

~~~sh
python3 reload.py
python3 audit.py
python3 run.py
python3 explore.py
python3 canonical.py
python3 reload.py
~~~
