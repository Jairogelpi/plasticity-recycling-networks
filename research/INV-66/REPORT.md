# INV-66 · Los momentos adicionales no mejoraron la transferencia temporal

**2027-01-01. Solo descriptivo.** Falló el control con cero pasos de red y ninguna de las cuatro predicciones alcanzó su umbral. [Preregistro local](PREREGISTRATION.md) anterior al entrenamiento, SHA-256 cfb54c4a63f7d93120757a0031468a2b4755f8c475995a8888f9b4fcc4b174c7. No tiene sello temporal externo.

## Experimento

Se repitieron desde cero las mismas quince series de INV-65. Hay doce estaciones de contaminación de una región, dos canales de un sistema de bicicletas y una vivienda. No son quince muestras independientes. Por serie se emplearon 512 ventanas para cuatro pronósticos horarios y 32 o 128 posteriores para aprender media, pico, rango y mayor salto de las próximas cuatro horas. Test temporal de 28 616 ventanas entre todas las series. Los dos tamaños comparten test. Los predictores auxiliares no suman aciertos.

N usa redes certificadas, L regresiones y T XGBoost. El sufijo 4 indica solo cuatro niveles previstos, 8 añade cuatro señales de dispersión y 14 incorpora seis relaciones entre horas. La dispersión se estima mediante el segundo momento menos el cuadrado de la media. La dependencia usa el producto cruzado esperado menos el producto de medias. Se acotan las señales individualmente. El adaptador solo recibe pronósticos. Q14 omite la certificación y Z14 usa cero pasos de entrenamiento neuronal. Los modelos directos D, X y S conservan el primer nivel y aprenden las tareas nuevas a partir del historial.

## Observaciones principales con 32 ejemplos

Acierto con R² de test ≥0,50. Cada propiedad tiene quince tareas. R² var. es la media en rango y salto, con suelo −1. Bytes máximos de estado y segundos CPU medios por serie.

| Método | Origen | Media | Pico | Rango | Salto | Nuevas /60 | Total /120 | R² var. | B | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N4 | 50 | 10 | 9 | 1 | 1 | 21 | 71 | −0,08480 | 1392 | 0,413 |
| N8 | 50 | 10 | 9 | 1 | 1 | 21 | 71 | −0,09194 | 2472 | 0,767 |
| N14 | 50 | 10 | 8 | 1 | 1 | 20 | 70 | −0,09051 | 4092 | 1,364 |
| Q14 | 50 | 10 | 8 | 1 | 1 | 20 | 70 | −0,09051 | 1764 | 1,419 |
| Z14 | 0 | 3 | 3 | 0 | 0 | 6 | 6 | −0,06862 | 4092 | 0,068 |
| L4 | 52 | 10 | 10 | 0 | 0 | 20 | 72 | −0,11646 | 504 | 0,006 |
| L8 | 52 | 10 | 10 | 0 | 0 | 20 | 72 | −0,10952 | 728 | 0,009 |
| L14 | 52 | 10 | 8 | 0 | 0 | 18 | 70 | −0,12905 | 1064 | 0,017 |
| T4 | 51 | 10 | 9 | 0 | 0 | 19 | 70 | −0,05891 | 2408 | 0,064 |
| T8 | 51 | 10 | 9 | 0 | 0 | 19 | 70 | −0,07021 | 4536 | 0,135 |
| T14 | 51 | 9 | 8 | 0 | 0 | 17 | 68 | −0,08486 | 7728 | 0,220 |
| D · cuadrático directo | 52 | 4 | 4 | 0 | 0 | 8 | 60 | −0,29278 | 712 | 0,006 |
| X · XGBoost directo | 51 | 5 | 4 | 1 | 1 | 11 | 62 | −0,09400 | 4178 | 0,077 |
| S · red directa | 50 | 8 | 6 | 0 | 0 | 14 | 64 | −0,41520 | 932 | 0,721 |

### Contrastes congelados

- **H1 falla.** N14 pierde un acierto frente a N4 y N8 y supera a ambos en cero de quince series. Se pedían seis aciertos adicionales y diez victorias frente a cada rival.
- **H2 falla.** Dos aciertos en 30 tareas de variabilidad, empate con N4, N8 y X. Se exigían tres adicionales.
- **H3 falla.** N14 obtiene 70 frente a 72 de L4 y L8, lejos de la ventaja exigida de seis.
- **H4 falla.** Añadir dispersión cambia el R² medio de variabilidad en −0,00714. Añadir dependencias después lo cambia en +0,00143. Se pedía +0,02 por paso.
- **Control cero fallido.** Z14 no resuelve pronósticos de origen, pero el adaptador supervisado resuelve 6 tareas nuevas con 32 y 24 con 128. Las mayores medias por serie de la segunda etapa son 0,506 y 0,501. Las escalas de origen también se estiman con datos. No hay atribución confirmatoria al gradiente. Una [implementación independiente](../../experiments/inv66_moments/independent.py) reprodujo sus 240 puntuaciones reconstruyendo los pesos desde las semillas y el ajuste mediante mínimos cuadrados aumentados.

## Diagnóstico de incertidumbre

Comparación del error cuadrático contra los productos observados de errores de pronóstico. Medias de los errores por serie con igual peso, a 32 ejemplos. La referencia de cada familia es la media constante del producto de errores en adquisición usando su propio predictor, no un pronóstico común entre familias. La columna de matrices informa del número de ventanas con autovalor mínimo inferior a −10⁻⁸, ponderando por ventanas.

| Método | Diagonal frente a constante | Series mejores | Cruces frente a constante | Series mejores | Matrices inválidas |
|---|---:|---:|---:|---:|---:|
| N14 | 0,24043 frente a 0,27586 | 12/15 | 0,16983 frente a 0,19825 | 8/15 | 27763/28616 |
| L14 | 0,24745 frente a 0,27612 | 2/15 | 0,19332 frente a 0,19743 | 2/15 | 18115/28616 |
| T14 | 0,28557 frente a 0,30087 | 14/15 | 0,20892 frente a 0,21905 | 11/15 | 24786/28616 |

N14 mejora la media del error frente a su referencia constante, pero el 97,02 % de sus matrices no es semidefinido positivo. Se verificaron los quince recuentos con un lector independiente y un menor negativo en cada serie. Esas salidas no representan covarianzas conjuntas válidas. Las señales acotadas tampoco son intervalos calibrados. La certificación solo protege la sustitución funcional. [Cota y contraejemplo](../../theory/inv66_moments.md).

## Desglose secundario

Aciertos nuevos por familia. Aire aporta 48 tareas, bicicletas ocho y electricidad cuatro. En electricidad todos los métodos obtienen cero en ambos tamaños.

| Método | Aire 32 | Bicis 32 | Aire 128 | Bicis 128 | Nuevas 128 | Total 128 | R² var. 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| N4 | 15 | 6 | 22 | 6 | 28 | 78 | −0,24781 |
| N8 | 15 | 6 | 22 | 6 | 28 | 78 | −0,30292 |
| N14 | 15 | 5 | 22 | 6 | 28 | 78 | −0,38715 |
| Q14 | 15 | 5 | 22 | 6 | 28 | 78 | −0,38715 |
| Z14 | 4 | 2 | 22 | 2 | 24 | 24 | −0,14561 |
| L4 | 16 | 4 | 23 | 4 | 27 | 79 | −0,27073 |
| L8 | 16 | 4 | 23 | 4 | 27 | 79 | −0,29546 |
| L14 | 15 | 3 | 23 | 4 | 27 | 79 | −0,31849 |
| T4 | 16 | 3 | 23 | 6 | 29 | 80 | −0,26665 |
| T8 | 16 | 3 | 23 | 5 | 28 | 79 | −0,28213 |
| T14 | 15 | 2 | 23 | 6 | 29 | 80 | −0,28727 |
| D | 8 | 0 | 21 | 2 | 23 | 75 | −0,42486 |
| X | 5 | 6 | 21 | 6 | 27 | 78 | −0,27723 |
| S | 12 | 2 | 16 | 5 | 21 | 71 | −0,37006 |

## Recursos y decisión

Google Compute Engine c2d-highcpu-32, 30 procesos de un hilo, Python 3.10.12, NumPy 2.2.6 y XGBoost CPU 3.2.0. Las 420 ejecuciones tardaron 7,165 s de pared, excluidos arranque, transferencia, preparación común y auditoría posterior. VM apagada. Máximos 7728 B y 1,537 s CPU por ejecución, bajo topes de 8192 B y 30 s. No se igualaron uso efectivo ni RAM transitoria. El [JSON](results.json) desglosa CPU de ajuste, compilación y comprobación, preparación interna, inferencia con ruta y diagnóstico. No interpretar las fluctuaciones de tiempo entre procesos concurrentes como efecto causal de certificar.

La [auditoría](../../experiments/inv66_moments/audit.py) reprodujo 3360 puntuaciones y 1680 comprobaciones con controles negativos, sin falsa aceptación. Cota máxima 0,209546 en unidades estandarizadas, bajo ε=0,30. N14 y Q14 predijeron exactamente lo mismo. Los seis controles N4, L4, T4, D, X y S reprodujeron los R² de INV-65 sin diferencia. El archivo N14 incluye 56 B de cabecera y escalas, 14 × 254 B de fuentes con testigo y 4 × 120 B de adaptadores certificados. Frente a Q14 se pagan 2328 B adicionales. Las tareas auxiliares no inflan el marcador.

**Decisión.** No escalar la estimación independiente de productos como mejora de CPRN. Un modelo conjunto tendría que garantizar coherencia y demostrar utilidad fuera de este panel. El contraejemplo de paridad muestra que aun con momentos exactos no hay suficiencia universal para extremos. No identifica la causa de los fallos observados.

## Reproducción desde la raíz

Con las [versiones](../INV-60/versions.txt) del proyecto y la caché exacta del preregistro, omitir run66.py para auditar lo guardado. Para repetir el entrenamiento usar una copia separada, ya que el programa escribe archivos y JSON. Si falta el panel, preparar los datos con experiments/inv65_temporal/prepare.py y verificar la huella del NPZ. El empaquetado puede variar con la versión de Python.

~~~sh
python experiments/inv66_moments/run66.py
python experiments/inv66_moments/counterexample.py
python experiments/inv66_moments/independent.py
python experiments/inv66_moments/audit.py
~~~

El último comando finaliza con INVALID por el resultado científico de Z14 tras comprobar los archivos y cotas. SHA-256 del JSON 22ba08708e354e799c5151b558dcc9cfd8177ecf85a0aad058c7da462d0e710e. La huella del paquete descargado coincidió con la obtenida en la VM.
