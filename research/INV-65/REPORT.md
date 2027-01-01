# INV-65 · Predicción horaria y composición temporal

**2027-01-01. Resultado descriptivo.** Falló el control con redes de origen sin entrenamiento. Tampoco se alcanzó ninguna de las tres predicciones del [preregistro local](PREREGISTRATION.md). SHA-256 80164ac14577a1e1b20e84edc2f4356ad9c0284a4b7a0ed8a0130000e27a5aa9, fijada antes de preparar las ventanas y entrenar, sin sello de tiempo externo.

## Qué se midió

Quince series nuevas de [tres conjuntos públicos UCI](../../sota/PAPERS.md), con cuatro pronósticos por serie y cuatro tareas derivadas de la trayectoria observada. Cada tarea pregunta por las próximas cuatro horas desde el mismo historial. Las etiquetas derivadas son agregaciones de mediciones reales, no observaciones independientes de los horizontes. El segundo nivel solo recibe pronósticos estandarizados y saturados. Aprende los coeficientes sin acceso a las fórmulas de agregación. Los rivales directos conservan las tareas antiguas y entrenan las nuevas desde el historial.

Se entrenó con 512 ventanas por serie para las primeras cuatro salidas y con las últimas 32 o 128 ventanas de un tramo posterior para aprender media, pico, rango y mayor salto horario absoluto. Test final sobre 28 616 ventanas entre todas las series. Las ventanas de pronóstico no se solapan. Se permite observar el pasado real en cada consulta, sin reentrenar. Se descartaron ventanas incompletas. Cada archivo atiende una serie y recibe como clave de consulta la tarea pedida. No existe un selector oculto de series.

## Resultados principales con 32 ejemplos

Acierto si R² de test ≥ 0,50. Cada columna de propiedad temporal tiene 15 tareas. La media de R² de tareas nuevas aplica suelo −1. El coste es por serie y ejecución, con CPU media y bytes máximos de estado.

| Método | Origen /60 | Media | Pico | Rango | Salto | Nuevas /60 | Total /120 | R² nuevas | B | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N · transferencia certificada | 50 | 10 | 9 | 1 | 1 | 21 | 71 | 0,165 | 1390 | 0,386 |
| Q · mismos FP16 sin certificado | 50 | 10 | 9 | 1 | 1 | 21 | 71 | 0,165 | 702 | 0,378 |
| L · transferencia lineal | 52 | 10 | 10 | 0 | 0 | 20 | 72 | 0,147 | 502 | 0,006 |
| T · transferencia XGBoost | 51 | 10 | 9 | 0 | 0 | 19 | 70 | 0,160 | 2406 | 0,063 |
| D · cuadrático directo | 52 | 4 | 4 | 0 | 0 | 8 | 60 | −0,021 | 710 | 0,006 |
| X · XGBoost directo | 51 | 5 | 4 | 1 | 1 | 11 | 62 | 0,065 | 4176 | 0,077 |
| S · red directa | 50 | 8 | 6 | 0 | 0 | 14 | 64 | −0,070 | 930 | 0,692 |
| Z · origen sin pasos | 0 | 2 | 1 | 0 | 0 | 3 | 3 | −0,022 | 1390 | 0,022 |

- **H1 falla.** N aventaja al mejor rival de transferencia en 1 tarea, se pedían 6. Supera a L, T, D, X y S respectivamente en 1, 2, 6, 5 y 4 series de 15. Se exigían 10 contra cada uno.
- **H2 falla.** N resuelve 2/30 tareas de variabilidad y empata con X. Se exigía ventaja de 3. En media y pico N obtiene 19/30.
- **H3 falla.** N obtiene 71 frente a 72 de L al incluir los pronósticos originales. Se exigían seis aciertos adicionales.
- **Falsación.** Z supera el umbral en 3 tareas nuevas a 32 y en 9 a 128. Su mayor R² medio de etapa por serie fue 0,403 y 0,449 respectivamente. Los cuatro adaptadores sí usan etiquetas nuevas. Una [reconstrucción independiente posterior](../../experiments/inv65_temporal/check_zero.py) reprodujo sus 240 puntuaciones con redes inicializadas desde semillas y mínimos cuadrados aumentados, sin importar el entrenador ni los archivos de los modelos. El control impide atribución confirmatoria al entrenamiento neuronal de origen.

## Análisis secundario y composición del panel

Aciertos nuevos por familia. Aire agrupa 12 estaciones, bicicletas dos canales y electricidad una vivienda. Los dos tamaños de ajuste comparten test. Las estaciones y los canales no son réplicas independientes.

| Método | Aire 32 /48 | Bicicletas 32 /8 | Electricidad 32 /4 | Aire 128 /48 | Bicicletas 128 /8 | Electricidad 128 /4 | Nuevas 128 /60 | Total 128 /120 | R² nuevas 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N | 15 | 6 | 0 | 22 | 6 | 0 | 28 | 78 | 0,221 |
| Q | 15 | 6 | 0 | 22 | 6 | 0 | 28 | 78 | 0,221 |
| L | 16 | 4 | 0 | 23 | 4 | 0 | 27 | 79 | 0,227 |
| T | 16 | 3 | 0 | 23 | 6 | 0 | 29 | 80 | 0,221 |
| D | 8 | 0 | 0 | 23 | 0 | 0 | 23 | 75 | 0,052 |
| X | 5 | 6 | 0 | 21 | 6 | 0 | 27 | 78 | 0,166 |
| S | 12 | 2 | 0 | 16 | 5 | 0 | 21 | 71 | 0,051 |
| Z | 2 | 1 | 0 | 6 | 3 | 0 | 9 | 9 | 0,168 |

## Auditoría y límites

Google Compute Engine c2d-highcpu-32, 30 procesos de un hilo, Python 3.10.12, NumPy 2.2.6 y XGBoost CPU 3.2.0. Las 240 ejecuciones tardaron 3,178 s de pared sin arranque, preparación, transferencia ni auditoría. VM apagada. Máximos de 4182 B y 0,796 s CPU, por debajo de los topes de 8192 B y 30 s. No se igualó consumo efectivo ni RAM pico. Los rivales no agotaron el presupuesto. La conclusión solo cubre las configuraciones fijadas. El [JSON](results.json) registra CPU de ajuste, compilación y comprobación, escalado y organización, y consulta con enrutamiento. El empaquetado incluye los escaladores, identificadores, longitudes, parámetros, cuerpos de árboles, testigos y cotas cuando corresponden. Durante exportación neural también se cobran 156 B del bloque. Sin memoria auxiliar persistente.

Se reprodujeron 1920 puntuaciones desde los 240 archivos. Las salidas de origen se conservaron al añadir tareas. N y Q coincidieron exactamente en todas las consultas. La certificación añadió 688 B por archivo, 4 × (156 B del testigo y 8 B de cota) más 4 × 8 B de las nuevas cotas. En N y Z se comprobaron 240 exportaciones y 240 composiciones. Ninguna falsa aceptación entre 480 controles con violación comprobada. Cota máxima 0,100350 en unidades estandarizadas, redondeada al alza. No garantiza precisión ni cubre el error de redondeo del intérprete.

**Decisión.** No escalar esta composición como superior. [Demostración y contraejemplo](../../theory/inv65_composition.md) muestran que las medias horarias pueden perder información sobre la variabilidad futura. No se ha identificado la causa empírica de cada fallo. **Hipótesis pendiente** comprobar si añadir información sobre dispersión y dependencia entre horas mejora el rango y los saltos frente a rivales que también puedan usarla.

## Reproducción desde la raíz

Con versiones de [INV-60](../INV-60/versions.txt), preparar los archivos UCI y ejecutar los comandos siguientes. Para auditar lo guardado omitir run65.py, que escribe modelos y JSON. Para repetirlo usar una copia separada.

~~~sh
python experiments/inv65_temporal/prepare.py
python experiments/inv65_temporal/run65.py
python experiments/inv65_temporal/counterexample.py
python experiments/inv65_temporal/check_zero.py
python experiments/inv65_temporal/audit.py
~~~

El último termina con INVALID por el fallo científico esperado de Z tras comprobar archivos y cotas. Se verificó la huella de transferencia de entrada y salida. SHA-256 del JSON cae02c95198c859f90dd301ec68ae45dfe01265069a47bbe40993392763698b6.
