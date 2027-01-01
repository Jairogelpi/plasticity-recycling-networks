# INV-68 · Aprender directamente de las trayectorias no aumentó los aciertos

**2027-01-01. Resultado descriptivo.** H1–H4 no alcanzaron los umbrales y falló el control con origen aleatorio y lector entrenado. El [preregistro local](PREREGISTRATION.md) se fijó antes de las pruebas con SHA-256 fb3e97742ef6a31659080f00cdff9f7c3d902cb051789f267b7e44da44d06204. No hay sello temporal externo.

## Qué se probó

El nuevo lector ajusta una red compartida sobre las 16 trayectorias centradas por su propia media. Promedia las respuestas y añade una función afín de la media. Cada una de las cuatro tareas nuevas aprende sus 77 parámetros directamente de las distribuciones generadas, sin recibir la fórmula de los objetivos. Se conserva el generador de INV-67 y el coste de adquirirlo. Las cuatro tareas anteriores pronostican horas consecutivas. Las nuevas estiman media, máximo, rango y mayor salto de esas cuatro horas.

**Prueba previa superada** en local y en la VM. Los tres pares sintéticos se distinguieron con configuraciones explícitas. El entrenamiento ordinario del primer par produjo −0,02744 y 0,02635, separación 0,05379 frente a 0,00001 exigido. Pasaron 77 comprobaciones de gradiente e invariancia. [Justificación](../../theory/inv68_reader.md).

Se usaron las mismas quince series UCI de INV-65, con 512 ventanas para adquirir las previsiones y 32 o 128 posteriores para adaptar. Test temporal de 28 616 ventanas. Doce estaciones de una región y dos canales de bicicletas comparten factores y fechas. La vivienda es única. Es un panel observado con anterioridad, sin réplica ciega ni independencia de todos los grupos.

## Contrastes principales con 32 ejemplos

- **H1 falla.** UG resuelve 21 de 60 frente a 23 de UM. No supera a UM en ninguna serie. Se exigían seis aciertos adicionales y diez victorias contra cada rival.
- **H2 falla.** UG resuelve 0 de 30 tareas de variabilidad. Los mejores rivales resuelven dos. Se exigían tres adicionales.
- **H3 falla.** UG obtiene 74/120 y UM 76/120. Se exigían seis aciertos adicionales.
- **H4 falla.** En rango y salto, R² medio con suelo −1 de 0,03032 frente a −0,09178 de G, −0,00033 de UM y 0,04278 de UP. Las diferencias son +0,12210, +0,03066 y −0,01246. Se pedía +0,03 contra cada uno. El nuevo lector mejoró la métrica continua respecto al anterior, pero no alcanzó el umbral de acierto de 0,50 en esas tareas.
- **Controles.** U0, sin pasos en origen ni lector, cumple ambas condiciones. UZ no resuelve tareas a 32, pero su mayor R² medio de etapa por serie alcanza 0,18282 frente al máximo permitido de 0,05. A 128 alcanza 0,22030 y resuelve media y pico de Wanshouxigong (0,57649 y 0,59094). UZ aprende el lector con etiquetas reales. No se cambia el criterio después de ver resultados.

## Mediciones

UG usa las trayectorias conjuntas, UP las horas desplazadas entre escenarios y UM las trayectorias colapsadas a la media. UQ omite la certificación. UA usa generador afín, UR XGBoost con residuos y UK vecinos. Sin U, G/P/M/A/R/K usan el lector fijo de INV-67. N4 y N14 transfieren medias y momentos neuronales, L4 y T4 transfieren regresión y árboles. D, X y S son los rivales directos cuadrático, XGBoost y neuronal. Bytes máximos y segundos CPU medios por serie para n=32. Cada columna de propiedad contiene 15 tareas. El criterio de acierto es R² ≥0,50.

| Método | Origen | Media | Pico | Rango | Salto | Nuevas /60 | Total /120 | Máx. B | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UG | 53 | 11 | 10 | 0 | 0 | 21 | 74 | 6901 | 0.8971 |
| UQ | 53 | 11 | 10 | 0 | 0 | 21 | 74 | 5585 | 0.7765 |
| UP | 53 | 10 | 11 | 0 | 0 | 21 | 74 | 6901 | 0.8842 |
| UM | 53 | 12 | 11 | 0 | 0 | 23 | 76 | 6901 | 0.8912 |
| UA | 50 | 11 | 11 | 0 | 0 | 22 | 72 | 2777 | 0.7273 |
| UR | 51 | 12 | 10 | 0 | 0 | 22 | 73 | 3509 | 0.4738 |
| UK | 48 | 10 | 8 | 0 | 0 | 18 | 66 | 7757 | 0.5083 |
| UZ | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6901 | 0.5557 |
| U0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6901 | 0.1647 |
| G | 53 | 10 | 10 | 0 | 1 | 21 | 74 | 6532 | 0.4965 |
| P | 53 | 10 | 10 | 0 | 1 | 21 | 74 | 6532 | 0.5112 |
| M | 53 | 10 | 10 | 0 | 1 | 21 | 74 | 6532 | 0.5168 |
| A | 50 | 10 | 9 | 0 | 0 | 19 | 69 | 3016 | 0.3242 |
| R | 51 | 10 | 9 | 0 | 0 | 19 | 70 | 3140 | 0.0685 |
| K | 48 | 9 | 9 | 1 | 1 | 20 | 68 | 7388 | 0.0973 |
| N4 | 50 | 10 | 9 | 1 | 1 | 21 | 71 | 1392 | 0.3900 |
| N14 | 50 | 10 | 8 | 1 | 1 | 20 | 70 | 4092 | 1.4954 |
| L4 | 52 | 10 | 10 | 0 | 0 | 20 | 72 | 504 | 0.0060 |
| T4 | 51 | 10 | 9 | 0 | 0 | 19 | 70 | 2408 | 0.0636 |
| D | 52 | 4 | 4 | 0 | 0 | 8 | 60 | 712 | 0.0057 |
| X | 51 | 5 | 4 | 1 | 1 | 11 | 62 | 4178 | 0.0783 |
| S | 50 | 8 | 6 | 0 | 0 | 14 | 64 | 932 | 0.7333 |

### Aciertos nuevos por familia y contraste secundario

Aire aporta 48 tareas, bicicletas ocho y electricidad cuatro. En electricidad ninguno alcanza el umbral en tareas nuevas. Ambos tamaños comparten test. R² var. se calcula en rango y salto con suelo −1.

| Método | Aire 32 | Bicis 32 | Aire 128 | Bicis 128 | Nuevas 128 | Total 128 | R² var. 32 | R² var. 128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| UG | 17 | 4 | 24 | 5 | 29 | 82 | 0.03032 | -0.13033 |
| UQ | 17 | 4 | 24 | 5 | 29 | 82 | 0.03032 | -0.13033 |
| UP | 17 | 4 | 24 | 4 | 28 | 81 | 0.04278 | -0.11434 |
| UM | 19 | 4 | 24 | 4 | 28 | 81 | -0.00033 | -0.07797 |
| UA | 18 | 4 | 24 | 4 | 28 | 78 | 0.04776 | -0.06200 |
| UR | 19 | 3 | 24 | 4 | 28 | 79 | -0.02197 | -0.10321 |
| UK | 14 | 4 | 24 | 6 | 30 | 78 | 0.04901 | -0.02771 |
| UZ | 0 | 0 | 2 | 0 | 2 | 2 | -0.08787 | 0.03781 |
| U0 | 0 | 0 | 0 | 0 | 0 | 0 | -0.20052 | -0.05666 |
| G | 16 | 5 | 23 | 6 | 29 | 82 | -0.09178 | -0.20350 |
| P | 16 | 5 | 23 | 6 | 29 | 82 | -0.09240 | -0.20109 |
| M | 16 | 5 | 23 | 6 | 29 | 82 | -0.09338 | -0.19890 |
| A | 16 | 3 | 22 | 4 | 26 | 76 | -0.07614 | -0.18317 |
| R | 16 | 3 | 23 | 6 | 29 | 80 | -0.06669 | -0.25009 |
| K | 14 | 6 | 21 | 6 | 27 | 75 | 0.05082 | -0.22058 |
| N4 | 15 | 6 | 22 | 6 | 28 | 78 | -0.08480 | -0.24781 |
| N14 | 15 | 5 | 22 | 6 | 28 | 78 | -0.09051 | -0.38715 |
| L4 | 16 | 4 | 23 | 4 | 27 | 79 | -0.11646 | -0.27073 |
| T4 | 16 | 3 | 23 | 6 | 29 | 80 | -0.05891 | -0.26665 |
| D | 8 | 0 | 20 | 3 | 23 | 75 | -0.29278 | -0.42486 |
| X | 5 | 6 | 21 | 6 | 27 | 78 | -0.09400 | -0.27723 |
| S | 12 | 2 | 16 | 5 | 21 | 71 | -0.41520 | -0.37006 |

## Auditoría y límites

Google Compute Engine c2d-highcpu-32, 30 procesos de un hilo, Python 3.10.12, NumPy 2.2.6 y XGBoost CPU 3.2.0. Las 660 ejecuciones duraron 14,041 s de pared, excluidos arranque, transferencia, preparación común y auditoría posterior. La VM quedó apagada. Máximos 7757 B y 1,581 s CPU por ejecución bajo topes de 8192 B y 30 s. No se igualaron uso efectivo ni pico de RAM transitoria. [JSON](results.json) con desglose por fase, siguiendo INV-67 para los generadores y el formato de INV-66 para los rivales anteriores. Los 6901 B de UG incluyen 89 B de cabecera y escalas, 5512 B de generador con testigo y cotas y cuatro registros de 325 B con rutas y adaptadores.

La [auditoría](../../experiments/inv68_direct/audit.py) reprodujo 5280 puntuaciones y revisó 750 certificados nuevos con controles negativos. Ninguna falsa aceptación. Los 390 archivos de los rivales históricos coincidieron byte por byte con los de INV-67. La cota máxima global fue 0,247081 en unidades estandarizadas, dentro de ε=0,30. UG y UQ coinciden exactamente. UP conserva las marginales de UG. Permutar las trayectorias completas alteró los resultados como máximo en 5,78 × 10⁻¹⁵ unidades estandarizadas. Se certifica fidelidad funcional con lector fijo, no calibración ni generalización.

**Análisis posterior.** Un [lector independiente](../../experiments/inv68_direct/independent.py) reprodujo 720 puntuaciones de UG, UZ y U0 y comprobó las inicializaciones aleatorias. Con el lector UG ya entrenado y sin reajustar, colapsar las trayectorias a su media cambia su salida en promedio 0,467 desviaciones estándar absolutas, y desplazar las horas la cambia 0,251. Esto muestra sensibilidad. El contraste de utilidad es distinto: al entrenar cada lector por separado, la representación completa no ganó al colapso. Los valores no son directamente comparables al porcentaje de características medido en INV-67.

**Decisión.** No escalar este lector como ventaja de capacidad. Sigue abierta la utilidad del generador en tareas que valoren explícitamente la calidad de las distribuciones. Estas pruebas no justifican extrapolar a otros datos ni cambiar la métrica principal después de observarla.

## Reproducción desde la raíz

Con la caché de INV-65, los archivos de INV-67 y las dependencias de INV-60, ejecutar los comandos siguientes. Para revisar lo guardado omitir run68.py, que vuelve a escribir resultados y modelos. No desactivar las aserciones.

~~~sh
python experiments/inv68_direct/gate.py
python experiments/inv68_direct/run68.py
python experiments/inv68_direct/independent.py
python experiments/inv68_direct/audit.py
~~~

El último termina con INVALID por el fallo científico esperado de UZ, tras efectuar la recarga. SHA-256 del JSON feb2d44513c6842ec2afc6b0a51523a5025fe1b11265f5d57d7d5c94bb5a64cb. La huella del paquete descargado coincidió con la obtenida en la VM.
