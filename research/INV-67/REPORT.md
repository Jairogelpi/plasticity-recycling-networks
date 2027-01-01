# INV-67 · Mejora de la distribución conjunta sin aumento de tareas resueltas

**2027-01-01. Solo descriptivo.** H4 alcanza los dos umbrales numéricos. H1–H3 no los alcanzan y el control sin entrenamiento de origen invalida la confirmación. [Preregistro local](PREREGISTRATION.md) anterior al entrenamiento, SHA-256 f152b9bc63b4715ead4d6ffc8960c19c171a4c74a9b8ffd06099b115acace055. No tiene sello de tiempo externo.

## Experimento

Quince series del panel UCI de INV-65, con 512 ventanas para adquirir cuatro previsiones horarias y 32 o 128 posteriores para adaptar a media, pico, rango y mayor salto. Test en las últimas 28 616 ventanas sumadas entre series. Cada pronóstico conjunto tiene 16 trayectorias equiprobables. Las consultas de origen devuelven sus medias horarias. Cada adaptador nuevo usa cuatro medias saturadas, sus diez productos y 24 promedios de proyecciones ReLU. El generador no recibe fórmulas de las tareas nuevas.

Las doce estaciones de contaminación de una región y los dos canales de bicicletas comparten condiciones y fechas. La vivienda es única. Este panel ya se evaluó en INV-65 y 66. Los tamaños comparten test y no constituyen una réplica ciega.

## Contrastes fijados para 32 ejemplos

| Método | Origen /60 | Media | Pico | Rango | Salto | Nuevas /60 | Total /120 | Máx. B | CPU media s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G · generador certificado | 53 | 10 | 10 | 0 | 1 | 21 | 74 | 6532 | 0,511 |
| Q · mismo FP16 sin certificado | 53 | 10 | 10 | 0 | 1 | 21 | 74 | 5824 | 0,364 |
| Z · origen sin pasos | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6532 | 0,167 |
| P · permutación temporal | 53 | 10 | 10 | 0 | 1 | 21 | 74 | 6532 | 0,508 |
| M · colapso a la media | 53 | 10 | 10 | 0 | 1 | 21 | 74 | 6532 | 0,510 |
| A · generador afín | 50 | 10 | 9 | 0 | 0 | 19 | 69 | 3016 | 0,327 |
| R · XGBoost y residuos conjuntos | 51 | 10 | 9 | 0 | 0 | 19 | 70 | 3140 | 0,076 |
| K · vecinos históricos | 48 | 9 | 9 | 1 | 1 | 20 | 68 | 7388 | 0,104 |
| N4 · medias neuronales | 50 | 10 | 9 | 1 | 1 | 21 | 71 | 1392 | 0,417 |
| N14 · momentos neuronales | 50 | 10 | 8 | 1 | 1 | 20 | 70 | 4092 | 1,357 |
| L4 · transferencia lineal | 52 | 10 | 10 | 0 | 0 | 20 | 72 | 504 | 0,006 |
| T4 · transferencia XGBoost | 51 | 10 | 9 | 0 | 0 | 19 | 70 | 2408 | 0,063 |
| D · cuadrático directo | 52 | 4 | 4 | 0 | 0 | 8 | 60 | 712 | 0,006 |
| X · XGBoost directo | 51 | 5 | 4 | 1 | 1 | 11 | 62 | 4178 | 0,079 |
| S · red directa | 50 | 8 | 6 | 0 | 0 | 14 | 64 | 932 | 0,686 |

Acierto con R² de test ≥0,50. Cada propiedad tiene 15 tareas. Consumo por serie, método y tamaño. Q y Z son controles.

- **H1 falla.** G empata con P, M y N4 en 21 aciertos. Se exigían seis adicionales y diez victorias por rival. No supera ni a M ni a P en ninguna serie por número de aciertos.
- **H2 falla.** G resuelve una de las 30 tareas de variabilidad y el mejor rival dos. Se exigían tres adicionales.
- **H3 falla.** G, P y M empatan en 74 totales. Se exigían seis adicionales. La mejora frente a N4 procede de las tres tareas de origen adicionales.
- **Control cero fallido.** Z no resuelve ninguna tarea, pero su mayor R² medio sin suelo por serie en adaptación alcanza 0,13165 con 32 y 0,21651 con 128 frente al límite de 0,05. La primera etapa alcanza como máximo 0,01341. El adaptador sí usa etiquetas. Se reconstruyeron sus 240 puntuaciones sin usar el entrenador ni los pesos archivados. No se modifica la regla tras observar los resultados.

## Calidad de las distribuciones

Menor valor es mejor. Se evalúan los 16 átomos completos con igual peso por serie. El ajuste de los adaptadores no modifica la distribución de origen, por lo que ambos tamaños dan las mismas puntuaciones.

| Método | Energía | Variograma |
|---|---:|---:|
| G y Q | 0,633835 | 0,231103 |
| P | 0,659681 | 0,294850 |
| M | 0,838831 | 0,271167 |
| A | 0,754436 | 0,265063 |
| R | 0,781773 | 0,291656 |
| K | 0,827014 | 0,242302 |
| Z | 1,659518 | 0,438120 |

**H4 cumple numéricamente.** Frente a A, el mejor rival previsto en energía entre A, R y K, la reducción es 15,99 %. Frente a P, que mantiene las marginales y altera su emparejamiento, el variograma baja 21,62 %. Ambas mejoras se observan en 15/15 series. Los umbrales eran del 5 %. P no implica independencia. Estas puntuaciones no certifican la calibración real ni establecen que certificar mejore la precisión. Q reproduce exactamente a G.

**Diagnóstico posterior.** Al sustituir los escenarios por su media, el 83,17 % de los valores de las 24 características adicionales cambia como máximo 1e-10. El cambio absoluto medio es 0,00130. No es el porcentaje de ventanas con representación idéntica. Un [contraejemplo exacto](../../theory/inv67_scenarios.md) muestra dos leyes que el adaptador no puede distinguir. No se atribuye causalmente el empate a ese mecanismo.

## Desglose secundario

Aciertos nuevos por familia. Aire aporta 48 tareas, bicicletas ocho y electricidad cuatro. En electricidad ninguno alcanza el umbral en tareas nuevas.

| Método | Aire 32 | Bicis 32 | Aire 128 | Bicis 128 | Nuevas 128 | Total 128 |
|---|---:|---:|---:|---:|---:|---:|
| G, Q, P y M, cada uno | 16 | 5 | 23 | 6 | 29 | 82 |
| Z | 0 | 0 | 0 | 0 | 0 | 0 |
| A | 16 | 3 | 22 | 4 | 26 | 76 |
| R | 16 | 3 | 23 | 6 | 29 | 80 |
| K | 14 | 6 | 21 | 6 | 27 | 75 |
| N4 | 15 | 6 | 22 | 6 | 28 | 78 |
| N14 | 15 | 5 | 22 | 6 | 28 | 78 |
| L4 | 16 | 4 | 23 | 4 | 27 | 79 |
| T4 | 16 | 3 | 23 | 6 | 29 | 80 |
| D | 8 | 0 | 21 | 2 | 23 | 75 |
| X | 5 | 6 | 21 | 6 | 27 | 78 |
| S | 12 | 2 | 16 | 5 | 21 | 71 |

## Recursos y solidez

Google Compute Engine c2d-highcpu-32, 30 procesos de un hilo, Python 3.10.12, NumPy 2.2.6 y XGBoost CPU 3.2.0. Las 450 ejecuciones tardaron 7,164 s de pared, sin arranque, transferencia, preparación común ni auditoría posterior. VM apagada. Máximos de 7388 B y 1,567 s CPU, bajo topes de 8192 B y 30 s. La igualdad es de límites, no de consumo efectivo ni RAM transitoria. En [results.json](results.json) se detallan CPU de adquisición, comprobación y compilación, ajuste posterior, consulta y métricas probabilísticas. Para los siete rivales heredados se mantiene el desglose de INV-66.

G usa 328 B de cabecera, escalas y proyecciones, 1832 B FP16, 3664 B de testigo que conserva el bloque activo, 16 B de cotas y 692 B para cuatro registros. Q guarda 2820 B finales y llega a 5824 B en exportación. La diferencia de archivos finales es 3712 B. La generación es determinista para las mismas entradas y la ley se obtiene por índice uniforme. No se guardan las trayectorias de test.

La auditoría local reprodujo 3600 puntuaciones y verificó 600 certificados de generador y adaptadores con controles falsos en G, Z, P y M. Ninguna falsa aceptación. Los siete rivales heredados reprodujeron byte a byte sus archivos de INV-66. Para G las cotas máximas redondeadas hacia arriba fueron 0,010296 por coordenada, 0,020591 en W₁ y 0,121608 para el adaptador. La máxima global con rivales fue 0,209546, bajo ε=0,30. W₁ compara la exportación con el generador FP32, no con la ley real desconocida.

**Decisión.** No escalar como ventaja de capacidad. Queda abierta la pregunta de si una representación sensible a la dispersión y a la dependencia puede aprovechar la mejora de calidad conjunta. Antes de entrenar otra variante conviene exigir que la representación distinga leyes de prueba con iguales medias y diferente rango.

## Reproducción desde la raíz

Con el panel exacto de INV-65, los archivos de INV-66 para la comprobación histórica y las versiones de INV-60, ejecutar los comandos siguientes. Para auditar lo guardado omitir run67.py, que vuelve a escribir modelos y JSON.

~~~sh
python experiments/inv67_scenarios/test_scores.py
python experiments/inv67_scenarios/run67.py
python experiments/inv67_scenarios/independent.py
python experiments/inv67_scenarios/diagnostic.py
python experiments/inv67_scenarios/audit.py
~~~

El último termina con INVALID por el resultado científico de Z después de la recarga. El control de gradiente cubre 128 derivadas. La implementación independiente comprobó además los 45 pares de puntuaciones probabilísticas de G, P y A a 32 ejemplos. SHA-256 del JSON 50e6f7b7a80f9d48109e469bb9c5d155ac8f0d68541f1090f00983e33e3a1768. La huella del paquete descargado coincidió con la de la VM.
