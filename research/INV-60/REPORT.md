# INV-60 · La ventaja sintética no se mantuvo frente a XGBoost

**2027-01-01 · H1 y H2 rechazadas en el panel fijado.** En las tres tablas nuevas PlasticCore perdió las 30 comparaciones con XGBoost. En el control sintético ganó las diez. El [preregistro](PREREGISTRATION.md) y las huellas de los seis archivos se fijaron localmente antes del cálculo. No hay sello temporal externo. La [exploración](EXPLORATION.md) es anterior y queda separada.

## Hechos observados

R² de test medio de diez particiones por objetivo. Δ es red menos rival, con mínimo, máximo y número de victorias estrictas de la red. D es la familia auxiliar de regresiones. Selector elige por validación. Cero indica media y máximo del control sin entrenar. Diferencias calculadas antes de redondear.

| Objetivo | Red | XGB | D | Selector | Δ XGB [mín,máx] victorias | Δ D [mín,máx] victorias | Cero media/máx |
|---|---:|---:|---:|---:|---|---|---|
| concrete | 0.8678 | 0.9310 | 0.8245 | 0.9310 | -0.0632 [-0.1044,-0.0421] 0 | +0.0433 [+0.0158,+0.0633] 10 | -0.5817/-0.3561 |
| airfoil | 0.7825 | 0.9497 | 0.6823 | 0.9497 | -0.1672 [-0.2219,-0.1108] 0 | +0.1002 [+0.0312,+0.1786] 10 | -2.2759/-0.7721 |
| yacht | 0.9945 | 0.9971 | 0.9933 | 0.9971 | -0.0026 [-0.0056,-0.0003] 0 | +0.0012 [-0.0010,+0.0061] 7 | -1.6949/-1.3177 |
| heat | 0.9911 | 0.9988 | 0.9846 | 0.9988 | -0.0076 [-0.0132,-0.0052] 0 | +0.0065 [-0.0003,+0.0097] 9 | -2.1082/-1.4932 |
| cool | 0.9708 | 0.9889 | 0.9592 | 0.9889 | -0.0181 [-0.0293,-0.0098] 0 | +0.0116 [-0.0020,+0.0161] 9 | -2.0826/-1.3874 |
| red | 0.3510 | 0.3460 | 0.3427 | 0.3446 | +0.0050 [-0.0455,+0.0446] 6 | +0.0083 [-0.0248,+0.0452] 7 | -0.4832/-0.2652 |
| white | 0.3536 | 0.3790 | 0.3540 | 0.3643 | -0.0254 [-0.0518,-0.0046] 0 | -0.0004 [-0.0371,+0.0169] 5 | -0.4431/-0.1084 |
| compose | 0.9584 | 0.0573 | 0.3049 | 0.9584 | +0.9011 [+0.8282,+0.9889] 10 | +0.6536 [+0.4764,+1.0372] 10 | -0.4500/-0.2213 |

Las tres primeras filas deciden H1 y H2. Las cuatro siguientes son réplicas descriptivas y la última es el control positivo. El umbral era Δ ≥ 0,02 y ≥ 8 victorias en al menos dos tablas. Ninguna lo alcanza frente a XGB. Frente a D lo alcanzan Concrete y Airfoil, pero H2 exigía ambos rivales. En Yacht, con XGB en 0,9971, incluso una predicción perfecta solo podría mejorar la media en 0,0029. Este efecto techo limita el criterio, aunque tampoco se ganó ninguna partición allí.

El control sintético supera el mínimo de 0,10. Su test está libre de ruido, mientras que los objetivos reales pueden contenerlo. El control de cero pasos queda por debajo de 0,05 incluso en su mejor partición. La auditoría comprueba cobertura, finitud, hiperparámetros y selector contra las puntuaciones guardadas. No se guardaron predicciones por fila. En las 70 particiones reales, el selector escogió XGB 60 veces, la red 7 y D 3. En ambos vinos quedó por debajo del mejor algoritmo fijo por media.

## Costes y alcance

Google Compute Engine, c2d-highcpu-32, 32 procesos, Python 3.10.12 y XGBoost CPU 3.2.0. Tiempo de pared del programa 13,246 s, excluidos arranque, preparación y transferencia. Segundos CPU acumulados en las 80 ejecuciones por búsqueda / reajuste / predicción, incluyendo serialización XGB en los ajustes, sin carga, preparación común ni control cero.

| Familia | Búsqueda | Reajuste | Predicción |
|---|---:|---:|---:|
| PlasticCore | 122,986 | 31,547 | 0,005 |
| XGBoost | 111,301 | 19,128 | 0,168 |
| D | 0,513 | 0,098 | 0,014 |

Panel principal, medias de 545 B de parámetros neuronales y 1 857 373 B del modelo UBJ de XGB. Las representaciones no son comparables directamente. No incluyen el motor ni el preprocesamiento y no se midieron bytes de D. No se ejecutó el ciclo de consolidación, verificación, enrutamiento o reciclaje. No se igualaron bytes ni CPU. Por tanto solo se compara precisión con seis configuraciones por familia.

## Interpretación y decisión

**Deducción limitada.** El control refuta que XGB domine siempre a esta red. Las tablas refutan la predicción de transferencia al panel. Las particiones se solapan y Energy comparte entradas. No se identifica el mecanismo causal ni se excluyen redes profundas, datos distintos o ventajas a igual memoria. Clasificación **Adaptado**, comparación tabular de Grinsztajn et al. con PlasticCore y agrupación por entradas repetidas, véase [fuentes](../../sota/PAPERS.md).

**Hipótesis pendiente.** Con almacenamiento limitado podría cambiar el orden. Para comprobarlo habría que incluir árboles pequeños y comprimidos y medir el coste total desplegable. No ampliar el formato por estos resultados.

## Reproducción desde la raíz en un entorno limpio de Linux

Para revisar la decisión basta con el último comando, sin instalar dependencias. Para repetir el entrenamiento usar una copia separada, pues confirm.py escribe results.json. El archivo original de la VM y la copia local dieron SHA-256 ef375ae84136651a7c3aa8f225dcb901c7abc53ffd400370d3d9c85345ff3f41. Los tiempos variarán.

~~~sh
python -m pip install -r research/INV-60/versions.txt
python experiments/inv60_differential_knowledge/download.py
python experiments/inv60_differential_knowledge/confirm.py
python experiments/inv60_differential_knowledge/audit.py
~~~
