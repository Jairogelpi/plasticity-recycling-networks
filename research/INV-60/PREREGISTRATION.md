# INV-60 · Preregistro bloqueado 2027-01-01

## Alcance y predicción

Regresión tabular, pérdida cuadrática, R² sin truncar en test. Unidad de decisión = objetivo. Se contrasta la generalización predictiva de PlasticCore frente a XGBoost. No se infiere composición latente de una victoria. No se prueba equivalencia de programas, ventaja a igual memoria, extracción ni reciclaje. ε de sustitución no aplica. Sin compilador, biblioteca, router ni certificados.

Tres lecturas del problema y mecanismos previos a la consulta bibliográfica, desde EXPLORATION.md. Geometría (aprender proyecciones con ReLU), aproximación (particiones por ejes mediante árboles), decisión (elegir por validación entre familias incluyendo bases fijas y espectrales). Contraejemplo previsto a la universalidad de la ventaja sintética: tablas dominadas por umbrales o ruido. Se conserva un control positivo independiente.

## Diseño

- Panel principal nuevo UCI Concrete Compressive Strength, Airfoil Self-Noise y Yacht Hydrodynamics, última columna como objetivo. Réplica descriptiva en Energy Efficiency (Y1 e Y2 por separado, solo X1–X8) y Wine Quality tinto y blanco, ya explorados en INV-59. Sin descartar filas. Archivos fijados en data.sha256.
- Semillas 600–609. Agrupar vectores de entrada idénticos antes de dividir. Permutar grupos únicos ordenados con numpy default_rng(seed), primeros floor(0,6 G) ajuste, hasta floor(0,8 G) validación, resto test. Escalar entradas con extremos del ajuste a [-1,1], saturar fuera, columna constante a cero. Reajustar también escala en ajuste+validación. Mismas filas para todos.
- Seis candidatos por familia, sin parada temprana. PlasticCore con skip y regularización predeterminada como en exploración, h=4,8,16 en ese orden, cada uno 400 y 1200 pasos Adam lr 0,02, semilla h, y estandarizada con el ajuste. XGBoost hist cuadrático, profundidades 2,4,8 cada una con 150 y 500 árboles, eta 0,05, semilla de partición, un hilo, demás valores por defecto. Directo auxiliar de map_regimes: ridge sobre hinge y cross cada una con lambda 0,1 y 10, después spectral k=1,3 con lambda 0,1. No representa todos los directos posibles.
- Máximo R² de validación por familia, desempate por orden, reajuste en 80 %, evaluar una vez. Selector secundario entre familias por validación (red, XGB, directo). Registrar CPU de búsqueda, reajuste e inferencia y bytes de parámetros neuronales y modelo UBJ XGB como diagnóstico, sin equiparar costes. Sin comparación de capacidad total.
- Control positivo compose de map_regimes con 16 entradas uniformes en [-1,1], 1250 filas por semilla, ruido normal de desviación 0,316 veces la desviación de la señal en el 80 % de desarrollo, solo en desarrollo. Test limpio. Mismo protocolo. Control negativo en cada partición con la anchura elegida y cero pasos por idéntica ruta. Si el R² medio de cero pasos alcanza 0,05 en algún objetivo o faltan ejecuciones finitas se invalida la confirmación. Mostrar también máximos individuales. Si la media de red menos XGB en compose es inferior a 0,10, declarar que el contraste sintético no se reprodujo y no extrapolar.

## Decisión congelada

H1 predice que en al menos dos de las tres tablas nuevas la media pareada de R²(red) menos R²(XGB) será ≥0,02 y habrá al menos 8/10 diferencias positivas en cada una. H2 exige además en esas mismas dos tablas ambos umbrales frente al directo auxiliar. Informar medias, extremos de diferencias y victorias. Particiones solapadas, sin tratarlas como diez estudios independientes. Las cuatro réplicas y el selector no rescatan H1. Sin reintentos por rendimiento. Si falla H1, no ampliar el formato por esta vía.
