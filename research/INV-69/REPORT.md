# INV-69 · Composición secuencial entre problemas físicos

**Decisión del 2027-01-01. Solo descriptiva.** Fallan los dos controles de entrenamiento nulo y las cuatro metas principales. No escalar esta cadena. [Preregistro local](PREREGISTRATION.md) y [huellas](PREREGISTRATION.sha256) preparados antes de entrenar, sin sello externo. [Fuentes](../../sota/PAPERS.md) y [deducción](../../theory/inv69_chain.md).

## Hechos observados

H representa 2.205 ciclos hidráulicos con combinaciones de condiciones reservadas. E representa 19.735 observaciones de una vivienda con cinco bloques futuros. En cada sistema se adquieren ocho problemas de origen, ocho intermedios y cuatro finales. Cada celda H o E da los aciertos por fase sobre 40, 40 y 20 evaluaciones acumuladas en cinco particiones. Umbral R² ≥ 0,50. No hay respuestas de test constantes. Los mismos objetivos se evalúan varias veces y las particiones comparten datos de ajuste.

|Método|H 32|E 32|Final /40|Total /200|H 128|E 128|Final /40|Total /200|Pico B|CPU máx. s|
|---|---|---|---:|---:|---|---|---:|---:|---:|---:|
|C cascada|40/20/5|7/2/0|5|74|40/20/7|7/2/1|8|77|3014|0,9272|
|F plana|40/20/4|7/2/0|4|73|40/20/5|7/2/0|5|74|2758|0,9556|
|B salto|40/19/8|7/8/0|8|82|40/19/12|7/8/2|14|88|3302|0,9548|
|L transferencia lineal|40/20/4|6/8/1|5|79|40/20/6|6/8/2|8|82|1206|0,0221|
|T transferencia árboles|40/21/5|3/0/0|5|69|40/21/5|3/0/0|5|69|4006|0,2283|
|Q sin testigos|40/20/5|7/2/0|5|74|40/20/7|7/2/1|8|77|1606|0,8771|
|Z redes aleatorias|1/17/5|0/3/0|5|26|1/17/7|0/3/1|8|29|3014|0,0876|
|O sin ajustes posteriores|1/0/0|0/0/0|0|1|1/0/0|0/0/0|0|1|3014|0,0853|
|S especialistas neuronales|40/19/9|7/11/2|11|88|40/19/13|7/11/1|14|91|2010|1,9969|
|X XGBoost|40/18/4|3/4/0|4|69|40/18/5|3/4/0|5|70|7836|0,1952|
|D cuadrática|40/20/8|6/10/0|8|84|40/20/11|6/10/1|12|88|2534|0,0301|
|R lineal|40/20/8|6/9/2|10|85|40/20/13|6/9/2|15|90|854|0,0161|

## Contraste principal con 32 ejemplos finales

- H1. C queda seis aciertos por debajo de S. Se exigían cuatro por encima. C gana estrictamente a S en 0/10 secuencias frente a las siete exigidas.
- H2. Diferencia total −14 frente a S, mínimo requerido +10.
- H3. Diferencia de R² medio con suelo −1 frente a F de +0,07284 en H y −0,07997 en E. Se exigía +0,03 en ambos.
- H4. Tras la primera fase C consigue 27/120 frente a 41 de S. Por panel C obtiene 25 y 2 frente a 28 y 13 de S. Se exigía +6 agregado sin perder por panel.
- Secundario con 128 ejemplos. C obtiene 8 finales frente a 15 de R y 30 posteriores frente a 44 de R y S. El salto mejora el recuento final hasta 14. Es una comparación prevista, sin cambiar el método principal.

## Falsación y presupuesto

Z iguala el recuento final de C en ambos tamaños. Sus medias sin suelo alcanzan o superan 0,05 en seis secuencias intermedias y dos finales con 32 ejemplos, seis y cuatro con 128. O pasa las medias pero acierta TS2 en H, partición 0 (R² 0,512162, mismo origen para ambos tamaños). Incluso O conserva las escalas ajustadas de cada objetivo. Una reconstrucción sin archivos de modelos, con inicialización directa y mínimos cuadrados aumentados, reproduce las 800 puntuaciones de Z y O con tolerancia absoluta 1e-5. El empate en recuento no implica predicciones idénticas.

Los 240 archivos se recargaron y reprodujeron localmente. C y Q coinciden en todas las puntuaciones. Se preservaron las predicciones anteriores en las rondas de consulta. En los cinco métodos certificados, 2.000 comprobaciones con falsos verificados en el origen y ninguna aceptación falsa. Máxima cota 0,203606 frente a 0,30. Esto cubre la sustitución en el modelo matemático, sin garantía predictiva.

Topes idénticos de 8.192 B y 30 s de CPU por secuencia, con consumos efectivos distintos. Para C, 246 B de cabecera y registros con enrutamiento y escalas de salida, 48 de escala de entrada, 624 de redes FP16, 1.248 de testigos, 160 de cotas y 688 de adaptadores. El bloque activo de 156 B durante exportación neuronal queda por debajo del tamaño final en C. Se excluyen memoria temporal de entrenamiento, código común, preparación de datos y escritura. [Resultados](results.json) registra CPU en segundos por ajuste, compilación y verificación, resto de preparación y consultas de transferencia, y evaluación con enrutamiento. Sin búsqueda de hiperparámetros. No se optimizó cada rival hasta agotar sus límites.

## Reproducción

Desde la raíz, sin desactivar aserciones. Se pueden omitir los entrenamientos para auditar las evidencias incluidas. El segundo comando regenera los modelos y tiempos. Google Cloud c2d-32, 30 procesos de un hilo, Python 3.10.12, NumPy 2.2.6 y XGBoost CPU 3.2.0. Ejecución de entrenamiento y evaluación en 5,871 s de reloj sin arranque ni preparación. VM detenida.

~~~sh
python experiments/inv69_cross_task/prepare.py
python experiments/inv69_cross_task/run69.py
python experiments/inv69_cross_task/audit.py
python experiments/inv69_cross_task/counterexample.py
~~~

**Interpretación y límites.** Se prueba transferencia entre objetivos de cada sistema, sin transferencia entre edificios o máquinas. Las presiones y condiciones contemporáneas pueden correlacionarse por el ciclo de operación. Los estados de condición tratados como números dependen de su codificación. Hay una sola vivienda. La evidencia no permite atribuir ventaja a los donantes ni concluir imposibilidad general. Para una prueba futura convendría medir la diferencia emparejada frente a múltiples inicializaciones aleatorias y frente al acceso directo a x, con nuevas tareas y preregistro independiente.
