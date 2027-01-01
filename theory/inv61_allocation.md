# INV-61 · Asignación estática de bytes y límite del control sin gradiente

**Deducción (adaptado, mochila de elección múltiple).** Sea una lista finita de candidatos por tarea. Cada candidato j de la tarea i tiene coste entero positivo cᵢⱼ = longitud del cuerpo + longitud de ruta y valor vᵢⱼ fijado por validación. Cada cuerpo contiene su escala, estructura y parámetros sin referencias a otros cuerpos. El archivo concatenado lleva cuatro bytes comunes. Reservándolos, quedan 4092.

1. Sea F(i,b) el mejor valor al cubrir exactamente las primeras i tareas con b bytes. F(0,0)=0 y F(0,b) es menos infinito para b positivo.
2. Toda solución factible termina en algún j. Al retirar ese cuerpo completo con su ruta quedan las primeras i−1 tareas con b−cᵢⱼ bytes. Por inducción el valor de ese resto no excede F(i−1,b−cᵢⱼ).
3. Recíprocamente, concatenar j a una solución óptima de ese resto alcanza la suma. Por tanto F(i,b) es el máximo de F(i−1,b−cᵢⱼ)+vᵢⱼ para costes que caben. Un conjunto vacío da menos infinito.
4. Maximizar en b ≤ 4092 y retroceder por las elecciones devuelve una solución óptima para esos valores y ese catálogo. La implementación usa flotantes. La demostración no cubre redondeo, pesos compartidos, calidad futura ni optimización del tiempo de entrenamiento. El tope de CPU se comprueba por separado.

**Contraejemplo.** Cero pasos no implica independencia de los objetivos. Para una función inicial no constante f y una muestra con y=f(x), el R² sin actualizar los pesos es 1. Incluso sin esa construcción, elegir la inicialización por validación y estimar la media y escala de la respuesta es ajuste supervisado. [Reconstrucción independiente](../experiments/inv61_budget/check_zero.py) de las tres tablas reales afectadas. No se deduce que la red entrenada carezca de señal. Se invalida la atribución exclusiva al gradiente por ese control.
