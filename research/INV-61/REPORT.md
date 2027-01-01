# INV-61 · El híbrido no acredita ventaja bajo dos límites comunes

**Decisión del 2027-01-01.** H1 no alcanza el umbral. H2 tampoco y falla su control de cero pasos. No escalar el selector ni atribuir al aprendizaje neuronal una ventaja de capacidad. [Preregistro local](PREREGISTRATION.md) anterior al entrenamiento, con huella local sin sello temporal externo.

## Medición

Media de diez particiones por brazo. R² por tabla truncado por abajo en −1 para el promedio, tareas resueltas con R² ≥ 0,75. Las nuevas son Real Estate, Auto MPG y Hardware. Se usaron también las siete tareas reales de INV-60. Los datos se solapan entre particiones. La unidad de presupuesto es el conjunto de diez predictores.

| Brazo | R² global | R² nuevas | Resueltas / 10 | Bytes medios | CPU media s | CPU máx. s |
|---|---:|---:|---:|---:|---:|---:|
| H, todas las familias | 0,76555 | 0,77740 | 6,9 | 3456,0 | 16,466 | 18,362 |
| N, solo red | 0,76545 | 0,78151 | 6,8 | 3240,6 | 14,547 | 16,471 |
| T, solo XGBoost compacto | 0,64382 | 0,75973 | 3,6 | 4061,2 | 2,692 | 3,111 |
| D, regresiones | 0,74872 | 0,78357 | 6,1 | 2276,4 | 0,128 | 0,161 |
| TD, árboles y regresiones | 0,75966 | 0,77901 | 6,9 | 4052,4 | 3,000 | 3,342 |
| Cero pasos | −0,11431 | −0,11877 | 0 | 1649,8 | 0,026 | 0,031 |

H elige 45 redes, 42 regresiones y 13 ensembles de árboles entre 100 elecciones. Frente a N gana 5/10 y mejora 0,00010, lejos de 8/10 y 0,02. Frente a T y D gana 10/10 con diferencias de 0,12173 y 0,01683. Frente a TD gana 9/10 con diferencia de 0,00589 y consume 5,49 veces su CPU. En las tres nuevas H pierde 0,00162 frente a TD. Los 6,9 aciertos medios de ambos no implican resolver las mismas tareas.

## Auditoría y límites

- Google Compute Engine c2d-highcpu-32, 20,141 s de pared para 60 bibliotecas. Los topes por ejecución fueron 4096 B y 30 s de CPU de proceso. Máximos observados 4089 B y 18,36225 s. Se midió el tiempo acumulado de ajuste y búsqueda, codificación, asignación e inferencia sobre test. La lectura inicial, partición común, escritura de resultados y auditoría posterior quedan fuera. Sin igualar consumo efectivo ni pico de RAM. El tiempo es una comprobación al final, no un corte del proceso.
- Archivo compuesto de cabecera de 4 B, 83 B de rutas y cuerpos con escalas, estructura y parámetros. Solo se conserva la familia elegida por tabla. No hay núcleo activo adicional, memoria externa ni certificados. El intérprete común se excluye. XGBoost se recodifica en FP16 y se mide desde esa representación sin afirmar equivalencia. La API requiere nombrar la tabla. No se resuelve enrutamiento semántico.
- Recarga desde disco en la VM, 600/600 puntuaciones reproducidas con tolerancia 1e-8. Huella del paquete de transferencia comprobada. La mochila pasó 100 pruebas contra enumeración exhaustiva. [Demostración y alcance](../../theory/inv61_allocation.md).
- **Fallo del control.** R² medio sin truncar a cero pasos en MPG 0,3578, calefacción 0,1918 y refrigeración 0,1794. Superan el máximo preregistrado de 0,05. Una [comprobación posterior](DIAGNOSTIC.md) reproduce los 100 conjuntos de pesos desde d y h y las 30 puntuaciones afectadas sin importar el entrenador. Las semillas dependen de la anchura, se selecciona con validación y se ajustan estadísticas de la respuesta. No se ha aislado cuánto explica cada componente. Cero pasos aquí no equivale a cero uso de etiquetas.
- **Adaptado.** Selección por validación y mochila sobre predictores completos. [Antecedentes](../../sota/PAPERS.md). No se entrenó un rival de árboles con poda avanzada. No se hizo aprendizaje secuencial, sustitución certificada ni prueba de plasticidad. Esta comparación estática no satisface el criterio principal del proyecto.

## Reproducción

Desde la raíz, para revisar resultados guardados basta el comando audit.py sin opciones. Para repetir el entrenamiento ejecutar run.py en una copia separada, ya que escribe los archivos. El entorno usado fue Linux y Python 3.10.12.

~~~sh
python -m pip install -r research/INV-60/versions.txt
python experiments/inv60_differential_knowledge/download.py
python experiments/inv61_budget/download.py
python experiments/inv61_budget/allocate.py
python experiments/inv61_budget/audit.py --replay
python experiments/inv61_budget/check_zero.py
~~~

**Pregunta abierta.** Para seguir hacia el objetivo central hace falta medir aprendizaje de nuevas tareas después de liberar pesos contra el mismo sistema sin liberarlos y contra TD. Aislar el control sin gradiente fijando la arquitectura antes de ver etiquetas y conservar por separado el control que sí selecciona por validación. No reinterpretar este fallo como éxito.
