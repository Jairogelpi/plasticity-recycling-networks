# INV-68 · Funcional simétrico de escenarios y sustitución

**Adaptado.** Se usa una transformación compartida por trayectoria, con centrado por la media de la ley y agregación simétrica. Ver [antecedentes](../sota/PAPERS.md). No se reivindica originalidad.

## Invariancia y error

Sea μ la media de 16 escenarios sₖ de cuatro coordenadas. El lector devuelve c + v·μ + (1/16) Σₖ w·ReLU((sₖ−μ)W+b). Cada salida nueva tiene sus propios parámetros. No se alimenta el índice de escenario al lector.

1. Una permutación conjunta de las filas deja μ fija y solo reordena los sumandos. Una permutación distinta en cada hora puede alterar el resultado. Si todos los escenarios son iguales, la parte centrada se reduce a w·ReLU(b), constante. Así UM aprende una función afín de la media.
2. En la caja [−1,1]⁶, el [certificado del generador](inv67_scenarios.md) acota cada diferencia de coordenadas por d tras emparejar escenarios del mismo índice. El coste euclídeo del acoplamiento es como máximo 2d. La media cambia como máximo d por coordenada y el vector centrado cambia como máximo 2d.
3. La activación j cambia como máximo 2d ‖W[:,j]‖₁, por desigualdad triangular y Lipschitz 1 de ReLU. El promedio conserva ese máximo. El error total no supera d (‖v‖₁ + 2 Σⱼ |wⱼ| ‖W[:,j]‖₁). Para un sesgo final diferente, añadir |c−c′|. El verificador rechaza comparar otros cambios de parámetros.
4. Los pesos fijos del lector son los FP32 almacenados. El ajuste limita la expresión entre paréntesis, pero la prueba vuelve a calcularla exactamente tras el redondeo, sin dar por supuesto el límite nominal 24. Se usan fracciones y redondeo final hacia arriba. El control altera el sesgo y confirma en x=0 con racionales la violación antes de exigir rechazo. El error de salida en unidades reales se obtiene multiplicando por su desviación almacenada.
5. Se conservan los mismos bytes del generador, escalas y códigos de ruta tras añadir cuatro registros. La función de origen solo usa ese prefijo. El certificado no garantiza generalización, calibración, redondeos intermedios del intérprete ni equivalencia si se reentrena el lector sobre otro generador.

## Capacidad de distinción previa

Una columna de W en la dirección (1,−1,1,−1), sesgo cero y peso de salida uno separa la ley nula de una ley simétrica sobre ±ε veces esa dirección. También separa dos leyes con las mismas marginales, una con signos comunes y otra alternantes. Para las leyes de paridad de INV-66, elegir la dirección (1,1,1,1) y sesgo −1,5 detecta el átomo 1111 tras el centrado. La prueba de [gate.py](../experiments/inv68_direct/gate.py) construye estos testigos y comprueba aprendizaje desde la inicialización ordinaria solo en el primer par. Los testigos no se usan al ajustar datos reales.
