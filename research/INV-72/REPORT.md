# INV-72 · Ningún problema examinado justifica seguir con CPRN

**Decisión del 2027-01-02: 0 de 6 casos cumplen las cuatro condiciones. Se cierra CPRN como arquitectura**, como fijaba el [preregistro](PREREGISTRATION.md). No se hace la prueba decisiva porque no hay caso donde hacerla.

## Resultado

Error medio (RMSE) de diez semillas. Menor es mejor. Cada columna usa la unidad de su panel.

| Panel | Red | Mejor rival | Mejora de la red | Semillas ganadas | a / b / c | d |
|---|---:|---:|---:|---:|---|---|
| `sarcos` | 6,98 | 5,17 (lineal) | −35,0 % | 0/10 | no / sí / sí | no |
| `red_electrica` | 0,0070 | 0,0082 (arboles) | +14,3 % | 10/10 | sí / no / sí | **sí** |
| `central` | 3,97 | 3,16 (arboles) | −25,6 % | 0/10 | no / sí / no | no |
| `nox` | 14,86 | 11,27 (lineal) | −32,0 % | 0/10 | sí / no / sí | no |
| `superconductor` | 14,94 | 13,36 (arboles) | −11,8 % | 0/10 | sí / sí / sí | no |
| `proteina` | 4,31 | 4,01 (arboles) | −7,3 % | 0/10 | sí / sí / sí | no |

Condiciones: **a**, la respuesta no llega gratis; **b**, regla estable y desconocida; **c**, error silencioso caro; **d**, los métodos directos fallan y la red no. Las tres primeras son juicios fijados antes de ejecutar.

- **La red solo gana en `red_electrica`.** Son datos simulados con ecuaciones conocidas: se pueden resolver directamente, así que no cumple **b**.
- **Los dos casos con a, b y c** (`superconductor` y `proteina`) los ganan los árboles en las diez semillas.
- **En `sarcos`** gana la regresión lineal. La partición es temporal; no es comparable con trabajos que usan el test oficial, repetido casi entero en el entrenamiento.
- **En `nox` fallan todos:** R² negativo incluso para el mejor método. Lo aprendido hasta 2013 no sirve para 2014 y 2015; no he investigado la causa.

## Controles

| Control | Resultado |
|---|---|
| Panel sintético para la red | Cumple `d`: +51 %, 10/10 |
| Panel sintético para árboles | No cumple `d`, 0/10 |
| Cero pasos, 100 redes por semilla | Pasa en 7 de 8 paneles. **Falla en `nox`**, 10/10 |
| Grupos separados y orden temporal | Correcto |
| Respuestas releídas y errores recalculados | Coinciden, en Linux y en Windows |

En `nox` la red entrenada es peor que las redes sin entrenar. Por la letra del preregistro, ese fallo deja el resultado como **descriptivo**. No favorece a la red ni cambia la decisión.

El control nuevo confirma el defecto del antiguo: en el panel sintético de árboles, alguna red sin entrenar alcanza R² 0,156 por puro azar. El umbral fijo de 0,05 habría saltado sin que hubiera fuga.

## Predicción frente a resultado

Acerté que no habría ningún caso, y cinco de los seis paneles. Fallé en `sarcos`, donde daba un 60 % a la red.

## Límites

- Seis paneles de tablas numéricas. No dice nada de texto, imágenes ni redes grandes, y no demuestra que no exista ningún caso.
- a, b y c son juicios míos. Aun aceptándolos todos, solo `red_electrica` pasaría.
- La síntesis simbólica es una selección voraz sobre un diccionario fijo, no un buscador general de fórmulas.
- Las semillas comparten datos; «10/10» no son diez experimentos independientes.

## Trazabilidad

Preregistro y código fijados en el commit `e7578c3` y en [SEAL.sha256](SEAL.sha256); ejecución a las 23:03:58 UTC del 2027-01-01 en `c2d-highcpu-32`, 3 min 13 s. Los controles sintéticos se habían ejecutado antes, como dice el preregistro. Un primer intento local, solo con esos controles, se detuvo por falta de memoria sin dar resultados. VM apagada.

~~~sh
python experiments/inv72_problem_screen/audit72.py DATOS research/INV-72/results
~~~
