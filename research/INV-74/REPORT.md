# INV-74 · Componer demostraciones con piezas: tampoco llega

Fecha: 2027-01-02. [Preregistro](PREREGISTRATION.md) · [Resultados](results/summary.json) · [Código](../../experiments/inv74_proof_components/run_inv74.py)

## Conclusión

**Las piezas guardadas no bastan para construir demostraciones baratas.** Incluso regalando la solución, la estructura y la mejor pieza para cada hoja, ninguna familia alcanza 10×. No se entrenó ninguna red.

Sí hay una señal: elegir bien la pieza cierra bastantes más hojas que la regla sencilla. Pero ese margen no compensa el coste de lo que queda abierto.

## Resultados

45 días no evaluados antes, con piezas de los 200 primeros. Se excluyen los días que no necesitan piezas y los que no tienen demostración propia.

| | Pedidos | Electricidad | Turnos |
|---|---:|---:|---:|
| Días medidos | 36 | 44 | 15 |
| Piezas disponibles | 85.320 | 91.987 | 6.989 |
| Hojas cerradas con la mejor pieza | 25 % | 48 % | 8 % |
| Hojas cerradas con las del día más parecido, sin red | 3 % | 26 % | 0 % |
| Días con todas las hojas cerradas | 0 | 0 | 2 |
| **Velocidad del oráculo frente a HiGHS** | **0,36×** | **0,20×** | **2,88×** |
| Si los problemas lineales fueran 10 veces más rápidos | 3,5× | 1,5× | 25× |

Por debajo de 1× significa más lento que resolver desde cero.

| Criterio | Resultado |
|---|---|
| K1, oráculo ≥ 10× en 2 de 3 | **No**, 0 de 3 |
| K2, ≥ 10 puntos sobre la regla sencilla en 2 de 3 | **Sí**, pedidos y electricidad |
| Validez | **Sí**: 0 cotas falsas, 694 de 694 particiones correctas, 1.665 de 1.665 controles rechazados |

El 25× de turnos en la sensibilidad no procede de las piezas: sin ellas, solo con la estructura regalada, las hojas ya son muy pocas (mediana de 5).

## Por qué falla

Una hoja cierra si su cota alcanza el óptimo, y las piezas de otro día se quedan algo cortas. Con cientos de hojas, las que quedan abiertas exigen un problema lineal cada una. Ese coste ya supera el de HiGHS, que con sus cortes y su presolución evita buena parte de ese trabajo.

## Corrección del verificador de INV-73

Una revisión externa señaló que `check_cover` no exigía que las hojas estuvieran dentro del dominio. **Es cierto:** aceptaba cajas disjuntas, con el volumen correcto, situadas fuera.

- El [verificador corregido](../../experiments/inv74_proof_components/cover.py) lo exige, y además comprueba que los límites sean enteros y los duales, finitos.
- El caso que antes se colaba tiene un [test](../../tests/test_inv74_cover.py) y un control en cada demostración de más de una hoja.
- Se regeneraron y repasaron las **737 demostraciones de INV-73**, 575 de biblioteca y 162 de prueba. Todas son correctas, así que sus conclusiones no cambian.
- El archivo sellado de INV-73 se conserva con el defecto.

## Originalidad

**Adaptado.** Reutilizar duales como cotas válidas es dualidad estándar, y predecirlos ya se ha estudiado ([Demelas et al.](https://arxiv.org/abs/2310.14659), [Dinitz et al.](https://arxiv.org/abs/2107.09770)). No se hizo una búsqueda específica sobre composición de piezas.

## Lo que no cubre

- **Piezas nuevas calculadas por una red**, en lugar de reutilizadas.
- **Otra estructura** que aproveche mejor las piezas. El techo vale para la que se regaló.
- Problemas grandes, cortes, y datos o reglas de una empresa concreta.
- **Tiempos poco estables.** El equipo iba más lento que en INV-73. Resolver frente a verificar en electricidad da una mediana de 15×, no de 103×. Las fracciones de hojas cerradas no dependen de eso.
- Los problemas lineales llevan sobrecoste de Python. La fila de sensibilidad lo acota y no cambia la decisión en pedidos ni en electricidad.

## Reproducir

Con los datos de INV-73:

~~~sh
uv run --no-project --with highspy --with numpy --with openpyxl python experiments/inv74_proof_components/run_inv74.py DATOS SALIDA
uv run --no-project --with numpy python experiments/inv74_proof_components/analyze_inv74.py SALIDA
~~~
