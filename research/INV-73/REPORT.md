# INV-73 · Demostraciones reutilizables: la red no llega a entrenarse

Fecha: 2027-01-02. [Preregistro](PREREGISTRATION.md) · [Resultados](results/summary.json) · [Código](../../experiments/inv73_proof_reuse/run_inv73.py) · [Lean](../../theory/lean/CPRN/ProofReuse.lean)

> **Corrección posterior.** El verificador de particiones no comprobaba que las hojas estuvieran dentro del dominio. Se corrigió y se repasaron las 737 demostraciones: todas son correctas y las conclusiones no cambian. [Detalle](../INV-74/REPORT.md).

## Conclusión

**La propuesta se descarta en esta forma.** Ni eligiendo siempre la mejor demostración guardada se alcanza el acierto necesario. No se entrenó ninguna red, porque no había margen que pudiera aprovechar.

La idea de partida sí es correcta: aquí un certificado tiene valor propio, porque permite dejar de calcular. Lo que falla es que **las demostraciones de un día casi nunca sirven para otro**.

## Resultados

60 días de prueba por familia, 200 de biblioteca, demanda real y reglas supuestas.

| | Pedidos | Electricidad | Turnos |
|---|---:|---:|---:|
| Aciertos con elección perfecta | 0 % | 5 % | 85 % |
| de ellos, sin usar ninguna demostración guardada † | – | 0 de 3 | **39 de 51** |
| Aciertos probando las 5 más parecidas, sin red | 0 % | 5 % | 65 % |
| Resolver frente a verificar la prueba propia, mediana | 52× | 103× | 103× |
| Aceleración con elección perfecta y gratuita | 1,00× | 1,04× | 4,86× |
| Trabajo evitado partiendo de la prueba con mejor cota | −74 % | −14 % | −125 % |
| Tamaño mediano de una demostración | 123 kB | 545 kB | 0,5 kB |

† Exploratorio, calculado después. En esos días basta la relajación lineal del propio día. La reutilización real en turnos es de 12 de 60, un 20 %.

## Criterios preregistrados

| | Resultado |
|---|---|
| H1, el oráculo acierta ≥ 90 % en 2 de 3 | **No**, 0 de 3 |
| H2, verificar ≥ 10 veces más barato en 3 de 3 | **Sí** |
| H3, hueco de ≥ 10 puntos para la red en 2 de 3 | **No**, solo turnos |
| H4, uso parcial evita ≥ 90 % en 2 de 3 | **No**, empeora en las tres |
| Validez | **Sí**: 0 cotas falsas y 90 de 90 controles manipulados rechazados |

## Por qué falla

- Una demostración típica tiene unas 500 a 700 hojas en pedidos y electricidad. Para el óptimo exacto, **todas** deben seguir cerrando con la demanda nueva. Basta que falle una.
- Ampliar la biblioteca ayuda poco. En electricidad se pasa del 3 % con 25 días al 5 % con 200.
- Partir de una partición vieja obliga a recorrer divisiones que ya no convienen. Sale peor que empezar de cero.

## Qué dice Lean

Demostrado en enteros y sin `sorry`:

- **Corrección y generalización:** lo aceptado es óptimo, y una misma cota vale para toda demanda (`accepted_is_optimal`, `weak_duality`).
- **Composición** de ramas y de bloques independientes (`cover_bound`, `independent_blocks`).
- **10× exige ≥ 90 % de aciertos** si cada fallo cuesta una resolución completa. Con un 80 %, el máximo es 5× (`tenfold_needs_ninety`, `eighty_caps_five`). La meta de «≥ 80 % de reutilización» no basta para «≥ 10×».
- **Un recorrido sin red encuentra una prueba válida siempre que exista en la biblioteca.** Elegir mejor ahorra como mucho un factor igual a su tamaño (`scan_matches_any_selector`, `selector_gain_le_library`).

**No se demostró** el sexto punto de la propuesta, una ventaja de coste frente a competidores. Tampoco hay una condición general de cuándo cada prueba nueva compensa.

## Originalidad

- **Conocido:** la idea central. [Russo et al., 2023](https://arxiv.org/abs/2303.12152) predicen con una red o un bosque aleatorio la partición y la solución entera, y demuestran que ese certificado vale en una región de problemas.
- **Conocido:** los límites de compartir pruebas. [Das et al., 2026](https://arxiv.org/abs/2608.19351) hallan en verificación de redes que a menudo no aporta aceleración.
- **No encontrado:** una biblioteca de estas pruebas gestionada a presupuesto fijo durante toda su vida. No equivale a original, y este resultado le quita interés práctico.

## Exploratorio: aceptar un margen

Con un margen certificado en vez del óptimo exacto, la biblioteca sin red frente a HiGHS con el mismo margen logra como mucho **1,38×** (electricidad, margen del 5 %). En pedidos siempre pierde. Ver [exploratory.json](results/exploratory.json).

## Lo que no cubre

- **Una red que invente demostraciones nuevas.** H2 deja esa puerta abierta: verificar una prueba perfecta sería entre 52 y 103 veces más barato que resolver. Pero tendría que escribir cientos de hojas sin un solo fallo, y el antecedente ya trabaja ahí.
- Problemas grandes, donde resolver cuesta minutos. El banco público MIPcc23 no fue viable en local.
- Cortes y otras técnicas de solucionadores comerciales, que dan pruebas más cortas.
- Datos de una empresa concreta. Las reglas y costes son supuestos.
- En 18 de los 180 días de prueba nuestra ramificación no completó su propia demostración. Cuentan en los aciertos, pero no en la verificación ni en el uso parcial.
- Las cotas se calcularon en coma flotante. Se repitieron 24 en aritmética racional exacta y ninguna superó el óptimo de HiGHS más allá de la tolerancia.

## Reproducir

Descargar de UCI los conjuntos 352, 849 y 275 como `352.zip`, `849.zip` y `275.zip`. Sus huellas están en [data.sha256](data.sha256).

~~~sh
uv run --no-project --with highspy --with numpy --with openpyxl python experiments/inv73_proof_reuse/run_inv73.py DATOS SALIDA
uv run --no-project --with numpy python experiments/inv73_proof_reuse/analyze_inv73.py SALIDA
~~~
