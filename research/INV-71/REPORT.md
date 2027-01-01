# INV-71 · La biblioteca no compite con sistemas más simples en datos reales

**Decisión del 2027-01-01: H1, H2 y H3 fallan. Se abandona esta línea como arquitectura competitiva**, como fijaba el [preregistro](PREREGISTRATION.md). Queda la teoría de INV-70.

Una ejecución, sin repeticiones. Sellado a las 22:02:03 UTC ([huellas](SEAL.sha256), sello local sin testigo externo), ejecución a las 22:02:33 en `c2d-highcpu-32`, 22 s. VM apagada. [Resultados](results/).

## Resultado principal

`J = (fallos + consultas) / respuestas`. Menor es mejor. Medias de 10 semillas.

| Panel | Red + biblioteca | Mejor base sin red + biblioteca | Mejora de la red (IC95) | Semillas ganadas |
|---|---:|---:|---:|---:|
| Seoul | 0,587 | 0,585 (tabla) | −0,4 % (−3,8 a −0,1) | 2/10 |
| Metro | 0,475 | 0,434 (tabla) | −9,5 % (−11,6 a −8,5) | 0/10 |
| Tetuán | 0,0456 | 0,0472 (cuadrática) | +3,4 % (−9,2 a +6,7) | 8/10 |

**H1 falla:** ningún panel llega al 10 % exigido y Metro se pierde.

| Panel | Mejor base + biblioteca (B\*) | Mejor sistema sin biblioteca | Diferencia |
|---|---:|---:|---|
| Seoul | 0,644 | 0,367 (último valor) | 1,8 veces peor |
| Metro | 0,438 | 0,176 (base fija) | 2,5 veces peor |
| Tetuán | 0,0474 | 0,0073 (último valor) | 6,5 veces peor |

**H2 falla en los tres paneles, en 0 de 10 semillas cada uno.** **H3 falla:** la red con biblioteca cuesta entre 1,6 y 6,3 veces más que el mejor rival. Se pedía la mitad.

## Por qué pierde

No es solo el precio de las consultas. Contando **únicamente fallos**, la mejor variante con biblioteca también pierde:

| Panel | Mejor con biblioteca | Mejor sin biblioteca |
|---|---:|---:|
| Seoul | 1.479 | 1.310 |
| Metro | 2.690 | 2.210 |
| Tetuán | 958 | 183 |

- **Hecho:** en Tetuán la biblioteca con red registra unas 150 altas y 963 fallos. La mayoría ocurre en posiciones que ya conocía.
- **Causa en el diseño:** guarda un valor por celda y mes, y no lo actualiza aunque vuelva a fallar. INV-70 supone que el valor no cambia dentro de la tarea salvo ruido acotado. Aquí esa suposición no se cumple.
- «Último valor» corrige siempre y no paga consultas. Con retroalimentación gratis, esa regla de una línea basta.
- En Metro, además, el tope de 65.536 B frena altas: 440 fallos sin archivar con la mejor base.

## Controles

| Control | Resultado |
|---|---|
| Cero pasos, R² < 0,05 en cada semilla | **Falla en 5 de 30** (Metro 2, Tetuán 3; máximo 0,207) |
| Certificados, recarga y programas falsos | 30/30 correctos, 0 aceptaciones falsas |
| Fuga temporal | Ninguna |
| Simulación independiente desde las tablas | Idéntica |
| Lean, primera semilla de cada panel | Idéntico en los 3 |
| Modelo lineal elegido por el motor | Nunca |

Por el control fallido, los resultados son **formalmente descriptivos** y no se atribuye nada a la red. El ensayo previo ya avisó de que una red aleatoria puede superar ese umbral por azar. No se relajó. No afecta a la decisión: las hipótesis tampoco se cumplen sin él.

## Análisis secundarios

Mejora de H1 y de H2 al cambiar condiciones. No rescatan nada.

| Condición | Seoul | Metro | Tetuán |
|---|---|---|---|
| Consulta a 0,25 | −1 % / −59 % | −9 % / −54 % | +2 % / −466 % |
| τ = 100 | 0 % / −45 % | −8 % / −71 % | −3 % / −342 % |
| τ = 350 | 0 % / −101 % | −4 % / −293 % | +22 % / −101 % |

La única celda favorable a la red es Tetuán con τ = 350. Es una entre nueve y no era el criterio.

La red sin certificar (P) iguala o mejora ligeramente a la certificada en Seoul y Metro, y empata en Tetuán. Un modelo mayor no cambia el cuadro.

## Predicción frente a resultado

Acerté que H1, H2 y H3 fallarían y que la tabla ganaría en Metro. Fallé en Tetuán, donde esperaba árboles o tabla y la mejor base media fue la red, por un margen no concluyente. También fallé en Seoul: el 47 % de celdas nuevas no dio ventaja a la red. Para H2 señalé a la tabla viva y ganó más veces el último valor.

## Límites

- Tres series horarias y 41 meses de test. No dice nada de otros dominios, Transformers ni agentes.
- «Último valor» solo es posible porque el valor real llega gratis tras cada respuesta. Sin eso habría que repetir la comparación, pero la biblioteca tampoco tendría su garantía.
- En algún remuestreo de Tetuán el mejor rival no tuvo fallos y la división por cero dio −∞. Solo afecta al extremo inferior de H2 y H3.
- Los árboles reentrenados superaron el tope de memoria en Seoul (89.510 B). Como estaba previsto, se puntuaron igual; no fueron el mejor rival.
- Las huellas son de los bytes ejecutados. Algunos archivos del motor tenían finales de línea de Windows, así que en un clon de Linux pueden diferir.

## Reproducción

Con `492.zip`, `560.zip` y `849.zip` de UCI en `DATOS`. Comprobar los resultados incluidos, sin entrenar:

~~~sh
python experiments/inv71_base_showdown/audit71.py DATOS research/INV-71/results theory/lean
~~~

Repetir todo: `python experiments/inv71_base_showdown/run71.py DATOS SALIDA 30`. Python 3.10.12, NumPy 2.2.6, scikit-learn 1.7.2, XGBoost CPU 3.2.0.
