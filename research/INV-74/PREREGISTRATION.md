# INV-74 · Preregistro: techo de componer demostraciones con piezas

Fecha: 2027-01-02. Escrito después de un piloto y antes de evaluar ningún día de prueba.

## Pregunta

[INV-73](../INV-73/REPORT.md) descartó reutilizar demostraciones completas. ¿Basta con sus **piezas** para construir una nueva que salga más barata que resolver?

Una pieza es el vector dual de una hoja. Acota cualquier caja y cualquier demanda, así que puede recolocarse con total libertad.

## Techo favorable a la hipótesis

Al oráculo se le regala todo esto:

1. La solución óptima.
2. La estructura completa de una demostración válida del día nuevo.
3. La mejor pieza de toda la colección para cada hoja, con búsqueda gratuita.
4. El coste de la red, que se cuenta como cero.

Solo paga la comprobación y los problemas lineales de las hojas que ninguna pieza cierra. Se excluyen los días en que basta la relajación lineal, porque no necesitan piezas, y los días sin demostración propia.

Datos, problemas y tolerancia son los de INV-73. Piezas: 200 primeros días. Prueba: días 261 a 305, **no evaluados en INV-73**.

## Criterios

| | Criterio |
|---|---|
| K1 | El oráculo es ≥ 10 veces más rápido que HiGHS, en coste total, en al menos 2 de 3 familias |
| K2 | El oráculo cierra ≥ 10 puntos más de hojas que usar solo las piezas del día más parecido, en 2 de 3 |
| Validez | Ninguna pieza supera la cota real de su hoja, todas las particiones pasan el verificador corregido y todos los controles se rechazan |

**Se entrenará una red solo si se cumplen los tres.** Como análisis de sensibilidad, sin efecto en la decisión, se repite K1 con problemas lineales 10 veces más rápidos.

## Limitaciones conocidas

- El techo vale para **esa** estructura. Otra distinta podría aprovechar mejor las piezas.
- No cubre piezas nuevas calculadas por la red, solo las reutilizadas.
- El tiempo de cada problema lineal incluye el sobrecoste de Python.
- Los problemas son pequeños y sus reglas son supuestos nuestros.

## Piloto declarado

Piezas de los días 1 a 150 y ensayo en 151 a 160, todos de la biblioteca. Se cerró el 45 % de las hojas en pedidos, el 40 % en electricidad y 0 de 22 en turnos. Ningún criterio se cumplía en su conjunto. Tras verlo se excluyeron los días sin demostración propia, cambio que **favorece** a la hipótesis, y se añadió la sensibilidad. Los umbrales no cambiaron.
