# INV-73 · Preregistro: techo de la reutilización de demostraciones

Fecha: 2027-01-02. Escrito después de un piloto y antes de evaluar ningún día de prueba.

## Pregunta

La propuesta es que una red aprenda demostraciones de optimalidad reutilizables para no volver a calcular. Antes de entrenarla se mide **cuánto ahorraría con una elección perfecta**. Si un oráculo no llega, ninguna red que elija de esa biblioteca puede llegar.

## Problemas

Tres planificaciones diarias de programación entera mixta. La demanda es **real**. Las reglas, costes y capacidades son **supuestos nuestros**. Solo cambia la demanda, que es el caso más favorable: una misma cota sirve para cualquier demanda ([ProofReuse.lean](../../theory/lean/CPRN/ProofReuse.lean)).

| Familia | Demanda | Decisión |
|---|---|---|
| Pedidos | UCI 352, Online Retail | Qué 25 productos fabricar con capacidad limitada |
| Electricidad | UCI 849, Tetuán | Qué centrales encender en 12 tramos |
| Turnos | UCI 275, Bike Sharing | Cuántas personas por turno |

Orden cronológico: 200 días de biblioteca y los 60 siguientes de prueba. Todo lo calibrado usa solo la biblioteca.

## Qué se guarda y se comprueba

Una demostración es la partición final de la búsqueda y un vector dual por hoja. Se acepta si cubre todo el dominio y su cota alcanza el óptimo, con tolerancia relativa de 1e-6 en coma flotante. No es aritmética exacta.

- **Acierto:** alguna partición guardada certifica el óptimo del día nuevo, **regalándole la solución óptima** y dejando recalcular sus hojas.
- **Rival sin red:** probar las 5 demostraciones con demanda más parecida.
- **Otros rivales:** HiGHS desde cero y HiGHS con la solución del día más parecido.
- **Uso parcial:** seguir ramificando desde una partición guardada, contando problemas lineales.

## Criterios

| | Criterio | Motivo |
|---|---|---|
| H1 | El oráculo acierta ≥ 90 % en al menos 2 de 3 familias | Mínimo matemático para 10× (`tenfold_needs_ninety`) |
| H2 | Verificar la demostración propia es ≥ 10 veces más barato que resolver, mediana, en 3 de 3 | Si falla, ni una red perfecta que **genere** la prueba llega a 10× |
| H3 | El oráculo supera en ≥ 10 puntos a los 5 vecinos en 2 de 3 | Si falla, la red sobra |
| H4 | El mejor uso parcial evita ≥ 90 % de los problemas lineales en 2 de 3 | Vía alternativa a H1 |

**Se entrenará una red solo si** se cumplen H2, H3 y una de H1 o H4. Si no, la propuesta se descarta en esta forma.

**Validez:** ninguna cota por encima del óptimo, todas las particiones correctas y todos los controles manipulados rechazados. Si falla algo, el resultado no cuenta.

## Limitaciones conocidas

- Para el uso parcial, el oráculo es la partición con mejor cota guardada, no el mínimo sobre las 200. No es un techo estricto.
- El oráculo limita a quien **elige** de esta biblioteca. No limita a una red que invente demostraciones nuevas; eso solo lo acota H2.
- Nuestra ramificación no usa cortes, así que las particiones son mayores que las de un solucionador comercial.
- Los problemas son pequeños: HiGHS los resuelve en menos de un segundo.

## Piloto declarado

Se vieron los 12 primeros días de biblioteca: 9 como biblioteca y 3 como ensayo. No hubo ningún acierto en pedidos ni electricidad, y sí uno en turnos. Verificar lo propio fue entre 1,6 y 158 veces más barato. Los criterios salen de las metas de la propuesta, no del piloto. El banco público MIPcc23 se descartó por coste: HiGHS resolvió 1 de 15 en 200 s.
