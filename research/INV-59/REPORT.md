# INV-59 — Con datos reales, ¿aporta algo la red neuronal? Informe

**Resultado:** no, en lo medido. H1 y H2 confirmadas, H3 rechazada: las tres predicciones del preregistro (`7ab50021…`). Una sola ejecución, semillas 400–409.
**Decisión fijada de antemano:** se recomienda reformular CPRN sin núcleo neuronal.

## Productos reales (459 reservados, UCI Online Retail, 4 KiB, evaluados en ventas posteriores)

| Método | Productos resueltos (R² ≥ 0,75) | Con R² ≥ 0,95 | Guardados |
|---|---:|---:|---:|
| `shared`: base compartida, sin red | 283,5 | 48,2 | 459 |
| `linear`: regresión por producto | 206,1 | 33,5 | 340 |
| Ciclo 2 | 186,1 | 35,1 | 272 |
| Unión simple, sin reorganizar | 186,0 | 35,1 | 272 |
| Diccionario certificado (`INV-57`) | 182,8 | 32,2 | 270 |

- **H2, confirmada:** el diccionario resuelve 21,9 puntos menos que `shared` (IC95 −24,4 a −19,5) y 5,1 menos que `linear` (−7,1 a −3,1).
- **H1, confirmada:** sin límite de bytes ni certificado, la red de 8 neuronas queda por debajo de la regresión lineal: −0,032 de R² (IC95 −0,047 a −0,020).
- **La ventaja de `INV-57` no se traslada a estos datos:** el diccionario no supera ni a la unión simple de programas.

## Tablas no lineales (256 B, R² medio de 10 particiones)

| Tabla | Red | Directo | Diferencia |
|---|---:|---:|---:|
| Refrigeración | 0,971 | 0,967 | +0,004 |
| Calefacción | 0,992 | 0,993 | −0,001 |
| Vino tinto | 0,374 | 0,366 | +0,008 |
| Vino blanco | 0,361 | 0,361 | −0,000 |

- **H3, rechazada:** la red gana `≥ 0,01` en 0 de 4 tablas (se pedían 2). Con 128 B sí gana 0,020 en vino tinto, pero pierde en las otras tres.

**Validez:** 0 falsas aceptaciones, auditoría exacta y recarga correctas, presupuesto respetado y 0 resueltas sin entrenar la red.

## Límites

- El precio por producto es casi lineal en estas variables: es un caso difícil para que una red destaque.
- Las tablas ya se usaron en desarrollo; son particiones nuevas, no datos nuevos.
- Solo se probaron redes pequeñas de una capa, las del motor. **No dice nada de redes profundas, texto o imágenes.**
- Los rivales directos necesitan las etiquetas y no llevan certificado de equivalencia; tampoco tienen una red que sustituir.
- El motor recibió 428 B gratis por su coste fijo.

Código: [run_inv59.py](../../experiments/inv59_real_data/run_inv59.py). Datos: [inv59_confirm.json](../../experiments/inv59_real_data/inv59_confirm.json).
