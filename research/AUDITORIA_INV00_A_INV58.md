# Auditoría de INV-00 a INV-58: qué afirmaciones siguen en pie

Fecha: 2027-01-02. Se contrastaron los textos públicos con los scripts y los JSON ya guardados. **No se ejecutó ningún experimento.**

## Conclusión

- **La mecánica sigue en pie.** Se puede copiar una red pequeña a un programa aparte, acotar su diferencia en un dominio y borrar la red sin perder la copia.
- **La superioridad frente a otros métodos no.** Ninguna de las ventajas revisadas puede citarse sin salvedades, y varias son falsas tal como están escritas.
- **Casi todas las cifras contrastadas coinciden con su JSON.** Los fallos están sobre todo en lo que se omite, en los rivales y en la interpretación.
- **Queda un tramo sin auditar:** INV-18 a INV-25 y las etapas v3 a v7. No debe citarse como revisado.

## Cómo leer los veredictos

| Veredicto | Significado |
|---|---|
| En pie | Puede citarse |
| Con matices | Solo puede citarse junto a la salvedad |
| No citar | El texto publicado no se sostiene con sus propios archivos |
| No auditada | Nadie la ha revisado aquí |

† Evidencia decisiva leída dos veces, por el revisor y de nuevo en el archivo. El resto tiene una sola lectura. «Registro» indica que el veredicto viene del [registro de fallos](FAILED_EXPERIMENTS_LEDGER.md) y no se ha vuelto a comprobar.

## No citar

| Afirmación | Por qué |
|---|---|
| INV-00: umbrales de rentabilidad (30,8 %, ahorro de 71,4 %) | Salen de constantes escritas a mano, como una aceleración de 25×. Es un cálculo de supuestos, no una medición. |
| Fase 4: 3,51× menos memoria que Soft-WSN † | La reimplementación del rival multiplica sus pesos por la máscara de cada tarea y borra pesos de tareas anteriores. Su olvido de 0,18 es compatible con ese defecto. |
| Bloque 4: CPRN factorizado, olvido 0,000 «tras borrar todo el núcleo» † | El script nunca borra el núcleo. Con 100 tareas, una sigue viviendo en él, y con la semilla 7777, dos. |
| v2 Feynman: 9/10 leyes y R² de 0,9995 fuera de rango † | El JSON da **0,680** de media en las diez leyes. La regresión directa del mismo script obtiene 0,999 con 496 B frente a 45.532 B. Una fórmula aceptada es errónea. El PackNet de comparación reentrena pesos ya usados. |
| INV-28b: «todos los rivales caen a 0/60» con profundidad 4 † | Una semilla y rivales sin recursión. Con un rival INT8 recursivo y cinco semillas, INV-30a da **34,8 frente a 15,6 en contra** de CPRN. |
| INV-29a: 1,81× como efecto del reciclaje † | Al rival se le cobran unos 196 B por tarea, con columnas a cero incluidas. Con formato compacto gana el rival: 47 a 43 en profundidad 16 y 41 a 38 en 32 (semilla 42). |
| INV-29b: California, R² 0,6265 † | Es la mejor de cuatro tareas. La **media es 0,186** y otra da −0,395. El control sin entrenamiento consta como no superado. |
| INV-30c: 401× mejor en un Transformer † | Cada corpus es un texto corto repetido 45 veces, así que la prueba repite el entrenamiento. El 401× mide el olvido del rival secuencial: en el último dominio la diferencia es 2,09 frente a 1,90. |
| INV-34: vence a DreamCoder, Stitch y LILO; 6,18× más rápido † | Los tres rivales son una misma función propia, no el software oficial. El 6,18× divide entre 165,88 s, una constante medida en otras condiciones. |
| INV-36 e INV-37 | Registro: corpus repetido y simulación presentada como agente real. |
| INV-40: vence a los seis rivales en precisión y memoria † | El rival llamado Stitch ocupa **menos**: 311 B frente a 800 B. Además es una búsqueda aleatoria de 200 subconjuntos. Los formatos de archivo no son equivalentes. |
| INV-46 e INV-46b: ventaja del Ciclo 2 | Registro: falsificadas. |
| INV-49: comparación con Stitch | Registro: el rival es una regresión sobre (1, x, x²). |
| INV-53: agentes autónomos | Registro: modelo de costes con constantes, sin ningún LLM. |

## Con matices

| Investigación | Qué se sostiene | Salvedad obligatoria |
|---|---|---|
| INV-00, rivales | Las cifras coinciden | Reimplementaciones propias, una semilla |
| INV-01 | Las comprobaciones se ejecutan | La no interferencia compara una expresión consigo misma. La parte CPRN de la plasticidad es un texto, no un cálculo |
| INV-03 | El programa no depende de la red | Es la misma red podada en 16 bits, no un algoritmo descubierto |
| INV-04 | El verificador rechaza los controles | Certifica que el programa se parece a la **red**, no que acierte. Pocos controles |
| INV-05 a 07 | Se reutilizan ranuras sin perder lo guardado | Esperable: cada programa es una copia aparte |
| INV-08 † | Compone con cero pasos | El objetivo se fabrica con los propios programas. Hoy se marca como empírica, no certificada |
| INV-09 a 13 | 20/20 frente a 4/20 | El 4/20 sale por construcción (4 ranuras) y los presupuestos son 9.769 B frente a 2.736 B |
| INV-14 a 17 | 100/100 tareas sintéticas; 3,06× menos que PackNet | CPRN guarda en 8 bits y PackNet en 32. Falta PackNet en 8 bits. El diseño preregistrado no llegó a su meta de 2× |
| v2 MNIST permutado † | 90,05 % con datos reales | Certifica una bola de radio 0,015 alrededor de **una** imagen. Formatos de 8 y 32 bits. «Olvido 0» está escrito a mano |
| v2 GPT-2 | 14,85× en el bloque aislado | Red 12 veces menor, 0/4 certificados y precisión medida en los datos de ajuste |
| v3-alpha | 24/24 certificados | El adaptador congelado acierta más (70,34 % frente a 68,0 %). Dos tareas fallan aun certificadas |
| INV-26 † | La transferencia colapsa sin entrenar | Una semilla. El router recibe el dominio verdadero. Gasta 8.196 B frente a 4.346 B del especialista |
| INV-27 | 254 y 253 tareas | No cumple su meta de 2× en la primera familia (1,94×). Las funciones «suaves» usan valor absoluto y máximo |
| INV-28 † | Gana en composición recursiva | Por 1,17× a 1,60×, no 2×. Pierde en los otros dos regímenes y empata en la semilla ciega. «Odoo» son fórmulas |
| INV-30a | **La comparación más sólida:** 206,2 frente a 159,2 y 167,8, cinco semillas, mismos bytes | Datos sintéticos. El rival no se poda y CPRN sí. Sin saturación suele ganar el rival |
| INV-30b † | California: 0,717 frente a 0,645 y 0,662 | Una semilla, 1.500 filas, sin boosting. En Digits, INT8 sin reserva resuelve 42 y la regresión logística 39, frente a 32. En cáncer gana la regresión logística |
| INV-31 | La reorganización ahorra bytes | Datos sintéticos. Un rival queda limitado a menos factores de los reales |
| INV-32 | Ahorro en datos clínicos: 506 B frente a 606 B | No mejora en tareas nuevas: 0,940 frente a 0,941 desde cero |
| INV-33 | 0/500 violaciones | Tolerancia de 1e-6. INV-38 encontró después 8/500 de ~1e-7, ya corregidas |
| INV-35 y 35b | Escala a 2.000 tareas sintéticas | Una semilla. La mejora de 35b es de 25 tareas (1,4 %) |
| INV-38 † | Aritmética exacta del archivo | No es «de extremo a extremo»: la cota entre red y programa se lee del propio archivo |
| INV-39 | Perplejidad en textos reales | Medida con el dominio correcto ya dado. El 5,72× excluye la atención |
| INV-41 | Datos reales con corte temporal | Bosque aleatorio tiene menor error absoluto. Faltan un rival lineal y un control sin reutilización |
| INV-42 | +3,07 % | Una semilla. Ya era parcial |
| INV-43 | El hash del preregistro coincide | Se calcula y se compara en el mismo momento: no prueba que fuera anterior |
| INV-44 | Certificación de la biblioteca | Solo sin Ciclo 2. Los «1.000 ciclos» no reorganizan nada |
| INV-45, 50, 51 y 55 | Registro: parciales | El escalado medido llega a 10.000 tareas, no a un millón |
| INV-47 † | 5 de 7 regímenes | En el quinto, la ablación (0,95 y 0,70) y la comprobación exacta están **escritas a mano** |
| INV-48 † | −82 % de ejemplos | Su JSON cumple 5 de 7 criterios y **gasta un 9,2 % más de bytes**; el informe dice un 36 % menos |
| INV-57 | Registro: +51,8 % de capacidad | Hasta 61× de cómputo. INV-58 la iguala sin red |

## En pie

- **INV-02:** ordenar y podar neuronas por su contribución máxima.
- **Bloque 4.3:** cuatro filtros recurrentes dentro de su cota en secuencias de 300 pasos. Sintético, una semilla.
- **INV-58 (registro):** un método directo, sin red, iguala al diccionario de INV-57. Es un resultado en contra de CPRN.

## Sin auditar o sin contenido

- **No auditadas:** INV-18 a INV-25 y las etapas v3 a v7 (CIFAR-100, modelos de lenguaje, Odoo, GPU). La revisión automática de ese tramo se interrumpió y no se sustituyó por otra.
- **Originalidad (INV-00):** no comprobable aquí. Los artículos y repositorios descargados no están en el repositorio.
- **INV-52, 54 y 56:** nunca empezaron.

## Problemas que se repiten

1. **Formatos desiguales:** CPRN en 8 o 16 bits contra rivales en 32.
2. **Rivales propios con nombre ajeno**, a veces con defectos que los perjudican.
3. **Falta el método directo sencillo**, o está y gana.
4. **Certificar no es acertar.** La cota compara programa y red. En INV-26 se certifican 12 de 14 programas sin haber entrenado.
5. **Una sola semilla** en muchas cifras de portada.
6. **Comprobaciones escritas a mano** como si fueran medidas.

## Límites de esta auditoría

- No se reprodujo ninguna cifra, ni se ejecutaron sus tests ni Lean.
- La hicieron agentes de IA sobre el trabajo del propio proyecto. No sustituye a una revisión externa.
- Que falte un rival no prueba que hubiera ganado: habría que ejecutarlo.
- Las pruebas están en los scripts y JSON de cada carpeta de `experiments/`, `sota/REPRODUCTIONS/` y `theory/proofs/`.
