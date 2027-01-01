# INV-64L · Resultados verificados y alcance

**Estado parcial**, 2027-01-01. Se formalizan tres modelos complementarios. Los modelos de umbral y regresión tienen supuestos distintos. No se trasladan sus garantías entre sí. No se declara superioridad general, ni se ha ejecutado un benchmark confirmatorio.

## Resultado central

En [ResidualSearch.lean](../../theory/lean/CPRN/ResidualSearch.lean), la señal de una tarea es b(x) más un salto de amplitud conocida A en una posición desconocida j entre 2^d posiciones. El programa previo aproxima b con error máximo E. En cada solicitud se recibe una etiqueta con error máximo L. Si A > 2(E+L), comparar la diferencia entre etiqueta y programa con A/2 recupera un bit correcto en cada consulta. La búsqueda divide el intervalo en dos y acaba en d consultas. Se recupera j exactamente y el error uniforme de la nueva función se mantiene en E. No hace falta independencia del ruido.

- **recovery, from_archive.** Se usa el programa anterior como predictor, sin pasar j al aprendiz. La segunda prueba conecta el archivo de bytes con la adquisición, tras cualquier número de intentos de añadir otras tareas. Para ese archivo E=0. El banco anterior respeta su límite. Guardar la nueva posición, las características, la amplitud y el enrutado tiene un coste adicional.
- **optimal, passive.** Para distinguir todos los umbrales, cualquier árbol de preguntas de comparación binarias necesita d en el peor caso. Cualquier lista de consultas fijada antes de recibir las respuestas necesita al menos 2^d−1 posiciones para identificar siempre el umbral, incluso sin ruido. Es una separación entre protocolos de acceso. Un rival directo con las mismas consultas puede usar la misma búsqueda.
- **example1024.** El núcleo de Lean calcula 731 en 10 consultas, con salto 5 y ruido alternante ±2 sobre un predictor archivado. El límite pasivo da 1023 posiciones. El caso concreto comprueba la implementación.
- **boundary.** A igualdad A=2(E+L), dos fondos y umbrales diferentes producen el mismo programa previo y las mismas observaciones en todo el dominio. Con esos datos es imposible garantizar el índice. La condición de margen tiene contenido real.
- **unknown_background.** Sin restricciones en la función previa, una lista fija que deja algún punto sin consultar no garantiza acierto allí. La pertenencia a la familia es un supuesto del teorema. Este modelo aún no detecta automáticamente violaciones del supuesto.

## Selección automática sin entregar la identidad de la red

**Hecho verificado en Lean.** Se añadió una decisión para tareas nuevas que nunca modifica el archivo. El código recibe sus bytes y el mapa de entradas, busca entre las claves decodificadas y devuelve una propuesta (índice de red, umbral) o se abstiene. La validación no otorga un certificado universal ni permite liberar pesos. Se supone conocida la familia de saltos, la amplitud y la profundidad de búsqueda. El error de la función previa y el ruido se reflejan en la tolerancia de la política.

### Dos opciones y sus costes

| Método | Adquisición | Validación independiente | Total de etiquetas |
|---|---:|---:|---:|
| [Selection.screen](../../theory/lean/CPRN/Selection.lean) | 8 × 10 | 173 | 253 |
| [Anchor.run](../../theory/lean/CPRN/Anchor.lean) | 1 + 10 | 133 | 144 |

- **Selection.** Construye una candidata por cada red usando d consultas adaptativas por red. El mismo lote nuevo sirve para probarlas todas. Propone la primera que cumple la tolerancia en el lote completo. Si una red aproxima el fondo con error E y se cumple el margen con ruido L, hay al menos una candidata que supera cualquier lote válido de tolerancia E+L. La primera que pasa podría ser otra. El programa revisa presupuesto y tamaño de validación.
- **Anchor.** En x = 2^d − 1 el salto ya se ha producido para todos los umbrales posibles. Basta pedir una etiqueta, restar la amplitud y contrastar el resultado con cada red. Si hay cero o varias claves compatibles se abstiene. Cuando la salida de la red correcta en ese punto dista más de 2(E+L) de cada alternativa, la identifica. El teorema `endToEnd` demuestra bajo margen, separación, ruido acotado y política válida que se devuelve la pareja exacta, con error uniforme E y coste 1+d+t etiquetas. Se evalúan las redes en ese punto aunque se pague una sola etiqueta. Las etiquetas de validación se cuentan una vez y las facilita el llamante.
- **Tercera alternativa.** Comprobar exhaustivamente una tabla finita elimina la incertidumbre sobre esas entradas al coste de toda la tabla. No da garantía fuera de ella. La separación en un punto puede fallar en redes reales. Los dos métodos de la tabla son alternativas fijadas antes de validar. Elegir entre ellos mirando el mismo lote o reintentar tras el rechazo requiere otra corrección estadística.

### Qué riesgo se limita

Los teoremas `Selection.controlled` y `Anchor.controlled` cuentan secuencias de muestras. Para una población fija de N parejas entrada-etiqueta equiprobables y t sorteos independientes con reemplazo, hay N^t secuencias. Una candidata que cumple la tolerancia en q casos como máximo supera todas las comprobaciones en a lo sumo q^t secuencias. Con K candidatas fijadas antes de validar, el riesgo conjunto de proponer una y que sea mala queda acotado por K(q/N)^t. Para Anchor queda una candidata como máximo, incluso si hay muchas redes. El resultado estadístico no presupone que alguna red sea buena. Si todas fallan, `allPoor` acota la probabilidad de cualquier propuesta del método completo.

**Ejemplo de política elegido para la prueba.** N = 1024, q = 972, tolerancia absoluta 2 y riesgo máximo 1/1000. Fallar en 52 o más casos supera el 5 %. Los mínimos para esta cota concreta son t = 173 y t = 133. Lean comprueba que quitar una observación o una unidad de presupuesto desactiva cada política. Es una garantía por ejecución sobre proponer una candidata mala. No es una probabilidad condicionada a que el programa haya propuesto algo. Tampoco garantiza que el fallo respecto a una verdad sin ruido se mantenga en 2. El criterio mide desviación de las etiquetas observables.

**Controles.** Ocho redes enteras constantes separadas por diez unidades, amplitud 5 y ruido alternante ±2. Ambos programas devuelven el índice 6 y el umbral 731. El lote determinista comprueba ejecución, no aleatoriedad. Una colisión, una observación incompatible, la falta de presupuesto y un archivo no decodificable tienen controles negativos. `blindSpot` exhibe una propuesta que falla en una entrada no observada. El script independiente cubre 70 976 combinaciones de menús, muestras y cortes y 16 384 búsquedas. El muestreo independiente es responsabilidad externa. Repetir intencionadamente una sola observación invalida el razonamiento probabilístico.

**Alcance.** El 43,1 % de reducción en etiquetas corresponde a estas dos políticas y al ejemplo. No mide tiempo, RAM, FLOPs o ventaja sobre otros sistemas. La segunda política puede abstenerse más a menudo. Las redes se construyeron a mano, sin entrenamiento. Un rival con acceso al mismo banco y al mismo punto puede usar idéntica consulta. No se asigna esta mejora a plasticidad neuronal ni se considera confirmación de G4–G6.

## Transferencia con etiquetas arbitrarias

[ResidualGate](../../theory/lean/CPRN/ResidualGate.lean) predice b+(w/m)(r−b), con b la estimación base, r la que reutiliza y w un entero inicialmente cero. Tras recibir la etiqueta, actualiza el peso por subgradiente proyectado de la pérdida absoluta. Empate implica paso cero. Para cualquier secuencia y peso fijo u entre 0 y m, m positivo, se obtiene

    pérdida acumulada − pérdida fija(u) ≤ (u² + suma (r−b)²)/(2m).

[TransferSystem](../../theory/lean/CPRN/TransferSystem.lean) une esta prueba al archivo. Para T=k² observaciones, |r−b|≤D y m=kD con D entero positivo, el exceso medio sobre el mejor entre los dos extremos fijos es como máximo D/k. Con T=10000 y D=1 equivale a 0,01 unidades de error absoluto medio adicional. Esta cota se refiere a las predicciones secuenciales recibidas. El orden causal de acceso a los dos predictores corresponde al llamante. Exige evaluar ambos, y no garantiza reducir ejemplos, tiempo, R² o pérdida en cada paso. El resultado first_lower_bound demuestra por qué exigir pérdida adicional cero para cualquier secuencia adversarial no es viable cuando los predictores discrepan.

## Estadística, compilación y recursos

- [Risk](../../theory/lean/CPRN/Risk.lean) demuestra el criterio de transferencia desde etiquetas y ajuste por correlación. Para escenarios finitos equiponderados, diseños ortogonales de entrenamiento y test con matrices de Gram nI y mI, y ruido de segundo momento σ²I, se obtiene ganancia estricta al restringir al subespacio si y solo si n‖v‖² < σ²(d−r). v recoge las coordenadas omitidas. En el código V es la suma de cuadrados del ruido por coordenada sobre todos los escenarios, equivalente al número de escenarios por σ². Se eliminan denominadores. La identidad observable conecta la pérdida con las predicciones. Se comprueban casos donde conservar la base ayuda y donde perjudica. Supone una base dada y diseños balanceados de rango completo. No resuelve la estimación de v a partir de pocos datos ni el caso general n<d.
- [ActiveTransfer](../../theory/lean/CPRN/ActiveTransfer.lean) sintetiza un árbol adaptativo con coste máximo por hipótesis. Demuestra corrección y completitud para listas finitas, observaciones binarias sin ruido y profundidad acotada. [Capacity](../../theory/lean/CPRN/Capacity.lean) demuestra una cota de Kraft para precios unitarios. El algoritmo puede consumir tiempo exponencial. Una respuesta fuera del catálogo puede coincidir con una conocida.
- [CertifiedReuse](../../theory/lean/CPRN/CertifiedReuse.lean) reduce dos ReLU de preactivaciones opuestas a una parte lineal y como máximo una ReLU con igualdad en todos los vectores enteros. Esta ruta es independiente del codificador del archivo. Es una reducción de activaciones. No mide aceleración en hardware.
- [Archive](../../theory/lean/CPRN/Archive.lean) factoriza vectores idénticos de redes enteras por diccionario. Se comprueba la igualdad de las redes decodificadas contra la entrada de confianza al instalar. Se conserva el estado anterior si falla la comprobación o el presupuesto. La prueba permanent cubre consultas antiguas tras cualquier cantidad de intentos. El ejemplo de ocho redes ocupa 62 bytes frente a 185 en el formato sencillo con cabeceras explícitas. Se trata de un caso construido, con vectores repetidos. Los campos de longitud e índice tienen un byte. La verificación durante la instalación requiere el original, y el archivo se considera inmutable después. El intérprete reconstruye parámetros desde los bytes, por lo que su memoria transitoria y ejecución no están acotadas por el tamaño del archivo. Se requiere una clave de tarea.

## Estado de las puertas del plan

| Puerta | Evidencia actual | Pendiente |
|---|---|---|
| G0 | Código Lean ejecutable con auditoría y revisión externa automática | Correspondencia con el motor Python de producción |
| G1 | Rechazo, preservación y reemplazo exactos en el modelo entero | Aritmética real del motor, referencias compartidas y redondeos |
| G2 | Condición de riesgo, consultas, selección con riesgo controlado y exceso de pérdida acotado | Descubrir la familia y aprender el fondo sin estructura privilegiada, medir sus costes |
| G3 | Longitud de bytes y coste por pregunta | CPU, pico de RAM, coste del archivo, ejecución y comparación completa |
| G4–G6 | Sin nueva evidencia experimental | Controles causales, rivales con mismo acceso, generalización y réplica externa |

Para afirmar ventaja específica se necesita identificar una familia sin que el evaluador entregue su estructura, o contabilizar el coste de identificarla. Si los rivales reciben programas y consultas equivalentes, la búsqueda binaria por sí sola no separa a CPRN. La comparación necesaria incluye el aprendizaje del fondo, la opción directa y el sistema idéntico con reutilización desconectada. No se justifica puntuar estas pruebas como victoria sobre todos los rivales. Véanse [objetivos originales](FORMAL_TARGET.md) y [antecedentes](../../sota/PAPERS.md).

## Reproducción

Desde la raíz con Lean 4.37.1 y los binarios de su distribución oficial disponibles en PATH, sin dependencias Mathlib.

~~~sh
python3 experiments/inv64l_formal_design/check_bounds.py
python3 experiments/inv64l_formal_design/check_selection.py
cd theory/lean
lake clean
python3 audit64.py
lake exe cprncheck
~~~

[Auditoría](AUDIT.txt). Los 91 enunciados incluyen lemas auxiliares y casos de prueba. Tras la compilación, leanchecker reproduce los once módulos. Se exportan las pruebas y dependencias a Nanoda con lista cerrada de axiomas estándar. El control separado que exporta sorryAx fue rechazado. Un intento adicional con lean4lean devolvió incompatibilidad de cabecera de olean, por eso se usó la exportación para el segundo comprobador. Las verificaciones externas automáticas no equivalen a una reproducción científica por terceros. El script Python independiente comprueba casos finitos, sin validar datos reales.
