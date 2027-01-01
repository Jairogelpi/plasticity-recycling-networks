# INV-71 · ¿Aporta algo la base neuronal a la biblioteca? (Preregistro)

**Estado: APROBADO por el investigador el 2027-01-01 y sellado antes de ejecutar.** Huellas del texto, el código y los datos en [SEAL.sha256](SEAL.sha256). Es un sello local, sin testigo externo. Después no se cambia nada. Autorizada la ejecución en la VM de Google Cloud.

## Pregunta

INV-70 demuestra que los fallos de la biblioteca no superan el número de entradas donde la base falla. Eso no dice qué base conviene. Dos preguntas separadas:

1. ¿Una habilidad neuronal certificada de CPRN-X es mejor base que una base sin red?
2. ¿La biblioteca gana a sistemas más simples que no la usan?

Tres lecturas consideradas: coste por respuesta correcta (elegida), tamaño de `S` a igualdad de bytes, y precisión R² de la base. Las dos últimas se descartan como criterio principal porque una base puede mejorar en ellas sin reducir el coste de uso.

## Qué se sabía antes

- INV-59 a INV-69: la red no supera a los métodos directos en ningún panel real.
- De estos tres datos solo se han leído fechas, meteorología y festivos para calcular la [cobertura](../../experiments/inv71_base_showdown/coverage.py). **Incidente:** una primera versión usó por error la columna de alquileres de Seoul como si fuera la hora. Solo produjo recuentos de filas y celdas. No se vio ninguna relación entre entradas y respuesta, y el script comprueba ahora el nombre de cada columna.
- Son datos públicos conocidos. Ninguno aparece en experimentos anteriores del repositorio. Bike Sharing (275) se descartó por haberse usado en INV-65–68.

## Datos

Huellas en [data.sha256](data.sha256). Respuesta: `round(1000 · ln(1 + valor))`.

| Panel | Respuesta | Meses de test | Respuestas puntuadas | En celdas no vistas en train |
|---|---|---:|---:|---:|
| Seoul Bike, UCI 560 | bicicletas alquiladas | 7 | 3.565 | 47 % |
| Metro Interstate, UCI 492 | tráfico por hora | 28 | 12.580 | 0,1 % |
| Tetuán, UCI 849 | consumo de la zona 1 | 6 | 25.116 | 12 % |

- **Catálogo:** celda = hora × (fin de semana o festivo) × franja de 5 °C × húmedo. Húmedo es lluvia o nieve en Seoul y Metro, y humedad ≥ 70 % en Tetuán. Filtros exactos en `coverage.py`.
- **Entradas de toda base:** seno y coseno de la hora, no laborable, centro de la franja de temperatura escalado de [−30, 45] a [−1, 1], y húmedo. Binarias en ±1. Cinco números que dependen solo de la celda.
- **Tiempo:** el mes que contiene la fila central abre el test. Train son los meses anteriores. Cada mes de test es una tarea, en orden.
- **Ajuste:** 3.000 filas de train al azar por semilla `s`, con `default_rng(7100 + s)`, `s = 0..9`. Las mismas para todos.

## Protocolo de cada mes

1. La **primera** observación de cada celda en el mes es la *consulta*. No se puntúa para nadie. Solo la ve quien paga **1 etiqueta**.
2. Las demás se responden por orden. Tras responder, todos reciben el valor real gratis.
3. Hay **fallo** si `|respuesta − valor| > τ`, con **τ = 200** (≈ 22 %). Se cuentan todos los fallos, también en posiciones ya conocidas.
4. La biblioteca usa `noise = τ` y paga la consulta de cada celda conocida que aparezca ese mes. Si no aparece, archiva el valor de la base y no paga.

**Métrica única:** `J = (fallos + etiquetas) / respuestas puntuadas`. Menor es mejor.

Con estos datos no se conoce una cota del ruido. Los teoremas de error de INV-70 no se invocan: `τ` es una tolerancia de uso.

## Brazos

Todos los de la primera tabla usan `OnlineResidualLibrary`. Solo cambia la base.

| Base | Definición | Configuraciones |
|---|---|---|
| **N** red certificada | `CPRNXEngine`, `raw_dim=5`, `max_refs=2`, sin Ciclo 2, guardada y recargada de `.cprnx` | ocultas máx. {4, 8} × épocas {200, 400} |
| R lineal | ridge | λ {0,01; 0,1; 1; 10} |
| D cuadrática | ridge con cuadrados y productos | λ {0,01; 0,1; 1; 10} |
| X árboles | XGBoost hist, eta 0,1, un hilo | árboles {50, 200} × profundidad {3, 6} |
| M tabla | media por celda, encogida hacia hora × no laborable y después a la media global | peso {0, 3, 10, 30} |
| K constante | media de train | ninguna |
| Z cero pasos | N con `enable_neural_training=False` | la elegida por N |
| P red sin certificar | `MLPRegressor`, solo descriptivo | ocultas {16, 64} × alpha {1e-4, 1e-2} |

Sistemas **sin** biblioteca, que no pagan consultas:

| Sistema | Definición |
|---|---|
| G árboles reentrenados | X reajustado al inicio de cada mes con 3.000 filas al azar de train más los valores ya recibidos |
| O tabla viva | M actualizada con cada valor recibido |
| U último valor | último valor recibido de la celda; si no hay, M |
| F base fija | la base elegida, sin biblioteca |

**Elección de configuración:** último 20 % temporal de las 3.000 filas, menor fracción de fallos a τ, empate a favor de la primera. Reajuste con las 3.000. Respuesta estandarizada con media y desviación del ajuste. Si el motor no certifica la habilidad (ε = 0,14 estandarizado), N usa K y se cuenta así, sin reintentos.

**B\*** es la base de N, R, D, X, M o K con menos fallos en validación. Se elige sin mirar el test.

## Presupuesto

- **65.536 B** por brazo y panel: base, certificados, escalas, cabeceras y archivo completo de la biblioteca. Con el modelo de árboles en formato compacto. En O, U y G también las estadísticas o filas guardadas.
- La biblioteca solo admite una celda nueva si su coste proyectado hasta el último mes cabe. Si no cabe, sigue fallando ahí y se cuenta. En el peor caso Seoul ocuparía 32.568 B y Tetuán 24.328 B, pero Metro 235.656 B: **en Metro el tope puede frenar a la biblioteca**, y perjudica más a las bases malas.
- **60 s de CPU, un hilo**, por brazo, panel y semilla: elección, ajuste, compilación, certificación, consultas y servicio.
- Si **N** supera un tope, pierde ese panel. Si lo supera un rival, se termina, se puntúa igual y se anota. Así un tope nunca elimina a un rival fuerte.
- Se informa de bytes y CPU reales. No se miden RAM pico ni energía.

## Hipótesis y criterios

Mejora relativa = `1 − J(propuesto) / J(mejor rival)`, con `J` medio de las 10 semillas. El mejor rival se toma **en el propio test**, lo que favorece a los rivales. IC95 con 10.000 remuestreos de meses, recalculando el mejor rival en cada uno, `default_rng(7199)`.

Un panel se **gana** si la mejora es ≥ 10 %, el límite inferior del IC95 es > 0 y se gana en ≥ 8 de 10 semillas. Se **pierde** si la mejora es < −5 %.

- **H1, principal. La red aporta como base:** N con biblioteca frente al mejor de R, D, X, M y K con biblioteca. Gana ≥ 2 de 3 paneles y no pierde ninguno.
- **H2. La biblioteca aporta:** B\* con biblioteca frente al mejor de G, O, U y F(B\*). Mismo criterio.
- **H3. Meta de excelencia:** `J` de N con biblioteca ≤ la mitad del mejor entre todos los rivales de H1 y H2, en ≥ 2 paneles.

**Predicción:** H1 falla, con probabilidad ~90 %. Espero que M gane en Metro, que X o M ganen en Tetuán y que la única oportunidad de N esté en Seoul. H2 falla con ~70 %, por O. H3 falla con > 98 %. Son juicios, no cálculos.

## Decisión fijada de antemano

| Resultado | Decisión |
|---|---|
| H1 y H2 se cumplen | Repetir con paneles nuevos antes de afirmar ventaja. |
| H1 falla, H2 se cumple | La biblioteca sigue **sin núcleo neuronal**, con la mejor base directa. |
| H1 se cumple, H2 falla | La red sirve como predictor y la biblioteca se abandona para este uso. |
| H1 y H2 fallan | Se abandona esta línea como arquitectura competitiva. Queda la teoría de INV-70. |
| H3 se cumple | Solo cuenta si también se cumplen H1 y H2. |

Un resultado que no llega a los umbrales cuenta como **fallo**, no como «casi».

## Controles que invalidan

Si falla uno, los resultados son solo descriptivos y no se atribuye nada a la red.

- **Cero pasos:** la base Z debe tener R² < 0,05 en test en cada panel, de media y en cada semilla.
- **Red de verdad:** si el motor elige ancho 0 (modelo lineal) en más de 5 de 10 semillas, ese panel no cuenta a favor de H1.
- **Certificados:** cero aceptaciones falsas, con un programa falso comprobado por certificado. Predicciones idénticas tras recargar.
- **Lean:** la primera semilla de N en cada panel debe dar posiciones, filas y fallos idénticos al binario `cprncheck online`, sobre los valores que llegaron a la biblioteca.
- **Fugas:** ninguna fila de test, consulta no pagada ni valor futuro llega a un brazo. Una prueba altera los valores futuros y exige las mismas respuestas anteriores.
- **Control positivo:** los 12 residuales sintéticos de INV-70 pasan por el mismo arnés y dan ≤ 12 altas.

## Ataques al diseño y respuesta

| Ataque | Respuesta |
|---|---|
| La base depende solo de la celda, así que una tabla basta | Cierto en celdas vistas. Por eso M es rival y Seoul tiene 47 % en celdas nuevas. |
| La biblioteca gana a fuerza de consultar | Cada consulta cuesta lo mismo que un fallo. Secundario: consulta a 0,25. |
| El «mejor rival» se elige después | Sí, a favor de los rivales. |
| La red es demasiado pequeña | P mide redes mayores sin certificado. No cambia H1. |
| τ decide el ganador | Fijado sin ver respuestas. Secundarios: 100 y 350. |
| Pocos meses | Es la debilidad principal: 6 y 7 meses en dos paneles dan intervalos inestables. Por eso se exigen además semillas y 2 de 3 paneles. |
| Las semillas no son datos nuevos | Solo miden estabilidad. La incertidumbre se calcula por meses. |

Los secundarios se publican siempre y **no pueden rescatar** una hipótesis fallida. También se publican `|S|`, fallos y etiquetas por separado, y `J` en celdas vistas y nuevas.

## Límites

- Tres paneles de series horarias. No dicen nada sobre Transformers, agentes ni otros dominios.
- Agrupar en celdas pierde información que un modelo directo sobre las entradas originales aprovecharía. Perjudica a todos, pero no mide el mejor sistema posible.
- El rechazo de H1 afectaría a esta red y este uso, no a toda red neuronal.

## Ejecución

Versiones previstas: las de `research/INV-60/versions.txt`. [Arnés](../../experiments/inv71_base_showdown/run71.py), [auditor independiente](../../experiments/inv71_base_showdown/audit71.py) y [pruebas](../../experiments/inv71_base_showdown/test71.py). VM `c2d-highcpu-32`, 30 procesos de un hilo.

## Precisiones añadidas antes de sellar

No cambian hipótesis, rivales, umbrales ni controles. Concretan lo que el texto dejaba abierto.

- «Ganar en una semilla» es tener menor `J` que el mejor rival **de esa misma semilla**.
- M encoge en dos pasos con el mismo peso: global → hora × no laborable → celda. O usa el peso elegido para M y U parte de M.
- G guarda una muestra uniforme de 3.000 filas por reservorio, `default_rng(7200 + s)`, con la configuración de X.
- Las redes de validación sin certificado puntúan como constante, igual que la final.
- Cada τ secundario repite la elección de configuración con ese τ. `|S|` cuenta también las consultas.
- R² de Z se mide sobre las respuestas puntuadas de test.
- **Ensayo previo:** el circuito se ejecutó entero en la VM con las entradas reales y una **respuesta inventada**, función de la propia fila. Sirvió para probar lectores, tiempos, auditor y Lean. El auditor detectó tres manipulaciones. En ese ensayo, 7 de 30 redes sin entrenar superaron por azar R² 0,05. El control se mantiene como se aprobó, sin relajarlo: si salta, no se atribuye nada a la red.
