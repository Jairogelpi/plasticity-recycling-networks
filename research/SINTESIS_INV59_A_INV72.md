# Cuándo compensa consolidar una red en programas certificados

**Síntesis de INV-59 a INV-72 · 2027-01-02**

**Respuesta corta:** en lo medido, nunca. La red no supera de forma concluyente a métodos directos en datos reales, el certificado no mejora ninguna predicción y liberar pesos no mejora lo que se aprende después. Las demostraciones son correctas; lo que falla son sus supuestos o su utilidad.

## Qué pasó en cada investigación

| INV | Qué se probó | Qué bastó | Resultado | Supuesto que falló |
|---|---|---|---|---|
| [59](INV-59/REPORT.md) | Diccionario certificado, 459 productos | Base compartida sin red | 182,8 frente a 283,5 resueltos | Que la ventaja sintética pasaría a datos reales |
| [60](INV-60/REPORT.md) | Red frente a XGBoost, 3 tablas | XGBoost | 0 de 30 victorias | Que los datos reales combinan direcciones como el sintético |
| [61](INV-61/REPORT.md) | Selector híbrido con 4 KiB | Árboles y regresiones | +0,006 de R², con 5,5 veces más cómputo | Que sumar familias aporta con memoria escasa |
| [62](INV-62/REPORT.md) | Exportar y reiniciar pesos | Crear un bloque nuevo | Archivos idénticos | Que reiniciar mejora el aprendizaje, y no solo el espacio |
| [63](INV-63/REPORT.md) | Transferir programas con 8 ventas | Media de regresiones | 144 frente a 149 de 315 | Que la fuente neuronal aporta algo propio |
| [64](INV-64/REPORT.md) | Elegir tres especialistas | Media lineal | 258 frente a 261 de 450 | Que seleccionar supera a promediar |
| [65](INV-65/REPORT.md) | Componer pronósticos | Transferencia lineal | 71 frente a 72 de 120 | Que las medias bastan para rango y salto |
| [66](INV-66/REPORT.md) | Añadir momentos | Las cuatro medias | 20 frente a 21 de 60 | Que estimarlos por separado da covarianzas válidas: el 97 % no lo eran |
| [67](INV-67/REPORT.md) | Escenarios conjuntos | Colapsarlos a la media | 21 frente a 21 de 60 | Que una distribución mejor resuelve más tareas |
| [68](INV-68/REPORT.md) | Leer los escenarios | Solo la media | 21 frente a 23 de 60 | Lo mismo, con el lector entrenado |
| [69](INV-69/REPORT.md) | Cascada entre problemas físicos | Especialistas o regresión | 5 frente a 11 y 10 de 40 | Que lo intermedio conserva lo que hará falta después |
| [71](INV-71/REPORT.md) | Biblioteca que corrige errores | Último valor o base fija | 1,8 a 6,5 veces más coste | Que el valor no cambia dentro del mes |
| [72](INV-72/REPORT.md) | Buscar un problema adecuado | Árboles o regresión | 0 de 6 casos | Que existía uno a mano |

INV-70 es teoría: sus teoremas siguen siendo válidos bajo sus supuestos. Falta en la tabla porque no compite con nadie. La mayoría de estos resultados son **descriptivos**, porque falló algún control de cero pasos; cada informe lo detalla.

## Las cuatro causas

### 1. El certificado protege la copia, no la verdad

Certificar demuestra que el programa `p` se parece a la red `f`: `|p(x) − f(x)| ≤ ε`. Sobre la respuesta real `y` solo se deduce

`|p(x) − y| ≤ |f(x) − y| + ε`

Si la red se equivoca, el programa certificado se equivoca casi igual.

**Proposición.** Si una medida depende solo de las predicciones y hay un tope de memoria, el mejor sistema certificado nunca supera al mejor sistema sin certificar.

*Demostración.* Se toma cualquier biblioteca certificada que quepa y se le quitan los certificados. Predice lo mismo y ocupa igual o menos, así que también cabe y puntúa igual. El máximo sin certificados es, por tanto, igual o mayor. Si certificar sirvió para rechazar programas malos, se aplica el mismo filtro y después se borra el certificado. ∎

Las mediciones lo ilustran: la versión sin certificado puntuó **exactamente igual** en INV-65, 66, 67, 68 y 69, con menos bytes. En INV-62 cupieron tres programas más por secuencia.

**Consecuencia:** ningún experimento de precisión podía dar la victoria al certificado. Solo aporta si alguien valora la garantía en sí, y solo si la red de partida ya es la referencia de confianza.

### 2. Reciclar pesos es gestionar memoria

Reiniciar un bloque o crear otro igual produce los mismos bytes ([demostración](../theory/inv62_reset.md) y nueve de nueve archivos en INV-62). El ahorro viene de guardar en 16 bits, no de recuperar plasticidad. Esto vale para bloques aislados; no cubre redes con pesos compartidos.

### 3. La transferencia funciona, pero no necesita una red

Reutilizar tareas antiguas ayudó con pocos ejemplos. Una fuente lineal ayudó lo mismo o más, con una fracción del cómputo.

### 4. El problema casi nunca pedía una red

La red ganó con claridad en funciones sintéticas que combinan muchas direcciones a la vez, y en un simulador eléctrico. En las tablas reales examinadas casi siempre ganaron árboles, regresiones o reglas de una línea; donde la red quedó delante, el margen no fue concluyente.

## Cuándo sí podría compensar

Harían falta **todas** estas condiciones. Es una hipótesis: no se ha encontrado ningún caso.

1. La respuesta correcta no llega gratis después.
2. La regla es estable y no se conoce de antemano.
3. Un error silencioso sale caro.
4. Tabla, regresión, árboles y síntesis directa fallan, y una red no.
5. La red de partida ya está validada y repetir esa validación sobre la copia es más caro que certificarla.

Incluso entonces hay un rival fuerte: comprimir la referencia de forma exacta. Es lo que hace un trabajo de 2026 con las tablas certificadas de un sistema anticolisión aéreo, sin usar redes (arXiv 2604.27008).

## Lecciones de método

- **Empezar por el rival tonto.** «Último valor» habría bastado para descartar INV-71 antes de construirla.
- **Calibrar el control de cero pasos.** Un umbral fijo de R² 0,05 salta por azar: hay redes sin entrenar que llegan a 0,156. Es mejor comparar con muchas inicializaciones, como en INV-72.
- **Mirar los supuestos del teorema en los datos** antes de construir sobre él.
- **Desconfiar de los test heredados.** El de SARCOS está repetido casi entero en su entrenamiento.

## Antecedentes y originalidad

| Pieza | Nivel | Trabajo más cercano | Diferencia |
|---|---|---|---|
| Verificar que una red comprimida equivale a otra | Conocido | ReluDiff, NeuroDiff, Teuber et al. | Ninguna de fondo; aquí, redes de una capa |
| Extraer políticas verificables de una red | Conocido | VIPER | Aquí la salida es numérica |
| Árboles por delante de redes en tablas | Conocido | Grinsztajn et al., McElfresh et al. | Aquí, topes de memoria y programas certificados |
| Reglas simples que cuestionan el progreso | Conocido | GDumb, Zeng et al. | Otro dominio, misma lección |
| Preferir modelos simples a explicar cajas negras | Conocido | Rudin | Aquí se mide el coste de certificar la caja negra |
| Proposición de la causa 1 | Adaptado | Argumento elemental de inclusión | Se aplica a comparaciones de precisión con presupuesto |
| Mapa de condiciones completo | No encontrado | — | Búsqueda corta: unas veinte consultas en arXiv, Crossref y la web |

«No encontrado» no significa original. Antes de enviar esto a una revista hace falta una revisión bibliográfica completa. Fuentes en [PAPERS.md](../sota/PAPERS.md).

## Qué no demuestra

- No es un teorema de imposibilidad. No cubre Transformers, texto, imágenes ni redes con pesos compartidos.
- Muchos paneles son pequeños, se reutilizaron entre investigaciones o comparten fechas.
- Los sellos son locales. Nadie ajeno al proyecto ha reproducido aún estos resultados.
- INV-00 a INV-58 no se han vuelto a auditar aquí.
