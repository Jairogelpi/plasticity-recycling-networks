# INV-63 · Preregistro local, 2027-01-01

## Pregunta y alternativas previas

¿Permite una biblioteca ya pagada predecir mejor el precio de productos posteriores con pocas etiquetas? Tres formulaciones: representación compartida para reducir dimensión, función media como estimador de una señal común y amortización de bytes y CPU. Antes del contraste bibliográfico se consideraron elegir un donante, mezclar linealmente sus salidas y promediar sin selección. Se fija la tercera para evitar selección supervisada entre inicializaciones. Posibles refutaciones: los donantes se cancelan, una media lineal logra lo mismo o el coste de consultar 15 redes supera al de ajustar desde cero.

## Panel conocido y protocolo

Caché y secuencias de INV-62, semillas 6201–6209. Por secuencia los primeros 15 productos son donantes de A con testigo, los 35 restantes objetivos. Ningún solapamiento de claves. Datos ya evaluados y prefiltrados por variación futura en INV-59, sin alegar réplica ciega. Mismo test temporal y prefijos anidados n=8,32,128 de las 150 ventas aleatorias del 70 % inicial. Objetivo log precio. Consulta explícita por clave del producto. Sin reajuste tras test ni uso de etiquetas de otros objetivos.

- N toma la media de 15 programas FP16 en unidades estandarizadas, sin estadísticas de precio de los donantes en esa media. Ajusta pendiente e intercepto a las n ventas del objetivo por ridge con lambda 0,1 e intercepto libre. Z sustituye los programas por los de cero pasos de INV-62 con las mismas inicializaciones. Mismo algoritmo y datos posteriores.
- B ajusta ridge lineal lambda 0,1 a cada donante sobre sus 150 filas y respuesta estandarizada como en INV-62, guarda su media de coeficientes y usa el mismo adaptador que N. L y D ajustan ridge lambda 0,1 directamente sobre las seis entradas o sobre ellas y sus productos de segundo grado. Todos los coeficientes y adaptadores en FP32. S ajusta desde cero PlasticCore con skip como INV-62, h=4, 400 pasos, lr 0,02 y semilla de la posición, estándar de y del ajuste, suelo 1e-6, inferencia FP16.
- Ningún predictor de origen recibe etiquetas nuevas. Verificar los 135 programas A contra sus pesos con los dos verificadores racionales, controles negativos y dominio de INV-62. La cota transferida es solo de sustitución frente al mismo adaptador con donantes FP32, D=[-1,1]^6, tolerancia 0,30 en log precio. No es garantía de predicción. Almacenar cota superior redondeada en 8 B. Z es control sin garantía de sustitución, comprobar sus pesos contra la inicialización de INV-62.

## Presupuesto

Una biblioteca por brazo, bloque y n. Tope 8192 B persistentes más activos en total y 30 s CPU por ejecución, un hilo. Conservar íntegra A de 3931 B en todos los métodos para seguir atendiendo tareas antiguas. Incluir rutas, parámetros adicionales, certificados y 156 B de trabajo de S. Z paga los 15 cuerpos FP16 auxiliares. Sin etiquetas ni memoria externa persistente. Excluir memoria transitoria, carga de datos, instrumentación y escritura de auditoría. CPU desde reverificación hasta inferencia, incluyendo compilación y enrutamiento. Añadir a cada ejecución el coste común de adquisición A registrado en INV-62 e informar por separado el coste incremental. Medir parámetros nuevos y bytes por tarea. No se iguala RAM pico ni se mide el coste de construir la biblioteca desde cero en el equipo actual.

## Decisión congelada

Acierto con R² test ≥0,75. Publicar totales sobre 315 objetivos y aciertos por bloque. H1 a 8 etiquetas, N supera al mejor de S,L,D en ≥5 puntos porcentuales y gana ≥7 de 9 bloques frente a cada uno. H2 de ahorro de muestras, N con 8 iguala o supera al mejor de S,L,D con 32 en aciertos totales. H3 de especificidad, a 8 N supera por ≥5 puntos a B y gana ≥7 bloques. H4 de eficiencia, a 8 N usa menos CPU incremental media y menos parámetros nuevos por objetivo que el mejor de S,L,D a 8, desempate por menor CPU. Los demás contrastes son descriptivos.

Control cero exigente de INV-62: Z debe resolver cero objetivos y tener R² medio sin truncar <0,05 en cada bloque y n. Si falla, invalidar atribución neural, mantener todos los resultados descriptivos. El adaptador de Z sí usa etiquetas, por lo que su éxito refuta la necesidad del entrenamiento de origen para esos aciertos. Cualquier falsa aceptación, discrepancia de recarga, violación de presupuesto o cota superior a tolerancia invalida la comparación. Sin cambiar umbrales después de observar datos.
