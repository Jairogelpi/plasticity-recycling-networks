# INV-78 · Protocolo previo, 2027-01-02

Hipótesis de ingeniería sobre datos reales. Penalizar los tipos presentes durante el aprendizaje de una capa de votos ternarios reduce el almacenamiento con precisión y diversidad funcional cercanas a una red entrenada sin esa penalización. El criterio se exige en conjunto. No se presupone que los tipos distintos se mantengan constantes, pues se pretende reducirlos.

Datos sklearn load_digits. Cinco tareas en orden (0,1), (2,3), (4,5), (6,7), (8,9). Dentro de cada clase, primeros 60 % para ajuste, 20 % siguientes para selección y resto reservado, redondeando los cortes hacia abajo. Verificar que no hay imágenes idénticas entre ajuste/selección y prueba, excluir del test coincidencias exactas y contar. Diez semillas 7800 a 7809, mismos datos en todas. Son repeticiones algorítmicas. No extrapolar a nuevas poblaciones.

Cada tarea conoce su índice. Se añaden cabezas independientes e inmutables, cargadas de sus bytes, sin compartir etiquetas antiguas. Límite 5000 bytes para la colección de cinco cabezas, incluyendo cabecera y rutas. Se mide el coste incremental. Esto prueba conservación por aislamiento, no transferencia ni aprendizaje con memoria constante.

Cada cabeza suma 64 votos binarios con pesos ternarios sobre 64 píxeles centrados en 8. Se inicia con 64 vectores distintos de un banco de 512 vectores aleatorios distintos por tarea y semilla. Cuatro recorridos de optimización por coordenadas, orden fijo, objetivo cuadrático contra ±32. Probar penalización por tipo igual a 0, 1, 4, 16, 64 o 256 veces el tamaño de ajuste en la suma de cuadrados. Elegir la más pequeña en bytes que en validación pierda como máximo 1 punto porcentual y conserve el 90 % del desacuerdo de la de penalización cero. Desempatar por precisión y luego menor penalización. Incluye la opción de no cambiar. Medir aparte el coste de todas las búsquedas. El banco aleatorio se descarta para inferencia. Guardar la semilla para reconstruirlo. La garantía de continuación no se extiende a recuperar el orden original de las coordenadas.

Controles con datos idénticos: inicial sin entrenar, ajuste libre de penalización con el mismo formato de INV-77, ajuste prohibiendo repetir, y diferencia de medias lineal. Añadir coste de una referencia que guarda índices del mismo banco y su semilla. Sin reivindicar superioridad sobre aprendizaje continuo o métodos generales.

Umbrales fijados antes de ejecutar, medias sobre semillas con igual peso para cada tarea:
- A. Al menos 50 % menos bytes totales que el ajuste libre con el mismo codificador INV-77. Publicar también la comparación con índices.
- B. Precisión de prueba media al menos 90 %, pérdida de hasta 1 punto frente al ajuste libre y como máximo 3 puntos en cada tarea.
- C. Conservar al menos 90 % del desacuerdo medio de pares de neuronas en prueba respecto al libre. Reportar tipos exactos. El desacuerdo binario no equivale a rango ni plasticidad.
- D. Cero cambios en las salidas antiguas tras cada alta y recarga. Cada tarea posterior debe superar 85 % de acierto medio. Los parámetros no se ajustan con test.
- Control de validez. El modelo elegido debe superar al inicial en 15 puntos de media. Comprobar votos antes y después de guardar y rango de índices. Si falla un control, resultado descriptivo. Sin GPU. Tiempos locales orientativos. No cambiar el protocolo en función del resultado.
