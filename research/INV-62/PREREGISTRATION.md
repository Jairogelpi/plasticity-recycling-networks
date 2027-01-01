# INV-62 · Preregistro bloqueado el 2027-01-01 antes de ejecutar

## Pregunta y posibles refutaciones

En regresión secuencial con tareas explícitas, ¿cuántas habilidades útiles quedan tras 50 llegadas bajo el mismo límite de estado y CPU? Tres lecturas. Almacenamiento (sustituir FP32 por un programa FP16), dinámica (reiniciar frente a continuar desde los pesos anteriores), asignación (reutilizar un bloque físico frente a crear otro con idéntica inicialización). Si los pesos iniciales, los datos y el optimizador coinciden, cambiar de dirección de memoria por sí solo debería dar empate exacto. Alternativas consideradas antes de contrastar antecedentes: conservar especialistas, reiniciar después de exportar, transferir pesos sin reinicio. Adaptado de los controles de congelación y plasticidad, sin reivindicar novedad ni reproducir PackNet.

## Datos y métrica

UCI Online Retail, caché pública procesada de INV-59 SHA-256 0abb6a4460b9618003814fe4d76e3efae11d07b6cfb2f5a7d9a4407c3c356d0b. 459 claves confirm ordenadas y permutadas con default_rng(6200). Nueve bloques consecutivos disjuntos de 50, nueve sobrantes fuera. Semillas 6201–6209 por bloque, 150 filas sin reposición del primer 70 % por producto, test en 30 % posterior. Predecir log precio con las seis variables de INV-59. Ajuste de media y desviación de y solo con entrenamiento, suelo 1e-6. Datos ya estudiados y prefiltrados por INV-59 por varianza no nula en ambos tramos, no es cohorte ciega. Se nombra el producto para consultar, sin añadir su identidad al vector.

Puntuación por flujo a 20 y 50 llegadas = número de tareas retenidas con R² de test ≥0,75 en unidades originales. No guardada vale cero aciertos. Primaria a 50. Secundaria, aciertos incorporados tras llegar a 20. FIFO de admisión sin expulsión, omitir si no cabe. Sin selección neural con etiquetas ni realimentación del test. Solo se conserva el estado declarado entre tareas, sin replay.

## Brazos ejecutados por separado

PlasticCore 6 entradas, 4 ocultas, skip, regularización estándar, 400 pasos Adam lr 0,02 por tarea admitida con optimizador nuevo, inicialización default_rng(100*semilla + posición desde cero). Programa matemático ReLU sobre D=[-1,1]^6 con parámetros diádicos, ε=0,30 en unidades estandarizadas. El compilador recibe solo los pesos. No se afirma extracción simbólica estructural ni garantía de redondeos de ejecución.

- R, exportar FP16 tras comprobación racional continua y reiniciar los mismos arrays para la siguiente tarea. W, idéntico sin reinicio de pesos. F, crear un especialista nuevo por tarea con el mismo protocolo de exportación que R. P, congelar especialistas FP32 en el mismo presupuesto, sin compresión. Q, especialistas FP16 posentrenamiento sin certificado, asignación nueva. A, como R conservando además todos los originales FP32 para reverificación autónoma. Z, mismo camino que R con cero pasos.
- TD, regresión lineal y cuadrática completa ridge lambda 0,1 y 1 y XGBoost hist de 4 árboles profundidad 1, eta 0,25 y base 0. Selección por mínimo MSE sobre las últimas 30 de las 150 filas muestreadas tras ajustar sobre 120, reajuste en 150. Validar y evaluar desde FP16. Sin datos extra ni elección por test.

## Límites y controles

4096 B por flujo en cada paso. Cabecera y contador, rutas de 64 bits sin colisiones comprobadas, formato, longitud, escalas, pesos y cota en su caso. Cobrar también el slot FP32 de trabajo al coexistir con los registros, sin duplicar en P cuando se congela directamente. TD paga los coeficientes o árboles serializados. Datos, intérprete común y espacio transitorio de entrenamiento y verificación no persistente fuera de B. No comparar RAM pico. Máximo 30 segundos CPU acumulada por brazo y flujo, un hilo, desde escalado hasta inferencia incluyendo selección, entrenamiento, comprobaciones, compilación y enrutamiento. Se excluyen preparación común del flujo y escritura de auditoría. Reportar uso efectivo.

Dos cotas por aritmética exacta independientes antes de soltar pesos, almacenar máximo redondeado hacia arriba. Rechazar si excede ε. Sin testigo original persistente salvo A. Para cada comprobación crear programa falso alterando sesgo, confirmar primero violación en x=0 y exigir rechazo de ambos verificadores. Verificar que todas las predicciones almacenadas se mantienen idénticas tras reutilizar y destruir el slot. Invalida la atribución neural cualquier falsa aceptación, pérdida de predicciones, incumplimiento de recursos, divergencia R/F en registros, o si Z resuelve una tarea o alcanza R² medio sin truncar ≥0,05 en algún flujo.

## Decisión

H1 operativa, R guarda ≥25 % más tareas resueltas que P (cociente de medias), gana ≥7/9 flujos y suma ≥3 aciertos medios nuevos después de 20. H2 causal, R supera por ≥10 % de media y ≥7/9 a W. H3 competitiva, R supera por ≥10 % de media y ≥7/9 a cada uno de Q y TD. F debe empatar exactamente con R, control de identidad, no cuenta como rival para H3. A se publica siempre. Si solo pasa H1, la ventaja queda limitada al contraste con FP32. Ninguna victoria sobre P por sí sola demuestra más plasticidad intrínseca. Un fallo de validez deja los contrastes descriptivos. Sin variar umbrales, semillas o arquitectura tras ver resultados.
