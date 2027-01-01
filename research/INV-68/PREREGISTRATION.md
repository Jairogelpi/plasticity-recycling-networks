# INV-68 · Preregistro local 2027-01-01

## Pregunta y alternativas

¿Aprender la función de lectura directamente sobre escenarios completos, sin proyecciones aleatorias congeladas, aumenta la capacidad útil bajo límites comunes? Tres reformulaciones antes de contrastar antecedentes: aprender un funcional simétrico de muestras, hacer regresión con un núcleo sobre leyes, o aprender una transformación por trayectoria con agregación compartida. Se elige la tercera con suma normalizada y coordenadas centradas por ley. La separación de un contraejemplo no garantiza aprender la señal útil, y una función más flexible puede sobreajustar.

## Prueba anterior al entrenamiento real

Usar 16 átomos equiprobables. Comprobar la colisión del adaptador de INV-67 para la ley cero y la ley simétrica de vectores alternantes de amplitud 295/32768. Exigir que exista una configuración de la nueva familia que separe ese par, otro par con marginales idénticas pero distinta dependencia (signos conjuntos frente a alternantes) y las dos leyes binarias de paridad de INV-66. Probar también el ajuste ordinario en el primer par con respuestas −1,+1 y semilla 68000: exigir orden correcto y separación >1e-5. Comprobar invariancia a permutar átomos con tolerancia 1e-6 y gradientes por diferencias finitas. Si falla, detener la confirmación. No transferir ajustes ni ejemplos de esta prueba al panel real.

## Datos y protocolos

Panel ya observado de INV-65, SHA-256 e674a6b369adabc85d386e0582a15641c8485f945615bfbe38ab852ec0c8a1cd. Quince series, doce de contaminación de una región, dos canales de bicicletas y una vivienda. No hay independencia entre todas ni réplica ciega. Mismo orden y cortes por suelo de INV-67, últimas 512 ventanas antes del 55 % para adquisición, últimas n=32 (principal) o 128 (secundario) antes del 75 % para adaptación, último 25 % como test temporal. Seis entradas de INV-65, cuatro pronósticos horarios y cuatro tareas nuevas de media, máximo, rango y mayor salto. Las etiquetas nuevas solo ajustan el adaptador. No se entrega la fórmula de los objetivos.

## Modelos y controles

Reentrenar desde cero cada brazo y tamaño. G, Q, P, M, Z, A, R y K designan las fuentes de INV-67 sin cambiar su entrenamiento, exportación ni semillas. Los métodos nuevos llevan prefijo U. UG es el principal. UQ omite certificado y testigo. UP desplaza las horas 0,3,7,11 posiciones entre átomos. UM repite la media. UA, UR y UK reciben el mismo adaptador con origen afín, XGBoost con residuos y vecinos respectivamente. UZ deja el origen a cero pasos con adaptador supervisado. U0 deja a cero pasos tanto origen como adaptador. Nueva ejecución de G,P,M,A,R,K de INV-67 con adaptador anterior y N4,N14,L4,T4,D,X,S de INV-66, con sus rutas originales, todos en la misma máquina.

Para cada nueva tarea ajustar de manera independiente un escalar sobre la distribución estandarizada. Con μ media de los 16 vectores s, predecir c + v·μ + promedio sobre s de w·ReLU((s−μ)W+b). Doce unidades, parámetros almacenados FP32. Adam 300 pasos de lote completo lr 0,01, beta 0,9 y 0,999, epsilon 1e-8, pérdida media cuadrática sobre objetivo estandarizado con penalización 0,001 por suma de cuadrados de W,w,v. Inicializar W normal de desviación √(2/4), w normal de desviación 0,15, resto cero. Semilla 68000+10 por índice de serie alfabético desde cero más índice de salida 0–3. Para todos los adaptadores nuevos, tras cada paso, si la norma 1 de v más dos veces la suma de |w| por norma 1 de las columnas de W supera 24, reescalar conjuntamente v y w hasta 24. Las salidas antiguas nunca se actualizan.

## Presupuesto y controles de validez

8192 B totales de estado por serie, método y n. Cobrar pesos activos, archivo, rutas, escalas, registros, metadatos, testigos y cotas. El bloque FP32 pasa a testigo sin duplicarse. El adaptador pasa directamente a su registro. Cobrar coexistencia con exportación sin testigo. 30 s CPU de proceso acumulada a un hilo incluyendo entrenamiento, adaptación, compilación, verificación, enrutamiento, predicción y métricas. Excluir preparación compartida, RAM transitoria, escritura de evidencias y auditoría posterior. Reportar uso efectivo.

D=[−1,1]^6, ε=0,30 en unidades estandarizadas por coordenada, W1 euclídea y salida adaptada. Mantener el verificador de INV-67 y propagar racionalmente por media, centrado, ReLU y salida fija. Por comprobación, verificar antes que el control falso viola el contrato en el origen y exigir rechazo. Una falsa aceptación, exceso de cota o presupuesto, pérdida de predicciones anteriores, divergencia de recarga o UG/UQ, alteración de marginales en UP o falta de invariancia a permutación conjunta (error >1e-6 en respuesta estandarizada) invalida la confirmación. UZ y U0 deben resolver cero tareas y tener R² medio sin suelo <0,05 en cada serie, etapa y n. Si falla cualquier control, todos los contrastes son descriptivos.

## Decisión congelada

Acierto si R² de test ≥0,50. Principal n=32. Rivales de utilidad todos salvo UG y los controles UQ, UZ y U0. H1 exige superar al mejor en ≥6 tareas nuevas de 60 y ganar estrictamente en ≥10/15 series frente a cada rival. H2 exige ≥3 aciertos más en 30 tareas de variabilidad que el mejor rival en ellas. H3 exige ≥6 aciertos más sobre el mejor en 120 tareas acumuladas. H4 exige ganar ≥0,03 de R² medio con suelo −1 sobre rango y salto frente a cada uno de G, UM y UP, para atribuir valor al aprendizaje directo y al emparejamiento conjunto. Publicar ambas curvas y desglose por familia. No escalar sin controles válidos y H1–H4. Sin cambiar criterios tras observar datos.
