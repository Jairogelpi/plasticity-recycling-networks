# INV-75 · Comprimir el estado que determina el aprendizaje futuro

2 de enero de 2027. Línea teórica separada de CPRN y de INV-73/74. Prototipo verificado para un bloque cuadrático con actualización común. No se reivindica originalidad, entrenamiento útil en tareas reales ni ventaja sobre el estado del arte.

## Pregunta y elección

Tres formulaciones equivalentes del objetivo son conservar la respuesta a toda continuación del entrenamiento, encontrar estadísticas suficientes cerradas bajo actualización y eliminar grados de libertad que ningún experimento futuro permitido distingue. Guardar solo la predicción falla en el ejemplo inferior. Agrupar pares idénticos no comprime pares distintos. Se elige representar directamente los dos modos de la actualización, incluso con pares distintos. El espacio de observaciones es el de salidas del bloque, no el de pesos.

## Arquitectura

Un bloque contiene pares enteros (a,b). La salida de referencia es P = 4 Σ ab y la predicción para x es xP. Cada ejemplo (x,y,r) induce g = r x (xP − y). Se actualizan simultáneamente a' = a − gb y b' = b − ga con los valores anteriores. Equivale algebraicamente a un paso de gradiente de tasa r para (xP − y)²/8. Se permiten tasas enteras, sin momento, sin redondeo y sin estado oculto del optimizador.

Solo se persisten U = Σ(a+b)² y V = Σ(a−b)². La identidad P = U − V da la salida. El paso se reduce a U' = (1−g)² U y V' = (1+g)² V. Añadir pares suma sus estadísticos y permite descartar los pares inmediatamente. Una vez compilado el bloque, el coste aritmético por ejemplo es constante en su anchura. Leer y compilar m pares cuesta trabajo lineal en m. El coste en bits de cada operación depende de la magnitud de los enteros.

Cuando g vale 1 o −1 se anula un modo. Desde entonces se almacena solo P con una marca de formato. Su signo permite reconstruir el modo activo y el otro queda a cero en todos los pasos posteriores hasta una ampliación. El programa comprueba si hay ceros tras cada paso, sin forzar g. Esto puede reducir expresividad. Si ambos modos se anulan, sin nuevas incorporaciones el bloque queda inmóvil.

En un banco de bloques el controlador ve todas las salidas y la muestra actual. Puede elegir un evento distinto por bloque y usar una lectura no lineal. La prueba cubre cualquier controlador puro de este tipo aplicado igual a ambas representaciones. No cubre inspeccionar los pesos eliminados, entrenar cada par con una señal distinta o sustituir el cálculo por coma flotante.

## Qué está demostrado

- Future.exact y Future.compressed cubren toda lista finita de ejemplos e incorporaciones. Cualquier prefijo es otra lista válida. Future.bank y Future.observable elevan la igualdad a bancos acoplados.
- Future.minimal caracteriza las clases de equivalencia de un bloque con acceso a todos los eventos. Si P coincide, la muestra (1,P−1,1) fuerza g=1 y revela −4V. Con ello queda determinado también U. Future.necessary obliga a toda representación suficiente a distinguir estados con estadísticos distintos. Esto no establece un número mínimo de bytes ni se extiende a controladores que restringen las observaciones.
- Future.collapse y Future.staysSmall demuestran reducción durante el entrenamiento y persistencia sin adiciones. Future.witness verifica que (1,4) y (2,2) dan 16 y, tras la misma muestra (1,15,1), pasan a −36 y 0. Añadir (1,0) al primer estado vuelve a activar ambos modos.
- Se auditaron 16 enunciados, incluidos lemas y ejemplo, con Lean 4.37.1, leanchecker y la exportación a Nanoda. El archivo audit.txt incluye las dependencias. El código Python es una implementación independiente con controles finitos, sin prueba de equivalencia del intérprete.

## Intentos de refutación

Controles de ingeniería de check.py, sin preregistro experimental. Los 28 125 pasos y la secuencia de 1 000 eventos con recarga JSON coinciden. El generador de estrés usa etiquetas construidas a partir de la predicción para mantener acotadas las señales. No mide aprendizaje sobre datos externos.

Con 1 024 pares enteros pequeños se midieron 6 951 bytes JSON frente a 11 para el resumen inicial. Guardar P y Σ(a²+b²) también cuesta 11 bytes en ese caso. De hecho U,V se recuperan como Σ(a²+b²) ± P/2. No hay separación frente a ese rival. El tamaño excluye código, memoria temporal y estructura del controlador. En un flujo inestable el resumen crece de 6 a 1 695 bytes en seis pasos. Una máscara que entrena solo el primer par distingue dos listas permutadas que el resumen identifica. Esa operación queda fuera del contrato.

Este bloque escalar admite por construcción una representación pequeña. Expandirlo para luego comprimirlo no añade utilidad frente a empezar por los estadísticos. Queda abierta la posibilidad de encontrar una ventaja medible en modelos con estado compartido y entrenamiento estable. Una prueba decisiva tendría que superar la parametrización directa y justificar la utilidad de la ampliación frente a iniciar directamente los modos necesarios.

## Reproducción desde esta carpeta

Con los ejecutables oficiales de Lean 4.37.1 en PATH, ejecutar python3 audit.py y python3 check.py. El primer comando genera Future.olean localmente. Véanse audit.txt y checks.txt. El prototipo se mantiene aislado de la compilación original del repositorio.
