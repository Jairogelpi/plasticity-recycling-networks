# INV-67 · Certificado conjunto e información que pierde el adaptador

## Ley discreta y coherencia

**Deducción.** Una entrada x de la caja [−1,1]⁶ determina 16 vectores sₖ(x) de cuatro horas y una masa 1/16 por índice. La distribución es la suma de esas masas, incluso si hay duplicados. Para cada vector a, la forma cuadrática de la covarianza empírica es la media de los cuadrados de a·(sₖ−media). Es no negativa. Se evita por construcción la incoherencia de INV-66, sin garantizar calibración, acierto ni suficiencia de 16 escenarios.

## Cota de sustitución sobre toda la caja

**Adaptado** de la prueba de [INV-62](inv62_reset.md). Para las funciones matemáticas FP32 y FP16, las marcas primas denotan parámetros exportados. Se conservan testigos y se usan fracciones exactas para los pasos siguientes.

1. Cada neurona oculta i tiene preactivación aᵢ·x+bᵢ. Su activación está acotada por mᵢ=max(0,bᵢ+‖aᵢ‖₁). La diferencia entre activaciones es como máximo eᵢ=‖aᵢ−a′ᵢ‖₁+|bᵢ−b′ᵢ| por Lipschitz 1 de ReLU.
2. En la salida j con pesos vᵢⱼ y sesgo cⱼ, sumar y restar la salida que usa los pesos exportados y activaciones originales. El error no supera |cⱼ−c′ⱼ|+Σᵢ (|vᵢⱼ−v′ᵢⱼ|mᵢ+|v′ᵢⱼ|eᵢ). Sea d el máximo sobre 64 coordenadas redondeado hacia arriba. Permutar índices con la misma regla en ambas versiones y promediar no aumentan el máximo.
3. Acoplar por el mismo índice uniforme empareja trayectorias con distancia euclídea ≤√4 d. Como W₁ es el ínfimo del coste medio de los acoplamientos, W₁ ≤ 2d en coordenadas estandarizadas. La media horaria cambia como máximo d. En el control falso se suma cuatro a una hora de todos los escenarios y se comprueba la violación en x=0 mediante el cambio de la media. Este es también un límite inferior de W₁ por la desigualdad triangular.
4. Recortar y dividir por tres da error ≤d/3 tanto en medias como en átomos. Los productos de medias acotadas por uno tienen error ≤2d/3. Para la proyección ReLU con pesos r y sesgo b, el promedio cambia como máximo ‖r‖₁d/3 y su magnitud es ≤max(0,b+‖r‖₁). Son válidos sin suponer que la ReLU mantiene el signo.
5. Con cotas de diferencia δ y de magnitud B, el adaptador de pesos w frente a w′ cambia como máximo Σ |wᵢ|δᵢ + Σ |wᵢ−w′ᵢ|Bᵢ. Para el intercepto se usa δ=0 y B=1. Los pesos fijos son iguales en el caso normal. En el falso se comprueba por separado la violación en el origen al cambiar el intercepto.
6. Las cuatro tareas nuevas solo añaden registros, sin modificar pesos, ruta, escalas ni proyecciones anteriores. La consulta de origen lee el mismo generador con independencia del contador de los adaptadores. La identidad se preserva al consultar desde el archivo sin el entrenador.

Se prueba fidelidad con los adaptadores fijos en unidades estandarizadas. No se cubren la distribución real desconocida, redondeos intermedios del intérprete ni un reajuste independiente desde FP32. El certificado del generador acota W₁ respecto a su propia exportación.

## Contraejemplo posterior al experimento

Sea ε la mitad del menor sesgo absoluto de las 24 proyecciones almacenadas. Es estrictamente positivo. Comparar una distribución degenerada en cero con otra que asigna la mitad de sus átomos a (ε,−ε,ε,−ε) y la mitad al opuesto. Las medias y sus productos coinciden. Para cada proyección la perturbación tiene magnitud ≤ ε‖r‖₁/3 ≤ ε/3 y no cruza el umbral. ReLU es afín sobre esos átomos y su promedio coincide exactamente con su valor en cero. Las 38 características son idénticas. Los rangos son cero y 295/16384 respectivamente. La [comprobación independiente con racionales](../experiments/inv67_scenarios/diagnostic.py) inspecciona las 24 proyecciones reales.

Esto prueba que existen leyes indistinguibles para este adaptador, no que el generador entrenado produzca concretamente esas dos leyes ni que el ejemplo explique todos los errores observados.
