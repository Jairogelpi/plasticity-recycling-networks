# INV-66 · Cotas de sustitución y suficiencia de los momentos

## Deducción sobre el adaptador fijo

**Adaptado** de [INV-65](inv65_composition.md). Para x en D=[−1,1]⁶, sea fᵢ la función de origen y pᵢ la exportada. Ambas producen salidas estandarizadas. Sea eᵢ la cota exacta redondeada hacia arriba de su diferencia absoluta, comprobada como en [INV-62](inv62_reset.md).

1. Recortar las cuatro primeras salidas a ±3 y dividir por 3 da uᵢ y vᵢ con módulo ≤1. Por la propiedad de Lipschitz del recorte, su diferencia absoluta es ≤dᵢ=eᵢ/3.
2. La identidad uᵢuⱼ−vᵢvⱼ=(uᵢ−vᵢ)uⱼ+vᵢ(uⱼ−vⱼ) da un máximo de dᵢ+dⱼ, incluidos los cuadrados.
3. Para el predictor auxiliar h del producto ij, desestandarizar con la misma escala positiva sₕ e intercepto y dividir por 9 da un máximo de sₕeₕ/9. Al restar el producto anterior y saturar, la cota de sustitución de esa señal es sₕeₕ/9+dᵢ+dⱼ. El intervalo es [0,1] para la diagonal y [−1,1] para los demás términos.
4. Sean δ las cotas precedentes de las características en orden. Para dos adaptadores con vectores w y w′, incluidos los interceptos, sumar y restar la evaluación de w sobre las entradas exportadas da el límite Σₖ |wₖ|δₖ + ‖w−w′‖₁. El sumatorio excluye el intercepto. El último término es válido porque todas las características están acotadas por uno. Se usa aritmética racional sobre coeficientes almacenados y redondeo hacia arriba. Para la sustitución normal w=w′. Para el programa falso se cambia el intercepto en cuatro unidades y se comprueba su violación en x=0 con racionales antes de exigir rechazo.
5. Cada archivo incluye clave y longitud por registro. El segundo nivel conserva todos los registros anteriores sin alterar su orden e incorpora otros cuatro. El despacho de un pronóstico antiguo solo lee su propio cuerpo, sin dependencia del nuevo adaptador.

El alcance es la función matemática con ruta, escalas y ajuste fijos. No cubre redondeos intermedios del intérprete, un nuevo ajuste desde FP32, calidad predictiva, calibración o validez probabilística.

## Dos límites diferentes

**Coherencia.** Para cualquier vector real a con segundos momentos finitos, aᵀ Cov(Y) a = Var(aᵀY) ≥ 0. En particular, el cuadrado de cada covarianza no puede exceder el producto de las varianzas respectivas. Ajustar y recortar cada entrada por separado no impone esta restricción. La [auditoría independiente](../experiments/inv66_moments/independent.py) obtiene un menor principal negativo en cada serie, calculado exactamente sobre las señales binarias de doble precisión reconstruidas. Esto descarta interpretar esas matrices como covarianzas conjuntas en esos ejemplos.

**Suficiencia.** Incluso con momentos exactos y coherentes, considerar dos historiales. En el primero, el futuro es uniforme sobre los ocho vectores binarios de longitud cuatro cuya suma es par. En el segundo, es uniforme sobre los ocho cuya suma es impar. Fijadas dos posiciones, las otras dos admiten dos completaciones en cada caso. Por ello las cuatro medias valen 1/2 y los seis productos cruzados esperados 1/4. Las dos matrices de covarianza son la identidad dividida por cuatro. Sin embargo, la ley par contiene 0000 y 1111, mientras la impar excluye ambos. El pico esperado es 7/8 frente a 1 y tanto el rango como el máximo salto esperados son 3/4 frente a 1. [Enumeración exacta posterior](../experiments/inv66_moments/counterexample.py).

Ningún adaptador que solo observe esos momentos puede distinguir ambos casos. El ejemplo no identifica la causa de los resultados UCI ni excluye que los momentos sean útiles en otros dominios.
