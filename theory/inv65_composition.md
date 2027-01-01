# INV-65 · Componer modelos certificados y límites de las medias

## Cota de sustitución

**Adaptado** de la cota de INV-63. Para x en D = [−1,1]⁶, cada predictor estandarizado de origen fᵢ y su exportación pᵢ tienen error máximo demostrado eᵢ. Los testigos FP32 y los dos cálculos racionales se describen en [INV-62](inv62_reset.md). La equivalencia es sobre las funciones matemáticas definidas por las representaciones almacenadas.

1. Definir uᵢ = clip(fᵢ,−3,3)/3 y vᵢ análogamente sobre pᵢ. La proyección escalar es 1-Lipschitz. Por tanto |uᵢ−vᵢ| ≤ dᵢ = eᵢ/3 y ambas entradas son de módulo ≤1.
2. Para todo i ≤ j, uᵢuⱼ−vᵢvⱼ = (uᵢ−vᵢ)uⱼ + vᵢ(uⱼ−vⱼ). El módulo queda acotado por dᵢ+dⱼ, también para los cuadrados.
3. Sea φ el vector de cuatro entradas y diez productos, y δ el vector de las catorce cotas anteriores. Al comparar dos polinomios de coeficientes w y w′, incluidos sus interceptos, añadir y restar la evaluación de w en v. Se obtiene una cota por Σ |wₖ|δₖ sobre las catorce características más ‖w−w′‖₁ sobre los quince parámetros, porque cada característica y la constante están acotadas por uno.
4. En producción se fija el mismo adaptador almacenado, por lo que el segundo sumando es cero. El código calcula la cota racionalmente, redondea hacia arriba y la auditoría la contrasta con 3/10. Para el control negativo se altera el intercepto en cuatro unidades y se verifica de forma exacta la violación en x=0 antes de exigir rechazo. Al desestandarizar debe multiplicarse la cota por la desviación almacenada.
5. El segundo nivel depende de la misma versión de los cuatro programas. Solo concatena registros y actualiza el contador. Identificadores y cuerpos anteriores permanecen intactos. Las consultas de origen no leen los adaptadores. La prueba no abarca redondeo de ejecución, cambios del ajuste por reentrenar con otras entradas, ni error predictivo frente al dato observado.

## Contraejemplo posterior al experimento

**Deducción.** Supóngase que la primera etapa predice perfectamente las medias condicionales de las próximas cuatro horas, como en regresión poblacional bajo pérdida cuadrática. Considerar dos estados distinguibles por el historial.

- En A, el futuro es siempre (1,1,1,1).
- En B, el futuro vale (0,2,0,2) o (2,0,2,0), con probabilidad 1/2 cada uno.

En ambos estados la representación de cuatro medias y su media temporal valen uno por componente. Sin embargo, los valores esperados de pico, rango y máximo salto son (1,0,0) en A y (2,2,2) en B. Ningún adaptador que solo observe ese vector puede distinguir ambos casos, incluso con certificación sin error. [Reproducción exacta](../experiments/inv65_temporal/counterexample.py).

Es un límite de suficiencia de la representación bajo esos supuestos. No demuestra que este fenómeno concreto explique los fallos en los datos UCI, ni que una red finita entrenada por mínimos cuadrados represente exactamente la media condicional. **Hipótesis pendiente** probar si incertidumbre y dependencia entre horas aportan señal adicional.
