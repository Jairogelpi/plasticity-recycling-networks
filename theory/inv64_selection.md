# INV-64 · Qué se certifica tras seleccionar donantes

**Adaptado.** Para cada columna de predicciones z del donante sobre las ventas de ajuste, el adaptador afín minimiza error cuadrático total más 0,1 veces la pendiente al cuadrado. El intercepto no se penaliza.

1. Centrar z permite separar el ajuste de la media. Con g igual a z centrada, la matriz que lleva etiquetas a predicciones es H = 11ᵀ/n + ggᵀ/(gᵀg+0,1).
2. Al reemplazar yᵢ por la predicción del ajuste sin i, el residuo en esa fila es cero. El óptimo sin i satisface entonces las ecuaciones normales del ajuste completo modificado. Hay unicidad por la penalización y porque quedan filas.
3. Por linealidad, la predicción omitida u cumple u = (Hy)ᵢ + Hᵢᵢ(u−yᵢ). Despejando, el residuo omitido es (yᵢ−(Hy)ᵢ)/(1−Hᵢᵢ). La diagonal es menor que uno porque gᵢ² ≤ (1−1/n)gᵀg y la penalización es positiva. [Prueba numérica separada](../experiments/inv64_specialists/check_loo.py).
4. Fijados los índices J y la pendiente almacenada a, la desigualdad triangular de [INV-63](inv63_transfer.md) da una cota |a| Σ(j en J) eⱼ / |J| para la sustitución en toda la caja. Se calcula como racional y redondea hacia arriba. La prueba no cubre cambios de ruta, reajuste ni redondeo de ejecución.
5. La cabecera ocupa 10 B. El archivo previo ocupa 16 + 15 × (19 + cuerpo) B. El cuerpo neuronal incluye 78 B FP16, 8 B de cota y 156 B de testigo. El lineal contiene 28 B. Cada objetivo añade 8 B de clave y 8 B de ajuste, más 3 B si selecciona y 8 B si conserva cota. Las claves son disjuntas y una consulta antigua se delega al archivo sin modificar. El máximo incluye también la fase de adquisición con bloque activo, menor que el archivo final en este diseño.
