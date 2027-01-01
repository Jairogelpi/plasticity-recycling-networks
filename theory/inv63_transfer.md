# INV-63 · Transferencia de la cota con adaptador fijo

**Adaptado.** En el dominio D de INV-62 cada función donante estandarizada fᵢ y su programa pᵢ cumplen |fᵢ(x) − pᵢ(x)| ≤ eᵢ, para todo x de D, con eᵢ verificada contra los pesos originales. La dimensión de entrada y la escala de cada característica son comunes.

1. Fijar los parámetros almacenados a y b del nuevo objetivo. Definir F(x) = b + a Σᵢ fᵢ(x)/15 y P(x) = b + a Σᵢ pᵢ(x)/15.
2. Restar las expresiones elimina b. Por desigualdad triangular, |F(x) − P(x)| ≤ |a| Σᵢ eᵢ/15 para todo x.
3. El código convierte los escalares diádicos a racionales y redondea la cota hacia arriba. Verifica el resultado contra 3/10 en unidades de log precio. La demostración cubre los programas matemáticos. No incluye los redondeos intermedios de evaluación, un adaptador reajustado con otras entradas ni generalización a etiquetas desconocidas.
4. El prefijo A está copiado íntegramente tras una cabecera de ocho bytes. Las claves nuevas son disjuntas de las previas. En una consulta antigua, el despacho recorre las claves nuevas sin coincidencia y llama a la misma función sobre A. Por tanto el ajuste nuevo no modifica las funciones anteriores. El tamaño lógico es 8 + 3931 + auxiliares compartidos + 35 × (8 + cuerpo). En S se cobran además 156 B del slot activo.

**Límite.** El promedio puede cancelar funciones opuestas aun si cada una está certificada exactamente. Para f₁(x)=x₁, f₂(x)=−x₁ y trece funciones cero, todo adaptador afín de la media es constante. No se deduce suficiencia estadística de la cota de sustitución.
