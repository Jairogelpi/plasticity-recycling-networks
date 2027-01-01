# INV-60 — ¿Qué conocimiento adquiere una red que un método directo no? (EXPLORATORIO, sin preregistro: no cuenta como evidencia)

**Pregunta:** tras `INV-58` e `INV-59`, ¿existe algún régimen donde la red sea necesaria y lo aprendido se pueda certificar?

## Tres hipótesis, escritas antes de consultar literatura

1. La red solo aporta cuando hay que descubrir direcciones (combinaciones de variables) que no están en una base fija.
2. Un método espectral sin gradiente encuentra esas direcciones, y la red tampoco haría falta ahí.
3. A la red le queda la composición de varias direcciones, donde no hay atajo espectral.

## Qué se midió

Funciones sintéticas, 1.000 muestras, 4 semillas, R² en test. «Ruido» = 10 % de la varianza. Cada familia elige su tamaño con el mismo 20 % de validación. Rivales sin gradiente: bases fijas, espectral, selección dispersa (tipo MARS), búsqueda entre 20.000 direcciones al azar y núcleo RBF.

| Función (con ruido) | Variables | Mejor directo | Red |
|---|---:|---:|---:|
| Aditiva | 32 | 0,99 | 0,98 |
| Producto de dos variables | 32 | 1,00 | 0,94 |
| Una dirección | 32 | 0,97 | 0,98 |
| Tres direcciones | 32 | 0,95 | 0,98 |
| **Composición** `‖a·x|−|b·x‖` | 6 | 0,82 | **0,99** |
| **Composición** | 16 | 0,42 | **0,96** |
| **Composición** | 32 | 0,27 | **0,59** (0,96 sin ruido) |
| Onda `sen(3·a·x)` | 6 | 0,79 | **0,97** |
| Onda | 16 y 32 | ≈ 0 | falla también (< 0) |

- **Hipótesis 1, solo en parte:** con una a tres direcciones la red gana poco.
- **Hipótesis 2, apoyada:** el método espectral se queda a 0,01–0,03 de la red en esos casos.
- **Hipótesis 3, apoyada:** la ventaja grande aparece en la composición. Con 150 muestras desaparece a partir de 16 variables.
- **Selector por validación** (la idea híbrida): pierde 0,007 de R² de media frente a la mejor familia elegida a posteriori; usar siempre la red pierde 0,026.

## Certificación de lo aprendido (cota racional exacta sobre todo el dominio, en desviaciones típicas del objetivo)

| Composición, 16 variables, con ruido | Cota de error | Bytes |
|---|---:|---:|
| Pesos FP16 | 0,035 | 342 |
| Pesos INT8 | 0,556 | 216 |

- FP16 se certifica con holgura; INT8 no cumple el ε = 0,30 habitual.
- **Es una certificación fácil:** el programa es la misma red con menos precisión. No extrae un programa más simple.
- **Límite encontrado:** el formato `.cprnx` solo admite 16 entradas. Con 32 no se puede guardar ni certificar.

## Límites

- Las funciones son sintéticas, y la composición está hecha de piezas que una red ReLU representa bien. **Falta comprobar si esta estructura aparece en datos reales.**
- Faltan árboles potenciados (XGBoost o similar), el rival más fuerte en tablas reales según Grinsztajn et al.

## Originalidad

- **Conocido:** que las redes aprenden direcciones ocultas que los núcleos no aprenden (Bach 2014; Damian et al. 2022); elegir algoritmo por validación; reutilizar una representación común entre tareas (Du et al. 2020).
- **Adaptado:** el híbrido selector + certificación. Lo más cercano localizado es *Neural Certificate Distillation* (2026): aprende con una red y destila a algo verificable, pero para certificados de sistemas dinámicos, no para bibliotecas de habilidades.
- **No encontrado:** nada que se pueda reclamar todavía.

Código: [map_regimes.py](../../experiments/inv60_differential_knowledge/map_regimes.py), [attack_regimes.py](../../experiments/inv60_differential_knowledge/attack_regimes.py).
