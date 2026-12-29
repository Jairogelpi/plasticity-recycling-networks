# Protocolo de Evaluación Independiente y Ciega (`INV-18` e `INV-19`)

- **Preregistro congelado:** [experiments/PREREGISTRATION.md](../experiments/PREREGISTRATION.md).
- **Auditoría adversarial (`INV-18`):** verificación de controles negativos reales ($0\%$ de aceptaciones falsas), ataque de esquinas continuas en $[-1, 1]^d$ comparando CPRN certificado vs. destilación empírica no verificada, y bloqueo de entradas fuera de dominio ($x \notin D$).
- **Evaluación ciega (`INV-19`):** ejecución del código congelado sobre `seed=7777` (50 tareas secuenciales).
- **Batería de pruebas automatizadas:** `uv run --with numpy --with sympy --with z3-solver --with pytest pytest tests -v`.
