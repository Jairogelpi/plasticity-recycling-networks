# Benchmarks y Líneas Base — CPRN

- **Banco de tareas rotadas continuas + leyes algorítmicas (`INV-00.02`):** implementado en [sota/REPRODUCTIONS/run_rivals_benchmark.py](../sota/REPRODUCTIONS/run_rivals_benchmark.py) (`make_benchmark`).
- **Flujo mixto primitivo + composicional a 20, 50 y 100 tareas (`INV-14`–`INV-19`):** implementado en [experiments/run_fase4_sota_benchmark.py](../experiments/run_fase4_sota_benchmark.py) (`make_compositional_stream`).
- **Semilla de desarrollo:** `seed=42`.
- **Semilla ciega reservada (`INV-19`):** `seed=7777` (ejecutada con código e hiperparámetros congelados).
