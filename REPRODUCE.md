# Cómo reproducir los resultados

## Estado actual: INV-59 a INV-72

~~~sh
git clone https://github.com/Jairogelpi/plasticity-recycling-networks.git
cd plasticity-recycling-networks
uv run reproduce_synthesis.py
~~~

Descarga los datos públicos, comprueba sus huellas y los sellos, relee las respuestas y recalcula errores y decisiones de INV-71 e INV-72, audita INV-60 y, si Lean está instalado, verifica los teoremas de INV-64L e INV-70. No entrena nada.

Las auditorías de INV-61 a INV-69 se ejecutan con las órdenes de cada informe. Varias terminan en `INVALID` a propósito, porque falló un control. INV-59, 62, 63 y 64 parten de un archivo de Online Retail que hay que preparar antes.

### Revisión externa

Falta que lo haga alguien ajeno al proyecto. Lo más útil, por orden:

1. Ejecutar la orden anterior en un equipo propio y adjuntar la salida completa, el sistema y la versión de Python.
2. Repetir el entrenamiento: `run71.py` y `run72.py`, con las órdenes de sus informes, y comparar las decisiones.
3. Discutir los juicios a, b y c del [preregistro de INV-72](research/INV-72/PREREGISTRATION.md), o proponer un caso que cumpla las cinco condiciones de la [síntesis](research/SINTESIS_INV59_A_INV72.md).

Abrir una *issue* con el resultado, también si no coincide.

---

# Historical guide (CPRN v1–v6, 2026-12-30)

This repository is engineered for **zero-trust, independent external reproduction** of every formal proof, soundness regression test, continual-learning benchmark, and GPU Transformer experiment.

## 1. Fast Local Reproduction (CPU + Lean 4, ~2–3 min)

```bash
git clone https://github.com/Jairogelpi/plasticity-recycling-networks.git
cd plasticity-recycling-networks
pip install numpy sympy z3-solver pytest matplotlib torch
python reproduce_all.py
```

This executes and logs SHA-256 checksums for:
- All **10 Lean 4 machine-checked theorems** (`theory/lean/`, `0 sorry`, audited via `#print axioms`)
- All **`35/35` unit & soundness regression tests** (`tests/`, including the external audit's `tanh`-GELU 1-neuron counterexample, the `R²=96%` compositional exception counterexample, and CUDA-Graph static-KV bit-exactness)
- All **v5 Audit-Response benchmarks** (`500` sequential tasks sublinear shared library, `8`-stage Odoo positive transfer + zero-weight cold disk reboot, and zero-`domain_id` autonomous token-stream routing)

## 2. Containerized Reproduction (Docker — Clean-Room Environment)

```bash
docker build -t cprn-reproduce .
docker run --rm cprn-reproduce
```

## 3. One-Click Real GPU Reproduction (NVIDIA Tesla T4 / L4 / A100, `0 €` on Google Colab / Kaggle)

Open the `v6` notebook directly in Google Colab:
- `https://colab.research.google.com/github/Jairogelpi/plasticity-recycling-networks/blob/main/experiments/v6_gpu_native_shared/cprn_v6_124m_colab.ipynb`

Or run from any CUDA machine:
```bash
pip install transformers datasets
python reproduce_all.py --gpu --preset 124m --steps 250
```

## 4. Reporting External Reproductions

Independent researchers who run `reproduce_all.py` (CPU or `--gpu`) are invited to open a GitHub Issue or Pull Request attaching their generated `reproduction_verification_report.json` and hardware summary (`nvidia-smi` / CPU info) to be logged as an independent external reproduction.
