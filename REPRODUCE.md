# Independent External Reproduction Guide (CPRN v1–v6)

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
