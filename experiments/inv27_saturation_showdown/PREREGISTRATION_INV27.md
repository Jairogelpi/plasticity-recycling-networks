# Pre-Registration: INV-27 — Saturation Showdown Under Strict Equal Total Byte Budget

**Date:** 2026-12-30 (registered BEFORE executing `run_inv27.py`)  
**Rule compliance:** Strictly adheres to `AGENTS.md` Rules 2.9, 3.1, 3.2, 3.3, and 3.7 (zero shortcuts, neural-only compilation, mandatory Kill-Switch `0`-step ablation, real executed rivals).

---

## 1. Central Falsifiable Hypothesis

> Under a **strict, equal total byte budget $B_{\max}$** (accounting for EVERY byte: active neural core + stored programs/weights + interfaces + certificates + router overhead) pushed to **saturation** (`10 -> 50 -> 100 -> 200 -> 500` sequential tasks), **CPRN** (using bitmask-packed `int8` neural-decompiled programs + dead-channel elimination + independent continuous-domain certification + physical weight recycling + hierarchical reuse of $K_t$) acquires and retains **$\ge 2.0\times$ more useful certified tasks** than the **strongest rival** (including **Frozen INT8 Quantized Networks**, **Frozen FP16**, **Frozen FP32**, **Real Iterative-Pruning PackNet**, **Experience Replay**, and **Independent Compressed INT8 Specialists**), while simultaneously reducing future learning cost by **$\ge 25\%$** on related tasks, achieving **$100\%$ weight independence** after wiping $N_\theta$ to zero, **$0$ false certificate acceptances**, and **failing catastrophically under the mandatory `0`-step neural training Kill-Switch ablation**.

---

## 2. Independent Problem Families (Two Distinct Families, Smooth Non-ReLU Ground Truth)

1. **Family A — Scientific / Physics Laws & Coupled Nonlinear Systems (`250` sequential tasks on $D = [-1, 1]^8$):**
   - `16` smooth non-ReLU base physical primitives (`sin`, `tanh`, `exp(-x^2)`, quadratic, bilinear products, rational saturation) + `2` irrelevant distractors.
   - `232` progressively composed nonlinear coupled systems combining subsets of base primitives + brand-new smooth nonlinear residuals learned in low-data regime (`N_train = 45`).
2. **Family B — Enterprise / Odoo Multi-Stage Business & Financial Mechanics (`250` sequential tasks on $D = [-1, 1]^8$):**
   - `16` smooth/piecewise base business mechanics (pricing curves, volume discounts, stock fulfillment, tax/VAT, returns, FX/financing curves) + `2` irrelevant distractors.
   - `232` multi-stage enterprise order & margin policies combining prior mechanics + unseen regional/contract nonlinear residuals learned from numeric `(X_train, y_train)` ONLY (ZERO `y_true` or formula leakage to compiler!).

---

## 3. Strict Equal Total Byte Budget $B_{\max}$ & Exact Accounting

- Fixed strict saturation budget: **$B_{\max} = 16{,}384\text{ bytes}$ (`16 KB`)** per family across **`300` sequential tasks per family (`600` tasks total across 2 independent families)** — ensuring EVERY weight-isolation rival (including **Frozen INT8**) genuinely hits saturation well before task `300`!
- Every rival counts its **EXACT real serialized bytes** (weights + biases + quantization scales + pruning masks + replay buffer + active core + interfaces + certificates). When adding the next task would exceed $B_{\max}$, weight-isolation rivals (`Frozen FP32/FP16/INT8`, `Independent INT8 Specialists`, `PackNet`) MUST stop accepting new tasks (saturation!).
- **Task utility criterion:** A task counts as **solved / useful** ONLY if held-out test $R^2 \ge 0.75$ **AFTER** all sequential tasks have completed (and for CPRN, **AFTER** physically wiping all active neural weights to `0.0` and cold-reloading raw binary bytes from disk!).

---

## 4. Pre-Registered Quantitative Success Criteria (External Audit Section 6)

| Criterion | Pre-Registered Target | Falsification Condition |
|---|---|---|
| Useful capacities vs. BEST rival at equal $B_{\max}$ | **$\ge 2.0\times$** in **BOTH** independent families | $< 2.0\times$ vs. Frozen INT8 / FP16 / PackNet / ER |
| Future learning cost reduction (samples on related tasks) | **$\ge 25\%$** fewer samples (paired across 5 seeds) | $< 25\%$ or $p \ge 0.05$ |
| Independence of wiped neural weights | **$100\%$** (`active_norm == 0.0`, `cold_diff == 0.0`) | Any dependency or forgetting $> 10^{-6}$ |
| Independently verified withdrawals | **$100\%$** verified directly on deserialized binary bytes | Any uncertified withdrawal |
| Certificate violations / negative-control false acceptances | **$0$** | $\ge 1$ false acceptance |
| Mandatory Kill-Switch Ablation (`0` neural steps) | Total collapse ($R^2 < 0.05$, `0` tasks solved) | Any task solved without neural training |
| Multi-seed reproducibility + blind seed | **5 seeds** (95% CI) + held-out blind seed `9999` | Advantage disappears on blind seed |
