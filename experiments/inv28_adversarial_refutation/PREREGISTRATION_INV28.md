# Pre-Registration: INV-28 — Definitive Adversarial Refutation & Recursive Saturation Suite

**Date:** 2026-12-30 (registered BEFORE executing `run_inv28.py`)  
**Rule compliance:** Strictly adheres to `AGENTS.md` Rules 2.9, 3.1, 3.2, 3.3, and 3.7.

---

## 1. Central Scientific Question

> Can a unified Adaptive Recursive CPRN (`CPRNv28Engine`) automatically transform learned neural mechanisms into provably sound, domain-enclosed binary programs (`Lean 4 Theorems 11–13`), physically recycle its neural core, and **both**:
> (a) acquire **$\ge 2.0\times$ more useful certified capabilities** than **ALL 11 executed rivals** (including the auditor's killer rival **`INT8 + Ridge`**, **`Certified INT8 + Sparse Ridge`**, **`LoRA`**, **`MoCL`**, **`Optimized PackNet`**, **`CBP`**, **`Experience Replay`**, **`Independent INT8 Specialists`**, **`CPRN w/o Recycling`**, and **`CPRN w/o Reuse`**) on recursive nonlinear streams up to **`4,096` tasks** across **`8, 16, 32, 64 KiB`** budgets; AND
> (b) become **progressively more sample-efficient** ($\ge 25\%$ fewer examples) as its certified library grows, while honestly reporting regimes (such as flat linear readouts) where simpler rivals (`INT8 + Ridge`) tie or match CPRN?

---

## 2. Pre-Registered Regimes & Falsification Protocol

1. **Regime A — Flat Linear Compositions (`1,024` tasks @ `8, 16, 32, 64 KiB`):**
   - Explicitly tests the auditor's `INT8 + Ridge` strength regime. Expected honest outcome: `INT8 + Ridge` and `Certified Ridge` are ultra-competitive here (`~20-36 B/task`) and may tie or outperform CPRN on purely flat linear tasks.
2. **Regime B — Recursive Nonlinear Depth 1→2→3→4 Compositions (`1,024` tasks @ `8, 16, 32, 64 KiB`, plus `4,096`-task scaling check @ `64 KiB`, 5 seeds ± 95% CI + blind seed `314159`):**
   - Falsification target: CPRN MUST beat the **strongest rival** (`INT8 + Ridge`, `Certified Ridge`, `LoRA`, `MoCL`, `PackNet`, `CBP`, `ER`, `Indep INT8`) by **$\ge 2.0\times$** useful solved tasks ($R^2 \ge 0.75$) at saturation, with **`0`** false certifications, **`0`** domain-inclusion escapes (Lean 4 Theorem 11), **`100%`** weight independence, and **`0`** tasks solved under the mandatory `0`-step Kill-Switch ablation.
3. **Regime C — Adversarial Mixed + Shuffled Order + Held-Out Unknown Generator Family (`log1p(exp)`, `x/(1+x^2)`, `arctan`, `25%` completely independent skills, random order, blind seed `314159`):**
   - Tests whether advantage survives when curriculum order is destroyed and the functional family was unseen during development.
4. **Regime D — Progressive Learning Acceleration + Clean-Process Subprocess Cold Reboot + Cross-Company Odoo Transfer:**
   - Measures exact `N_needed` to hit $R^2 \ge 0.85$ as `|K_t|` grows (`0 -> 10 -> 40 -> 100`), verifies `0.0` forgetting & continued post-reboot training inside a **fresh OS subprocess**, measures real RAM (`tracemalloc`) & wall-clock costs, and tests cross-company Odoo transfer (Company A → cold disk library → Company B).
