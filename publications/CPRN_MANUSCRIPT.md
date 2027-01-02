# Certified Plasticity-Recycling Networks: Reclaiming Active Neural Capacity via Formal Program Compilation and Causal Non-Interference

> **Aviso, 2027-01-02.** **Superseded manuscript, kept for the record. Do not cite its advantage claims.** An internal audit found unequal byte formats, defective or mislabelled baselines and omitted averages. The architecture was later closed with a negative result. Ver la [auditoría](../research/AUDITORIA_INV00_A_INV58.md) y la [síntesis](../research/SINTESIS_INV59_A_INV72.md).

**Project:** Certified Plasticity-Recycling Networks (CPRN)  
**Date:** 2026-12-29  
**Verification Artifacts:** Lean 4 (`v4.37.1`, 10 theorems, 0 `sorry`), Z3 SMT (`QF_LRA`), 22 automated pytest tests, 5 publication figures (`publications/figures/`).

---

## Abstract

Continual learning under a fixed resource budget is governed by the stability–plasticity dilemma: freezing parameter subsets prevents catastrophic forgetting at the cost of monotonic capacity exhaustion (e.g., PackNet, Soft-WSN), whereas resetting dormant neurons restores plasticity without preserving past skills (e.g., Continual Backpropagation, ReDo). Recent neuro-symbolic hybrids (e.g., NeSyBiCL) reset neural heads across tasks but discard learned neural mechanisms rather than compiling and formally certifying them. We introduce **Certified Plasticity-Recycling Networks (CPRN)**, a coupled dual-medium architecture $M_t = (N_{\theta_t}, K_t, R_t)$ that transforms active learned neural mechanisms into standalone symbolic programs $p \in K_t$, proves continuous-domain functional equivalence $\sup_{x \in D} |f_{\theta, S}(x) - p(x)| \le \varepsilon$ and causal non-interference ($\delta_g = 0$) before physically wiping and reinitializing the retired active weights, and composes certified programs to accelerate future learning. We formalize 10 core theorems in **Lean 4** (zero `sorry`, standard axioms only), including total-storage dominance, exact slot-isolated non-interference, per-unit 1-Lipschitz verifier soundness, and an all-length contractive recurrent invariant. Under strict byte-level total-storage accounting ($B_{\text{total}}$) across 20, 50, and 100 sequential rotated continuous-algorithmic tasks (plus a blind held-out seed), Factorized CPRN solves **100/100** tasks ($R^2 = 0.9832$, **0.000** forgetting even after zeroing the entire neural core) in **18.1 KB** total—**3.06× less storage** and **3.92× more solved tasks per kilobyte** than PackNet (`78/100`, `55.4 KB`), while achieving **8.6×–13.0×** FLOP reduction and **0% false acceptances** on adversarial negative controls. Across four application benchmarks (scientific law discovery, edge robotics, auditable Odoo rules, and open-weight MLP/agent consolidation), CPRN achieves **4.0×–4.7×** storage compression over PackNet while transparently characterizing where existing optimizations (prompt caching, vLLM) still dominate on pure compute.

---

## 1. Introduction & Scientific Question

Can a neural architecture progressively expand its acquired capabilities under a comparable total resource budget by automatically compiling learned mechanisms into standalone, mathematically certified programs and recycling the freed active neural capacity for new learning?

Existing paradigms address fragments of this loop without closing it:
- **Subnetwork freezing** (PackNet [Mallya & Lazebnik, 2018](https://arxiv.org/abs/1711.05769v2); Soft-WSN [Kang et al., 2023](https://arxiv.org/abs/2303.14962v1)) achieves zero forgetting but saturates free weights monotonically and incurs linear per-task head/mask storage growth.
- **Dormant neuron recycling** (Continual Backprop [Dohare et al., *Nature* 2024](https://doi.org/10.1038/s41586-024-07711-7); ReDo [Sokar et al., 2023](https://arxiv.org/abs/2302.12902v2); SNR [Farias & Jozefiak, 2024](https://arxiv.org/abs/2410.20098v3)) restores plasticity only on *inactive* units without conserving past tasks.
- **Neuro-symbolic continual learning & library learning** (HOUDINI [Valkov et al., 2018](https://arxiv.org/abs/1804.00218v2); DreamCoder [Ellis et al., 2020](https://arxiv.org/abs/2006.08381v1); Neurocoder [Le & Venkatesh, 2022](https://arxiv.org/abs/2009.11443v1); DreamDecompiler [Palmarini, Lucas & Siddharth, ICML 2024](https://arxiv.org/abs/2306.07856v3); NeSyBiCL [Banayeeanzade & Rostami, 2025](https://arxiv.org/abs/2503.12635v1)) either store neural weights, require pre-defined DSLs/detectors, or discard the learned neural head without formal equivalence verification.
- **Formal mechanistic interpretability** (Hadad, Katz & Bassan, [ICLR 2026](https://arxiv.org/abs/2602.16823v1); Ladner & Althoff, [2026](https://arxiv.org/abs/2609.15533v1)) demonstrates that empirical replacements fail catastrophically under minor perturbations (up to $-95\%$ top-20 feature overlap) and that verification-aware training tightens certified bounds ($\approx -90\%$), yet targets static post-hoc auditing rather than continual active-weight recycling.

---

## 2. Formal Foundations (Machine-Checked in Lean 4)

All 10 foundational theorems are formally proved in `theory/lean/` (`leanprover/lean4:v4.37.1`, verified via `lake build` and `#print axioms` with **zero `sorryAx`**):

| Lean 4 Theorem | File | Mathematical Guarantee |
|---|---|---|
| `CPRN.consolidation_dominates_packnet` | `CPRN/Dividend.lean` | Strict total-storage dominance $B_{\text{CPRN}}(T) < B_{\text{PackNet}}(T)$ iff amortized cost $b_{\text{eff}} < b_{\text{head}}$ for $T > T^*$. |
| `CPRN.incompressible_counterexample` | `CPRN/Dividend.lean` | Constructive proof (0 axioms) that consolidating incompressible tasks ($b_{\text{eff}} = 608 > 516$) strictly worsens $B_{\text{total}}$ (`63,424 > 55,440`). |
| `CPRN.economic_controller_sound` | `CPRN/Dividend.lean` | Approving consolidation iff $b_{\text{eff}} < b_{\text{slot}}$ guarantees a strict positive net byte dividend. |
| `CPRN.slot_isolated_non_interference` | `CPRN/NonInterference.lean` | Recycling an isolated slot $s$ to **any** arbitrary parameter state causes $\delta_g \equiv 0$ interference on all remaining active tasks $s' \neq s$. |
| `CPRN.registry_total_independence` | `CPRN/NonInterference.lean` | Wiping the entire `PlasticCore` leaves every certified program $p \in K_t$ bit-for-bit invariant (0 axioms). |
| `CPRN.dense_superposition_counterexample` | `CPRN/NonInterference.lean` | Constructive witness ($x = -1 \in [-1, 1]$) proving weight reset breaks co-resident tasks in dense shared-neuron MLPs. |
| `CPRN.reluInt_one_lipschitz` & `decomposed_verifier_sound` | `CPRN/VerifierSoundness.lean` | Soundness of per-unit 1-Lipschitz ReLU verification + triangle inequality over continuous domains. |
| `CPRN.contractive_all_length_bound` | `CPRN/Stateful.lean` | Induction over **all sequence lengths $L \in \mathbb{N}$**: if $\rho = R/D < 1$ and one-step error $\le \delta$, then $(D-R)e(L) \le D\delta$ for every $L \ge 0$. |
| `CPRN.cprn_plasticity_conserved` | `CPRN/Plasticity.lean` | Free plastic slots remain strictly conserved at $K_{\text{slots}}$ across arbitrarily many certified consolidate-and-recycle cycles. |

---

## 3. Architecture & Consolidation-Oriented Learning

CPRN couples 10 modular components (`architecture/`): a slot-isolated `PlasticCore`, exact continuous-domain `MechanismDiscovery`, `InterfaceLearner`, `FactorizedKnowledgeCompiler` (combining SVD shared-basis dictionary + per-neuron symmetric `int8` scale quantization), dual sound `FormalVerifier` (1-Lipschitz bound + exact per-unit Z3 `QF_LRA` SMT solver + causal non-interference check), `EconomicController`, immutable `KnowledgeRegistry` ($K_t$), domain-guarded `KnowledgeRouter` ($R_t$), atomic `PlasticityRecycler`, and `CompositionalLearner`.

During training (`INV-10`), `PlasticCore` ramps a consolidation-oriented objective after initial discovery:
$$\mathcal{L}(\theta) = \mathcal{L}_{\text{tarea}}(\theta) + \lambda_1 C_{\text{ejecución}}(\text{group-L1}) + \lambda_2 C_{\text{descripción}}(\text{L1 } W_1) + \lambda_3 C_{\text{consolidación}}(\text{interval smoothness})$$

![Fase III Preregistered Ablation](figures/fig1_fase3_ablation.png)

In our preregistered Fase III ablation (`20` tasks, `4` physical slots), `CPRN_NoRecycle` exhausts at `4/20` tasks ($R^2 = -0.601$), whereas `CPRN_Full` solves **20/20** ($R^2 = 0.988$, `0.000` forgetting after full `PlasticCore` wipe) while consolidation-oriented regularization cuts mean compiled program size by **$-32.5\%$** (`345.2 B` vs `511.7 B`) and verification time by **$-36.6\%$** (`7.23 s` vs `11.41 s`) with slightly higher accuracy.

---

## 4. Main Experimental Results (20, 50, 100 Tasks & Blind Evaluation)

![SOTA Scaling Across 20, 50, and 100 Tasks](figures/fig2_sota_scaling_20_50_100.png)

| System | $N=20$ Solved / Bytes | $N=50$ Solved / Bytes | $N=100$ Solved / Bytes | $N=100$ $R^2$ / Forget | Blind $N=50$ (`seed=7777`) |
|---|---|---|---|---|---|
| Dense Sequential Adam | `1/20` (`3.5 KB`) | — | — | `-5.756` / `6.712` (@20) | — |
| ReDo (Dormant Reset) | `1/20` (`3.5 KB`) | — | — | `-5.787` / `6.747` (@20) | — |
| Direct Symbolic Raw (OMP) | `4/20` (`0.9 KB`) | `9/50` (`2.2 KB`) | `17/100` (`4.4 KB`) | `0.739` / `0.000` | `16/50` (`2.2 KB`) |
| Soft-WSN (Huffman Masks) | `6/20` (`14.8 KB`) | `14/50` (`32.6 KB`) | `41/100` (`62.1 KB`) | `0.674` / `0.182` | `12/50` (`32.6 KB`) |
| PackNet (Frozen + Heads) | `20/20` (`13.8 KB`) | `44/50` (`28.9 KB`) | `78/100` (`54.1 KB`) | `0.839` / `0.000` | `46/50` (`28.9 KB`) |
| CPRN Base (Sparse f16) | `20/20` (`8.4 KB`) | `50/50` (`18.7 KB`) | `100/100` (`35.5 KB`) | `0.984` / `0.000` | `50/50` (`17.4 KB`) |
| **CPRN Factorized (SVD+int8)** | **`20/20` (`5.8 KB`)** | **`50/50` (`10.2 KB`)** | **`100/100` (`17.7 KB`)** | **`0.983` / `0.000`** | **`50/50` (`10.1 KB`, $R^2=0.988$)** |

At $N=100$, **Factorized CPRN** achieves **3.06× less total storage** than PackNet (`18,115 B` vs `55,440 B`), **3.51× less** than Soft-WSN (`63,640 B`), and **3.92× more solved tasks per kilobyte** (`5.65/KB` vs `1.44/KB`). Under mixed non-consolidable stress (`2` forced incompressible tasks in a `20`-task stream on `4` slots), CPRN retains both incompressible tasks safely in 2 neural slots ($R^2 = 0.996$) while recycling the other 2 slots across all 18 structured tasks (`20/20`, $R^2 = 0.9907$).

---

## 5. Formal Verification Soundness: Adversarial & Stateful All-Length Tests

![Adversarial Corners & Stateful All-Length Certification](figures/fig3_adversarial_and_stateful.png)

- **Negative Controls (`INV-04`):** 0% false acceptances across all verified violating negative controls.
- **Adversarial Corners (`INV-18`):** Across 2,000 extreme corners of $[-1, 1]^{12}$, CPRN's worst empirical error is **`0.0174`** (strictly inside its formal Z3 bound `0.0326 <= 0.10`), while unverified empirical distillation suffers **`3.1138`** error ($> 31\times$ above $\varepsilon$) and is rejected by our verifier. Out-of-domain inputs ($x \notin [-1, 1]^{12}$) are blocked by the router contract guard.
- **Stateful Contractive Recurrent CPRN (Bloque 4.3):** 4 sequential dynamical filters trained in **one single reused slot** (`132 B`) compile to `72 B` standalone programs certified for **every length $L \ge 1$** (`rho = 0.825`). Evaluated on rollouts **15× longer than training ($L=300$)**, empirical max errors (`0.00003–0.00024`) stay strictly inside the Lean-proved all-length bounds (`0.0020–0.0046`), with `0.000` degradation after wiping the neural slot.

---

## 6. Fase V Real-World Application Benchmarks & Honest Economic Frontier

![Fase V Real-World Applications](figures/fig4_fase5_applications.png)

| Application | Result After Full Core Wipe | Storage vs PackNet | Speedup / Export |
|---|---|---|---|
| **INV-23 Scientific Laws** (12 physical laws) | **`12/12`**, $R^2 = 0.9901$, `4/4` composed | `1,526 B` vs `6,096 B` (**4.00×**) | Beats Direct Symbolic (`9/12`, `0.9179`) |
| **INV-22 Edge Robotics** (15 control policies) | **`15/15`**, $R^2 = 0.9785$, `11` composed | `1,539 B` vs `7,260 B` (**4.72×**) | **`11.29×` FLOPs**, **`9.46×` real wall-clock** (`0.73 ms` vs `6.93 ms` / 10k steps) |
| **INV-24 Odoo ERP Rules** (10 business rules) | **`10/10` Z3-certified**, $R^2 = 0.9941$ | `1,523 B` total | Exported standalone Python `odoo_exported_rules.py` (max diff `4.8e-07`) |
| **INV-20/21 Open-Weight MLP / Agents** (20 skills) | **`20/20`**, $R^2 = 0.9898$, `5` composed | `5,739 B` total | **`13.01×` consolidated FLOPs**; beats vLLM $2.2\times$ iff $f \ge 0.65$ (`1.85×` at $f=0.85$) |

![Honest Amdahl Economic Frontier](figures/fig5_amdahl_utility_frontier.png)

---

## 7. Limitations & Conclusions

1. **Incompressibility bound (`Counting.lean` & Theorem 2):** CPRN yields gains strictly on structured/compressible or compositional task families; random high-entropy functions cannot be compressed beyond Kolmogorov limits and must remain in neural slots.
2. **Modular design requirement (Proposition 5):** Safe active-weight recycling requires slot-isolated or weakly coupled architectures; unregularized dense superposition breaks co-resident tasks upon weight reset.
3. **Production economics (`INV-00.04`):** On generic LLM chat traffic ($f < 65\%$–$80\%$), prompt caching and vLLM speculative decoding already win on pure compute. CPRN's strongest real-world advantages lie in **fixed-budget lifelong capability accumulation, formal auditability, scientific law discovery, edge robotics, and structured high-repetition workloads**.
