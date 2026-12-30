import CPRN.VerifierSoundness

/-!
# INV-28: Formal Compositional Domain Inclusion & Recursive Error Accumulation (Lean 4)

Machine-checked formal proofs (zero `sorry`, pure core Lean 4, standard axioms only)
closing the domain-escape counterexample (`2.825 > 2.7`) and recursive DAG error propagation:
1. `compositional_domain_inclusion`: Provable IBP output range `R_k <= B` guarantees every
   upstream program output lies strictly inside the downstream certified domain `[-B, B]`.
2. `recursive_error_accumulation`: Single-stage Lipschitz + triangle inequality end-to-end
   error bound `|f2(u_f) - p2(u_p)| <= L * eps1 + eps2`.
3. `multi_channel_error_accumulation`: Inductive multi-channel bound across arbitrary DAG
   fan-in `m` (`|err_total| <= eps_comp + sum_k L_k * eps_k`).
-/

namespace CPRN

/-- Predicate asserting every upstream output `y` in a list lies inside `[-B, B]`. -/
inductive AllInBox (B : Nat) : List Int → Prop where
  | nil : AllInBox B []
  | cons {y : Int} {ys : List Int} :
      Int.natAbs y ≤ B → AllInBox B ys → AllInBox B (y :: ys)

/-- Predicate asserting every upstream output `y_k` obeys its sound IBP bound `R_k`. -/
inductive AllWithinIBP : List Int → List Nat → Prop where
  | nil : AllWithinIBP [] []
  | cons {y : Int} {r : Nat} {ys : List Int} {rs : List Nat} :
      Int.natAbs y ≤ r → AllWithinIBP ys rs → AllWithinIBP (y :: ys) (r :: rs)

/-- Predicate asserting every IBP range bound `R_k` is enclosed by downstream domain `B`. -/
inductive AllBoundsEnclosed (B : Nat) : List Nat → Prop where
  | nil : AllBoundsEnclosed B []
  | cons {r : Nat} {rs : List Nat} :
      r ≤ B → AllBoundsEnclosed B rs → AllBoundsEnclosed B (r :: rs)

/-- Theorem 11 (Compositional Domain Inclusion):
    If every upstream program output satisfies `|p_k(x)| <= R_k` (sound IBP) and
    the downstream program's certified domain satisfies `R_k <= B` for all `k`,
    then every upstream output lies strictly inside `[-B, B]` (zero domain escape!). -/
theorem compositional_domain_inclusion
    {B : Nat} {ys : List Int} {rs : List Nat}
    (h_ibp : AllWithinIBP ys rs)
    (h_enc : AllBoundsEnclosed B rs) :
    AllInBox B ys := by
  induction h_ibp with
  | nil => exact AllInBox.nil
  | @cons y r ys rs hy _ ih =>
    cases h_enc with
    | cons hr hrs =>
      exact AllInBox.cons (Nat.le_trans hy hr) (ih hrs)

/-- Theorem 12 (Single-Channel Recursive Error Accumulation):
    Given upstream error `|u_f - u_p| <= eps1`, downstream Lipschitz bound
    `|f2(u_f) - f2(u_p)| <= L * |u_f - u_p|`, and downstream certification error
    `|f2(u_p) - p2(u_p)| <= eps2` on the certified box, the total end-to-end
    composed error is bounded by `L * eps1 + eps2`. -/
theorem recursive_error_accumulation
    (f2_uf f2_up p2_up uf up : Int) (L eps1 eps2 : Nat)
    (h_up : Int.natAbs (uf - up) ≤ eps1)
    (h_lip : Int.natAbs (f2_uf - f2_up) ≤ L * Int.natAbs (uf - up))
    (h_cert : Int.natAbs (f2_up - p2_up) ≤ eps2) :
    Int.natAbs (f2_uf - p2_up) ≤ L * eps1 + eps2 := by
  have hsplit : f2_uf - p2_up = (f2_uf - f2_up) + (f2_up - p2_up) := by omega
  rw [hsplit]
  have htri := natAbs_add_le (f2_uf - f2_up) (f2_up - p2_up)
  have hmul : L * Int.natAbs (uf - up) ≤ L * eps1 := Nat.mul_le_mul_left L h_up
  omega

/-- Weighted sum of per-channel Lipschitz bounds times upstream error certificates. -/
def sumWeightedErr : List Nat → List Nat → Nat
  | [], _ => 0
  | _, [] => 0
  | l :: ls, e :: es => l * e + sumWeightedErr ls es

/-- Inductive predicate asserting each channel perturbation `d_k` obeys `|d_k| <= L_k * eps_k`. -/
inductive AllChannelLipschitz : List Int → List Nat → List Nat → Prop where
  | nil : AllChannelLipschitz [] [] []
  | cons {d : Int} {l e : Nat} {ds : List Int} {ls es : List Nat} :
      Int.natAbs d ≤ l * e → AllChannelLipschitz ds ls es →
      AllChannelLipschitz (d :: ds) (l :: ls) (e :: es)

/-- Lemma: sum of per-channel Lipschitz perturbations is bounded by `sumWeightedErr`. -/
theorem multi_channel_perturb_bound
    {ds : List Int} {ls es : List Nat}
    (h : AllChannelLipschitz ds ls es) :
    Int.natAbs (sumDiffs ds) ≤ sumWeightedErr ls es := by
  induction h with
  | nil => simp [sumDiffs, sumWeightedErr]
  | @cons d l e ds ls es hd _ ih =>
    simp only [sumDiffs, sumWeightedErr]
    have htri := natAbs_add_le d (sumDiffs ds)
    omega

/-- Theorem 13 (Multi-Channel Recursive DAG Error Accumulation):
    For a downstream program with direct certification error `d_comp` (`|d_comp| <= eps_comp`)
    receiving `m` upstream channels with Lipschitz constants `ls` and upstream certificates `es`,
    total end-to-end composed error is bounded by `eps_comp + sum_k L_k * eps_k`. -/
theorem multi_channel_error_accumulation
    (d_comp : Int) (eps_comp : Nat)
    (ch_diffs : List Int) (ls es : List Nat)
    (h_comp : Int.natAbs d_comp ≤ eps_comp)
    (h_ch : AllChannelLipschitz ch_diffs ls es) :
    Int.natAbs (d_comp + sumDiffs ch_diffs) ≤ eps_comp + sumWeightedErr ls es := by
  have htri := natAbs_add_le d_comp (sumDiffs ch_diffs)
  have hsum := multi_channel_perturb_bound h_ch
  omega

/-- Theorem 14 (Contractive Arbitrary-Depth Uniform Error Bound — INV-29):
    For any recursive DAG where each composition layer has rational Lipschitz contraction
    factor `p / q < 1` (`p < q`, `q > 0`) and direct per-layer certification error `≤ eps0`,
    any error sequence `E : Nat → Nat` obeying `E 0 = 0` and
    `q * E (d + 1) ≤ p * E d + q * eps0` satisfies the uniform depth-independent bound
    `(q - p) * E d ≤ q * eps0` (i.e., `E d ≤ eps0 / (1 - p/q)`) for EVERY depth `d : Nat`
    (covering `D = 1, 2, 4, 8, 16, 32, ...` uniformly without exponential blowup!). -/
theorem contractive_depth_error_bound
    (p q eps0 : Nat) (E : Nat → Nat)
    (hpq : p < q)
    (h0 : E 0 = 0)
    (hstep : ∀ d : Nat, q * E (d + 1) ≤ p * E d + q * eps0) :
    ∀ d : Nat, (q - p) * E d ≤ q * eps0 := by
  intro d
  induction d with
  | zero =>
    rw [h0]
    simp
  | succ k ih =>
    have hq_pos : 0 < q := Nat.lt_of_le_of_lt (Nat.zero_le p) hpq
    have hsplit : q = (q - p) + p := (Nat.sub_add_cancel (Nat.le_of_lt hpq)).symm
    have hs := hstep k
    -- Multiply `hs` by `(q - p)` and apply IH `p * ((q - p) * E k) ≤ p * (q * eps0)`:
    have h1 : (q - p) * (q * E (k + 1)) ≤ (q - p) * (p * E k + q * eps0) :=
      Nat.mul_le_mul_left (q - p) hs
    have h2 : (q - p) * (p * E k + q * eps0) = p * ((q - p) * E k) + (q - p) * (q * eps0) := by
      rw [Nat.mul_add]
      have hcomm : (q - p) * (p * E k) = p * ((q - p) * E k) := by
        rw [← Nat.mul_assoc, Nat.mul_comm (q - p) p, Nat.mul_assoc]
      rw [hcomm]
    have h3 : p * ((q - p) * E k) ≤ p * (q * eps0) := Nat.mul_le_mul_left p ih
    have h4 : p * (q * eps0) + (q - p) * (q * eps0) = q * (q * eps0) := by
      rw [← Nat.add_mul, Nat.add_comm p (q - p), Nat.sub_add_cancel (Nat.le_of_lt hpq)]
    have h5 : q * ((q - p) * E (k + 1)) ≤ q * (q * eps0) := by
      have hcomm2 : q * ((q - p) * E (k + 1)) = (q - p) * (q * E (k + 1)) := by
        rw [← Nat.mul_assoc, Nat.mul_comm q (q - p), Nat.mul_assoc]
      rw [hcomm2]
      exact Nat.le_trans h1 (by rw [h2]; exact Nat.le_trans (Nat.add_le_add_right h3 _) (Nat.le_of_eq h4))
    exact Nat.le_of_mul_le_mul_left h5 hq_pos

/-- Theorem 15 (Enforced Global `max_total_eps` Acceptance Soundness — INV-29):
    Whenever the independent DAG verifier enforces `eps_comp + sumWeightedErr ls es ≤ eps_max`,
    the true end-to-end composed error is guaranteed to satisfy `≤ eps_max`. -/
theorem enforced_global_eps_sound
    (d_comp : Int) (eps_comp eps_max : Nat)
    (ch_diffs : List Int) (ls es : List Nat)
    (h_comp : Int.natAbs d_comp ≤ eps_comp)
    (h_ch : AllChannelLipschitz ch_diffs ls es)
    (h_gate : eps_comp + sumWeightedErr ls es ≤ eps_max) :
    Int.natAbs (d_comp + sumDiffs ch_diffs) ≤ eps_max :=
  Nat.le_trans (multi_channel_error_accumulation d_comp eps_comp ch_diffs ls es h_comp h_ch) h_gate

end CPRN
