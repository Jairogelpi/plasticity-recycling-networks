/-!
# INV-01.01: Consolidation Dividend and Storage Dominance Theorems (Lean 4)

Machine-checked formal proofs (zero `sorry`, standard axioms only) of:
1. Theorem 1 (`consolidation_dominates_packnet`): Strict total-storage dominance
   of CPRN over PackNet whenever amortized effective cost `b_eff < b_head` and `T > T*`.
2. Theorem 2 (`incompressible_counterexample`): Concrete witness where an
   incompressible program (`b_prog = 600 > b_head`) strictly worsens `B_total`.
3. `economic_controller_sound`: Accepting consolidation iff `b_eff < b_slot`
   guarantees a strictly positive net byte dividend.
-/

namespace CPRN

/-- Total storage bytes of PackNet after T tasks: shared + mask + T * b_head. -/
def B_packnet (B_shared B_mask b_head T : Nat) : Nat :=
  B_shared + B_mask + T * b_head

/-- Total storage bytes of CPRN after T consolidated tasks: core + enc + T * b_eff. -/
def B_cprn (B_core B_enc b_eff T : Nat) : Nat :=
  B_core + B_enc + T * b_eff

/-- Economic Controller decision rule (Theorem 2). -/
def economicApprove (b_slot b_eff : Nat) : Bool :=
  decide (b_eff < b_slot)

/-- Theorem 1 (Consolidation Dividend & Dominance):
    If marginal amortized cost b_eff < b_head and T * (b_head - b_eff) exceeds the
    initial base overhead difference, then CPRN strictly uses fewer total bytes than PackNet. -/
theorem consolidation_dominates_packnet
    (B_shared B_mask B_core B_enc b_head b_eff T : Nat)
    (h_rate : b_eff < b_head)
    (h_horizon : B_core + B_enc < B_shared + B_mask + T * (b_head - b_eff)) :
    B_cprn B_core B_enc b_eff T < B_packnet B_shared B_mask b_head T := by
  unfold B_cprn B_packnet
  have hmul : T * b_eff + T * (b_head - b_eff) = T * b_head := by
    rw [← Nat.mul_add]
    have hadd : b_eff + (b_head - b_eff) = b_head := Nat.add_sub_of_le (Nat.le_of_lt h_rate)
    rw [hadd]
  omega

/-- Corollary: Zero base overhead (or B_core + B_enc <= B_shared + B_mask) gives
    strict dominance for EVERY T >= 1 whenever b_eff < b_head. -/
theorem consolidation_dominates_from_task_one
    (B_shared B_mask B_core B_enc b_head b_eff T : Nat)
    (h_base : B_core + B_enc ≤ B_shared + B_mask)
    (h_rate : b_eff < b_head)
    (h_T : 1 ≤ T) :
    B_cprn B_core B_enc b_eff T < B_packnet B_shared B_mask b_head T := by
  apply consolidation_dominates_packnet B_shared B_mask B_core B_enc b_head b_eff T h_rate
  have h1 : 1 ≤ b_head - b_eff := by omega
  have hmul : 1 ≤ T * (b_head - b_eff) := by
    calc
      1 = 1 * 1 := by rfl
      _ ≤ T * (b_head - b_eff) := Nat.mul_le_mul h_T h1
  omega

/-- Theorem 2 (Constructive Counterexample — Incompressible Tasks):
    Calibrated on INV-00.02 (B_shared=3072, B_mask=768, b_head=516, B_core=2048, B_enc=576).
    If an incompressible program requires b_eff = 608 > 516, then at T = 100
    consolidating strictly WORSENS total storage (63424 > 55440). -/
theorem incompressible_counterexample :
    B_packnet 3072 768 516 100 < B_cprn 2048 576 608 100 := by
  decide

/-- Soundness of Economic Controller: approval implies strict net byte savings. -/
theorem economic_controller_sound (b_slot b_eff : Nat) :
    economicApprove b_slot b_eff = true → b_eff < b_slot ∧ 0 < b_slot - b_eff := by
  unfold economicApprove
  intro h
  have hlt : b_eff < b_slot := of_decide_eq_true h
  exact ⟨hlt, by omega⟩

end CPRN
