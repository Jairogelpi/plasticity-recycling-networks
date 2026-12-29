import CPRN.NonInterference

/-!
# INV-04: Formal Soundness of Per-Unit 1-Lipschitz ReLU Verification (Lean 4)

Machine-checked formal proofs (zero `sorry`, pure core Lean 4, standard axioms only) of:
1. `reluInt_one_lipschitz`: Exact 1-Lipschitz property of ReLU.
2. `list_discrepancy_sound`: Triangle inequality over finite lists of hidden units.
3. `decomposed_verifier_sound`: If every unit's discrepancy is bounded by its per-unit
   certificate and `|db| + sum(bounds) <= eps`, then `|db + sum(diffs)| <= eps` universally.
-/

namespace CPRN

/-- Lemma 1: ReLU is 1-Lipschitz on all integers (and scaled fixed-point reals). -/
theorem reluInt_one_lipschitz (a b : Int) :
    Int.natAbs (reluInt a - reluInt b) ≤ Int.natAbs (a - b) := by
  unfold reluInt
  split <;> split <;> omega

/-- Triangle inequality for Int.natAbs. -/
theorem natAbs_add_le (a b : Int) :
    Int.natAbs (a + b) ≤ Int.natAbs a + Int.natAbs b := by
  omega

/-- Sum of integer discrepancies over a list of hidden units. -/
def sumDiffs : List Int → Int
  | [] => 0
  | d :: ds => d + sumDiffs ds

/-- Sum of natural-number per-unit verified upper bounds. -/
def sumBounds : List Nat → Nat
  | [] => 0
  | u :: us => u + sumBounds us

/-- Inductive predicate asserting each unit discrepancy `d` is bounded by `u`. -/
inductive AllUnitBounds : List Int → List Nat → Prop where
  | nil : AllUnitBounds [] []
  | cons {d : Int} {u : Nat} {ds : List Int} {us : List Nat} :
      Int.natAbs d ≤ u → AllUnitBounds ds us → AllUnitBounds (d :: ds) (u :: us)

/-- Inductive lemma: if every unit's discrepancy is bounded by its per-unit certificate,
    then the total discrepancy is bounded by the sum of per-unit certificates. -/
theorem list_discrepancy_sound {diffs : List Int} {bounds : List Nat}
    (h : AllUnitBounds diffs bounds) :
    Int.natAbs (sumDiffs diffs) ≤ sumBounds bounds := by
  induction h with
  | nil =>
    simp [sumDiffs, sumBounds]
  | @cons d u ds us hd _ ih =>
    simp only [sumDiffs, sumBounds]
    have htri := natAbs_add_le d (sumDiffs ds)
    omega

/-- Theorem (Soundness of CPRN Per-Unit Decomposed Formal Verifier):
    Given bias error `db`, per-unit errors `diffs`, per-unit certified bounds `bounds`,
    and target tolerance `eps`: if every unit satisfies `|d_i| <= u_i` and
    `|db| + sum(bounds) <= eps`, then `|db + sum(diffs)| <= eps`. -/
theorem decomposed_verifier_sound
    (db : Int) (diffs : List Int) (bounds : List Nat) (eps : Nat)
    (h_units : AllUnitBounds diffs bounds)
    (h_budget : Int.natAbs db + sumBounds bounds ≤ eps) :
    Int.natAbs (db + sumDiffs diffs) ≤ eps := by
  have h1 := natAbs_add_le db (sumDiffs diffs)
  have h2 := list_discrepancy_sound h_units
  omega

end CPRN
