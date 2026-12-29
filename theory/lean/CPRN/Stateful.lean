/-!
# Bloque 4.3: All-Length Contractive Recurrent Invariant Theorem (Lean 4)

Machine-checked formal proof (zero `sorry`, standard axioms only) of the
all-length error bound for stateful contractive recurrent CPRN programs:

Let contraction factor be `rho = R / D < 1` (represented exactly with `R < D`
and `0 < D` to avoid floating-point rounding in the proof).
If `e 0 = 0` and for every step `t : Nat`,
    `D * e (t + 1) ≤ R * e t + D * delta`
then for EVERY sequence length `L : Nat` (arbitrarily long rollouts!):
    `(D - R) * e L ≤ D * delta`
i.e., `e L ≤ delta / (1 - rho)`.
-/

namespace CPRN

/-- Theorem (All-Length Geometric Series Contraction Invariant):
    Proved by induction on sequence length `L : Nat` for ALL `L >= 0`. -/
theorem contractive_all_length_bound
    (D R delta : Nat) (e : Nat → Nat)
    (h_contr : R < D)
    (h_zero : e 0 = 0)
    (h_step : ∀ t, D * e (t + 1) ≤ R * e t + D * delta) :
    ∀ L : Nat, (D - R) * e L ≤ D * delta := by
  intro L
  induction L with
  | zero =>
    simp [h_zero]
  | succ t ih =>
    have hs := h_step t
    -- Multiply hs by (D - R):
    -- (D - R) * (D * e (t+1)) ≤ (D - R) * (R * e t + D * delta)
    -- = R * ((D - R) * e t) + (D - R) * (D * delta)
    -- ≤ R * (D * delta) + (D - R) * (D * delta)   [by ih]
    -- = D * (D * delta)
    -- Cancel positive factor D > 0 to get (D - R) * e (t+1) ≤ D * delta!
    have hD_pos : 0 < D := by omega
    have h_mul_hs : (D - R) * (D * e (t + 1)) ≤ (D - R) * (R * e t + D * delta) :=
      Nat.mul_le_mul_left (D - R) hs
    have h_expand : (D - R) * (R * e t + D * delta) =
        R * ((D - R) * e t) + (D - R) * (D * delta) := by
      rw [Nat.mul_add]
      have hcomm : (D - R) * (R * e t) = R * ((D - R) * e t) := by
        rw [← Nat.mul_assoc, Nat.mul_comm (D - R) R, Nat.mul_assoc]
      rw [hcomm]
    have h_use_ih : R * ((D - R) * e t) + (D - R) * (D * delta) ≤
        R * (D * delta) + (D - R) * (D * delta) :=
      Nat.add_le_add_right (Nat.mul_le_mul_left R ih) _
    have h_combine : R * (D * delta) + (D - R) * (D * delta) = D * (D * delta) := by
      rw [← Nat.add_mul]
      have hsum : R + (D - R) = D := Nat.add_sub_of_le (Nat.le_of_lt h_contr)
      rw [hsum]
    have h_chain : D * ((D - R) * e (t + 1)) ≤ D * (D * delta) := by
      calc
        D * ((D - R) * e (t + 1))
            = (D - R) * (D * e (t + 1)) := by
                rw [← Nat.mul_assoc, Nat.mul_comm D (D - R), Nat.mul_assoc]
        _ ≤ (D - R) * (R * e t + D * delta) := h_mul_hs
        _ = R * ((D - R) * e t) + (D - R) * (D * delta) := h_expand
        _ ≤ R * (D * delta) + (D - R) * (D * delta) := h_use_ih
        _ = D * (D * delta) := h_combine
    exact Nat.le_of_mul_le_mul_left h_chain hD_pos

end CPRN
