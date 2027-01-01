import CPRN.ActiveTransfer

namespace CPRN.Active

/-- Kraft mass in units of 2^(-scale), with one unit per query.
The scale must dominate all declared limits for the lower bound. -/
def mass (p : Problem) (scale : Nat) (hs : List Nat) :=
  (hs.map fun h => 2^(scale-p.limit h)).sum

theorem partition_mass (p : Problem) (scale q : Nat) (hs : List Nat) :
    mass p scale hs = mass p scale (side p hs q false) +
      mass p scale (side p hs q true) := by
  induction hs with
  | nil => simp [mass,side]
  | cons h hs ih =>
    cases a : p.answer h q <;> simp [side,mass,a] at * <;> omega

theorem kraft {p : Problem} {hs : List Nat} {s n : Nat} {t : Plan}
    (unit : ∀ q ∈ p.probes, p.price q = 1) (distinct : hs.Nodup)
    (v : valid p hs s n t) (scale : Nat)
    (cap : ∀ h ∈ hs, p.limit h ≤ scale) :
    2^s * mass p scale hs ≤ 2^scale := by
  induction t generalizing hs s n with
  | emit i =>
    have hv := v.2
    simp only [run] at hv
    cases hs with
    | nil => simp [mass]
    | cons h hs =>
      have he := hv h (by simp)
      have bound := cap h (by simp)
      cases hs with
      | nil =>
        simp only [mass,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,Nat.add_zero,
          ← Nat.pow_add]
        exact Nat.pow_le_pow_right (by decide) (by omega)
      | cons j js =>
        have hj := hv j (by simp)
        have ne : h ≠ j := by
          intro e
          exact (List.nodup_cons.mp distinct).1 (by simp [e])
        omega
  | ask q l r il ir =>
    cases n with
    | zero => exact False.elim v.1
    | succ n =>
      obtain ⟨hq,vl,vr⟩ := (split_valid ..).mp v
      have nd (b : Bool) : (side p hs q b).Nodup :=
        distinct.sublist (List.filter_sublist)
      have bd (b : Bool) : ∀ h ∈ side p hs q b, p.limit h ≤ scale :=
        fun h hh => cap h (List.mem_filter.mp hh).1
      have a := il (nd false) vl (bd false)
      have b := ir (nd true) vr (bd true)
      rw [unit q hq,Nat.pow_succ,Nat.mul_right_comm] at a b
      rw [partition_mass p scale q hs,Nat.mul_add]
      omega

/-- No classifier identification plan can beat the information limit,
regardless of the maximum recursion depth used in the search. -/
theorem impossible {p : Problem} {hs : List Nat} (scale : Nat)
    (unit : ∀ q ∈ p.probes, p.price q = 1) (distinct : hs.Nodup)
    (cap : ∀ h ∈ hs, p.limit h ≤ scale)
    (over : 2^scale < mass p scale hs) (n : Nat) :
    solve p hs 0 n = none := by
  apply infeasible_iff.mpr
  intro t v
  have h := kraft unit distinct v scale cap
  simp at h
  omega

theorem demo_impossible (n : Nat) : solve (demo 1 2) family 0 n = none := by
  apply impossible 2
  · intro q _; rfl
  · decide
  · intro h _
    simp [demo]
    split <;> decide
  · decide

end CPRN.Active
