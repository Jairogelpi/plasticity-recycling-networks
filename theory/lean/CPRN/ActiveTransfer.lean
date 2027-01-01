import Std
/-!
Budgeted active transfer. Each h is an identifiable hypothesis, not a feature
supplied at inference. The guide only affects budgets. No oracle for membership.
-/
namespace CPRN.Active
structure Problem where
  probes : List Nat
  answer : Nat → Nat → Bool
  price : Nat → Nat
  limit : Nat → Nat

inductive Plan where
  | emit (id : Nat)
  | ask (probe : Nat) (no yes : Plan)
  deriving Repr

def run (p : Problem) (oracle : Nat → Bool) (spent : Nat) : Plan → Nat × Nat
  | .emit i => (i, spent)
  | .ask q l r => if oracle q then run p oracle (spent + p.price q) r
                  else run p oracle (spent + p.price q) l

def legal (p : Problem) : Plan → Nat → Prop
  | .emit _, _ => True
  | .ask _ _ _, 0 => False
  | .ask q l r, n+1 => q ∈ p.probes ∧ legal p l n ∧ legal p r n

def valid (p : Problem) (hs : List Nat) (spent depth : Nat) (t : Plan) : Prop :=
  legal p t depth ∧ ∀ h ∈ hs, (run p (p.answer h) spent t).1 = h ∧
    (run p (p.answer h) spent t).2 ≤ p.limit h

def side (p : Problem) (hs : List Nat) (q : Nat) (b : Bool) :=
  hs.filter fun h => p.answer h q == b

theorem split_valid (p : Problem) (hs : List Nat) (s n q : Nat) (l r : Plan) :
    valid p hs s (n+1) (.ask q l r) ↔ q ∈ p.probes ∧
      valid p (side p hs q false) (s+p.price q) n l ∧
      valid p (side p hs q true) (s+p.price q) n r := by
  simp only [valid, legal, side, List.mem_filter, beq_iff_eq]
  constructor
  · rintro ⟨⟨hq, hl, hr⟩, ok⟩
    refine ⟨hq, ⟨hl, ?_⟩, hr, ?_⟩
    · rintro h ⟨hh, e⟩
      simpa [run, e] using ok h hh
    · rintro h ⟨hh, e⟩
      simpa [run, e] using ok h hh
  · rintro ⟨hq, ⟨hl, ol⟩, hr, orr⟩
    refine ⟨⟨hq, hl, hr⟩, ?_⟩
    intro h hh
    cases e : p.answer h q
    · simpa [run, e] using ol h ⟨hh, e⟩
    · simpa [run, e] using orr h ⟨hh, e⟩

def firstPlan (f : Nat → Option Plan) : List Nat → Option Plan
  | [] => none
  | q :: qs => match f q with
    | some t => some t
    | none => firstPlan f qs

theorem first_ok {f : Nat → Option Plan} {qs : List Nat} {t : Plan}
    (e : firstPlan f qs = some t) : ∃ q ∈ qs, f q = some t := by
  induction qs with
  | nil => simp [firstPlan] at e
  | cons q qs ih =>
    cases a : f q with
    | some u => exact ⟨q, by simp, by simpa [firstPlan, a] using e⟩
    | none =>
      obtain ⟨k,hk,h⟩ := ih (by simpa [firstPlan,a] using e)
      exact ⟨k, by simp [hk], h⟩

theorem first_none {f : Nat → Option Plan} {qs : List Nat}
    (e : firstPlan f qs = none) : ∀ q ∈ qs, f q = none := by
  induction qs with
  | nil => simp
  | cons q qs ih =>
    cases a : f q with
    | some u => simp [firstPlan,a] at e
    | none => simpa [a] using ih (by simpa [firstPlan,a] using e)

def one (p : Problem) (hs : List Nat) (s : Nat) : Option Plan :=
  if hs.all (fun h => h == hs.headD 0 && decide (s ≤ p.limit h)) then
    some (.emit (hs.headD 0)) else none

def join (q : Nat) (l r : Option Plan) : Option Plan :=
  match l, r with
  | some a, some b => some (.ask q a b)
  | _, _ => none

def solve (p : Problem) (hs : List Nat) (s : Nat) : Nat → Option Plan
  | 0 => one p hs s
  | n+1 => match one p hs s with
    | some t => some t
    | none => firstPlan (fun q => join q
        (solve p (side p hs q false) (s+p.price q) n)
        (solve p (side p hs q true) (s+p.price q) n)) p.probes

theorem one_ok {p : Problem} {hs : List Nat} {s n : Nat} {t : Plan}
    (e : one p hs s = some t) : valid p hs s n t := by
  unfold one at e
  split at e
  · rename_i h
    simp only [List.all_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    cases e
    exact ⟨by simp [legal], fun i hi => ⟨(h i hi).1.symm, (h i hi).2⟩⟩
  · contradiction

theorem one_needed {p : Problem} {hs : List Nat} {s n i : Nat}
    (v : valid p hs s n (.emit i)) : one p hs s ≠ none := by
  have ok := v.2
  simp only [run] at ok
  have h : ∀ j ∈ hs, j = hs.headD 0 ∧ s ≤ p.limit j := by
    cases hs with
    | nil => simp
    | cons a xs =>
      intro j hj
      exact ⟨(ok j hj).1.symm.trans (ok a (by simp)).1, (ok j hj).2⟩
  simpa [one, List.all_eq_true] using h

theorem sound {p : Problem} {hs : List Nat} {s n : Nat} {t : Plan}
    (e : solve p hs s n = some t) : valid p hs s n t := by
  induction n generalizing hs s t with
  | zero => exact one_ok e
  | succ n ih =>
    cases a : one p hs s with
    | some u =>
      have ue : u = t := by simpa [solve,a] using e
      exact one_ok (ue ▸ a)
    | none =>
      simp only [solve,a] at e
      obtain ⟨q,hq,h⟩ := first_ok e
      unfold join at h
      split at h
      · rename_i l r el er
        cases h
        exact (split_valid ..).mpr ⟨hq, ih el, ih er⟩
      · contradiction

theorem complete {p : Problem} {hs : List Nat} {s n : Nat} {t : Plan}
    (v : valid p hs s n t) : solve p hs s n ≠ none := by
  induction n generalizing hs s t with
  | zero =>
    cases t with
    | emit i => exact one_needed v
    | ask q l r => exact False.elim v.1
  | succ n ih =>
    intro e
    cases a : one p hs s with
    | some u => simp [solve,a] at e
    | none =>
      cases t with
      | emit i => exact one_needed v a
      | ask q l r =>
        obtain ⟨hq,vl,vr⟩ := (split_valid ..).mp v
        simp only [solve,a] at e
        have h := first_none e q hq
        have hl := ih vl
        have hr := ih vr
        cases aL : solve p (side p hs q false) (s+p.price q) n with
        | none => exact hl aL
        | some l =>
          cases aR : solve p (side p hs q true) (s+p.price q) n with
          | none => exact hr aR
          | some r => simp [aL,aR,join] at h

theorem infeasible_iff {p : Problem} {hs : List Nat} {s n : Nat} :
    solve p hs s n = none ↔ ∀ t, ¬ valid p hs s n t := by
  constructor
  · exact fun h _ v => complete v h
  · intro hn
    cases e : solve p hs s n with
    | none => rfl
    | some t => exact False.elim (hn t (sound e))

/-- The selected program inherits the target's entire contract, not just
agreement on queried points. This requires coverage of the target class. -/
theorem deploy {p : Problem} {hs : List Nat} {s n i : Nat} {t : Plan}
    {X Y : Type} (archive : Nat → X → Y) (contract : X → Y → Prop)
    (e : solve p hs s n = some t) (hi : i ∈ hs)
    (oracle : Nat → Bool) (faithful : oracle = p.answer i)
    (cert : ∀ x, contract x (archive i x)) :
    (run p oracle s t).2 ≤ p.limit i ∧
    ∀ x, contract x (archive (run p oracle s t).1 x) := by
  subst oracle
  obtain ⟨eq, bound⟩ := (sound e).2 i hi
  exact ⟨bound, eq.symm ▸ cert⟩

/-- Probe 0 tests agreement with the archived all-zero rule.
Probes 1 and 2 reveal bits. No membership bit is passed to the learner. -/
def demo (hot cold : Nat) : Problem where
  probes := [0,1,2]
  answer h q := if q == 0 then h == 0 else
    if q == 1 then h ≥ 2 else h % 2 == 1
  price _ := 1
  limit h := if h == 0 then hot else cold

def family := [0,1,2,3]

theorem tradeoff :
    (∃ t, valid (demo 1 3) family 0 3 t) ∧
    (∀ t, ¬ valid (demo 1 2) family 0 3 t) ∧
    (∃ t, valid (demo 2 2) family 0 2 t) := by
  refine ⟨⟨_,sound (p := demo 1 3) (hs := family) (s := 0) (n := 3)
    (t := .ask 0 (.ask 1 (.emit 1) (.ask 2 (.emit 2) (.emit 3))) (.emit 0)) ?_⟩,
    infeasible_iff.mp ?_, ⟨_,sound (p := demo 2 2) (hs := family) (s := 0) (n := 2)
    (t := .ask 1 (.ask 0 (.emit 1) (.emit 0)) (.ask 2 (.emit 2) (.emit 3))) ?_⟩⟩
  all_goals rfl

end CPRN.Active
