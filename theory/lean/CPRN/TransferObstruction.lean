/-!
# INV-64: observational obstruction to certified transfer.
Candidate formalization, NOT YET machine checked in this environment.
This is a necessary impossibility result, not a proof of superiority.
-/
namespace CPRN.INV64

/-- An observation-only deterministic learner cannot exactly recover two
distinct targets that produce identical observations. -/
theorem observation_obstruction {Target Observation : Type}
    (observe : Target → Observation) (learn : Observation → Target)
    (f g : Target) (hobs : observe f = observe g) (hne : f ≠ g) :
    ¬ (learn (observe f) = f ∧ learn (observe g) = g) := by
  intro h
  apply hne
  calc
    f = learn (observe f) := h.1.symm
    _ = learn (observe g) := congrArg learn hobs
    _ = g := h.2

/-- The same obstruction applies to deciding whether a task belongs to a
transfer family: two indistinguishable observations, one in and one out. -/
theorem membership_obstruction {Target Observation : Type}
    (observe : Target → Observation) (member : Target → Bool)
    (classify : Observation → Bool) (f g : Target)
    (hobs : observe f = observe g)
    (hmem : member f ≠ member g) :
    ¬ (classify (observe f) = member f ∧
       classify (observe g) = member g) := by
  intro h
  exact hmem (calc
    member f = classify (observe f) := h.1.symm
    _ = classify (observe g) := congrArg classify hobs
    _ = member g := h.2)

end CPRN.INV64
