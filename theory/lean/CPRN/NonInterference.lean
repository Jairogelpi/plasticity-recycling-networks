/-!
# INV-01.02: Causal Non-Interference & Dense Superposition Counterexample (Lean 4)

Machine-checked formal proofs (zero `sorry`, standard axioms only) of:
1. Theorem 3 (`slot_isolated_non_interference`): Resetting an isolated slot `s`
   to ANY arbitrary new parameters `newSlot` produces ZERO change (`delta_g = 0`)
   on every remaining active task bound to `s' ≠ s`.
2. `registry_total_independence`: Wiping EVERY slot in `PlasticCore` leaves every
   certified standalone program in `K_t` bit-for-bit invariant.
3. Proposition 5 (`dense_superposition_counterexample`): Concrete witness of a
   shared dense ReLU neuron where resetting weights breaks a co-resident task.
-/

namespace CPRN

/-- Abstract slot-isolated PlasticCore: maps SlotId (Nat) to its disjoint parameter state. -/
abbrev PlasticCoreState (SlotParam : Type) := Nat → SlotParam

/-- Physically wipe & reinitialize ONLY slot `s` with arbitrary `newParam`. -/
def recycleSlot {SlotParam : Type} (core : PlasticCoreState SlotParam)
    (s : Nat) (newParam : SlotParam) : PlasticCoreState SlotParam :=
  fun id => if id = s then newParam else core id

/-- Evaluate an unconsolidated neural task bound to slot `ownerSlot`. -/
def evalBoundTask {SlotParam Input Output : Type}
    (evalSlot : SlotParam → Input → Output)
    (core : PlasticCoreState SlotParam)
    (ownerSlot : Nat) (x : Input) : Output :=
  evalSlot (core ownerSlot) x

/-- Theorem 3 (Exact Slot-Isolated Causal Non-Interference):
    For ANY other active task bound to `otherSlot ≠ s`, ANY arbitrary reset `newParam`,
    and ANY input `x`, recycling slot `s` causes IDENTICALLY ZERO interference. -/
theorem slot_isolated_non_interference
    {SlotParam Input Output : Type}
    (evalSlot : SlotParam → Input → Output)
    (core : PlasticCoreState SlotParam)
    (s otherSlot : Nat) (newParam : SlotParam) (x : Input)
    (h_disjoint : otherSlot ≠ s) :
    evalBoundTask evalSlot (recycleSlot core s newParam) otherSlot x =
    evalBoundTask evalSlot core otherSlot x := by
  unfold evalBoundTask recycleSlot
  simp [h_disjoint]

/-- Standalone certified program in K_t: depends ONLY on input `x`, never on PlasticCore. -/
structure CertifiedProg (Input Output : Type) where
  run : Input → Output

/-- System evaluation routing certified tasks to K_t independently of PlasticCore. -/
def evalCertified {SlotParam Input Output : Type}
    (_core : PlasticCoreState SlotParam)
    (prog : CertifiedProg Input Output) (x : Input) : Output :=
  prog.run x

/-- Theorem (Total Independence of K_t from PlasticCore):
    Replacing the ENTIRE PlasticCore with ANY wiped/randomized core leaves
    every certified program's output identically invariant. -/
theorem registry_total_independence
    {SlotParam Input Output : Type}
    (core wipedCore : PlasticCoreState SlotParam)
    (prog : CertifiedProg Input Output) (x : Input) :
    evalCertified wipedCore prog x = evalCertified core prog x := by
  rfl

/-- Integer ReLU helper for constructive superposition counterexample. -/
def reluInt (v : Int) : Int :=
  if v > 0 then v else 0

/-- Shared-neuron dense Task 2 output: c1 * ReLU(w1 * x + b1). -/
def denseTask2 (w1 b1 c1 x : Int) : Int :=
  c1 * reluInt (w1 * x + b1)

/-- Proposition 5 (Constructive Counterexample of Dense Superposition Barrier):
    If Task 2 shares neuron 1 (c1 = 2, w1 = 1, b1 = 0) and recycling Task 1 resets
    w1 from 1 to -1, then at x = -1 (inside [-1, 1]), Task 2 output jumps from 0 to 2. -/
theorem dense_superposition_counterexample :
    ∃ x : Int, -1 ≤ x ∧ x ≤ 1 ∧ denseTask2 1 0 2 x ≠ denseTask2 (-1) 0 2 x := by
  refine ⟨-1, by omega, by omega, ?_⟩
  decide

end CPRN
