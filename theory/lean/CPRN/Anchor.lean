import CPRN.Selection
/-! One shared query at the last possible change point. Unknown identity,
unknown threshold. Ambiguity is a reason to abstain, not to guess. -/
namespace CPRN.Anchor
open CPRN.Selection

def last (s : Task) := 2^s.depth - 1
def plausible (s : Task) (tol y : Int) (i : Nat) :=
  decide (-tol ≤ y - (base s i (last s) + s.amplitude) ∧
    y - (base s i (last s) + s.amplitude) ≤ tol)

def unique (f : Nat → Bool) (ids : List Nat) : Option Nat := do
  let i ← ids.find? f
  if ids.all (fun k => !f k || k == i) then some i else none

theorem iffUnique (f : Nat → Bool) (ids : List Nat) (i : Nat) :
    unique f ids = some i ↔ i ∈ ids ∧ f i = true ∧ ∀ k ∈ ids, f k = true → k = i := by
  cases h : ids.find? f with
  | none =>
    have no := List.find?_eq_none.mp h
    simp [unique,h]
    grind
  | some a =>
    have mem := List.mem_of_find?_eq_some h
    have ok := List.find?_some h
    simp [unique,h,List.all_eq_true]
    grind

def locate (s : Task) (tol : Int) (labels : Nat → Int) :=
  let y := labels (last s)
  unique (plausible s tol y) (keys s)

/-- Donors need separation only at one observable input, and only from
the true donor. The executable itself does not need its identity. -/
def apart (s : Task) (tol : Int) (i : Nat) :=
  ∀ k ∈ keys s, k ≠ i →
    base s k (last s) - base s i (last s) > 2*tol ∨
    base s i (last s) - base s k (last s) > 2*tol

theorem identify {s : Task} {labels b : Nat → Int} {i j : Nat} {e l : Int}
    (hi : i ∈ keys s) (cert : Search.close (base s i) b e)
    (noise : Search.close labels (Search.truth b s.amplitude j) l)
    (range : j < 2^s.depth) (gap : apart s (e+l) i) :
    locate s (e+l) labels = some i := by
  have h := cert (last s)
  have n := noise (last s)
  have le : j ≤ last s := by unfold last; omega
  simp only [Search.truth,Search.jump,ite_eq_left le] at n
  apply (iffUnique ..).mpr
  refine ⟨hi,decide_eq_true (by omega),?_⟩
  intro k hk hk'
  by_cases same : k=i
  · exact same
  have g := gap k hk same
  unfold plausible at hk'
  have := of_decide_eq_true hk'
  omega

/-- Count a single shared label even when every donor is rejected. -/
def acquire (s : Task) (tol : Int) (labels : Nat → Int) : List Candidate × Nat :=
  match locate s tol labels with
  | none => ([],1)
  | some i =>
    let r := train s labels i
    ([(i,r.1)],1+r.2)

theorem acquisition {s : Task} {labels b : Nat → Int} {i j : Nat} {e l : Int}
    (hi : i ∈ keys s) (cert : Search.close (base s i) b e)
    (noise : Search.close labels (Search.truth b s.amplitude j) l)
    (range : j < 2^s.depth) (gap : apart s (e+l) i)
    (margin : 2*(e+l) < s.amplitude) :
    acquire s (e+l) labels = ([(i,j)],1+s.depth) ∧
    Search.close (predict s (i,j)) (Search.truth b s.amplitude j) e := by
  have id := identify hi cert noise range gap
  obtain ⟨eq,bound⟩ := Search.recovery cert noise margin range
  rw [eq] at bound
  exact ⟨by simp [acquire,id,train,eq],bound⟩

def permits (s : Task) (p : Policy) : Bool :=
  decide (0 < p.drawsNeeded ∧ 0 ≤ p.tolerance ∧ 1 < p.denominator ∧
    p.cutoff < p.size ∧ 1+s.depth + p.drawsNeeded ≤ p.budget ∧
    p.denominator * p.cutoff^p.drawsNeeded ≤ p.size^p.drawsNeeded)

/-- The policy and acquisition must be frozen before seeing the row.
There is no second attempt with this same holdout. -/
def run (s : Task) (p : Policy) (labels : Nat → Int) (row : List Example) :
    Option Candidate :=
  if permits s p && row.length == p.drawsNeeded then
    pick (test s p.tolerance) (acquire s p.tolerance labels).1 row
  else none

theorem limits (s : Task) (p : Policy) (labels : Nat → Int) :
    let r := acquire s p.tolerance labels
    r.1.length ≤ 1 ∧ r.2 ≤ 1 + s.depth := by
  unfold acquire
  split <;> simp [train,calls]

theorem within {s : Task} {p : Policy} {labels : Nat → Int} {row : List Example}
    {c : Candidate} (h : run s p labels row = some c) :
    (acquire s p.tolerance labels).2 + row.length ≤ p.budget ∧
    locate s p.tolerance labels = some c.1 ∧
    c.2 = (train s labels c.1).1 ∧ ∀ z ∈ row, test s p.tolerance c z = true := by
  unfold run at h
  split at h
  · rename_i ok
    simp [permits] at ok
    have le := (limits s p labels).2
    have hp := picked (test := test s p.tolerance)
      (menu := (acquire s p.tolerance labels).1) (row := row) h
    refine ⟨by omega,?_,?_,hp.2⟩ <;>
      cases hh : locate s p.tolerance labels <;> simp [acquire,hh] at hp <;> simp [hp.1]
  · contradiction

/-- No margin, correct donor, or even a change-point model is needed
for the statistical bound on a proposal's observable performance. -/
theorem controlled (s : Task) (p : Policy) (labels : Nat → Int) (pool : List Example)
    (size : pool.length = p.size) :
    let rows := draws pool p.drawsNeeded
    p.denominator * rows.countP (fun row =>
      poor (test s p.tolerance) pool p.cutoff (run s p labels row)) ≤ rows.length := by
  dsimp only
  rw [rowCount,size]
  cases hr : permits s p with
  | false => simp [run,hr,poor]
  | true =>
    let menu := (acquire s p.tolerance labels).1
    have h := selection (test s p.tolerance) pool p.cutoff p.drawsNeeded menu
    have r := unionStep
      (fun row => poor (test s p.tolerance) pool p.cutoff (run s p labels row))
      (unsafePick (test s p.tolerance) pool p.cutoff menu)
      (fun _ => false) (draws pool p.drawsNeeded) (by
        intro row
        cases hh : row.length == p.drawsNeeded <;> simp [run,hr,hh,poor,unsafePick,menu])
    simp only [List.countP_false] at r
    have lim := Nat.mul_le_mul_right (p.cutoff ^ p.drawsNeeded) (limits s p labels).1
    rw [Nat.one_mul] at lim
    apply Nat.le_trans (Nat.mul_le_mul_left p.denominator (Nat.le_trans r (Nat.le_trans h lim)))
    simp [permits] at hr
    exact hr.2.2.2.2.2

theorem endToEnd {s : Task} {p : Policy} {labels b : Nat → Int} {i j : Nat} {e l : Int}
    (hi : i ∈ keys s) (cert : Search.close (base s i) b e)
    (noise : Search.close labels (Search.truth b s.amplitude j) l)
    (range : j < 2^s.depth) (gap : apart s (e+l) i)
    (margin : 2*(e+l) < s.amplitude)
    (ok : permits s p = true) (tolerance : p.tolerance = e+l)
    (row : List Example) (len : row.length = p.drawsNeeded)
    (valid : ∀ z ∈ row, -l ≤ z.2 - Search.truth b s.amplitude j z.1 ∧
      z.2 - Search.truth b s.amplitude j z.1 ≤ l) :
    run s p labels row = some (i,j) ∧
    (acquire s p.tolerance labels).2 + row.length = 1+s.depth+p.drawsNeeded ∧
    1+s.depth+p.drawsNeeded ≤ p.budget ∧
    Search.close (predict s (i,j)) (Search.truth b s.amplitude j) e := by
  obtain ⟨eq,bound⟩ := acquisition hi cert noise range gap margin
  have good : row.all (test s (e+l) (i,j)) = true := by
    apply List.all_eq_true.mpr
    intro z hz
    have d := bound z.1
    have v := valid z hz
    apply decide_eq_true
    omega
  refine ⟨?_,?_,?_,bound⟩
  · simp [run,ok,len,tolerance,eq,pick,good]
  · rw [tolerance,eq,len]
  · simp [permits] at ok
    exact ok.2.2.2.2.1

def leanPolicy : Policy := {policy with drawsNeeded := 133, budget := 144}
def ambiguous : Task :=
  {exampleTask with bytes := Archive.encode [[([129],188)],[([129],187)]]}

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
theorem exampleRun :
    permits exampleTask leanPolicy = true ∧
    permits exampleTask {leanPolicy with drawsNeeded := 132} = false ∧
    permits exampleTask {leanPolicy with budget := 143} = false ∧
    acquire exampleTask 2 noisy = ([(6,731)],11) ∧
    run exampleTask leanPolicy noisy (holdout.take 133) = some (6,731) ∧
    plausible ambiguous 2 (noisy 1023) 0 = true ∧ plausible ambiguous 2 (noisy 1023) 1 = true ∧
    acquire ambiguous 2 noisy = ([],1) ∧
    acquire exampleTask 2 (fun _ => 1000) = ([],1) ∧
    run exampleTask leanPolicy noisy (List.replicate 133 (0,1000)) = none := by
  decide +kernel
end CPRN.Anchor
