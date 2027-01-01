import CPRN.ResidualSearch
/-!
Validation of a frozen menu. Enumeration is used only for the proof.
No finite sample authorizes deleting a network. The selected candidate
is a proposal for a new task, or none if no candidate passes.
-/
namespace CPRN.Selection

variable {α β : Type}

def draws (pool : List α) : Nat → List (List α)
  | 0 => [[]]
  | t+1 => pool.flatMap fun x => (draws pool t).map (x :: ·)

theorem rowCount (pool : List α) (t : Nat) :
    (draws pool t).length = pool.length ^ t := by
  induction t with
  | zero => simp [draws]
  | succ t ih =>
    rw [draws,Nat.pow_succ]
    generalize h : draws pool t = ys at *
    rw [← ih]
    clear h ih
    induction pool with
    | nil => simp
    | cons x xs step =>
      simp only [List.flatMap_cons,List.length_append,List.length_map,step,
        List.length_cons,Nat.mul_succ]
      omega

theorem prepend (p : α → Bool) (pool : List α) (ys : List (List α)) :
    (pool.flatMap fun x => ys.map (x :: ·)).countP (fun row => row.all p) =
      (ys.countP fun row => row.all p) * pool.countP p := by
  induction pool with
  | nil => simp
  | cons x xs ih =>
    rw [List.flatMap_cons,List.countP_append,ih,List.countP_map,List.countP_cons]
    cases h : p x <;> simp [Function.comp_def,h,Nat.mul_succ,Nat.add_comm]

theorem survival (p : α → Bool) (pool : List α) (t : Nat) :
    (draws pool t).countP (fun row => row.all p) = (pool.countP p)^t := by
  induction t with
  | zero => simp [draws]
  | succ t ih => rw [draws,prepend,ih,Nat.pow_succ]

def pick (test : β → α → Bool) (menu : List β) (row : List α) : Option β :=
  menu.find? fun c => row.all (test c)

def poor (test : β → α → Bool) (pool : List α) (q : Nat) : Option β → Bool
  | none => false
  | some c => decide (pool.countP (test c) ≤ q)

def unsafePick (test : β → α → Bool) (pool : List α) (q : Nat)
    (menu : List β) (row : List α) : Bool :=
  poor test pool q (pick test menu row)

theorem unionStep (u v w : α → Bool) (xs : List α)
    (h : ∀ x, u x = true → v x = true ∨ w x = true) :
    xs.countP u ≤ xs.countP v + xs.countP w := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.countP_cons]
    specialize h x
    split <;> split <;> split <;> grind

/-- Count rows yielding a bad proposal, even when every donor is wrong.
The denominator for uniform sampling with replacement is rowCount. -/
theorem selection (test : β → α → Bool) (pool : List α) (q t : Nat) (menu : List β) :
    (draws pool t).countP (unsafePick test pool q menu) ≤ menu.length * q^t := by
  induction menu with
  | nil => simp [unsafePick,poor,pick]
  | cons c cs ih =>
    let headBad := fun row : List α =>
      decide (pool.countP (test c) ≤ q) && row.all (test c)
    have one : (draws pool t).countP headBad ≤ q^t := by
      by_cases h : pool.countP (test c) ≤ q
      · simp only [headBad,decide_eq_true h,Bool.true_and,survival]
        exact Nat.pow_le_pow_left h t
      · simp [headBad,h]
    have bound := unionStep (unsafePick test pool q (c::cs)) headBad
      (unsafePick test pool q cs) (draws pool t) (by
        intro row
        cases e : row.all (test c) <;> simp [unsafePick,poor,pick,e,headBad] <;> grind)
    rw [List.length_cons,Nat.succ_mul]
    omega

theorem picked {test : β → α → Bool} {menu : List β} {row : List α} {c : β}
    (h : pick test menu row = some c) :
    c ∈ menu ∧ ∀ z ∈ row, test c z = true :=
  ⟨List.mem_of_find?_eq_some h,List.all_eq_true.mp (List.find?_some (p := fun b => row.all (test b)) h)⟩

theorem reject (test : β → α → Bool) (menu : List β) (row : List α) :
    pick test menu row = none ↔ ∀ c ∈ menu, ¬ row.all (test c) = true :=
  List.find?_eq_none

abbrev Example := Nat × Int
abbrev Candidate := Nat × Nat

structure Task where
  bytes : Archive.Bytes
  features : Nat → List Int
  amplitude : Int
  depth : Nat

def base (s : Task) (i x : Nat) : Int :=
  (Archive.query s.bytes i (s.features x)).getD 0

def train (s : Task) (labels : Nat → Int) (i : Nat) : Nat × Nat :=
  Search.learn (Search.bit (base s i) labels s.amplitude) 0 s.depth

def fit (s : Task) (labels : Nat → Int) : List Nat → List Candidate × Nat
  | [] => ([],0)
  | i::is =>
    let r := train s labels i
    let tail := fit s labels is
    ((i,r.1)::tail.1, r.2+tail.2)

def keys (s : Task) : List Nat :=
  match Archive.decode s.bytes with
  | none => []
  | some bank => List.range bank.length

def predict (s : Task) (c : Candidate) (x : Nat) :=
  Search.truth (base s c.1) s.amplitude c.2 x

def test (s : Task) (tol : Int) (c : Candidate) (z : Example) :=
  decide (-tol ≤ predict s c z.1 - z.2 ∧ predict s c z.1 - z.2 ≤ tol)

theorem calls (f : Nat → Bool) (start d : Nat) :
    (Search.learn f start d).2 = d := by
  induction d generalizing start with
  | zero => rfl
  | succ d ih => simp only [Search.learn,ih]

theorem plan (s : Task) (labels : Nat → Int) (ids : List Nat) :
    (fit s labels ids).1 = ids.map (fun i => (i,(train s labels i).1)) ∧
    (fit s labels ids).2 = ids.length * s.depth := by
  induction ids with
  | nil => simp [fit]
  | cons i is ih =>
    simp only [fit,ih.1,ih.2,train,calls,List.map_cons,List.length_cons,Nat.succ_mul]
    exact ⟨trivial,Nat.add_comm ..⟩

/-- Holdout entries are supplied once and shared. No holdout labels
are available to fit. The caller must implement independent sampling. -/
def propose (s : Task) (labels : Nat → Int) (tol : Int) (row : List Example) :
    Option Candidate × Nat :=
  let r := fit s labels (keys s)
  (pick (test s tol) r.1 row,r.2 + row.length)

theorem cost (s : Task) (labels : Nat → Int) (tol : Int) (row : List Example) :
    (propose s labels tol row).2 = (keys s).length * s.depth + row.length := by
  simp only [propose,(plan s labels (keys s)).2]

theorem provenance {s : Task} {labels : Nat → Int} {tol : Int} {row : List Example}
    {c : Candidate} (h : (propose s labels tol row).1 = some c) :
    c.1 ∈ keys s ∧ c.2 = (train s labels c.1).1 ∧ ∀ z ∈ row, test s tol c z = true := by
  have hp := picked (test := test s tol) (menu := (fit s labels (keys s)).1) (row := row) h
  rw [(plan ..).1] at hp
  obtain ⟨⟨i,hi,rfl⟩,ok⟩ := And.intro (List.mem_map.mp hp.1) hp.2
  exact ⟨hi,rfl,ok⟩

theorem risk (s : Task) (labels : Nat → Int) (tol : Int) (pool : List Example) (q t : Nat) :
    (draws pool t).countP (fun row =>
      poor (test s tol) pool q (propose s labels tol row).1) ≤
      (keys s).length * q^t := by
  have h := selection (test s tol) pool q t (fit s labels (keys s)).1
  rw [(plan ..).1,List.length_map] at h
  unfold propose
  simp only [(plan ..).1]
  exact h

/-- When at least one archived background is correct up to e, it yields
a candidate passing every validation check with tolerance e+l. The
first passing candidate need not have the same identity. -/
theorem coverage {s : Task} {labels b : Nat → Int} {i j : Nat} {e l : Int}
    (hi : i ∈ keys s) (cert : Search.close (base s i) b e)
    (noise : Search.close labels (Search.truth b s.amplitude j) l)
    (margin : 2*(e+l) < s.amplitude) (range : j < 2^s.depth)
    (row : List Example)
    (valid : ∀ z ∈ row, -l ≤ z.2 - Search.truth b s.amplitude j z.1 ∧
      z.2 - Search.truth b s.amplitude j z.1 ≤ l) :
    (propose s labels (e+l) row).1 ≠ none := by
  obtain ⟨eq,bound⟩ := Search.recovery cert noise margin range
  have found : (train s labels i).1 = j := congrArg Prod.fst eq
  intro no
  have fail := (reject (test s (e+l)) (fit s labels (keys s)).1 row).mp no
  apply fail (i,j)
  · rw [(plan ..).1]
    exact List.mem_map.mpr ⟨i,hi,by simp [found]⟩
  apply List.all_eq_true.mpr
  intro z hz
  have a := valid z hz
  have d := bound z.1
  rw [eq] at d
  apply decide_eq_true
  simp only [predict]
  dsimp only at d
  omega

structure Policy where
  size : Nat
  cutoff : Nat
  drawsNeeded : Nat
  denominator : Nat
  budget : Nat
  tolerance : Int

/-- Preflight is integer-only. A denominator of 1000 requests risk
at most 1/1000 for the joint event of proposing a poor candidate.
The budget counts requested labels, not CPU time. -/
def ready (s : Task) (p : Policy) : Bool :=
  let k := (keys s).length
  decide (0 < k ∧ 0 < p.drawsNeeded ∧ 0 ≤ p.tolerance ∧ 1 < p.denominator ∧
    p.cutoff < p.size ∧ k*s.depth + p.drawsNeeded ≤ p.budget ∧
    p.denominator * (k*p.cutoff^p.drawsNeeded) ≤ p.size^p.drawsNeeded)

def screen (s : Task) (p : Policy) (labels : Nat → Int) (row : List Example) :
    Option Candidate :=
  if ready s p && row.length == p.drawsNeeded then
    (propose s labels p.tolerance row).1
  else none

theorem budgeted {s : Task} {p : Policy} {labels : Nat → Int} {row : List Example}
    {c : Candidate} (h : screen s p labels row = some c) :
    (propose s labels p.tolerance row).2 ≤ p.budget ∧
    c.1 ∈ keys s ∧ c.2 = (train s labels c.1).1 ∧ ∀ z ∈ row, test s p.tolerance c z = true := by
  unfold screen at h
  split at h
  · rename_i ok
    simp [ready] at ok
    rw [cost]
    exact ⟨by omega,provenance h⟩
  · contradiction

theorem controlled (s : Task) (p : Policy) (labels : Nat → Int) (pool : List Example)
    (size : pool.length = p.size) :
    let rows := draws pool p.drawsNeeded
    p.denominator * rows.countP (fun row =>
      poor (test s p.tolerance) pool p.cutoff (screen s p labels row)) ≤ rows.length := by
  dsimp only
  rw [rowCount,size]
  cases hr : ready s p with
  | false => simp [screen,hr,poor]
  | true =>
    have h := risk s labels p.tolerance pool p.cutoff p.drawsNeeded
    have r := unionStep
      (fun row => poor (test s p.tolerance) pool p.cutoff (screen s p labels row))
      (fun row => poor (test s p.tolerance) pool p.cutoff (propose s labels p.tolerance row).1)
      (fun _ => false) (draws pool p.drawsNeeded) (by
        intro row
        cases hh : row.length == p.drawsNeeded <;> simp [screen,hr,hh,poor])
    simp only [List.countP_false] at r
    have b := Nat.mul_le_mul_left p.denominator (Nat.le_trans r h)
    apply Nat.le_trans b
    simp [ready] at hr
    exact hr.2.2.2.2.2.2

/-- The gate can admit a proposal when appropriate. For a finite,
uniform pool of 1024 rows, 52 failures is more than five percent. -/
def exampleTask : Task :=
  let bank : Archive.Bank := [128,138,148,158,168,178,188,198].map
    fun a => [([129],a)]
  ⟨Archive.encode bank,fun x => [x],5,10⟩

def policy : Policy := ⟨1024,972,173,1000,253,2⟩

theorem calibration :
    (keys exampleTask).length = 8 ∧
    ready exampleTask policy = true ∧
    ready exampleTask {policy with drawsNeeded := 172} = false ∧
    ready exampleTask {policy with budget := 252} = false ∧
    ready {exampleTask with bytes := [255]} policy = false ∧
    1000 * (8*972^172) > (1024:Nat)^172 ∧
    1000 * (8*972^173) ≤ (1024:Nat)^173 := by
  decide +kernel

def noisy (x : Nat) := Search.truth (fun _ => 60) 5 731 x + (if x%2=0 then 2 else -2)
def holdout : List Example := (List.range 173).map fun x => (x,noisy x)

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
theorem executable :
    screen exampleTask policy noisy holdout = some (6,731) ∧
    (propose exampleTask noisy 2 holdout).2 = 253 ∧
    screen exampleTask policy noisy holdout.tail = none ∧
    screen exampleTask policy noisy ((0,1000)::holdout.tail) = none ∧
    screen exampleTask policy (fun _ => 1000) (List.replicate 173 (0,1000)) = none := by
  decide +kernel

/-- For a bad menu the bound includes every proposal, so abstention
is frequent. This is not a conditional risk given a proposal. -/
theorem allPoor (s : Task) (p : Policy) (labels : Nat → Int) (pool : List Example)
    (size : pool.length = p.size)
    (bad : ∀ i ∈ keys s,
      pool.countP (test s p.tolerance (i,(train s labels i).1)) ≤ p.cutoff) :
    let rows := draws pool p.drawsNeeded
    p.denominator * rows.countP (fun row => (screen s p labels row).isSome) ≤ rows.length := by
  have eq : (fun row => (screen s p labels row).isSome) =
      fun row => poor (test s p.tolerance) pool p.cutoff (screen s p labels row) := by
    funext row
    cases h : screen s p labels row with
    | none => rfl
    | some c =>
      obtain ⟨_,hi,he,_⟩ := budgeted h
      have hh := bad c.1 hi
      rw [← he] at hh
      simp [poor,hh]
  rw [eq]
  exact controlled s p labels pool size

/-- An atypical holdout can miss an error. Repeating a single example
does not simulate independent draws. -/
theorem blindSpot :
    screen exampleTask policy noisy (List.replicate 173 (0,62)) = some (6,731) ∧
    test exampleTask 2 (6,731) (1,1000) = false := by
  decide +kernel
end CPRN.Selection
