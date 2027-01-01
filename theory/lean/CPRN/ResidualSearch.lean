import CPRN.TransferSystem
/-!
Unknown change point on top of a certified background. Exact worst-case
query count, uniform error propagation and a matching obstruction at the
noise boundary. Queries are chosen by the learner, not passive samples.
-/
namespace CPRN.Search

def jump (a : Int) (j x : Nat) : Int := if j ≤ x then a else 0
def truth (b : Nat → Int) (a : Int) (j x : Nat) := b x + jump a j x
def bit (prior label : Nat → Int) (a : Int) (x : Nat) : Bool :=
  decide (a < 2*(label x-prior x))

def close (f g : Nat → Int) (e : Int) :=
  ∀ x, -e ≤ f x - g x ∧ f x - g x ≤ e

theorem separate {b prior label : Nat → Int} {a e l : Int} {j : Nat}
    (cert : close prior b e) (noise : close label (truth b a j) l)
    (margin : 2*(e+l) < a) (x : Nat) :
    bit prior label a x = decide (j ≤ x) := by
  obtain ⟨hl,hu⟩ := cert x
  obtain ⟨ll,lu⟩ := noise x
  unfold truth jump at ll lu
  unfold bit
  by_cases h : j ≤ x
  · rw [ite_eq_left h] at ll lu
    exact decide_eq_true (by omega) |>.trans (decide_eq_true h).symm
  · rw [ite_eq_right h] at ll lu
    exact (decide_eq_false (by omega)).trans (decide_eq_false h).symm

/-- The second component counts label requests. -/
def learn (response : Nat → Bool) (start : Nat) : Nat → Nat × Nat
  | 0 => (start,0)
  | d+1 =>
    let mid := start + 2^d
    let child := learn response (if response (mid-1) then start else mid) d
    (child.1,child.2+1)

theorem exact_search (response : Nat → Bool) (start d j : Nat)
    (signal : ∀ x, response x = decide (j ≤ x))
    (lo : start ≤ j) (hi : j < start + 2^d) :
    learn response start d = (j,d) := by
  induction d generalizing start with
  | zero =>
    simp only [Nat.pow_zero] at hi
    have eq : start = j := by omega
    rw [eq]; rfl
  | succ d ih =>
    rw [Nat.pow_succ] at hi
    have pos : 0 < 2^d := Nat.pow_pos (by decide)
    simp only [learn,signal,decide_eq_true_eq]
    split
    · rw [ih start (by omega) (by omega)]
    · rw [ih (start+2^d) (by omega) (by omega)]

theorem recovery {b prior label : Nat → Int} {a e l : Int} {j d : Nat}
    (cert : close prior b e) (noise : close label (truth b a j) l)
    (margin : 2*(e+l) < a) (inRange : j < 2^d) :
    let res := learn (bit prior label a) 0 d
    res = (j,d) ∧ close (truth prior a res.1) (truth b a j) e := by
  have eq := exact_search _ 0 d j (separate cert noise margin)
    (by omega) (by simpa using inRange)
  dsimp only
  rw [eq]
  refine ⟨rfl, ?_⟩
  intro x
  have h := cert x
  simp only [truth]
  omega

/-- Any binary query strategy for all the thresholds needs at least d
queries in the worst case. The tree and its probes are otherwise arbitrary. -/
def predict (j : Nat) : Active.Plan → Nat
  | .emit i => i
  | .ask q no yes => if j ≤ q then predict j yes else predict j no

def depth : Active.Plan → Nat
  | .emit _ => 0
  | .ask _ no yes => max (depth no) (depth yes) + 1

theorem capacity (t : Active.Plan) (lo hi : Nat)
    (ok : ∀ j, lo ≤ j → j < hi → predict j t = j) :
    hi ≤ lo + 2^(depth t) := by
  induction t generalizing lo hi with
  | emit i =>
    simp only [depth,Nat.pow_zero]
    apply Classical.byContradiction
    intro h
    have a := ok lo (by omega) (by omega)
    have b := ok (lo+1) (by omega) (by omega)
    simp only [predict] at a b
    omega
  | ask q no yes ihN ihY =>
    have left := ihY lo (min hi (q+1)) (by
      intro j a b
      simpa [predict,show j ≤ q by omega] using ok j a (by omega))
    have right := ihN (max lo (q+1)) hi (by
      intro j a b
      simpa [predict,show ¬ j ≤ q by omega] using ok j (by omega) b)
    have a : 2^(depth no) ≤ 2^(max (depth no) (depth yes)) :=
      Nat.pow_le_pow_right (by decide) (by omega)
    have b : 2^(depth yes) ≤ 2^(max (depth no) (depth yes)) :=
      Nat.pow_le_pow_right (by decide) (by omega)
    simp only [depth,Nat.pow_succ]
    omega

theorem optimal (t : Active.Plan) (d : Nat)
    (ok : ∀ j, j < 2^d → predict j t = j) : d ≤ depth t := by
  have lim := capacity t 0 (2^d) (fun j _ => ok j)
  apply Classical.byContradiction
  intro bad
  have h : 2^(depth t+1) ≤ 2^d := Nat.pow_le_pow_right (by decide) (by omega)
  rw [Nat.pow_succ] at h
  have pos : 0 < 2^(depth t) := Nat.pow_pos (by decide)
  omega

/-- At the boundary the same prior and labels fit two different thresholds.
Background and measurement uncertainties can be adversarial. -/
theorem boundary (e l : Int) (he : 0 ≤ e) (hl : 0 ≤ l) :
    let p : Nat → Int := fun _ => 0
    let b₀ : Nat → Int := fun _ => -e
    let b₁ : Nat → Int := fun x => if x=0 then e else -e
    let a := 2*(e+l)
    let y : Nat → Int := fun x => if x=0 then e+l else -e+a
    close p b₀ e ∧ close p b₁ e ∧ close y (truth b₀ a 0) l ∧
      close y (truth b₁ a 1) l := by
  simp only [close,truth,jump]
  refine ⟨?_,?_,?_,?_⟩ <;> intro x <;> by_cases h : x=0 <;> simp [h] <;> grind

/-- The only persistent input used by the learner is the new archive.
Old networks can be erased before queries for the new task begin. -/
theorem from_archive {cap : Nat} {old : Archive.Bytes} {bank : Archive.Bank}
    (net : Archive.Net) (ok : Archive.decode old = some bank)
    (accepted : Archive.install cap old net ≠ old) (future : Archive.Bank)
    (feat : Nat → List Int) (label : Nat → Int) (a l : Int) (j d : Nat)
    (noise : close label (truth (fun x => Archive.eval (feat x) net) a j) l)
    (margin : 2*l < a) (inRange : j < 2^d) :
    let bs := Archive.ingest cap (Archive.install cap old net) future
    let prior := fun x => (Archive.query bs bank.length (feat x)).getD 0
    let res := learn (bit prior label a) 0 d
    bs.length ≤ cap ∧ res = (j,d) ∧
      ∀ x, truth prior a res.1 x = truth (fun i => Archive.eval (feat i) net) a j x := by
  have h := Archive.lifetime net ok accepted future [] 1 0 (by decide) (by decide)
  dsimp only
  have cert : close (fun x => (Archive.query
      (Archive.ingest cap (Archive.install cap old net) future) bank.length (feat x)).getD 0)
      (fun x => Archive.eval (feat x) net) 0 := by
    intro x
    simp [h.2.1]
  obtain ⟨eq,bound⟩ := recovery cert noise (by omega) inRange
  refine ⟨h.1,eq,?_⟩
  intro x
  have := bound x
  omega

theorem covering (qs : List Nat) (n : Nat) (all : ∀ i < n, i ∈ qs) :
    n ≤ qs.length := by
  induction n generalizing qs with
  | zero => omega
  | succ n ih =>
    have hn := all n (by omega)
    have h := ih (qs.erase n) (by
      intro i hi
      apply (List.mem_erase_of_ne (show i ≠ n by omega)).mpr
      exact all i (by omega))
    have pos : 0 < qs.length := List.length_pos_of_mem hn
    rw [List.length_erase_of_mem hn] at h
    omega

/-- Even a decoder with the exact background available needs every
boundary between adjacent thresholds if its queries are fixed up front. -/
theorem passive (qs : List Nat) (n : Nat) (b : Nat → Int) (a : Int)
    (decode : List Int → Nat)
    (ok : ∀ j ≤ n, decode (qs.map (truth b a j)) = j) :
    n ≤ qs.length := by
  apply covering
  intro i hi
  apply Classical.byContradiction
  intro missing
  have eq : qs.map (truth b a i) = qs.map (truth b a (i+1)) := by
    apply List.map_congr_left
    intro x hx
    have ne : x ≠ i := fun e => missing (e ▸ hx)
    unfold truth jump
    split <;> split <;> omega
  have l := ok i (by omega)
  rw [eq,ok (i+1) (by omega)] at l
  omega

/-- Explicit nonzero noise and an archive that can no longer admit a
second copy. Program zero survives and supplies the baseline. -/
theorem example1024 :
    learn (bit (fun x => (Archive.query Archive.archive 0 [x]).getD 0)
      (fun x => truth (fun _ => 1) 5 731 x + (if x%2=0 then 2 else -2)) 5)
      0 10 = (731,10) := by
  decide +kernel

/-- An empty transfer class cannot rescue the identification of arbitrary
labels. At a single unobserved point two arbitrary functions may differ. -/
theorem unknown_background (qs : List Nat) (x : Nat) (miss : x ∉ qs)
    (learner : List Int → Nat → Int) :
    ∃ b : Nat → Int, learner (qs.map b) x ≠ b x := by
  let a := fun _ : Nat => (0 : Int)
  let b := fun i : Nat => if i=x then (1 : Int) else 0
  have e : qs.map a = qs.map b := by
    apply List.map_congr_left
    intro i hi
    have h : i ≠ x := fun eq => miss (eq ▸ hi)
    simp [a,b,h]
  by_cases h : learner (qs.map a) x = 0
  · refine ⟨b,?_⟩
    rw [← e,h]
    simp [b]
  · exact ⟨a,h⟩
end CPRN.Search
