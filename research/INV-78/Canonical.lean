import Std
namespace Canonical
abbrev Head := List Nat
abbrev Epoch := Head → Head
def le (i j : Nat) := decide (i ≤ j)
def sort (w : Head) := w.mergeSort le

theorem ordered (w : Head) : (sort w).Pairwise (fun i j => i ≤ j) := by
  have h := List.pairwise_mergeSort (le := le)
    (by intro a b c; simp [le]; omega) (by intro a b; simp [le]; omega) w
  simpa [le,sort] using h

theorem perm (w : Head) : (sort w).Perm w := List.mergeSort_perm _ _

theorem canonical {a b : Head} (p : a.Perm b) : sort a = sort b :=
  List.Perm.eq_of_pairwise (by intro x y _ _; omega) (ordered a) (ordered b)
    ((perm a).trans (p.trans (perm b).symm))

theorem vote {a b : Head} (p : a.Perm b) (f : Nat → Int) :
    (a.map f).sum = (b.map f).sum := by
  induction p with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap => simp [Int.add_left_comm]
  | trans _ _ ih jh => exact ih.trans jh

def full (w : Head) (e : Epoch) := e (sort w)
def replay (loadSave : Head → Head) (w : Head) (e : Epoch) :=
  loadSave (e (sort w))

/-- The expanded branch and the reloaded branch both use the same
canonical optimizer. Codec correctness is a distinct hypothesis. -/
theorem continueExact (ls : Head → Head) (ok : ∀ w, (ls w).Perm w)
    (w : Head) (es : List Epoch) :
    es.foldl (replay ls) (ls w) = ls (es.foldl full w) := by
  induction es generalizing w with
  | nil => rfl
  | cons e es ih =>
    rw [List.foldl_cons,List.foldl_cons,← ih]
    simp only [replay,full,canonical (ok w)]

theorem futureVote (ls : Head → Head) (ok : ∀ w, (ls w).Perm w)
    (w : Head) (es : List Epoch) (f : Nat → Int) :
    ((es.foldl (replay ls) (ls w)).map f).sum = ((es.foldl full w).map f).sum := by
  rw [continueExact ls ok]
  exact vote (ok _) f

theorem sortedReplay (w : Head) (es : List Epoch) :
    es.foldl (replay sort) (sort w) = sort (es.foldl full w) :=
  continueExact sort perm w es

theorem orderMatters :
    ([1,0] : Head).Perm [0,1] ∧ ([1,0] : Head).drop 1 ≠ ([0,1] : Head).drop 1 :=
  ⟨List.Perm.swap _ _ _,by decide⟩

/-- Colexicographic subset code. Bits run from largest index to smallest.
The Pascal recursion specifies the integer arithmetic behind the fast
binomial implementation. -/
def ways : Nat → Nat → Nat
 | 0,0 => 1
 | 0,_+1 => 0
 | _+1,0 => 1
 | n+1,k+1 => ways n (k+1) + ways n k
def ones : List Bool → Nat
 | [] => 0
 | true::xs => ones xs+1
 | false::xs => ones xs
def rank : List Bool → Nat
 | [] => 0
 | true::xs => ways xs.length (ones xs+1) + rank xs
 | false::xs => rank xs
def unpack : Nat → Nat → Nat → List Bool
 | 0,_,_ => []
 | n+1,0,r => false :: unpack n 0 r
 | n+1,k+1,r =>
    if r < ways n (k+1) then false :: unpack n (k+1) r
    else true :: unpack n k (r-ways n (k+1))

theorem below (xs : List Bool) : rank xs < ways xs.length (ones xs) := by
  induction xs with
  | nil => decide
  | cons a xs ih =>
    cases a with
    | true => simp only [rank,ones,List.length_cons,ways]; omega
    | false =>
      simp only [rank,ones,List.length_cons]
      have zero : ways xs.length 0 = 1 := by cases xs.length <;> rfl
      cases h : ones xs <;> rw [h] at ih <;> simp only [ways] at * <;> omega

theorem inverse (xs : List Bool) : unpack xs.length (ones xs) (rank xs) = xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    cases a with
    | true =>
      simp only [ones,rank,List.length_cons,unpack]
      rw [ite_eq_right (by omega),Nat.add_sub_cancel_left,ih]
    | false =>
      simp only [ones,rank,List.length_cons]
      have h := below xs
      cases eq : ones xs <;> rw [eq] at h ih <;> simp [unpack,h,ih]
end Canonical
