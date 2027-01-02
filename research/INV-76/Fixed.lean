import Std
/-! Exact fixed-size checkpoints for deterministic, permutation-equivariant
online networks with 27 local states and at most 255 units. -/
namespace Fixed
abbrev Net := List Nat
abbrev Bytes := List UInt8
def legal (w : Net) := w.length ≤ 255 ∧ ∀ i ∈ w, i < 27
def dot (w : Net) (f : Nat → Nat) := (w.map f).sum
def bin (k i : Nat) : Nat := if i = k then 1 else 0
def emit (n : Nat) (f : Nat → Nat) : Bytes :=
  (List.range n).map fun i => UInt8.ofNat (f i)
def pack (w : Net) := emit 27 (fun k => dot w (bin k))

/-- Index 0 is stored in the first byte. -/
def weigh (xs : Bytes) (f : Nat → Nat) : Nat :=
  match xs with
  | [] => 0
  | x::rest => x.toNat*f 0 + weigh rest (fun i => f (i+1))

theorem appendByte (xs : Bytes) (x : UInt8) (f : Nat → Nat) :
    weigh (xs ++ [x]) f = weigh xs f + x.toNat*f xs.length := by
  induction xs generalizing f with
  | nil => simp [weigh]
  | cons a xs ih => simp [weigh,ih,Nat.add_assoc]

theorem width (w : Net) : (pack w).length = 27 := by simp [pack,emit]

theorem limit (w : Net) (k : Nat) : dot w (bin k) ≤ w.length := by
  induction w with
  | nil => simp [dot]
  | cons x w ih =>
    simp only [dot,List.map_cons,List.sum_cons,List.length_cons,bin] at *
    split <;> omega

theorem scalar (w : Net) (k m : Nat) :
    dot w (bin k)*m = dot w (fun x => bin k x*m) := by
  induction w with
  | nil => simp [dot]
  | cons x w ih =>
    simp only [dot,List.map_cons,List.sum_cons,Nat.add_mul] at *
    rw [ih]

theorem plus (w : Net) (f g : Nat → Nat) :
    dot w f + dot w g = dot w (fun i => f i + g i) := by
  induction w with
  | nil => rfl
  | cons x w ih =>
    simp only [dot,List.map_cons,List.sum_cons] at *
    omega

theorem partialSum (w : Net) (cap : w.length ≤ 255) (n : Nat) (f : Nat → Nat) :
    weigh (emit n (fun k => dot w (bin k))) f =
      dot w (fun i => if i < n then f i else 0) := by
  induction n with
  | zero =>
    simp [emit,weigh,dot]
    clear cap
    induction w with
    | nil => rfl
    | cons a w ih => simp only [List.map_cons,List.sum_cons,Nat.zero_add]; exact ih
  | succ n ih =>
    unfold emit at *
    rw [List.range_succ,List.map_append,List.map_singleton,appendByte,ih,
        List.length_map,List.length_range]
    have h : (UInt8.ofNat (dot w (bin n))).toNat = dot w (bin n) % 256 := by rfl
    rw [h,Nat.mod_eq_of_lt (by have := limit w n; omega),scalar,plus]
    congr 1
    funext i
    unfold bin
    by_cases e : i = n
    · subst i; simp
    · simp [e,show (i < n+1) = (i < n) by apply propext; omega]

theorem exactDot (w : Net) (ok : legal w) (f : Nat → Nat) :
    weigh (pack w) f = dot w f := by
  rw [pack,partialSum w ok.1]
  unfold dot
  congr 1
  apply List.map_congr_left
  intro i hi
  exact ite_eq_left (ok.2 i hi)

structure Model (X : Type) where
  active : X → Nat → Nat
  change : X → Nat → Nat → Nat

variable {X : Type} (m : Model X)

def next (x : X) (p i : Nat) := m.change x p i % 27

def train (w : Net) (x : X) :=
  let p := dot w (m.active x)
  w.map (next m x p)

def advance (b : Bytes) (x : X) :=
  let p := weigh b (m.active x)
  emit 27 (fun k => weigh b (fun i => bin k (next m x p i)))

theorem closed (w : Net) (ok : legal w) (x : X) : legal (train m w x) := by
  constructor
  · simpa [train] using ok.1
  · intro j hj
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hj
    exact Nat.mod_lt _ (by decide)

theorem step (w : Net) (ok : legal w) (x : X) :
    advance m (pack w) x = pack (train m w x) := by
  simp only [advance,train,exactDot w ok]
  unfold pack
  congr 1
  funext k
  unfold dot
  rw [List.map_map]
  rfl

theorem trajectory (w : Net) (ok : legal w) (xs : List X) :
    xs.foldl (advance m) (pack w) = pack (xs.foldl (train m) w) ∧
    legal (xs.foldl (train m) w) := by
  induction xs generalizing w with
  | nil => exact ⟨rfl,ok⟩
  | cons x xs ih =>
    rw [List.foldl_cons,List.foldl_cons,step m w ok]
    exact ih _ (closed m w ok x)

theorem future (w : Net) (ok : legal w) (xs : List X) (f : Nat → Nat) :
    let b := xs.foldl (advance m) (pack w)
    b.length = 27 ∧ weigh b f = dot (xs.foldl (train m) w) f := by
  obtain ⟨eq,h⟩ := trajectory m w ok xs
  simp only [eq,width,exactDot _ h,and_self]

/-- Every natural number of copies of (1,1) needs a distinct observable
output in the uncapped INV-75 block. A finite list of states cannot cover it. -/
def bound : List Nat → Nat
  | [] => 0
  | a::xs => max a (bound xs)

theorem bounded (xs : List Nat) (z : Nat) (h : z ∈ xs) : z ≤ bound xs := by
  induction xs with
  | nil => simp at h
  | cons a xs ih =>
    rw [bound]
    rcases List.mem_cons.mp h with e|e
    · omega
    · have := ih e; omega

theorem escape (states : List Nat) : ∃ n : Nat, 4*n ∉ states := by
  refine ⟨bound states+1,?_⟩
  intro h
  have := bounded _ _ h
  omega

/-- Two binary features plus bias. States are ternary triples.
The third field is a desired score, not a feature. -/
abbrev Sample := Nat × Nat × Nat
def digit (i k : Nat) : Int := ((i / k % 3 : Nat) : Int)-1
def clip (a : Int) := (min 2 (a+1)).toNat
def pre (x : Sample) (i : Nat) :=
  digit i 1 * x.1 + digit i 3 * x.2.1 + digit i 9
def neuron : Model Sample where
  active x i := clip (pre x i)
  change x p i :=
    let z := pre x i
    let d : Int := if p < x.2.2 then 1 else if x.2.2 < p then -1 else 0
    if z < -1 ∨ z > 1 then i else
      clip (digit i 1 + d*x.1) + 3*clip (digit i 3 + d*x.2.1) + 9*clip (digit i 9+d)

theorem nonlinear (w : Net) (ok : legal w) (xs : List Sample) (x : Sample) :
    let b := xs.foldl (advance neuron) (pack w)
    b.length = 27 ∧ weigh b (neuron.active x) = dot (xs.foldl (train neuron) w) (neuron.active x) :=
  future neuron w ok xs _

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
theorem limitExceeded :
    pack (List.replicate 256 0) = pack [] ∧
    dot (List.replicate 256 0) (bin 0) ≠ dot [] (bin 0) := by
  decide +kernel

/-- For any finite codebook, no encoding can reproduce all outputs
4*n generated by an uncapped bank of n unit pairs. -/
theorem impossible (k : Nat) (enc : Nat → Fin k) (out : Fin k → Nat) :
    ∃ n : Nat, out (enc n) ≠ 4*n := by
  obtain ⟨n,h⟩ := escape (List.ofFn out)
  refine ⟨n,fun eq => h ?_⟩
  rw [← eq]
  exact List.mem_ofFn.mpr ⟨enc n,rfl⟩
end Fixed

namespace Fixed

/-- Two units in the same local state can never separate under this
shared update. This holds even when the population score changes. -/
theorem tied {X : Type} (m : Model X) (w : Net) (i j : Nat)
    (h : w[i]? = w[j]?) (xs : List X) :
    (xs.foldl (train m) w)[i]? = (xs.foldl (train m) w)[j]? := by
  induction xs generalizing w with
  | nil => exact h
  | cons x xs ih =>
    rw [List.foldl_cons]
    apply ih
    simp only [train,List.getElem?_map,h]

end Fixed

namespace Fixed

def shift (b : Bytes) (i j : Nat) :=
  emit 27 (fun k => weigh b (bin k) - bin k i + bin k j)

theorem permSum {a b : List Nat} (h : a.Perm b) : a.sum = b.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap => simp [Nat.add_left_comm]
  | trans _ _ ih jh => exact ih.trans jh

theorem one (w : Net) (ok : legal w) (i j : Nat) (hi : i ∈ w) (hj : j < 27) :
    shift (pack w) i j = pack (j :: w.erase i) ∧ legal (j :: w.erase i) := by
  constructor
  · unfold shift
    simp only [exactDot w ok]
    unfold pack
    congr 1
    funext k
    have perm := List.perm_cons_erase hi
    have eq := permSum (perm.map (bin k))
    simp only [dot,List.map_cons,List.sum_cons] at *
    omega
  · have len := (List.perm_cons_erase hi).length_eq
    constructor
    · simp only [List.length_cons] at *
      have := ok.1
      omega
    · intro a ha
      rcases List.mem_cons.mp ha with e|h
      · exact e.symm ▸ hj
      · exact ok.2 a (List.mem_of_mem_erase h)

abbrev Choice := Bytes → Nat × Nat
def replace (w : Net) (p : Nat × Nat) :=
  if p.2 < 27 ∧ p.1 ∈ w then p.2 :: w.erase p.1 else w

def evolve (b : Bytes) (c : Choice) :=
  let p := c b
  if p.2 < 27 ∧ 0 < weigh b (bin p.1) then shift b p.1 p.2 else b

theorem present (w : Net) (i : Nat) : 0 < dot w (bin i) ↔ i ∈ w := by
  induction w with
  | nil => simp [dot]
  | cons a w ih =>
    simp only [dot,List.map_cons,List.sum_cons,List.mem_cons] at *
    by_cases h : a = i
    · simp [bin,h]; omega
    · simp [bin,h,Ne.symm h] at *
      exact ih

theorem splitStep (w : Net) (ok : legal w) (c : Choice) :
    evolve (pack w) c = pack (replace w (c (pack w))) ∧ legal (replace w (c (pack w))) := by
  simp only [evolve,replace,exactDot w ok,present]
  split
  · rename_i h
    exact one w ok _ _ h.2 h.1
  · exact ⟨rfl,ok⟩

theorem splitForever (w : Net) (ok : legal w) (cs : List Choice) :
    cs.foldl evolve (pack w) = pack (cs.foldl (fun v c => replace v (c (pack v))) w) := by
  induction cs generalizing w with
  | nil => rfl
  | cons c cs ih =>
    obtain ⟨eq,h⟩ := splitStep w ok c
    rw [List.foldl_cons,List.foldl_cons,eq]
    exact ih _ h
end Fixed
