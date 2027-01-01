import Std
/-!
Finite exact version of the balanced-design model from INV-64L.
Coordinates are in the representation basis. No independence of noise
coordinates is required beyond their finite second moments. Every sum is
unnormalized. Use positive sample, test and scenario counts for averages.
-/
namespace CPRN.Risk
abbrev Vec := Nat → Int
abbrev Mat := Nat → Vec

def sum (xs : List Nat) (f : Vec) : Int := (xs.map f).sum

theorem linear (xs : List Nat) (f g : Vec) :
    sum xs (fun x => f x + g x) = sum xs f + sum xs g := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [sum] at *; omega

theorem factor (xs : List Nat) (a : Int) (f : Vec) :
    sum xs (fun x => a * f x) = a * sum xs f := by
  induction xs with
  | nil => simp [sum]
  | cons x xs ih => simp [sum] at *; grind

theorem commute (xs ys : List Nat) (f : Mat) :
    sum xs (fun x => sum ys (f x)) = sum ys (fun y => sum xs (fun x => f x y)) := by
  induction xs with
  | nil => induction ys <;> simp [sum] at * <;> omega
  | cons x xs ih =>
    change sum ys (f x) + sum xs (fun i => sum ys (f i)) =
      sum ys (fun y => f x y + sum xs (fun i => f i y))
    rw [linear,ih]

theorem congr (xs : List Nat) (f g : Vec) (h : ∀ i ∈ xs, f i = g i) :
    sum xs f = sum xs g := by
  unfold sum
  rw [List.map_congr_left h]

theorem delta (xs : List Nat) (j : Nat) (c : Int) (v : Vec)
    (nd : xs.Nodup) (hj : j ∈ xs) :
    sum xs (fun k => v k * (if j=k then c else 0)) = v j * c := by
  induction xs with
  | nil => simp at hj
  | cons a xs ih =>
    obtain ⟨notin,ds⟩ := List.nodup_cons.mp nd
    rcases List.mem_cons.mp hj with eq | hj
    · subst a
      have zero : sum xs (fun k => v k * (if j=k then c else 0)) = 0 := by
        have h : ∀ i ∈ xs, v i * (if j=i then c else 0) = (0:Int) := by
          intro i hi
          have ne : j ≠ i := fun e => notin (e.symm ▸ hi)
          simp [ne]
        rw [congr xs _ (fun _ => 0) h]
        clear h notin ds ih
        induction xs <;> simp_all [sum]
      simp [sum] at *
      omega
    · have ne : j ≠ a := fun e => notin (e ▸ hj)
      have := ih ds hj
      simp [sum,ne] at *
      omega

def dot (xs : List Nat) (u v : Vec) := sum xs (fun j => u j * v j)
def mv (cols : List Nat) (x : Mat) (v : Vec) : Vec := fun i => dot cols v (x i)
def col (x : Mat) (j : Nat) : Vec := fun i => x i j
def gram (rows cols : List Nat) (x : Mat) (c : Int) :=
  ∀ j ∈ cols, ∀ k ∈ cols, dot rows (col x j) (col x k) = if j=k then c else 0

theorem normal (rows cols : List Nat) (x : Mat) (v : Vec) (c : Int)
    (nd : cols.Nodup) (g : gram rows cols x c) (j : Nat) (hj : j ∈ cols) :
    dot rows (col x j) (mv cols x v) = v j * c := by
  calc
    _ = sum rows (fun i => sum cols (fun k => v k * (x i j * x i k))) := by
      apply congr
      intro i _
      unfold col mv dot
      rw [← factor]
      apply congr
      intro k _
      grind
    _ = sum cols (fun k => sum rows (fun i => v k * (x i j * x i k))) := commute rows cols _
    _ = sum cols (fun k => v k * (if j=k then c else 0)) := by
      apply congr
      intro k hk
      rw [factor]
      exact congrArg (v k * ·) (g j hj k hk)
    _ = _ := delta cols j c v nd hj

theorem energy (rows cols : List Nat) (x : Mat) (v : Vec) (c : Int)
    (nd : cols.Nodup) (g : gram rows cols x c) :
    sum rows (fun i => (mv cols x v i)^2) = c * sum cols (fun j => (v j)^2) := by
  calc
    _ = sum rows (fun i => sum cols (fun j => v j * (x i j * mv cols x v i))) := by
      apply congr
      intro i _
      rw [show ∀ x : Int, x^2=x*x from by intro x; grind]
      conv => lhs; lhs; unfold mv dot
      rw [Int.mul_comm,← factor]
      apply congr
      intro j _
      grind
    _ = sum cols (fun j => sum rows (fun i => v j * (x i j * mv cols x v i))) := commute rows cols _
    _ = _ := by
      rw [← factor]
      apply congr
      intro j hj
      rw [factor]
      change v j * dot rows (col x j) (mv cols x v) = _
      rw [normal rows cols x v c nd g j hj]
      grind

theorem constant (xs : List Nat) (a : Int) :
    sum xs (fun _ => a) = (xs.length : Int)*a := by
  induction xs with
  | nil => simp [sum]
  | cons i xs ih => simp [sum] at *; grind

/-- Raw labels enter only through the usual balanced least squares statistic.
No known true coefficient enters fit. Outputs are scaled by n. -/
def fit (train kept : List Nat) (x : Mat) (y : Vec) : Vec :=
  fun j => if j ∈ kept then dot train (col x j) y else 0

def labels (cols : List Nat) (x : Mat) (w noise : Vec) : Vec :=
  fun i => mv cols x w i + noise i

def deviation (train cols kept : List Nat) (x : Mat) (w noise : Vec) (n : Int) : Vec :=
  fun j => fit train kept x (labels cols x w noise) j - w j*n

def risk (train test scenarios cols kept : List Nat)
    (x z eta : Mat) (w : Vec) (n : Int) :=
  sum scenarios fun a => sum test fun i =>
    (mv cols z (deviation train cols kept x w (eta a) n) i)^2

theorem kept_error (train scenarios cols kept : List Nat) (x eta : Mat) (w : Vec)
    (n V : Int) (dt : train.Nodup) (dc : cols.Nodup)
    (gx : gram train cols x n) (ge : gram scenarios train eta V)
    (j : Nat) (hj : j ∈ cols) (hk : j ∈ kept) :
    sum scenarios (fun a => (deviation train cols kept x w (eta a) n j)^2) = V*n := by
  have eq (a : Nat) : deviation train cols kept x w (eta a) n j =
      mv train eta (col x j) a := by
    unfold deviation fit
    rw [ite_eq_left hk]
    have h : dot train (col x j) (labels cols x w (eta a)) =
        dot train (col x j) (mv cols x w) + mv train eta (col x j) a := by
      unfold labels mv dot
      rw [← linear]
      apply congr
      intro i _
      grind
    rw [h,normal train cols x w n dc gx j hj]
    omega
  simp only [eq]
  rw [energy scenarios train eta (col x j) V dt ge]
  have h := gx j hj j hj
  simp only [↓reduceIte] at h
  have sq : sum train (fun i => (col x j i)^2) = n := by
    rw [← h]
    apply congr
    intro i _
    grind
  rw [sq]

theorem expected (train test scenarios cols kept : List Nat)
    (x z eta : Mat) (w : Vec) (n m V : Int)
    (dt : train.Nodup) (dc : cols.Nodup)
    (gx : gram train cols x n) (gz : gram test cols z m)
    (ge : gram scenarios train eta V) :
    risk train test scenarios cols kept x z eta w n =
      m * sum cols (fun j => if j ∈ kept then V*n else
        (scenarios.length : Int) * (w j*n)^2) := by
  unfold risk
  simp only [energy test cols z _ m dc gz]
  rw [factor,commute]
  congr 1
  apply congr
  intro j hj
  by_cases hk : j ∈ kept
  · rw [ite_eq_left hk]
    exact kept_error train scenarios cols kept x eta w n V dt dc gx ge j hj hk
  · simp only [deviation,fit,hk,ite_false,Int.zero_sub]
    rw [constant]
    grind

theorem separation (train test scenarios shared residual : List Nat)
    (x z eta : Mat) (w : Vec) (n m V : Int)
    (dt : train.Nodup) (dc : (shared ++ residual).Nodup)
    (gx : gram train (shared ++ residual) x n)
    (gz : gram test (shared ++ residual) z m)
    (ge : gram scenarios train eta V) (hm : 0 < m) (hn : 0 < n) :
    let cols := shared ++ residual
    risk train test scenarios cols shared x z eta w n <
      risk train test scenarios cols cols x z eta w n ↔
    (scenarios.length : Int)*n * sum residual (fun j => (w j)^2) <
      (residual.length : Int)*V := by
  dsimp only
  rw [expected _ _ _ _ _ x z eta w n m V dt dc gx gz ge,
      expected _ _ _ _ _ x z eta w n m V dt dc gx gz ge]
  have splitSum (f : Vec) : sum (shared ++ residual) f =
      sum shared f + sum residual f := by simp [sum]
  rw [splitSum,splitSum]
  have common (k : List Nat) (sub : ∀ i ∈ k, i ∈ shared ++ residual) :
      sum k (fun j => if j ∈ shared ++ residual then V*n else
        (scenarios.length : Int) * (w j*n)^2) = sum k (fun _ => V*n) := by
    apply congr
    intro i hi
    simp [sub i hi]
  rw [common shared (fun i h => List.mem_append.mpr (.inl h)),common residual (fun i h => List.mem_append.mpr (.inr h))]
  have hs : sum shared (fun j => if j ∈ shared then V*n else
        (scenarios.length : Int) * (w j*n)^2) = sum shared (fun _ => V*n) := by
    apply congr
    intro i hi
    simp [hi]
  have hr : sum residual (fun j => if j ∈ shared then V*n else
        (scenarios.length : Int) * (w j*n)^2) =
        n * ((scenarios.length : Int)*n * sum residual (fun j => (w j)^2)) := by
    rw [← factor,← factor]
    apply congr
    intro i hi
    have ne : i ∉ shared := by
      intro hin
      exact (List.nodup_append.mp dc).2.2 i hin i hi rfl
    simp only [ne,ite_false]
    grind
  rw [hs,hr,constant residual]
  rw [Int.mul_lt_mul_left hm,Int.add_lt_add_iff_left]
  rw [show (residual.length : Int)*(V*n) = n*((residual.length : Int)*V) by grind,
    Int.mul_lt_mul_left hn]

/-- The loss above equals the observable squared prediction error on clean
test labels multiplied by n². No true coefficients enter the prediction. -/
theorem observable (train test scenarios cols kept : List Nat)
    (x z eta : Mat) (w : Vec) (n : Int) :
    risk train test scenarios cols kept x z eta w n =
      sum scenarios (fun a => sum test (fun i =>
       (mv cols z (fit train kept x (labels cols x w (eta a))) i -
        n * mv cols z w i)^2)) := by
  apply congr
  intro a _
  apply congr
  intro i _
  have sub (f g : Vec) : sum cols (fun j => f j - g j) = sum cols f - sum cols g := by
    have e := linear cols (fun j => f j - g j) g
    have e2 : sum cols f = sum cols (fun j => f j - g j) + sum cols g := by simpa using e
    omega
  apply congrArg (fun v : Int => v^2)
  unfold mv dot
  rw [← factor,← sub]
  apply congr
  intro j _
  unfold deviation
  grind

/-- Two orthogonal rows. Scenarios alternate each sign independently. -/
def design (i j : Nat) : Int := if i=1 ∧ j=1 then -1 else 1
def noise (a i : Nat) : Int := if (a / 2^i) % 2 = 1 then -1 else 1

theorem realized :
    gram [0,1] [0,1] design 2 ∧ gram [0,1,2,3] [0,1] noise 4 ∧
    risk [0,1] [0,1] [0,1,2,3] [0,1] [0] design design noise (fun j => if j=0 then 1 else 0) 2 = 16 ∧
    risk [0,1] [0,1] [0,1,2,3] [0,1] [0,1] design design noise (fun _ => 1) 2 = 32 ∧
    risk [0,1] [0,1] [0,1,2,3] [0,1] [0] design design noise (fun _ => 1) 2 = 48 := by
  constructor
  · simp [gram]; decide
  constructor
  · simp [gram]; decide
  · decide +kernel

end CPRN.Risk
