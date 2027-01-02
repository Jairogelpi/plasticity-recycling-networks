/-
INV-73. Demostraciones reutilizables en optimización: qué garantizan y qué limita su ahorro.
Todo es aritmética entera exacta, sin Mathlib.
-/
namespace CPRN.ProofReuse

/-- Suma de `f 0 … f (n-1)`. -/
def sum : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | n + 1, f => sum n f + f n

theorem sum_le {n : Nat} {f g : Nat → Int} (h : ∀ i, i < n → f i ≤ g i) : sum n f ≤ sum n g := by
  induction n with
  | zero => simp [sum]
  | succ n ih =>
    have h1 := ih (fun i hi => h i (by omega))
    have h2 := h n (by omega)
    simp only [sum]; omega

theorem sum_add (n : Nat) (f g : Nat → Int) : sum n (fun i => f i + g i) = sum n f + sum n g := by
  induction n with
  | zero => simp [sum]
  | succ n ih => simp only [sum, ih]; omega

theorem sum_zero (n : Nat) : sum n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sum, ih]

theorem sum_mul_left (n : Nat) (a : Int) (f : Nat → Int) : sum n (fun i => a * f i) = a * sum n f := by
  induction n with
  | zero => simp [sum]
  | succ n ih => simp only [sum, ih, Int.mul_add]

theorem sum_mul_right (n : Nat) (a : Int) (f : Nat → Int) : sum n (fun i => f i * a) = sum n f * a := by
  induction n with
  | zero => simp [sum]
  | succ n ih => simp only [sum, ih, Int.add_mul]

theorem sum_comm (m n : Nat) (f : Nat → Nat → Int) :
    sum m (fun i => sum n (fun j => f i j)) = sum n (fun j => sum m (fun i => f i j)) := by
  induction m with
  | zero => simp [sum, sum_zero]
  | succ m ih => simp only [sum, ih, sum_add]

/-- Problema: minimizar `c·x` con `A x ≥ b`, `x ≥ 0` y cualquier restricción adicional `S`
(por ejemplo, variables enteras). -/
structure Problem where
  m : Nat
  n : Nat
  A : Nat → Nat → Int
  c : Nat → Int

def Feasible (P : Problem) (S : (Nat → Int) → Prop) (b x : Nat → Int) : Prop :=
  (∀ j, j < P.n → 0 ≤ x j) ∧ (∀ i, i < P.m → b i ≤ sum P.n (fun j => P.A i j * x j)) ∧ S x

def cost (P : Problem) (x : Nat → Int) : Int := sum P.n (fun j => P.c j * x j)

/-- La prueba guardada. Nótese que no menciona `b`. -/
def DualOk (P : Problem) (y : Nat → Int) : Prop :=
  (∀ i, i < P.m → 0 ≤ y i) ∧ ∀ j, j < P.n → sum P.m (fun i => y i * P.A i j) ≤ P.c j

def bound (P : Problem) (b y : Nat → Int) : Int := sum P.m (fun i => y i * b i)

/-- 1 y 2. Una sola prueba `y` acota el coste de **todos** los problemas con la misma matriz. -/
theorem weak_duality (P : Problem) (S : (Nat → Int) → Prop) (y : Nat → Int) (hy : DualOk P y)
    (b x : Nat → Int) (hx : Feasible P S b x) : bound P b y ≤ cost P x := by
  have h1 : bound P b y ≤ sum P.m (fun i => y i * sum P.n (fun j => P.A i j * x j)) :=
    sum_le (fun i hi => Int.mul_le_mul_of_nonneg_left (hx.2.1 i hi) (hy.1 i hi))
  have h2 : sum P.m (fun i => y i * sum P.n (fun j => P.A i j * x j))
      = sum P.n (fun j => sum P.m (fun i => y i * P.A i j) * x j) := by
    have e : (fun i => y i * sum P.n (fun j => P.A i j * x j))
        = (fun i => sum P.n (fun j => y i * P.A i j * x j)) := by
      funext i; rw [← sum_mul_left]; congr; funext j; rw [Int.mul_assoc]
    rw [e, sum_comm]; congr; funext j; rw [sum_mul_right]
  have h3 : sum P.n (fun j => sum P.m (fun i => y i * P.A i j) * x j) ≤ cost P x :=
    sum_le (fun j hj => Int.mul_le_mul_of_nonneg_right (hy.2 j hj) (hx.1 j hj))
  omega

/-- 1. Lo aceptado es óptimo: cota igual al coste de una solución factible. -/
theorem accepted_is_optimal (P : Problem) (S : (Nat → Int) → Prop) (y : Nat → Int) (hy : DualOk P y)
    (b x0 : Nat → Int) (_ : Feasible P S b x0) (gap : cost P x0 ≤ bound P b y) :
    ∀ x, Feasible P S b x → cost P x0 ≤ cost P x :=
  fun x hx => Int.le_trans gap (weak_duality P S y hy b x hx)

/-- 3. Composición: si unas ramas cubren todo lo factible y cada una tiene su cota, la cota es global. -/
theorem cover_bound {X : Type} (feas : X → Prop) (f : X → Int) (leaves : List (X → Prop)) (L : Int)
    (cover : ∀ x, feas x → ∃ l, l ∈ leaves ∧ l x)
    (leaf : ∀ l, l ∈ leaves → ∀ x, feas x → l x → L ≤ f x) : ∀ x, feas x → L ≤ f x := by
  intro x hx
  obtain ⟨l, hl, hlx⟩ := cover x hx
  exact leaf l hl x hx hlx

/-- 3. Dos subproblemas independientes resueltos de forma óptima dan un óptimo conjunto. -/
theorem independent_blocks {X Y : Type} (p : X → Prop) (q : Y → Prop) (f : X → Int) (g : Y → Int)
    (x0 : X) (y0 : Y) (hx : ∀ x, p x → f x0 ≤ f x) (hy : ∀ y, q y → g y0 ≤ g y) :
    ∀ x y, p x → q y → f x0 + g y0 ≤ f x + g y :=
  fun x y h1 h2 => Int.add_le_add (hx x h1) (hy y h2)

/-- Coste de `T` problemas con `h` aciertos: cada uno paga `o`, cada fallo paga además `C`. -/
def total (T h o C : Nat) : Nat := T * o + (T - h) * C

/-- 5. Acelerar 10× exige al menos un 90 % de aciertos, aunque proponer y verificar sea gratis. -/
theorem tenfold_needs_ninety (T h o C : Nat) (hC : 0 < C) (hh : h ≤ T)
    (fast : 10 * total T h o C ≤ T * C) : 9 * T ≤ 10 * h := by
  have h0 : 10 * ((T - h) * C) ≤ T * C := by unfold total at fast; omega
  rw [← Nat.mul_assoc] at h0
  have := Nat.le_of_mul_le_mul_right h0 hC
  omega

/-- 5. Con un 80 % de aciertos o menos, el ahorro no pasa de 5×. -/
theorem eighty_caps_five (T h o C : Nat) (hh : 5 * h ≤ 4 * T) : T * C ≤ 5 * total T h o C := by
  have h0 : T * C ≤ (5 * (T - h)) * C := Nat.mul_le_mul_right C (by omega)
  rw [Nat.mul_assoc] at h0
  unfold total; omega

/-- Recorrer la biblioteca hasta dar con una prueba válida. -/
def scan {K : Type} (ok : K → Bool) : List K → Option K
  | [] => none
  | k :: ks => if ok k then some k else scan ok ks

/-- 6. Lo que acierte cualquier selector, neuronal o no, también lo acierta el recorrido. -/
theorem scan_matches_any_selector {K : Type} (ok : K → Bool) (lib : List K) (k : K)
    (hk : k ∈ lib) (hok : ok k = true) : ∃ k', scan ok lib = some k' ∧ ok k' = true := by
  induction lib with
  | nil => cases hk
  | cons a as ih =>
    by_cases ha : ok a = true
    · exact ⟨a, by simp [scan, ha], ha⟩
    · rcases List.mem_cons.mp hk with rfl | hm
      · exact absurd hok ha
      · obtain ⟨k', h1, h2⟩ := ih hm
        exact ⟨k', by simp [scan, ha, h1], h2⟩

/-- 6. Coste: con `m` pruebas y verificación `v`, recorrerlas cuesta como mucho `m` veces
lo que paga un selector perfecto. Esa es toda la ventaja posible de **elegir** mejor. -/
theorem selector_gain_le_library (T h m v C : Nat) (hm : 1 ≤ m) :
    total T h (m * v) C ≤ m * total T h v C := by
  have h1 : (T - h) * C ≤ m * ((T - h) * C) := Nat.le_mul_of_pos_left _ hm
  have h2 : T * (m * v) = m * (T * v) := by rw [Nat.mul_left_comm]
  unfold total; rw [Nat.mul_add, h2]; omega

end CPRN.ProofReuse
