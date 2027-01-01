import Std
/-!
Online residual gate with integer arithmetic. The prediction is a numerator,
with fixed positive denominator m. No labels enter the current prediction.
The two streams may depend on the past. No stochastic assumptions.
-/
namespace CPRN.Gate

structure Row where
  base : Int
  reuse : Int
  label : Int
  deriving Repr

def predict (m w b r : Int) := m*b + w*(r-b)
def err (m w : Int) (z : Row) := predict m w z.base z.reuse - m*z.label
def mag (a : Int) := if a < 0 then -a else a
def loss (m w : Int) (z : Row) := mag (err m w z)
def grad (m w : Int) (z : Row) :=
  if err m w z = 0 then 0 else if err m w z < 0 then -(z.reuse-z.base) else z.reuse-z.base
def clip (m w : Int) := if w < 0 then 0 else if m < w then m else w
def step (m w : Int) (z : Row) := clip m (w - grad m w z)
def total (m w : Int) : List Row → Int
  | [] => 0
  | z :: zs => loss m w z + total m (step m w z) zs
def fixed (m u : Int) : List Row → Int
  | [] => 0
  | z :: zs => loss m u z + fixed m u zs
def energy : List Row → Int
  | [] => 0
  | z :: zs => (z.reuse-z.base)^2 + energy zs

theorem stays (m w : Int) (z : Row) (hm : 0 ≤ m) :
    0 ≤ step m w z ∧ step m w z ≤ m := by
  unfold step clip
  grind

theorem square (x : Int) : 0 ≤ x^2 := by
  by_cases h : 0 ≤ x
  · have := Int.mul_nonneg h h
    grind
  · have hn : 0 ≤ -x := by omega
    have := Int.mul_nonneg hn hn
    grind

theorem projection (m v u : Int) (hu : 0 ≤ u) (hm : u ≤ m) :
    (clip m v-u)^2 ≤ (v-u)^2 := by
  unfold clip
  split
  · rename_i h
    have := Int.mul_nonneg (show 0 ≤ -v by omega) (show 0 ≤ 2*u-v by omega)
    grind
  · split
    · rename_i h
      have := Int.mul_nonneg (show 0 ≤ v-m by omega) (show 0 ≤ v+m-2*u by omega)
      grind
    · exact Int.le_refl _

theorem supporting (m w u : Int) (z : Row) :
    loss m w z - loss m u z ≤ (w-u)*grad m w z := by
  have e : err m w z - err m u z = (w-u)*(z.reuse-z.base) := by
    unfold err predict
    grind
  unfold loss mag grad
  by_cases eq : err m w z = 0
  · simp only [eq, ite_true, Int.mul_zero]; split <;> split <;> omega
  simp only [eq, ite_false]
  by_cases a : err m w z < 0 <;> by_cases b : err m u z < 0 <;> simp only [a,b, ite_true,ite_false,Int.mul_neg] <;> omega

theorem one_step (m w u : Int) (z : Row) (hu : 0 ≤ u) (hm : u ≤ m) :
    2*(loss m w z-loss m u z) + (step m w z-u)^2 ≤
      (w-u)^2 + (z.reuse-z.base)^2 := by
  have hg : (grad m w z)^2 ≤ (z.reuse-z.base)^2 := by
    unfold grad
    split
    · simpa using square (z.reuse-z.base)
    · split <;> grind
  have h := supporting m w u z
  have a := projection m (w-grad m w z) u hu hm
  have e : (w-grad m w z-u)^2 =
      (w-u)^2 - 2*((w-u)*grad m w z) + (grad m w z)^2 := by grind
  unfold step
  omega

theorem regret (m w u : Int) (zs : List Row) (hu : 0 ≤ u) (hm : u ≤ m) :
    2*(total m w zs - fixed m u zs) ≤ (w-u)^2 + energy zs := by
  induction zs generalizing w with
  | nil =>
    simp only [total, fixed, energy, Int.sub_self, Int.mul_zero, Int.add_zero]
    exact square _
  | cons z zs ih =>
    have h := one_step m w u z hu hm
    have a := ih (step m w z)
    simp only [total, fixed, energy]
    omega

theorem energy_bound (D : Int) (zs : List Row)
    (h : ∀ z ∈ zs, -D ≤ z.reuse-z.base ∧ z.reuse-z.base ≤ D) :
    energy zs ≤ (zs.length : Int)*D^2 := by
  induction zs with
  | nil => simp [energy]
  | cons z zs ih =>
    obtain ⟨hl,hr⟩ := h z (by simp)
    have h1 := Int.mul_nonneg (show 0 ≤ D+(z.reuse-z.base) by omega)
      (show 0 ≤ D-(z.reuse-z.base) by omega)
    have h2 : (z.reuse-z.base)^2 ≤ D^2 := by grind
    have h3 := ih fun u hu => h u (by simp [hu])
    simp only [energy,List.length_cons,Int.natCast_succ]
    grind

/-- At T=k² with m=kD, the excess cumulative absolute loss (divided
by m) is at most kD against ANY fixed convex grid mixture. -/
theorem horizon (k D u : Int) (zs : List Row)
    (_hk : 0 < k) (_hd : 0 < D) (ht : (zs.length : Int) = k^2)
    (h : ∀ z ∈ zs, -D ≤ z.reuse-z.base ∧ z.reuse-z.base ≤ D)
    (hu : 0 ≤ u) (hm : u ≤ k*D) :
    total (k*D) 0 zs ≤ fixed (k*D) u zs + (k*D)*(k*D) := by
  have a := regret (k*D) 0 u zs hu hm
  have b := energy_bound D zs h
  rw [ht] at b
  have p := Int.mul_nonneg (show 0 ≤ k*D-u by omega) (show 0 ≤ k*D+u by omega)
  have f : (0-u)^2 ≤ (k*D)*(k*D) := by grind
  have g : k^2*D^2 = (k*D)*(k*D) := by grind
  omega

end CPRN.Gate

namespace CPRN.Gate
/-- With two different integer predictions, one adversarial first label
can force at least half the gap in excess loss over the better endpoint. -/
theorem first_lower_bound (b r a m : Int) (h : b ≤ r) (hm : 0 < m) :
    m*(r-b) ≤ 2*mag (a-m*b) ∨ m*(r-b) ≤ 2*mag (a-m*r) := by
  have := Int.mul_nonneg (Int.le_of_lt hm) (show 0 ≤ r-b by omega)
  rw [Int.mul_sub] at *
  unfold mag
  grind
end CPRN.Gate
