import Std
/-! Exact trainable block. Output is scaled by four to avoid division.
    An event either trains all pairs simultaneously or adds new pairs. -/
namespace Future
abbrev Pair := Int × Int
abbrev Wide := List Pair
abbrev State := Int × Int

def sq (x : Int) := x*x
def add (s t : State) : State := (s.1+t.1,s.2+t.2)
def pack : Wide → State
  | [] => (0,0)
  | (a,b)::ws => add (sq (a+b),sq (a-b)) (pack ws)
def output (s : State) := s.1-s.2
def raw : Wide → Int
  | [] => 0
  | (a,b)::ws => 4*a*b + raw ws
def drive (p x y rate : Int) := rate*x*(x*p-y)
def move (g : Int) (w : Pair) : Pair := (w.1-g*w.2,w.2-g*w.1)
def scale (g : Int) (s : State) : State := (sq (1-g)*s.1,sq (1+g)*s.2)

theorem prediction (w : Wide) : output (pack w) = raw w := by
  induction w with
  | nil => rfl
  | cons a w ih =>
    rcases a with ⟨a,b⟩
    simp only [pack,raw,add,output,sq] at *
    grind

theorem merge (v w : Wide) : pack (v++w) = add (pack v) (pack w) := by
  induction v with
  | nil => simp [pack,add]
  | cons a v ih =>
    rcases a with ⟨a,b⟩
    simp [pack,ih,add,Int.add_assoc]

theorem update (g : Int) (w : Wide) : pack (w.map (move g)) = scale g (pack w) := by
  induction w with
  | nil => simp [pack,scale]
  | cons a w ih =>
    rcases a with ⟨a,b⟩
    rw [List.map_cons]
    simp only [move,pack] at *
    rw [ih]
    simp only [scale,add,sq,Prod.mk.injEq]
    constructor <;> grind

inductive Event where
  | train (x y rate : Int)
  | grow (v : Wide)

def wide (w : Wide) : Event → Wide
  | .train x y r => w.map (move (drive (raw w) x y r))
  | .grow v => v++w

def small (s : State) : Event → State
  | .train x y r => scale (drive (output s) x y r) s
  | .grow v => add (pack v) s

theorem step (w : Wide) (e : Event) : pack (wide w e) = small (pack w) e := by
  cases e <;> simp [wide,small,update,prediction,merge]

theorem forever (w : Wide) (es : List Event) :
    pack (es.foldl wide w) = es.foldl small (pack w) := by
  induction es generalizing w with
  | nil => rfl
  | cons e es ih => rw [List.foldl_cons,List.foldl_cons,ih,step]

/-- Equality of all future observations is precisely equality of the two sums. -/
def same (v w : Wide) := ∀ es : List Event, raw (es.foldl wide v) = raw (es.foldl wide w)

theorem minimal (v w : Wide) : same v w ↔ pack v = pack w := by
  constructor
  · intro h
    have now : raw v = raw w := h []
    have later := h [.train 1 (raw v-1) 1]
    simp only [List.foldl_cons,List.foldl_nil,wide,← prediction,update] at later
    rw [← prediction,← prediction] at now
    rw [now] at later
    have unit : drive (output (pack w)) 1 (output (pack w)-1) 1 = 1 := by unfold drive; omega
    rw [unit] at later
    simp only [scale,sq,output] at later now
    apply Prod.ext <;> omega
  · intro h es
    rw [← prediction,← prediction,forever,forever,h]

inductive Code where
  | one (p : Int)
  | two (u v : Int)
  deriving DecidableEq, Repr

def encode (s : State) : Code :=
  if s.2 = 0 then .one s.1 else if s.1 = 0 then .one (-s.2) else .two s.1 s.2

def decode : Code → State
  | .one p => (max p 0,max (-p) 0)
  | .two u v => (u,v)

theorem positive (w : Wide) : 0 ≤ (pack w).1 ∧ 0 ≤ (pack w).2 := by
  induction w with
  | nil => decide
  | cons a w ih =>
    rcases a with ⟨a,b⟩
    simp only [pack,add,sq]
    have h (x : Int) : 0 ≤ x*x := by
      by_cases hx : 0 ≤ x
      · exact Int.mul_nonneg hx hx
      · have := Int.mul_nonneg (show 0 ≤ -x by omega) (show 0 ≤ -x by omega)
        rw [Int.neg_mul_neg] at this
        exact this
    exact ⟨Int.add_nonneg (h _) ih.1, Int.add_nonneg (h _) ih.2⟩

theorem restore (w : Wide) : decode (encode (pack w)) = pack w := by
  have := positive w
  unfold encode
  split
  · simp only [decode]; apply Prod.ext <;> simp <;> omega
  split
  · simp only [decode]; apply Prod.ext <;> simp <;> omega
  · rfl

def run (c : Code) (e : Event) := encode (small (decode c) e)

theorem compressed (w : Wide) (es : List Event) :
    es.foldl run (encode (pack w)) = encode (pack (es.foldl wide w)) := by
  induction es generalizing w with
  | nil => rfl
  | cons e es ih =>
    rw [List.foldl_cons,List.foldl_cons,← ih]
    simp only [run,restore,step]

theorem exact (w : Wide) (es : List Event) :
    output (decode (es.foldl run (encode (pack w)))) = raw (es.foldl wide w) := by
  rw [compressed,restore,prediction]

theorem collapse (s : State) (g : Int) (h : g = 1 ∨ g = -1) :
    ∃ p, encode (scale g s) = .one p := by
  rcases h with rfl | rfl <;> simp [encode,scale,sq] <;> split <;> simp

theorem staysSmall (p x y r : Int) :
    ∃ q, run (.one p) (.train x y r) = .one q := by
  have h : max p 0 = 0 ∨ max (-p) 0 = 0 := by omega
  rcases h with h | h <;> simp [run,decode,small,encode,scale,h] <;> split <;> simp

theorem witness :
    raw [(1,4)] = raw [(2,2)] ∧
    raw (wide [(1,4)] (.train 1 15 1)) = -36 ∧
    raw (wide [(2,2)] (.train 1 15 1)) = 0 ∧
    encode (pack [(1,4)]) = .two 25 9 ∧
    run (.two 25 9) (.train 1 15 1) = .one (-36) ∧
    run (.one (-36)) (.grow [(1,0)]) = .two 1 37 := by
  decide +kernel

/- A shared controller sees only the vector of outputs and the new
sample. It may couple the updates of every block, e.g. through a loss. -/
variable {I X : Type}
def fullStep (policy : (I → Int) → X → I → Event)
    (w : I → Wide) (x : X) (i : I) :=
  wide (w i) (policy (fun j => raw (w j)) x i)

def compactStep (policy : (I → Int) → X → I → Event)
    (c : I → Code) (x : X) (i : I) :=
  run (c i) (policy (fun j => output (decode (c j))) x i)

def compileBank (w : I → Wide) := fun i => encode (pack (w i))

theorem bank (policy : (I → Int) → X → I → Event) (w : I → Wide) (xs : List X) :
    xs.foldl (compactStep policy) (compileBank w) =
    compileBank (xs.foldl (fullStep policy) w) := by
  induction xs generalizing w with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons,List.foldl_cons,← ih]
    have h : compactStep policy (compileBank w) x = compileBank (fullStep policy w x) := by
      funext i
      simp only [compactStep,compileBank,run,restore,prediction,fullStep,step]
    rw [h]

theorem observable (policy : (I → Int) → X → I → Event) (w : I → Wide)
    (xs : List X) (readout : (I → Int) → Int) :
    readout (fun j => output (decode (xs.foldl (compactStep policy) (compileBank w) j))) =
    readout (fun j => raw (xs.foldl (fullStep policy) w j)) := by
  rw [bank]
  simp only [compileBank,restore,prediction]

/-- Every sufficient representation distinguishes distinct packed states.
This is minimality of the equivalence classes, not a byte claim. -/
theorem necessary {A : Type} (rep : Wide → A)
    (sufficient : ∀ v w, rep v = rep w → same v w)
    (v w : Wide) (diff : pack v ≠ pack w) : rep v ≠ rep w :=
  fun eq => diff ((minimal v w).mp (sufficient v w eq))

end Future
