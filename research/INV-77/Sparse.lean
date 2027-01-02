import Std
namespace Sparse
abbrev Net := List Nat
abbrev Bag := List (Nat × Nat)
abbrev View := (Nat → Nat) → Nat
def keys (b : Bag) := b.map Prod.fst
def good (b : Bag) := (keys b).Nodup ∧ ∀ z ∈ b, 0 < z.2
def dot (w : Net) : View := fun f => (w.map f).sum
def mass : Bag → View
  | [],_ => 0
  | (i,n)::b,f => n*f i + mass b f
def bin (k i : Nat) : Nat := if i=k then 1 else 0
def represents (w : Net) (b : Bag) := good b ∧ ∀ f, mass b f = dot w f

def put (i n : Nat) : Bag → Bag
  | [] => [(i,n)]
  | (j,m)::b => if i=j then (j,m+n)::b else (j,m)::put i n b

theorem member (i n k : Nat) (b : Bag) :
    k ∈ keys (put i n b) ↔ k=i ∨ k ∈ keys b := by
  induction b with
  | nil => simp [keys,put]
  | cons z b ih =>
    rcases z with ⟨j,m⟩
    rw [put]
    split <;> simp only [keys,List.map_cons,List.mem_cons] at * <;> grind

theorem insert (i n : Nat) (b : Bag) (hn : 0<n) (ok : good b) :
    good (put i n b) := by
  induction b with
  | nil => simp [put,good,keys,hn]
  | cons z b ih =>
    rcases z with ⟨j,m⟩
    simp only [good,keys,List.map_cons,List.nodup_cons,List.forall_mem_cons] at ok
    have tail := ih ⟨ok.1.2,ok.2.2⟩
    rw [put]
    split
    · simp only [good,keys,List.map_cons,List.nodup_cons,List.forall_mem_cons]
      exact ⟨ok.1,by omega,ok.2.2⟩
    · rename_i ne
      have miss : j ∉ keys (put i n b) := by
        rw [member]
        exact not_or.mpr ⟨Ne.symm ne,ok.1.1⟩
      simp only [good,keys,List.map_cons,List.nodup_cons,List.forall_mem_cons]
      exact ⟨⟨miss,tail.1⟩,ok.2.1,tail.2⟩

theorem weigh (i n : Nat) (b : Bag) (f : Nat → Nat) :
    mass (put i n b) f = n*f i + mass b f := by
  induction b with
  | nil => simp [put,mass]
  | cons z b ih =>
    rcases z with ⟨j,m⟩
    rw [put]
    split
    · subst j; simp only [mass,Nat.add_mul]; omega
    · simp only [mass,ih]; omega

def pack : Net → Bag
  | [] => []
  | i::w => put i 1 (pack w)

theorem initial (w : Net) : represents w (pack w) := by
  induction w with
  | nil => simp [represents,pack,mass,dot,good,keys]
  | cons i w ih =>
    refine ⟨insert i 1 _ (by decide) ih.1,?_⟩
    intro f
    simp [pack,weigh,ih.2,dot]

def regroup (g : Nat → Nat) : Bag → Bag
  | [] => []
  | (i,n)::b => put (g i) n (regroup g b)

theorem moved (g : Nat → Nat) (b : Bag) (ok : good b) :
    good (regroup g b) ∧ ∀ f, mass (regroup g b) f = mass b (f ∘ g) := by
  induction b with
  | nil => simp [good,regroup,keys,mass]
  | cons z b ih =>
    rcases z with ⟨i,n⟩
    simp only [good,keys,List.map_cons,List.nodup_cons,List.forall_mem_cons] at ok
    obtain ⟨h,e⟩ := ih ⟨ok.1.2,ok.2.2⟩
    refine ⟨insert _ _ _ ok.2.1 h,?_⟩
    intro f
    simp [regroup,weigh,e,mass]

theorem support (w : Net) (b : Bag) (ok : represents w b) (i : Nat) :
    i ∈ keys b ↔ i ∈ w := by
  have a : ∀ t : Bag, good t → (0 < mass t (bin i) ↔ i ∈ keys t) := by
    intro t h
    induction t with
    | nil => simp [mass,keys]
    | cons z t ih =>
      rcases z with ⟨j,m⟩
      simp only [good,keys,List.map_cons,List.nodup_cons,List.forall_mem_cons] at h
      specialize ih ⟨h.1.2,h.2.2⟩
      simp only [keys,List.map_cons,List.mem_cons,mass] at ih ⊢
      by_cases eq : j=i
      · subst j; simp [bin]; omega
      · simp [bin,eq,Ne.symm eq] at ih ⊢; exact ih
  rw [← a b ok.1,ok.2]
  clear ok
  induction w with
  | nil => simp [dot]
  | cons j w ih =>
    simp only [dot,List.map_cons,List.sum_cons,List.mem_cons] at *
    by_cases h : j=i
    · subst j; simp [bin]; omega
    · simp [bin,h,Ne.symm h] at *; exact ih

def pop (i : Nat) : Bag → Bag
  | [] => []
  | (j,n)::b => if i=j then (if n=1 then b else (j,n-1)::b)
                else (j,n)::pop i b

theorem subkeys (b : Bag) (i : Nat) : keys (pop i b) ⊆ keys b := by
  induction b with
  | nil => simp [pop]
  | cons z b ih =>
    rcases z with ⟨j,n⟩
    rw [pop]
    intro k hk
    split at hk
    · split at hk
      · exact List.mem_cons_of_mem j hk
      · exact hk
    · simp only [keys,List.map_cons,List.mem_cons] at hk ⊢
      exact hk.imp_right (fun h => ih h)

theorem removed (b : Bag) (i : Nat) (ok : good b) (hi : i ∈ keys b) :
    good (pop i b) ∧ ∀ f, mass b f = f i + mass (pop i b) f := by
  induction b with
  | nil => simp [keys] at hi
  | cons z b ih =>
    rcases z with ⟨j,n⟩
    simp only [good,keys,List.map_cons,List.nodup_cons,List.forall_mem_cons] at ok
    have tail : good b := ⟨ok.1.2,ok.2.2⟩
    rw [pop]
    split
    · subst j
      split
      · subst n; exact ⟨tail,by simp [mass]⟩
      · refine ⟨?_,?_⟩
        · simp only [good,keys,List.map_cons,List.nodup_cons,List.forall_mem_cons]
          exact ⟨ok.1,by omega,ok.2.2⟩
        · intro f
          simp only [mass,Nat.sub_mul,Nat.one_mul]
          have := Nat.mul_le_mul_right (f i) ok.2.1
          simp only [Nat.one_mul] at this
          omega
    · rename_i h
      obtain ⟨p,e⟩ := ih tail ((List.mem_cons.mp hi).resolve_left h)
      constructor
      · simp only [good,keys,List.map_cons,List.nodup_cons,List.forall_mem_cons]
        exact ⟨⟨fun a => ok.1.1 (subkeys b i a),p.1⟩,ok.2.1,p.2⟩
      · intro f; simp only [mass,e]; omega

theorem permSum {u v : Net} (h : u.Perm v) : u.sum = v.sum := by
  induction h with
  | nil => rfl
  | cons _ _ ih => simp [ih]
  | swap => simp [Nat.add_left_comm]
  | trans _ _ ih jh => exact ih.trans jh

inductive Op where
  | all (g : Nat → Nat)
  | one (i j : Nat)

abbrev Policy := View → Op

def wide (w : Net) (c : Policy) : Net :=
  match c (dot w) with
  | .all g => w.map g
  | .one i j => if i ∈ w then j :: w.erase i else w

def run (b : Bag) (c : Policy) : Bag :=
  match c (mass b) with
  | .all g => regroup g b
  | .one i j => if i ∈ keys b then put j 1 (pop i b) else b

theorem step (w : Net) (b : Bag) (ok : represents w b) (c : Policy) :
    represents (wide w c) (run b c) := by
  unfold wide run
  rw [show mass b = dot w from funext ok.2]
  cases c (dot w) with
  | all g =>
    obtain ⟨h,e⟩ := moved g b ok.1
    refine ⟨h,?_⟩
    intro f; rw [e,ok.2]; simp [dot,List.map_map]
  | one i j =>
    simp only [support w b ok]
    split
    · rename_i hi
      obtain ⟨h,e⟩ := removed b i ok.1 ((support w b ok i).mpr hi)
      refine ⟨insert j 1 _ (by decide) h,?_⟩
      intro f
      have a := e f
      rw [ok.2] at a
      have p := permSum ((List.perm_cons_erase hi).map f)
      simp only [weigh,dot,List.map_cons,List.sum_cons,Nat.one_mul] at p a ⊢
      omega
    · exact ok

theorem forever (w : Net) (cs : List Policy) :
    represents (cs.foldl wide w) (cs.foldl run (pack w)) := by
  suffices ∀ v b, represents v b → represents (cs.foldl wide v) (cs.foldl run b) from
    this w _ (initial w)
  induction cs with
  | nil => exact fun _ _ h => h
  | cons c cs ih => exact fun v b h => ih _ _ (step v b h c)

theorem size (w : Net) (b : Bag) (ok : represents w b) :
    b.length = (pack w).length ∧ b.length ≤ w.length := by
  have p := (List.perm_ext_iff_of_nodup ok.1.1 (initial w).1.1).mpr
    (by intro i; rw [support w b ok,support w _ (initial w)])
  have sub : keys b ⊆ w := fun i h => (support w b ok i).mp h
  simpa [keys] using And.intro p.length_eq (ok.1.1.length_le_of_subset sub)

abbrev Bytes := List UInt8
def digits : Nat → Nat → Bytes
  | 0,_ => []
  | n+1,x => UInt8.ofNat x :: digits n (x/256)
def value : Bytes → Nat
  | [] => 0
  | x::xs => x.toNat + 256*value xs

theorem digitsSize (k x : Nat) : (digits k x).length = k := by
  induction k generalizing x <;> simp_all [digits]

theorem recover (k x : Nat) (h : x < 256^k) : value (digits k x) = x := by
  induction k generalizing x with
  | zero => simp at h; simp [digits,value,h]
  | succ k ih =>
    rw [Nat.pow_succ] at h
    rw [digits,value,ih _ ((Nat.div_lt_iff_lt_mul (by decide)).mpr h)]
    exact Nat.mod_add_div x 256

def wire (k m : Nat) : Bag → Bytes
  | [] => []
  | (x,n)::b => digits k x ++ (digits m n ++ wire k m b)

def loadBag (k m : Nat) : Nat → Bytes → Bag
  | 0,_ => []
  | t+1,xs =>
    let ys := xs.drop k
    (value (xs.take k),value (ys.take m)) :: loadBag k m t (ys.drop m)

theorem wireSize (k m : Nat) (b : Bag) :
    (wire k m b).length = (k+m)*b.length := by
  induction b with
  | nil => simp [wire]
  | cons z b ih =>
    rcases z with ⟨i,n⟩
    simp only [wire,List.length_append,digitsSize,ih,List.length_cons,Nat.mul_succ]
    omega

theorem restore (k m : Nat) (b : Bag)
    (fits : ∀ z ∈ b, z.1 < 256^k ∧ z.2 < 256^m) :
    loadBag k m b.length (wire k m b) = b := by
  induction b with
  | nil => rfl
  | cons z b ih =>
    rcases z with ⟨i,n⟩
    rw [List.forall_mem_cons] at fits
    have take (a x : Nat) (xs : Bytes) : (digits a x ++ xs).take a = digits a x := by
      exact List.take_left' (digitsSize a x)
    have drop (a x : Nat) (xs : Bytes) : (digits a x ++ xs).drop a = xs := by
      exact List.drop_left' (digitsSize a x)
    simp only [List.length_cons,wire,loadBag,take,drop,recover k i fits.1.1,
      recover m n fits.1.2,ih fits.2]

theorem countBound (b : Bag) (z : Nat × Nat) (hz : z ∈ b) :
    z.2 ≤ mass b (fun _ => 1) := by
  induction b with
  | nil => simp at hz
  | cons a b ih =>
    rcases a with ⟨i,n⟩
    simp only [mass,Nat.mul_one]
    rcases List.mem_cons.mp hz with e|e
    · subst z; omega
    · have := ih e; omega

theorem total (w : Net) : dot w (fun _ => 1) = w.length := by
  induction w with
  | nil => rfl
  | cons i w ih =>
    simp only [dot,List.map_cons,List.sum_cons,List.length_cons] at *
    omega

def safe (limit : Nat) (c : Policy) : Prop :=
  ∀ v, match c v with
    | .all g => ∀ i < limit, g i < limit
    | .one _ j => j < limit

theorem legal (w : Net) (limit : Nat) (hw : ∀ i ∈ w, i < limit)
    (cs : List Policy) (hc : ∀ c ∈ cs, safe limit c) :
    (cs.foldl wide w).length = w.length ∧ ∀ i ∈ cs.foldl wide w, i < limit := by
  induction cs generalizing w with
  | nil => exact ⟨rfl,hw⟩
  | cons c cs ih =>
    rw [List.forall_mem_cons] at hc
    have h := hc.1 (dot w)
    have a : (wide w c).length = w.length ∧ ∀ i ∈ wide w c, i < limit := by
      unfold wide
      cases eq : c (dot w) with
      | all g =>
        rw [eq] at h
        refine ⟨List.length_map _,?_⟩
        intro j hj
        obtain ⟨i,hi,rfl⟩ := List.mem_map.mp hj
        exact h i (hw i hi)
      | one i j =>
        rw [eq] at h
        dsimp only
        split
        · rename_i hi
          refine ⟨by simpa only [List.length_cons] using (List.perm_cons_erase hi).length_eq.symm,?_⟩
          intro k hk
          rcases List.mem_cons.mp hk with e|e
          · subst k; exact h
          · exact hw _ (List.mem_of_mem_erase e)
        · exact ⟨rfl,hw⟩
    obtain ⟨len,good'⟩ := ih _ a.2 hc.2
    exact ⟨len.trans a.1,good'⟩

def bytesPerKey (d : Nat) := (d+4)/4
theorem ternary (d : Nat) : 3^(d+1) ≤ 256^(bytesPerKey d) := by
  have a : 3^(d+1) ≤ 4^(d+1) := Nat.pow_le_pow_left (by decide) _
  have b : d+1 ≤ 4*bytesPerKey d := by unfold bytesPerKey; omega
  have c := Nat.pow_le_pow_right (show 0 < (4:Nat) by decide) b
  rw [Nat.pow_mul] at c
  exact Nat.le_trans a c

/-- The caller knows the key and count widths. Record count is
recovered from payload length. No table of all possible keys. -/
theorem checkpoint (d m : Nat) (w : Net) (cs : List Policy)
    (cap : w.length < 256^m) (hw : ∀ i ∈ w, i < 3^(d+1))
    (hc : ∀ c ∈ cs, safe (3^(d+1)) c) :
    let v := cs.foldl wide w
    let b := cs.foldl run (pack w)
    let k := bytesPerKey d
    let xs := wire k m b
    xs.length = (k+m)*(pack v).length ∧ b.length ≤ w.length ∧
    represents v (loadBag k m (xs.length / (k+m)) xs) := by
  dsimp only
  have h := forever w cs
  obtain ⟨eq,le⟩ := size _ _ h
  obtain ⟨len,ok⟩ := legal w _ hw cs hc
  rw [wireSize]
  have pos : 0 < bytesPerKey d + m := by unfold bytesPerKey; omega
  refine ⟨by rw [eq],by omega,?_⟩
  rw [Nat.mul_div_cancel_left _ pos,restore]
  · exact h
  intro z hz
  have it : z.1 ∈ keys (cs.foldl run (pack w)) := List.mem_map.mpr ⟨z,hz,rfl⟩
  have val := ok _ ((support _ _ h _).mp it)
  have bd := countBound _ _ hz
  rw [h.2,total,len] at bd
  exact ⟨Nat.lt_of_lt_of_le val (ternary d),by omega⟩
end Sparse
