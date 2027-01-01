/-!
# INV-70: coste de toda la vida de una biblioteca frente a cualquier aprendiz

Una tarea es `f : Nat → α` sobre las entradas `i < n`. `b` es la predicción de partida y el
residual `f ≠ b` vive en un conjunto OCULTO `S` con `S.length ≤ r`, común a todas las tareas.
Una etiqueta es el valor `f i`. Un rival es cualquier árbol adaptativo: el teorema cuantifica sobre
todos, así que cubre memoria del historial y cómputo ilimitados. No hay red neuronal en este archivo.
-/
namespace CPRN.Lifetime

variable {α : Type} [DecidableEq α]

/-! ## Cualquier aprendiz -/

inductive Learner (α : Type) where
  | stop (h : Nat → α)
  | ask (i : Nat) (k : α → Learner α)

def path : Learner α → (Nat → α) → List Nat
  | .stop _, _ => []
  | .ask i k, f => i :: path (k (f i)) f

def out : Learner α → (Nat → α) → (Nat → α)
  | .stop h, _ => h
  | .ask i k, f => out (k (f i)) f

def cost (t : Learner α) (f : Nat → α) : Nat := (path t f).length

/-- Acierta todas las entradas de todas las tareas de la clase. -/
def Exact (n : Nat) (C : (Nat → α) → Prop) (t : Learner α) : Prop :=
  ∀ f, C f → ∀ i, i < n → out t f i = f i

/-- Cambia una sola entrada. -/
def put (f : Nat → α) (i : Nat) (y : α) : Nat → α := fun j => if j = i then y else f j

omit [DecidableEq α] in
theorem unseen (t : Learner α) (f g : Nat → α) (h : ∀ i, i ∈ path t f → g i = f i) :
    out t g = out t f := by
  induction t with
  | stop _ => rfl
  | ask i k ih =>
    have hi : g i = f i := h i (by simp [path])
    simp only [out, hi]
    exact ih (f i) (fun j hj => h j (by simp [path, hj]))

theorem nodup_length (l s : List Nat) (nd : l.Nodup) (sub : ∀ i, i ∈ l → i ∈ s) :
    l.length ≤ s.length := by
  induction l generalizing s with
  | nil => simp
  | cons a l ih =>
    have ha : a ∈ s := sub a (by simp)
    rw [List.nodup_cons] at nd
    have h := ih (s.erase a) nd.2 (fun i hi => by
      have ne : i ≠ a := fun e => nd.1 (e ▸ hi)
      exact (List.mem_erase_of_ne ne).2 (sub i (by simp [hi])))
    rw [List.length_erase_of_mem ha] at h
    have pos := List.length_pos_of_mem ha
    simp only [List.length_cons]
    omega

omit [DecidableEq α] in
/-- Presupuesto insuficiente implica errores: si `t` acierta en `f`, falla en al menos
    `q.length - cost` de las tareas vecinas que cambian una sola entrada de `q`. -/
theorem shortfall (t : Learner α) (f alt : Nat → α) (q : List Nat) (nd : q.Nodup)
    (ok : ∀ i, i ∈ q → out t f i = f i) (ne : ∀ i, i ∈ q → alt i ≠ f i) :
    ∃ bad : List Nat, bad.Nodup ∧ (∀ i, i ∈ bad → i ∈ q) ∧ q.length ≤ cost t f + bad.length ∧
      ∀ i, i ∈ bad → out t (put f i (alt i)) i ≠ put f i (alt i) i := by
  refine ⟨q.filter (fun i => !(path t f).contains i), nd.filter _,
    fun i hi => (List.mem_filter.1 hi).1, ?_, ?_⟩
  · have h := nodup_length q (path t f ++ q.filter (fun i => !(path t f).contains i)) nd
      (fun i hi => by
        by_cases hp : i ∈ path t f
        · simp [hp]
        · simp [hp, hi])
    simpa [cost] using h
  · intro i hi
    have hq := (List.mem_filter.1 hi).1
    have hp : i ∉ path t f := by simpa using (List.mem_filter.1 hi).2
    rw [unseen t f (put f i (alt i)) (fun j hj => by
      have : j ≠ i := fun e => hp (e ▸ hj)
      simp [put, this]), ok i hq]
    simpa [put] using (ne i hq).symm

omit [DecidableEq α] in
/-- Cota inferior para todo aprendiz exacto: paga cada entrada que por sí sola podría cambiar. -/
theorem lower {n : Nat} {C : (Nat → α) → Prop} {t : Learner α} (ex : Exact n C t)
    (f alt : Nat → α) (hf : C f) (q : List Nat) (nd : q.Nodup) (lt : ∀ i, i ∈ q → i < n)
    (ne : ∀ i, i ∈ q → alt i ≠ f i) (near : ∀ i, i ∈ q → C (put f i (alt i))) :
    q.length ≤ cost t f := by
  obtain ⟨bad, _, sub, len, wrong⟩ := shortfall t f alt q nd (fun i hi => ex f hf i (lt i hi)) ne
  cases bad with
  | nil => simpa using len
  | cons i _ =>
    have hi := sub i (by simp)
    exact absurd (ex _ (near i hi) i (lt i hi)) (wrong i (by simp))

/-! ## La política de la biblioteca es uno de esos aprendices -/

/-- Tareas compatibles con lo ya descubierto (`known`) y con la promesa `|S| ≤ r`. -/
def Fam (n r : Nat) (b : Nat → α) (known : List Nat) (f : Nat → α) : Prop :=
  ∃ S : List Nat, S.length ≤ r ∧ (∀ i, i ∈ known → i ∈ S) ∧ ∀ i, i < n → f i ≠ b i → i ∈ S

def scan : List Nat → (Nat → α) → Learner α
  | [], h => .stop h
  | i :: q, h => .ask i (fun y => scan q (put h i y))

omit [DecidableEq α] in
theorem scan_path (q : List Nat) (h f : Nat → α) : path (scan q h) f = q := by
  induction q generalizing h with
  | nil => rfl
  | cons i q ih => simp [scan, path, ih]

omit [DecidableEq α] in
theorem scan_out (q : List Nat) (h f : Nat → α) (i : Nat) :
    out (scan q h) f i = if i ∈ q then f i else h i := by
  induction q generalizing h with
  | nil => simp [scan, out]
  | cons a q ih =>
    simp only [scan, out, ih, put, List.mem_cons]
    by_cases hq : i ∈ q
    · simp [hq]
    · by_cases ha : i = a <;> simp [hq, ha]

/-- Con el soporte completo reutiliza; mientras falte algo por descubrir, mide todo. -/
def policy (n r : Nat) (b : Nat → α) (known : List Nat) : Learner α :=
  if known.length = r then scan known b else scan (List.range n) b

def price (n r : Nat) (known : List Nat) : Nat := if known.length = r then r else n

omit [DecidableEq α] in
theorem policy_cost (n r : Nat) (b : Nat → α) (known : List Nat) (f : Nat → α) :
    cost (policy n r b known) f = price n r known := by
  unfold cost policy price
  split <;> simp_all [scan_path]

theorem complete (known S : List Nat) (nd : known.Nodup) (sub : ∀ i, i ∈ known → i ∈ S)
    (len : S.length ≤ known.length) (i : Nat) (hi : i ∈ S) : i ∈ known := by
  apply Classical.byContradiction
  intro no
  have h := nodup_length (i :: known) S (List.nodup_cons.2 ⟨no, nd⟩) (fun j hj => by
    rcases List.mem_cons.1 hj with e | hj
    · exact e ▸ hi
    · exact sub j hj)
  simp only [List.length_cons] at h
  omega

omit [DecidableEq α] in
theorem policy_exact (n r : Nat) (b : Nat → α) (known : List Nat) (nd : known.Nodup) :
    Exact n (Fam n r b known) (policy n r b known) := by
  intro f ⟨S, len, sub, supp⟩ i hi
  unfold policy
  split
  next full =>
    rw [scan_out]
    split
    · rfl
    next no =>
      apply Classical.byContradiction
      intro ne
      exact no (complete known S nd sub (by omega) i (supp i hi (fun e => ne e.symm)))
  · simp [scan_out, hi]

omit [DecidableEq α] in
/-- OPTIMALIDAD. Con el mismo historial y la misma promesa, ningún aprendiz exacto tiene mejor peor
    caso: en la tarea `b` paga al menos lo que la política paga en cualquier tarea. -/
theorem optimal (n r : Nat) (b alt : Nat → α) (ne : ∀ i, alt i ≠ b i) (known : List Nat)
    (nd : known.Nodup) (lt : ∀ i, i ∈ known → i < n) (len : known.length ≤ r)
    (t : Learner α) (ex : Exact n (Fam n r b known) t) (f : Nat → α) :
    cost (policy n r b known) f ≤ cost t b := by
  have hb : Fam n r b known b := ⟨known, len, fun _ h => h, fun i _ h => absurd rfl h⟩
  rw [policy_cost]
  unfold price
  split
  next full =>
    rw [← full]
    exact lower ex b alt hb known nd lt (fun i _ => ne i) (fun i hi =>
      ⟨known, len, fun _ h => h, fun j _ hj => by
        by_cases e : j = i
        · exact e ▸ hi
        · simp [put, e] at hj⟩)
  next part =>
    have h := lower ex b alt hb (List.range n) List.nodup_range (fun i hi => by simpa using hi)
      (fun i _ => ne i) (fun i _ =>
        ⟨i :: known, by simp only [List.length_cons]; omega, fun _ h => by simp [h], fun j _ hj => by
          by_cases e : j = i
          · simp [e]
          · simp [put, e] at hj⟩)
    simpa using h

omit [DecidableEq α] in
/-- Sin promesa de estructura, todo aprendiz exacto paga `n` en TODA tarea, tenga la memoria que tenga. -/
theorem no_free_transfer (n : Nat) (t : Learner α) (ex : Exact n (fun _ => True) t)
    (f alt : Nat → α) (ne : ∀ i, alt i ≠ f i) : n ≤ cost t f := by
  have h := lower ex f alt trivial (List.range n) List.nodup_range (fun i hi => by simpa using hi)
    (fun i _ => ne i) (fun _ _ => trivial)
  simpa using h

/-- Un rival que no guarda nada entre tareas paga `n` en cada tarea con menos de `r` residuales. -/
theorem isolated (n r : Nat) (b alt : Nat → α) (ne : ∀ i, alt i ≠ b i) (t : Learner α)
    (ex : Exact n (Fam n r b []) t) (f : Nat → α) (s : List Nat) (short : s.length < r)
    (supp : ∀ i, i < n → f i ≠ b i → i ∈ s) : n ≤ cost t f := by
  have h := lower ex f (fun i => if f i = b i then alt i else b i)
    ⟨s, by omega, by simp, supp⟩ (List.range n) List.nodup_range (fun i hi => by simpa using hi)
    (fun i _ => by
      by_cases e : f i = b i
      · simpa [e] using ne i
      · simpa [e] using fun h => e h.symm)
    (fun i _ => ⟨i :: s, by simp only [List.length_cons]; omega, by simp, fun j hj hne => by
      by_cases e : j = i
      · simp [e]
      · have hne' : f j ≠ b j := by simpa [put, e] using hne
        simp [supp j hj hne']⟩)
  simpa using h

/-! ## Vida completa: descubrir, guardar, reutilizar y pagar -/

/-- Solo usa lo que devolvió el aprendiz (`g`), nunca la tarea verdadera. -/
def grow (n r : Nat) (b : Nat → α) (known : List Nat) (g : Nat → α) : List Nat :=
  if known.length = r then known
  else known ++ (List.range n).filter (fun i => !known.contains i && decide (g i ≠ b i))

structure Result (α : Type) where
  known : List Nat
  rows : List (List α)
  labels : Nat

def life (n r : Nat) (b : Nat → α) : List Nat → List (Nat → α) → Result α
  | known, [] => ⟨known, [], 0⟩
  | known, f :: fs =>
    let t := policy n r b known
    let g := out t f
    let k := grow n r b known g
    let z := life n r b k fs
    ⟨z.known, k.map g :: z.rows, cost t f + z.labels⟩

/-- Lee una tarea archivada usando solo la biblioteca final y su fila. -/
def readRow (b : Nat → α) (known : List Nat) (row : List α) (i : Nat) : α :=
  ((known.zip row).lookup i).getD (b i)

omit [DecidableEq α] in
theorem lookup_row (l more : List Nat) (g : Nat → α) (i : Nat) :
    ((l ++ more).zip (l.map g)).lookup i = if i ∈ l then some (g i) else none := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.cons_append, List.map_cons, List.zip_cons_cons, List.lookup_cons, ih,
      List.mem_cons]
    by_cases e : i = a
    · simp [e]
    · have : (i == a) = false := by simpa using e
      simp [this, e]

/-- Invariante: todo lo descubierto es real, está en rango y no se repite. -/
def Good (n : Nat) (S known : List Nat) : Prop :=
  known.Nodup ∧ ∀ i, i ∈ known → i ∈ S ∧ i < n

/-- La tarea cumple la promesa con el soporte oculto `S`. -/
def Within (n : Nat) (b : Nat → α) (S : List Nat) (f : Nat → α) : Prop :=
  ∀ i, i < n → f i ≠ b i → i ∈ S

theorem grow_spec (n r : Nat) (b f : Nat → α) (S known : List Nat) (len : S.length ≤ r)
    (good : Good n S known) (hf : Within n b S f) :
    let g := out (policy n r b known) f
    let k := grow n r b known g
    (∀ i, i < n → g i = f i) ∧ Good n S k ∧ (∃ more, k = known ++ more) ∧
      ∀ i, i < n → i ∉ k → f i = b i := by
  intro g k
  have eq : ∀ i, i < n → g i = f i := policy_exact n r b known good.1 f
    ⟨S, len, fun i hi => (good.2 i hi).1, hf⟩
  refine ⟨eq, ?_, ?_, ?_⟩
  · simp only [k, grow]
    split
    · exact good
    · refine ⟨List.nodup_append.2 ⟨good.1, List.nodup_range.filter _, ?_⟩, ?_⟩
      · intro x hx y hy e
        subst e
        simp [hx] at hy
      · intro i hi
        rcases List.mem_append.1 hi with h | h
        · exact good.2 i h
        · simp only [List.mem_filter, List.mem_range, Bool.and_eq_true, decide_eq_true_eq] at h
          exact ⟨hf i h.1 (eq i h.1 ▸ h.2.2), h.1⟩
  · simp only [k, grow]
    split
    · exact ⟨[], by simp⟩
    · exact ⟨_, rfl⟩
  · intro i hi no
    apply Classical.byContradiction
    intro ne
    apply no
    simp only [k, grow]
    split
    next full => exact complete known S good.1 (fun j hj => (good.2 j hj).1) (by omega) i (hf i hi ne)
    next part =>
      by_cases h : i ∈ known
      · simp [h]
      · have : g i ≠ b i := by rw [eq i hi]; exact ne
        simp [h, hi, this]

/-- Conservación: tras cualquier secuencia, cada tarea aprendida se recupera exacta. -/
theorem retained (n r : Nat) (b : Nat → α) (S : List Nat) (len : S.length ≤ r)
    (fs : List (Nat → α)) (known : List Nat) (good : Good n S known)
    (all : ∀ f, f ∈ fs → Within n b S f) :
    let z := life n r b known fs
    Good n S z.known ∧ (∃ more, z.known = known ++ more) ∧
      ∀ (j : Nat) (f : Nat → α), fs[j]? = some f → ∃ row, z.rows[j]? = some row ∧
        ∀ i, i < n → readRow b z.known row i = f i := by
  induction fs generalizing known with
  | nil => exact ⟨good, ⟨[], by simp [life]⟩, by simp⟩
  | cons f fs ih =>
    obtain ⟨eq, gk, ⟨m, hm⟩, rest⟩ := grow_spec n r b f S known len good (all f (by simp))
    obtain ⟨gz, ⟨m', hm'⟩, mem⟩ := ih _ gk (fun f' h => all f' (by simp [h]))
    refine ⟨gz, ⟨m ++ m', ?_⟩, ?_⟩
    · simp only [life]
      rw [hm', hm, List.append_assoc]
    · intro j f' hj
      cases j with
      | succ j => simpa [life] using mem j f' (by simpa using hj)
      | zero =>
        have e : f = f' := by simpa using hj
        subst e
        refine ⟨(grow n r b known (out (policy n r b known) f)).map (out (policy n r b known) f),
          by simp [life], ?_⟩
        intro i hi
        simp only [life, readRow]
        rw [hm', lookup_row]
        split
        · simpa using eq i hi
        next no => simpa using (rest i hi no).symm

/-- Etiquetas pagadas, incluido el descubrimiento: `warm` tareas caras y el resto a precio `r`. -/
theorem spent (n r : Nat) (b : Nat → α) (hr : r ≤ n) (warm rest : List (Nat → α))
    (known : List Nat) (full : (life n r b known warm).known.length = r) :
    (life n r b known (warm ++ rest)).labels ≤ warm.length * n + rest.length * r := by
  induction warm generalizing known with
  | nil =>
    simp only [life] at full
    simp only [List.nil_append, List.length_nil, Nat.zero_mul, Nat.zero_add]
    induction rest with
    | nil => simp [life]
    | cons f fs ih =>
      have same : ∀ g : Nat → α, grow n r b known g = known := fun g => by simp [grow, full]
      simp only [life, same, policy_cost, price, full, ite_true, List.length_cons, Nat.succ_mul]
      omega
  | cons f fs ih =>
    have h := ih _ full
    have p : price n r known ≤ n := by unfold price; split <;> omega
    simp only [List.cons_append, life, policy_cost, List.length_cons, Nat.succ_mul]
    omega

/-- Memoria de índices y valores guardados (la tabla `b`, común, cuesta `n` celdas aparte). -/
def cells (z : Result α) : Nat := z.known.length + (z.rows.map List.length).sum

theorem memory (n r : Nat) (b : Nat → α) (S : List Nat) (len : S.length ≤ r)
    (fs : List (Nat → α)) (known : List Nat) (good : Good n S known)
    (all : ∀ f, f ∈ fs → Within n b S f) :
    cells (life n r b known fs) ≤ r + fs.length * r := by
  have bound : ∀ k, Good n S k → k.length ≤ r := fun k g =>
    Nat.le_trans (nodup_length k S g.1 (fun i hi => (g.2 i hi).1)) len
  have hz := bound _ (retained n r b S len fs known good all).1
  have rows : ((life n r b known fs).rows.map List.length).sum ≤ fs.length * r := by
    clear hz
    induction fs generalizing known with
    | nil => simp [life]
    | cons f fs ih =>
      have gk := (grow_spec n r b f S known len good (all f (by simp))).2.1
      have h := ih _ gk (fun f' h => all f' (by simp [h]))
      have := bound _ gk
      simp only [life, List.map_cons, List.sum_cons, List.length_map, List.length_cons, Nat.succ_mul]
      omega
  unfold cells
  omega

/-- VENTAJA NETA. Si el soporte queda descubierto en `warm` tareas, `4r ≤ n` y hay al menos
    `4·warm` tareas posteriores con menos de `r` residuales, la biblioteca paga como máximo la mitad
    de etiquetas que CUALQUIER familia de aprendices exactos sin memoria, descubrimiento incluido. -/
theorem half (n r : Nat) (b alt : Nat → α) (ne : ∀ i, alt i ≠ b i) (warm rest : List (Nat → α))
    (full : (life n r b [] warm).known.length = r) (small : 4 * r ≤ n)
    (many : 4 * warm.length ≤ rest.length)
    (sparse : ∀ f, f ∈ rest → ∃ s : List Nat, s.length < r ∧ Within n b s f)
    (rival : (Nat → α) → Learner α) (ex : ∀ f, Exact n (Fam n r b []) (rival f)) :
    2 * (life n r b [] (warm ++ rest)).labels ≤
      ((warm ++ rest).map (fun f => cost (rival f) f)).sum := by
  have ours := spent n r b (by omega) warm rest [] full
  have theirs : rest.length * n ≤ (rest.map (fun f => cost (rival f) f)).sum := by
    clear many ours
    induction rest with
    | nil => simp
    | cons f fs ih =>
      obtain ⟨s, hs, hw⟩ := sparse f (by simp)
      have h := isolated n r b alt ne (rival f) (ex f) f s hs hw
      have t := ih (fun f' h' => sparse f' (by simp [h']))
      simp only [List.length_cons, Nat.succ_mul, List.map_cons, List.sum_cons]
      omega
  have a : 4 * warm.length * n ≤ rest.length * n := Nat.mul_le_mul_right n many
  have c : rest.length * (4 * r) ≤ rest.length * n := Nat.mul_le_mul_left _ small
  rw [Nat.mul_assoc] at a
  rw [Nat.mul_left_comm] at c
  rw [List.map_append, List.sum_append]
  omega

/-! ## Límites: lo que ningún teorema puede conceder -/

/-- «Al menos el doble que todo rival con el mismo acceso» es contradictorio si el rival puede
    ejecutar la misma política: obliga a que la utilidad propia sea cero. -/
theorem no_double {ι : Type} (score : ι → Nat) (ours : ι)
    (claim : ∀ rival, 2 * score rival ≤ score ours) : score ours = 0 := by
  have := claim ours
  omega

/-- Control negativo: con la promesa rota (dos residuales, `r = 1`) el archivo falla en silencio. -/
theorem broken_promise :
    let b : Nat → Bool := fun _ => false
    let z := life 3 1 b [] [fun i => i == 0, fun i => i == 1]
    (z.rows[1]?.map fun row => readRow b z.known row 1) = some false := by decide

/-- Las hipótesis de `half` se cumplen: una tarea descubre, ocho reutilizan, 32 etiquetas. -/
theorem witness :
    let b : Nat → Bool := fun _ => false
    let warm : List (Nat → Bool) := [fun i => i == 3 || i == 11]
    let rest : List (Nat → Bool) := List.replicate 8 (fun i => i == 11)
    (life 16 2 b [] warm).known.length = 2 ∧ (life 16 2 b [] (warm ++ rest)).labels = 32 ∧
      cells (life 16 2 b [] (warm ++ rest)) = 20 := by decide

end CPRN.Lifetime
