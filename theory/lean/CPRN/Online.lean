import CPRN.Lifetime
/-!
# INV-70b: biblioteca con ruido acotado y SIN conocer `r` ni `n`

Cada tarea tiene una verdad `truth`, respuestas a consultas `ask` y una lista `uses` de entradas que
se sirven y cuya observación llega DESPUÉS de responder. Consultas y observaciones se desvían de la
verdad como mucho `L`, y el ruido puede ser distinto cada vez. El algoritmo no recibe `S`, ni su
tamaño, ni el dominio: `S` solo aparece en los enunciados.
-/
namespace CPRN.Online
open CPRN.Lifetime

abbrev near (e x y : Int) : Prop := -e ≤ x - y ∧ x - y ≤ e

structure Task where
  truth : Nat → Int
  ask : Nat → Int
  uses : List (Nat × Int)

/-- Sirve las entradas en orden. Devuelve posiciones conocidas, respuestas y fallos corregidos. -/
def serve (L : Int) (b : Nat → Int) :
    List Nat → (Nat → Int) → List (Nat × Int) → List Nat × (Nat → Int) × Nat
  | k, g, [] => (k, g, 0)
  | k, g, (i, o) :: us =>
    if i ∈ k ∨ near L o (b i) then serve L b k g us
    else
      let r := serve L b (k ++ [i]) (put g i o) us
      (r.1, r.2.1, r.2.2 + 1)

structure Result where
  known : List Nat
  rows : List (List Int)
  labels : Nat
  mistakes : Nat

def online (L : Int) (b : Nat → Int) : List Nat → List Task → Result
  | k, [] => ⟨k, [], 0, 0⟩
  | k, t :: ts =>
    let q := scan k b
    let r := serve L b k (out q t.ask) t.uses
    let z := online L b r.1 ts
    ⟨z.known, r.1.map r.2.1 :: z.rows, cost q t.ask + z.labels, r.2.2 + z.mistakes⟩

/-- Supuestos sobre el mundo: ruido acotado y residuales dentro de un `S` que el algoritmo no ve. -/
def Honest (L : Int) (b : Nat → Int) (S : List Nat) (t : Task) : Prop :=
  (∀ i, near L (t.ask i) (t.truth i)) ∧ (∀ u, u ∈ t.uses → near L u.2 (t.truth u.1)) ∧
    ∀ i, t.truth i ≠ b i → i ∈ S

def Inv (L : Int) (b f : Nat → Int) (k : List Nat) (g : Nat → Int) : Prop :=
  (∀ i, i ∈ k → near L (g i) (f i)) ∧ ∀ i, i ∉ k → g i = b i

theorem serve_spec (L : Int) (b f : Nat → Int) (S : List Nat)
    (supp : ∀ i, f i ≠ b i → i ∈ S) (uses : List (Nat × Int))
    (obs : ∀ u, u ∈ uses → near L u.2 (f u.1)) (k : List Nat) (g : Nat → Int)
    (nd : k.Nodup) (sub : ∀ i, i ∈ k → i ∈ S) (inv : Inv L b f k g) :
    let r := serve L b k g uses
    r.1.Nodup ∧ (∀ i, i ∈ r.1 → i ∈ S) ∧ Inv L b f r.1 r.2.1 ∧ (∃ more, r.1 = k ++ more) ∧
      r.2.2 + k.length = r.1.length ∧
      ∀ u, u ∈ uses → u.1 ∈ r.1 ∨ near (2 * L) (b u.1) (f u.1) := by
  induction uses generalizing k g with
  | nil => exact ⟨nd, sub, inv, ⟨[], by simp [serve]⟩, by simp [serve], by simp⟩
  | cons u us ih =>
    obtain ⟨i, o⟩ := u
    have ho : near L o (f i) := obs (i, o) (by simp)
    have obs' : ∀ u, u ∈ us → near L u.2 (f u.1) := fun u h => obs u (by simp [h])
    by_cases skip : i ∈ k ∨ near L o (b i)
    · obtain ⟨a, c, d, ⟨m, hm⟩, e, h⟩ := ih obs' k g nd sub inv
      simp only [serve, ite_eq_left skip]
      refine ⟨a, c, d, ⟨m, hm⟩, e, fun u hu => ?_⟩
      rcases List.mem_cons.1 hu with rfl | hu
      · rcases skip with hk | hb
        · exact .inl (hm ▸ List.mem_append_left m hk)
        · right
          obtain ⟨h1, h2⟩ := hb
          obtain ⟨h3, h4⟩ := ho
          constructor <;> dsimp only at * <;> omega
      · exact h u hu
    · have hk : i ∉ k := fun h => skip (.inl h)
      have hb : ¬ near L o (b i) := fun h => skip (.inr h)
      have hS : i ∈ S := supp i (fun e => hb (e ▸ ho))
      have nd' : (k ++ [i]).Nodup := by
        rw [List.nodup_append]
        exact ⟨nd, by simp, fun x hx y hy e => by
          rw [List.mem_singleton] at hy
          exact hk (hy ▸ e ▸ hx)⟩
      have sub' : ∀ j, j ∈ k ++ [i] → j ∈ S := fun j hj => by
        rcases List.mem_append.1 hj with h | h
        · exact sub j h
        · exact List.mem_singleton.1 h ▸ hS
      have inv' : Inv L b f (k ++ [i]) (put g i o) := by
        constructor
        · intro j hj
          by_cases e : j = i
          · subst e; simpa [put] using ho
          · have : j ∈ k := by simpa [e] using hj
            simpa [put, e] using inv.1 j this
        · intro j hj
          have hj' : j ∉ k ∧ j ≠ i := by simpa using hj
          simpa [put, hj'.2] using inv.2 j hj'.1
      obtain ⟨a, c, d, ⟨m, hm⟩, e, h⟩ := ih obs' _ _ nd' sub' inv'
      simp only [serve, ite_eq_right skip]
      refine ⟨a, c, d, ⟨[i] ++ m, by rw [hm, List.append_assoc]⟩, ?_, fun u hu => ?_⟩
      · simp only [List.length_append, List.length_singleton] at e
        omega
      · rcases List.mem_cons.1 hu with rfl | hu
        · left
          rw [hm]
          simp
        · exact h u hu

/-- GARANTÍA DE TODA LA VIDA sin conocer `r`, `n` ni `S`, con ruido distinto en cada medida:
    fallos corregidos = posiciones descubiertas, etiquetas y memoria ≤ `T·|S|`, y toda respuesta
    usada se recupera a `2L` (a `L` si los residuales superan `2L`). -/
theorem online_spec (L : Int) (b : Nat → Int) (S : List Nat) (ts : List Task) (k : List Nat)
    (nd : k.Nodup) (sub : ∀ i, i ∈ k → i ∈ S) (hon : ∀ t, t ∈ ts → Honest L b S t) :
    let z := online L b k ts
    z.known.Nodup ∧ (∀ i, i ∈ z.known → i ∈ S) ∧ (∃ more, z.known = k ++ more) ∧
      z.mistakes + k.length = z.known.length ∧ z.labels ≤ ts.length * S.length ∧
      (z.rows.map List.length).sum ≤ ts.length * S.length ∧
      ∀ (j : Nat) (t : Task), ts[j]? = some t → ∃ row, z.rows[j]? = some row ∧
        ∀ u, u ∈ t.uses →
          (0 ≤ L → near (2 * L) (readRow b z.known row u.1) (t.truth u.1)) ∧
          (0 ≤ L → (t.truth u.1 ≠ b u.1 → ¬ near (2 * L) (b u.1) (t.truth u.1)) →
            near L (readRow b z.known row u.1) (t.truth u.1)) := by
  induction ts generalizing k with
  | nil => exact ⟨nd, sub, ⟨[], by simp [online]⟩, by simp [online], by simp [online],
      by simp [online], by simp⟩
  | cons t ts ih =>
    obtain ⟨hask, hobs, hsupp⟩ := hon t (by simp)
    have inv : Inv L b t.truth k (out (scan k b) t.ask) :=
      ⟨fun i hi => by simpa [scan_out, hi] using hask i, fun i hi => by simp [scan_out, hi]⟩
    obtain ⟨a, c, d, ⟨m, hm⟩, e, h⟩ :=
      serve_spec L b t.truth S hsupp t.uses hobs k _ nd sub inv
    obtain ⟨a', c', ⟨m', hm'⟩, e', l', r', q'⟩ :=
      ih _ a c (fun t' h' => hon t' (by simp [h']))
    have len := nodup_length k S nd sub
    have len' := nodup_length _ S a c
    refine ⟨a', c', ⟨m ++ m', ?_⟩, ?_, ?_, ?_, ?_⟩
    · simp only [online]
      rw [hm', hm, List.append_assoc]
    · simp only [online]
      omega
    · simp only [online, cost, scan_path, List.length_cons, Nat.succ_mul]
      omega
    · simp only [online, List.map_cons, List.sum_cons, List.length_map, List.length_cons,
        Nat.succ_mul]
      omega
    · intro j t' hj
      cases j with
      | succ j => simpa [online] using q' j t' (by simpa using hj)
      | zero =>
        have et : t = t' := by simpa using hj
        subst et
        refine ⟨(serve L b k (out (scan k b) t.ask) t.uses).1.map
          (serve L b k (out (scan k b) t.ask) t.uses).2.1, by simp [online], ?_⟩
        intro u hu
        have eq : readRow b (online L b k (t :: ts)).known
            ((serve L b k (out (scan k b) t.ask) t.uses).1.map
              (serve L b k (out (scan k b) t.ask) t.uses).2.1) u.1 =
            (serve L b k (out (scan k b) t.ask) t.uses).2.1 u.1 := by
          simp only [online, readRow]
          rw [hm', lookup_row]
          split
          · simp
          next no => simpa using (d.2 u.1 no).symm
        rw [eq]
        by_cases hk : u.1 ∈ (serve L b k (out (scan k b) t.ask) t.uses).1
        · obtain ⟨h1, h2⟩ := d.1 u.1 hk
          exact ⟨fun _ => ⟨by omega, by omega⟩, fun _ _ => ⟨h1, h2⟩⟩
        · have far := (h u hu).resolve_left hk
          rw [d.2 u.1 hk]
          refine ⟨fun _ => far, fun hL margin => ?_⟩
          have same : t.truth u.1 = b u.1 := Classical.byContradiction fun ne => margin ne far
          rw [same]
          constructor <;> omega

/-- Desde cero, el total de fallos de TODA la vida es a lo sumo `|S|`, sin depender del número de
    tareas, de entradas servidas ni del tamaño del dominio. -/
theorem mistakes_bounded (L : Int) (b : Nat → Int) (S : List Nat) (ts : List Task)
    (hon : ∀ t, t ∈ ts → Honest L b S t) : (online L b [] ts).mistakes ≤ S.length := by
  obtain ⟨a, c, _, e, _⟩ := online_spec L b S ts [] (by simp) (by simp) hon
  have := nodup_length _ S a c
  simp only [List.length_nil] at e
  omega

/-- Base aproximada, como una red consolidada: `S` son solo las entradas donde falla en más de `E`.
    Con tolerancia `L + E` los fallos siguen acotados por `|S|` y el error por `2L + 3E`. -/
theorem approximate_base (L E : Int) (hL : 0 ≤ L) (hE : 0 ≤ E) (b : Nat → Int) (S : List Nat)
    (ts : List Task)
    (noise : ∀ t, t ∈ ts → (∀ i, near L (t.ask i) (t.truth i)) ∧
      ∀ u, u ∈ t.uses → near L u.2 (t.truth u.1))
    (fit : ∀ t, t ∈ ts → ∀ i, i ∉ S → near E (t.truth i) (b i)) :
    let z := online (L + E) b [] ts
    z.mistakes ≤ S.length ∧ z.labels ≤ ts.length * S.length ∧
      ∀ (j : Nat) (t : Task), ts[j]? = some t → ∃ row, z.rows[j]? = some row ∧
        ∀ u, u ∈ t.uses → near (2 * L + 3 * E) (readRow b z.known row u.1) (t.truth u.1) := by
  let fix : Task → Task := fun t => { t with truth := fun i => if i ∈ S then t.truth i else b i }
  have same : ∀ k, online (L + E) b k (ts.map fix) = online (L + E) b k ts := by
    clear noise fit
    induction ts with
    | nil => intro k; rfl
    | cons t ts ih => intro k; simp only [List.map_cons, online, ih, fix]
  have close : ∀ t, t ∈ ts → ∀ i, near E (t.truth i) ((fix t).truth i) := by
    intro t ht i
    by_cases h : i ∈ S
    · simp only [fix, h, ite_true]
      constructor <;> omega
    · simpa only [fix, h, ite_false] using fit t ht i h
  have widen : ∀ x y z : Int, near L x y → near E y z → near (L + E) x z := by
    intro x y z ⟨_, _⟩ ⟨_, _⟩
    constructor <;> omega
  have hon : ∀ t, t ∈ ts.map fix → Honest (L + E) b S t := by
    intro t' ht'
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 ht'
    refine ⟨fun i => widen _ _ _ ((noise t ht).1 i) (close t ht i),
      fun u hu => widen _ _ _ ((noise t ht).2 u hu) (close t ht u.1), fun i ne => ?_⟩
    apply Classical.byContradiction
    intro h
    exact ne (by simp [fix, h])
  have total := mistakes_bounded (L + E) b S (ts.map fix) hon
  obtain ⟨_, _, _, _, lab, _, rd⟩ := online_spec (L + E) b S (ts.map fix) [] (by simp) (by simp) hon
  rw [same] at total lab rd
  rw [List.length_map] at lab
  refine ⟨total, lab, fun j t hj => ?_⟩
  obtain ⟨row, hr, hu⟩ := rd j (fix t) (by simp [hj])
  refine ⟨row, hr, fun u hm => ?_⟩
  obtain ⟨h1, h2⟩ := (hu u hm).1 (by omega)
  obtain ⟨h3, h4⟩ := close t (List.mem_of_getElem? hj) u.1
  constructor <;> omega

/-- Un rival que solo aprende de la retroalimentación: cualquier función del historial. -/
def slips (L : Int) (P : List (Nat × Int) → Nat → Int) :
    List (Nat × Int) → List (Nat × Int) → Nat
  | _, [] => 0
  | h, (i, y) :: us => (if near L (P h i) y then 0 else 1) + slips L P (h ++ [(i, y)]) us

/-- Cota inferior coincidente: a todo predictor de ese tipo se le puede forzar `|S|` fallos. -/
theorem unavoidable (L c : Int) (gap : 2 * L < c) (P : List (Nat × Int) → Nat → Int)
    (b : Nat → Int) (S : List Nat) (nd : S.Nodup) (h : List (Nat × Int)) :
    ∃ f : Nat → Int, (∀ i, f i ≠ b i → i ∈ S) ∧
      slips L P h (S.map fun i => (i, f i)) = S.length := by
  induction S generalizing h with
  | nil => exact ⟨b, fun i h => absurd rfl h, rfl⟩
  | cons i S ih =>
    rw [List.nodup_cons] at nd
    let y := if near L (P h i) (b i) then b i + c else b i
    have wrong : ¬ near L (P h i) y := by
      by_cases e : near L (P h i) (b i)
      · simp only [y, ite_eq_left e]
        intro ⟨h1, h2⟩
        obtain ⟨h3, h4⟩ := e
        omega
      · simpa only [y, ite_eq_right e] using e
    obtain ⟨f, hf, count⟩ := ih nd.2 (h ++ [(i, y)])
    refine ⟨put f i y, fun j hj => ?_, ?_⟩
    · by_cases e : j = i
      · simp [e]
      · exact List.mem_cons_of_mem i (hf j (by simpa [put, e] using hj))
    · have same : (S.map fun j => (j, put f i y j)) = S.map fun j => (j, f j) := by
        apply List.map_congr_left
        intro j hj
        have : j ≠ i := fun e => nd.1 (e ▸ hj)
        simp [put, this]
      have hi : put f i y i = y := by simp [put]
      rw [List.map_cons, hi, slips, ite_eq_right wrong, same, count, List.length_cons, Nat.add_comm]

/-- Suelo del ruido: dos verdades a distancia `2L` dan la misma observación, así que ninguna
    respuesta queda a menos de `L` de ambas. -/
theorem noise_floor (L x y : Int) :
    near L y (y - L) → near L y (y + L) → ¬ (near (L - 1) x (y - L) ∧ near (L - 1) x (y + L)) := by
  intro _ _ ⟨⟨_, h⟩, ⟨h', _⟩⟩
  omega

/-- Control negativo: si el ruido rebasa `L`, se archiva una posición que no es residual. -/
theorem noise_violation :
    (online 1 (fun _ => 0) [] [⟨fun _ => 0, fun _ => 0, [(0, 2)]⟩]).known = [0] := by decide

/-- Ejecución completa con ruido: dos residuales descubiertos, el segundo día sin fallos. -/
theorem example_run :
    let day := fun e : Int => (⟨fun i => if i = 3 ∨ i = 7 then 10 else 0,
      fun i => (if i = 3 ∨ i = 7 then 10 else 0) + e, [(1, e), (3, 10 - e), (7, 10 + e)]⟩ : Task)
    let z := online 1 (fun _ => 0) [] [day 1, day (-1), day 1]
    z.known = [3, 7] ∧ z.mistakes = 2 ∧ z.labels = 4 ∧ z.rows = [[9, 11], [9, 9], [11, 11]] := by
  decide

end CPRN.Online
