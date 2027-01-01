import CPRN.Archive
import CPRN.Capacity

namespace CPRN.Archive

/-- Deployed learner. Only the serialized program, public index and baseline
are needed before the label arrives. A missing route defaults to the baseline. -/
def rows (bs : Bytes) (i : Nat) (xs : List Reuse.Trial) : List Gate.Row :=
  xs.map fun z => ⟨z.base,(query bs i z.x).getD z.base,z.label⟩

def reference (net : Net) (xs : List Reuse.Trial) :=
  Reuse.stream (fun x => eval x net) xs

theorem reference_eq {bs : Bytes} {i : Nat} {net : Net}
    (h : ∀ x, query bs i x = some (eval x net)) (xs : List Reuse.Trial) :
    rows bs i xs = reference net xs := by
  simp [rows,h,reference,Reuse.stream]

/-- End-to-end bound for every archive accepted by the installer, after
arbitrarily many later attempted additions. No teacher access during learning. -/
theorem lifetime {cap : Nat} {old : Bytes} {bank : Bank} (net : Net)
    (ok : decode old = some bank) (accepted : install cap old net ≠ old)
    (future : Bank) (xs : List Reuse.Trial)
    (m u : Int) (hu : 0 ≤ u) (hm : u ≤ m) :
    let bs := ingest cap (install cap old net) future
    let refRows := reference net xs
    bs.length ≤ cap ∧ (∀ x, query bs bank.length x = some (eval x net)) ∧
    2 * (Gate.total m 0 (rows bs bank.length xs) - Gate.fixed m u refRows) ≤
      u^2 + Gate.energy refRows := by
  obtain ⟨size,e⟩ := (transaction (cap := cap) net ok).resolve_left accepted
  have persist := permanent e size future bank.length (by simp)
  have he (x : List Int) := (persist x).2.trans (acquired net ok accepted x)
  refine ⟨(persist []).1,he,?_⟩
  rw [reference_eq he]
  have h := Gate.regret m 0 u (reference net xs) hu hm
  rw [show (0-u)^2 = u^2 by grind] at h
  exact h

/-- Uniform guarantee at a square horizon for the zero and full-transfer
comparators simultaneously. Losses are in units of 1/(k*D). -/
theorem guard {cap : Nat} {old : Bytes} {bank : Bank} (net : Net)
    (ok : decode old = some bank) (accepted : install cap old net ≠ old)
    (future : Bank) (xs : List Reuse.Trial) (k D : Int)
    (hk : 0 < k) (hd : 0 < D) (ht : (xs.length : Int) = k^2)
    (gap : ∀ z ∈ xs, -D ≤ eval z.x net-z.base ∧ eval z.x net-z.base ≤ D) :
    let bs := ingest cap (install cap old net) future
    let m := k*D
    let refRows := reference net xs
    Gate.total m 0 (rows bs bank.length xs) ≤
      min (Gate.fixed m 0 refRows) (Gate.fixed m m refRows) + m*m := by
  have hm := Int.mul_nonneg (Int.le_of_lt hk) (Int.le_of_lt hd)
  have h := lifetime net ok accepted future xs (k*D) 0 (by decide) hm
  have a := Gate.horizon k D (zs := reference net xs) (u := 0) hk hd
    (by simpa [reference,Reuse.stream] using ht)
    (by simpa [reference,Reuse.stream] using gap) (by decide) hm
  have b := Gate.horizon k D (zs := reference net xs) (u := k*D) hk hd
    (by simpa [reference,Reuse.stream] using ht)
    (by simpa [reference,Reuse.stream] using gap) hm (by omega)
  dsimp only
  rw [reference_eq h.2.1]
  omega

/-- Structured finite examples, deliberately transparent and not evidence
of empirical advantage. Predict a constant unit via a frozen bias. -/
def unitNet : Net := [([129],129)]
def start : Bytes := [0,0]
def archive := install 8 start unitNet

theorem witness :
    decode start = some [] ∧ archive ≠ start ∧
    decode archive = some [unitNet] ∧
    install 8 archive unitNet = archive ∧
    check 8 [unitNet] [1,1,129,1,2,0,130] = false ∧
    Gate.total 4 0 (rows archive 0 (List.replicate 16 ⟨[],0,1⟩)) = 10 ∧
    Gate.fixed 4 0 (rows archive 0 (List.replicate 16 ⟨[],0,1⟩)) = 64 ∧
    Gate.total 4 0 (rows archive 0 (List.replicate 16 ⟨[],0,0⟩)) = 0 := by
  decide +kernel

end CPRN.Archive
