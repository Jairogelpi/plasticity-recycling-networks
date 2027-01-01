import CPRN.CertifiedReuse
/-!
Self-contained exact integer bank. Keys are append-only task positions.
Each neuron has a byte vector (bias followed by weights) and one output byte.
All weights use offset binary. Identical vectors share a record across tasks.
The loader does not have access to original parameters. The installation
checker compares decoded syntax before releasing the originals.
-/
namespace CPRN.Archive
abbrev Bytes := List UInt8
abbrev Net := List (Bytes × UInt8)
abbrev Bank := List Net

def signed (w : UInt8) : Int := (w.toNat : Int) - 128

def eval (x : List Int) : Net → Int
  | [] => 0
  | (w,a)::rest => signed a * Reuse.pos (Reuse.dot (w.map signed) (1::x)) + eval x rest

def route (bank : Bank) (i : Nat) (x : List Int) :=
  bank[i]?.map (eval x)

def frame (bs : Bytes) : Bytes := UInt8.ofNat bs.length :: bs

def frames (rows : List Bytes) : Bytes :=
  UInt8.ofNat rows.length :: rows.flatMap frame

def readRows : Nat → Bytes → Option (List Bytes × Bytes)
  | 0, bs => some ([],bs)
  | _+1, [] => none
  | n+1, b::bs => do
    if b.toNat > bs.length then none else
    let (rows,tail) ← readRows n (bs.drop b.toNat)
    return (bs.take b.toNat :: rows,tail)

def parse : Bytes → Option (List Bytes × Bytes)
  | [] => none
  | n::bs => readRows n.toNat bs

def dictionary (bank : Bank) : List Bytes := (bank.flatten.map Prod.fst).eraseDups

def encode (bank : Bank) : Bytes :=
  let d := dictionary bank
  let refs := bank.map fun net =>
    net.flatMap fun (w,a) => [UInt8.ofNat (d.idxOf w),a]
  frames d ++ frames refs

def expand (d : List Bytes) : Bytes → Option Net
  | [] => some []
  | [_] => none
  | i::a::rest => do
    let w ← d[i.toNat]?
    let net ← expand d rest
    return (w,a)::net

def decode (bs : Bytes) : Option Bank := do
  let (d,tail) ← parse bs
  let (heads,extra) ← parse tail
  if extra.isEmpty then heads.mapM (expand d) else none

/-- The expected bank is a trusted acquisition input and never a field of
the candidate. Reject wrap-around, invalid encodings and excess storage. -/
def check (cap : Nat) (expected : Bank) (bs : Bytes) : Bool :=
  decide (bs.length ≤ cap) && decide (decode bs = some expected)

def install (cap : Nat) (old : Bytes) (newNet : Net) : Bytes :=
  match decode old with
  | none => old
  | some bank =>
    let next := bank ++ [newNet]
    let bs := encode next
    if check cap next bs then bs else old

theorem check_iff (cap : Nat) (bank : Bank) (bs : Bytes) :
    check cap bank bs = true ↔ bs.length ≤ cap ∧ decode bs = some bank := by
  simp [check]

theorem transaction {cap : Nat} {old : Bytes} {bank : Bank} (newNet : Net)
    (ok : decode old = some bank) :
    install cap old newNet = old ∨
    (install cap old newNet).length ≤ cap ∧
    decode (install cap old newNet) = some (bank ++ [newNet]) := by
  simp only [install,ok]
  split
  · rename_i h
    exact Or.inr ((check_iff ..).mp h)
  · exact Or.inl rfl

def query (bs : Bytes) (i : Nat) (x : List Int) :=
  (decode bs).bind fun bank => route bank i x

theorem retained {cap : Nat} {old : Bytes} {bank : Bank} (newNet : Net)
    (ok : decode old = some bank) (i : Nat) (hi : i < bank.length) (x : List Int) :
    query (install cap old newNet) i x = query old i x := by
  rcases transaction (cap := cap) newNet ok with e | ⟨_,e⟩
  · rw [e]
  · simp [query,ok,e,route,List.getElem?_append_left hi]

theorem acquired {cap : Nat} {old : Bytes} {bank : Bank} (newNet : Net)
    (ok : decode old = some bank) (changed : install cap old newNet ≠ old) (x : List Int) :
    query (install cap old newNet) bank.length x = some (eval x newNet) := by
  obtain ⟨_,e⟩ := (transaction (cap := cap) newNet ok).resolve_left changed
  simp [query,e,route]

def ingest (cap : Nat) (bs : Bytes) : Bank → Bytes
  | [] => bs
  | net::nets => ingest cap (install cap bs net) nets

theorem permanent {cap : Nat} {old : Bytes} {bank : Bank}
    (ok : decode old = some bank) (size : old.length ≤ cap)
    (nets : Bank) (i : Nat) (hi : i < bank.length) (x : List Int) :
    (ingest cap old nets).length ≤ cap ∧
      query (ingest cap old nets) i x = query old i x := by
  induction nets generalizing old bank with
  | nil => exact ⟨size,rfl⟩
  | cons net nets ih =>
    rw [ingest]
    rcases transaction (cap := cap) net ok with e | ⟨sz,e⟩
    · rw [e]
      exact ih ok size hi
    · obtain ⟨a,b⟩ := ih e sz (by simp; omega)
      exact ⟨a,b.trans (retained net ok i hi x)⟩

/-- Count actual bytes. Raw format frames each neuron's concatenated
output and affine weights, and prefixes each net with its neuron count. -/
def raw (bank : Bank) : Bytes :=
  UInt8.ofNat bank.length :: bank.flatMap fun net =>
    frames (net.map fun (w,a) => a::w)

def exampleBank : Bank := [1,2,3,4,5,6,7,8].map fun (a : UInt8) =>
  [([128,129,130,131,132,133,134,135,136], a),
   ([127,135,134,133,132,131,130,129,128], 129)]

theorem demo :
    check 62 exampleBank (encode exampleBank) = true ∧
    (encode exampleBank).length = 62 ∧
    (raw exampleBank).length = 185 ∧
    check 61 exampleBank (encode exampleBank) = false ∧
    decode [0,1,2,0,1] = none := by
  decide +kernel

end CPRN.Archive
