import Sparse
open Sparse

def policy (d t : Nat) (v : View) : Op :=
  let p := 3^(t % (d+1))
  let s := v (fun i => (i/p)%3)
  let u := 3^(d+1)
  if t%5 = 0 then .one 0 ((s+t+1)%u)
  else if t%5 = 1 then .one ((t+1)%u) 0
  else if t%5 = 2 then .all (fun i => i - (i/p%3)*p)
  else if t%5 = 3 then .all (fun i => (i+s*p)%u)
  else .all (fun i => if i%2 = 0 then i else 0)

def main : IO Unit := do
  for d in [2,8,32,128] do
    let k := bytesPerKey d
    let w := (List.range 512).map (fun i => ((i%16)*(3^d+5)) % (3^(d+1)))
    let mut b := pack w
    for t in [:250] do
      let buf := wire k 2 (run b (policy d t))
      IO.println (buf.map UInt8.toNat)
      b := loadBag k 2 (buf.length/(k+2)) buf
