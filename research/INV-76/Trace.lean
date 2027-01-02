import Fixed
open Fixed

def main : IO Unit := do
  let w := (List.range 255).map fun i => (i*17 + i/7) % 27
  let mut b := pack w
  for i in [:1000] do
    let x := i % 2
    let y := i / 2 % 2
    let target := if (i/100)%2 = 0 then x*y else (x+y)%2
    b := advance neuron b (x,y,510*target)
    IO.println (b.map UInt8.toNat)
