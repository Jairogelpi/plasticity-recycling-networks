import CPRN

/-!
# cprncheck: Executable Lean 4 Formal Certificate & Axiom Auditor

Prints the exact axioms used by every core CPRN theorem (confirming ZERO `sorryAx`)
and runs an executable certificate verification self-check compiled directly from Lean 4.
-/

#print axioms CPRN.consolidation_dominates_packnet
#print axioms CPRN.incompressible_counterexample
#print axioms CPRN.economic_controller_sound
#print axioms CPRN.slot_isolated_non_interference
#print axioms CPRN.registry_total_independence
#print axioms CPRN.dense_superposition_counterexample
#print axioms CPRN.reluInt_one_lipschitz
#print axioms CPRN.decomposed_verifier_sound
#print axioms CPRN.contractive_all_length_bound
#print axioms CPRN.cprn_plasticity_conserved
#print axioms CPRN.compositional_domain_inclusion
#print axioms CPRN.recursive_error_accumulation
#print axioms CPRN.multi_channel_error_accumulation
#print axioms CPRN.contractive_depth_error_bound
#print axioms CPRN.enforced_global_eps_sound
#print axioms CPRN.bab_partition_max_bound_sound
#print axioms CPRN.multi_round_reorg_triangle_sound
#print axioms CPRN.fp_outward_rounding_chain_sound
#print axioms CPRN.epistemic_negative_marginal_memory_iff
#print axioms CPRN.monotonic_domain_descendant_preservation
#print axioms CPRN.intervalRelu_sound
#print axioms CPRN.exact_serialized_cert_checker_sound

/-! Modo `online`: ejecuta `CPRN.Online.online` sobre casos enteros leídos de stdin, para comparar
    el motor Python con la definición demostrada. Formato: `L n b… T (ask… m (i obs)…)…`. -/

abbrev Scan := StateT (List Int) (Except String)

def int : Scan Int := do
  match ← get with
  | x :: xs => set xs; pure x
  | [] => throw "truncated input"

def nat : Scan Nat := do
  let x ← int
  if x < 0 then throw "negative count" else pure x.toNat

def many (p : Scan α) : Scan (List α) := do (List.range (← nat)).mapM fun _ => p

def onlineCase : Scan String := do
  let tol ← int
  let n ← nat
  let table : Scan (Nat → Int) := do
    let a := (← (List.range n).mapM fun _ => int).toArray
    pure fun i => a.getD i 0
  let b ← table
  let tasks ← many do
    let ask ← table
    let uses ← many do pure (← nat, ← int)
    pure (⟨ask, ask, uses⟩ : CPRN.Online.Task)
  let z := CPRN.Online.online tol b [] tasks
  pure s!"[{z.known}, {z.rows}, {z.labels}, {z.mistakes}]"

partial def onlineCases (input : List Int) : IO Unit := do
  unless input.isEmpty do
    match onlineCase.run input with
    | .ok (line, rest) => IO.println line; onlineCases rest
    | .error e => throw <| IO.userError e

def selfCheck : IO Unit := do
  IO.println "=== cprncheck (Lean 4 v4.37.1 Formal Verifier) ==="
  let bPack := CPRN.B_packnet 3072 768 516 100
  let bCprnGood := CPRN.B_cprn 2736 0 110 100
  let bCprnBad := CPRN.B_cprn 2048 576 608 100
  IO.println s!"PackNet(T=100) = {bPack} B"
  IO.println s!"CPRN_Factorized(b_eff=110, T=100) = {bCprnGood} B (approves: {CPRN.economicApprove 684 110})"
  IO.println s!"CPRN_Incompressible(b_eff=608, T=100) = {bCprnBad} B (worsens PackNet: {decide (bPack < bCprnBad)})"
  IO.println s!"Superposition witness at x=-1: before={CPRN.denseTask2 1 0 2 (-1)}, after={CPRN.denseTask2 (-1) 0 2 (-1)}"
  let validRec : CPRN.SerializedCertRecord := { direct_bound := 12000, upstream_lipschitz_sum := 18500, stored_accum_bound := 31000, eps_max := 350000 }
  let badRec : CPRN.SerializedCertRecord := { direct_bound := 200000, upstream_lipschitz_sum := 180000, stored_accum_bound := 380000, eps_max := 350000 }
  IO.println s!"Executable Lean4 Serialized Checker: valid={CPRN.checkSerializedCert validRec}, invalid_rejected={!CPRN.checkSerializedCert badRec}"
  IO.println "Run python3 audit64.py for the separate INV-64L kernel audit."
  let s := CPRN.Selection.exampleTask
  let y := CPRN.Selection.noisy
  let validation := CPRN.Selection.holdout
  let p := CPRN.Anchor.leanPolicy
  let first := CPRN.Selection.screen s CPRN.Selection.policy y validation
  let fast := CPRN.Anchor.run s p y (validation.take p.drawsNeeded)
  let collision := CPRN.Anchor.locate CPRN.Anchor.ambiguous 2 y
  let spent := (CPRN.Anchor.acquire s 2 y).2 + p.drawsNeeded
  IO.println s!"INV-64L constructed test only. Full={repr first}, anchor={repr fast}, labels={spent}, ambiguous={repr collision}"
  unless first == some (6,731) && fast == first && spent == 144 && collision == none do
    throw <| IO.userError "Selection self-check failed"

def main (args : List String) : IO Unit := do
  if args == ["online"] then
    let words := (← (← IO.getStdin).readToEnd).split Char.isWhitespace |>.toList.map toString
    onlineCases (← (words.filter (· ≠ "")).mapM fun w => match w.toInt? with
      | some x => pure x
      | none => throw <| IO.userError s!"not an integer: {w}")
  else selfCheck
