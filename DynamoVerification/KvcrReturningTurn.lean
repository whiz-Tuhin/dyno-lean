import DynamoVerification.Artifact

namespace DynamoVerification.KvcrReturningTurn

open Lean Artifact

private structure Case where
  ordinal : Nat
  prefixTokens : Nat
  seedIds : Array Nat
  promptIds : Array Nat
  outputIds : Array Nat
  churnBlocks : Nat
  gpuCachedPromptTokens : Nat
  externalPromptTokens : Nat
  computedPromptTokens : Nat
  localRestoredBlocks : Nat
  tierReadBytes : Nat
  ttftNs : Nat
  elapsedNs : Nat
  deriving FromJson, Inhabited

private structure Round where
  arm : String
  cases : Array Case
  deriving FromJson, Inhabited

private structure Capture where
  schemaVersion : Nat
  kind : String
  rounds : Array Round
  deriving FromJson

private def qualifyCase (restore : Bool) (i : Nat) (prefixLength : Nat) (row : Case) : Except String Unit := do
  if row.ordinal != i || row.prefixTokens != prefixLength || row.seedIds.size != prefixLength + 32 ||
      row.promptIds.size != prefixLength + 32 || row.outputIds.size != 2 || row.churnBlocks != 180 then
    throw "kvcr_returning_offer_shape"
  let seedPrefix := row.seedIds.extract 0 prefixLength
  let returningPrefix := row.promptIds.extract 0 prefixLength
  if restore then
    if seedPrefix != returningPrefix || row.seedIds == row.promptIds then
      throw "kvcr_returning_seed_mismatch"
  else if seedPrefix[0]? == returningPrefix[0]? then
    throw "kvcr_returning_seed_mismatch"
  if row.gpuCachedPromptTokens != 0 ||
      row.externalPromptTokens + row.computedPromptTokens != row.promptIds.size then
    throw "kvcr_returning_token_accounting"
  let expected := if restore then prefixLength / 64 else 0
  if row.localRestoredBlocks != expected || row.externalPromptTokens != 64 * expected ||
      row.tierReadBytes != 7340032 * expected then
    throw "kvcr_returning_restore_accounting"
  if row.ttftNs == 0 || row.elapsedNs < row.ttftNs then
    throw "kvcr_returning_timing"

private def validate (capture : Capture) : Except String Nat := do
  let arms := #["cold", "restore", "restore", "cold"]
  let prefixes := #[256, 768, 256, 768]
  if capture.schemaVersion != 1 || capture.kind != "kvcr-returning-turn" ||
      capture.rounds.map (·.arm) != arms || capture.rounds.any (fun r => r.cases.size != prefixes.size) then
    throw "kvcr_returning_round_plan"
  let mut restored := 0
  for round in capture.rounds do
    for h : i in [:prefixes.size] do
      let row := round.cases[i]!
      let reference := capture.rounds[0]!.cases[i]!
      qualifyCase (round.arm == "restore") i prefixes[i] row
      if row.promptIds != reference.promptIds || row.outputIds != reference.outputIds then
        throw "kvcr_returning_paired_output"
      restored := restored + row.externalPromptTokens
  return restored

/-- Verify the single-probe scope, the tier that served its prefix, exact model
outputs and conservation of engine token and native KVCR transfer counters. -/
def check (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (capture : Capture) =>
    match validate capture with
    | .error reason => ⟨.rejected, reason, [], some 0⟩
    | .ok restored => ⟨.accepted, "kvcr_returning_matches", [("probes", toJson (16 : Nat)),
      ("externalPromptTokens", toJson restored)], some 1⟩

end DynamoVerification.KvcrReturningTurn
