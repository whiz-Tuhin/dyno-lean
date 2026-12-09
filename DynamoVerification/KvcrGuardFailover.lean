import DynamoVerification.Artifact

namespace DynamoVerification.KvcrGuardFailover

open Lean Artifact

private structure Stage where
  ns : Nat
  deriving FromJson

private structure Stages where
  death_observed : Stage
  records_recovered : Stage
  records_adopted : Stage
  serving : Stage
  deriving FromJson

private structure Trial where
  arm : String
  killedNs : Nat
  readNs : Nat
  stages : Stages
  publishedBytes : Nat
  consumedBytes : Nat
  mapping : String
  recoveredBlocks : Nat
  routerHashBuckets : Option Nat := none
  absentBlockMissing : Bool
  probeBlock : Nat
  probeBytes : Nat
  probeWords : Array Nat
  deriving FromJson

private structure Profile where
  trials : Array Trial
  deriving FromJson

private structure Receipt where
  schemaVersion : Nat
  kind : String
  blocks : Nat
  blockBytes : Nat
  pairCount : Nat
  routerHashMode : Option String := none
  runs : Json
  deriving FromJson

private def Trial.validHashBuckets (trial : Trial) (receipt : Receipt) : Bool :=
  match receipt.routerHashMode with
  | none => trial.routerHashBuckets.isNone
  | some "low-byte" => trial.routerHashBuckets == some (min receipt.blocks 256)
  | some "unique" => trial.routerHashBuckets == some receipt.blocks
  | some _ => false

private def Trial.valid (trial : Trial) (receipt : Receipt) (backlog : Bool) : Bool :=
  let stages := trial.stages
  trial.killedNs < stages.death_observed.ns &&
    stages.death_observed.ns < stages.records_recovered.ns &&
    stages.records_recovered.ns < stages.records_adopted.ns &&
    stages.records_adopted.ns < stages.serving.ns && stages.serving.ns < trial.readNs &&
    trial.publishedBytes > 0 && trial.consumedBytes == (if backlog then 0 else trial.publishedBytes) &&
    !trial.mapping.isEmpty && trial.recoveredBlocks == receipt.blocks && trial.absentBlockMissing &&
    trial.validHashBuckets receipt &&
    trial.probeBlock + 1 == receipt.blocks && trial.probeBytes == receipt.blockBytes &&
    trial.probeWords.size * 8 == trial.probeBytes && trial.probeWords.all (· == receipt.blocks)

private def checkPairs (receipt : Receipt) (profile : Profile) (backlog : Bool) : Except String Unit := do
  if profile.trials.size != receipt.pairCount * 2 then
    throw "wrong_profile_trial_count"
  for pair in [:receipt.pairCount] do
    let some left := profile.trials[2 * pair]? | throw "missing_first_arm"
    let some right := profile.trials[2 * pair + 1]? | throw "missing_second_arm"
    let stockFirst := pair % 2 == 0
    if left.arm != (if stockFirst then "stock" else "candidate") ||
        right.arm != (if stockFirst then "candidate" else "stock") then
      throw "wrong_pair_order"
    if left.mapping != right.mapping || left.publishedBytes != right.publishedBytes then
      throw "unmatched_journal_workload"
    if !left.valid receipt backlog || !right.valid receipt backlog then
      throw "invalid_promotion_order_backlog_or_payload"

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error reason => invalidInput reason
  | .ok (receipt : Receipt) =>
    if receipt.schemaVersion != 1 || receipt.kind != "kvcr-guard-failover" ||
        receipt.pairCount < 2 || receipt.blocks < 2 || receipt.blockBytes < 8 then
      invalidInput "expected a native KVCR failover crossover with at least two pairs"
    else
      let checked : Except String Unit := do
        let caughtUp ← receipt.runs.getObjValAs? Profile "caught-up"
        let backlog ← receipt.runs.getObjValAs? Profile "full-backlog"
        checkPairs receipt caughtUp false
        checkPairs receipt backlog true
      match checked with
      | .error reason => ⟨.rejected, reason, [], none⟩
      | .ok () => ⟨.accepted, "kvcr_guard_failover_matches_commit_and_read_contract",
          [("trials", toJson (4 * receipt.pairCount)), ("blocksPerTrial", toJson receipt.blocks),
           ("verifiedBytesPerPeerRead", toJson receipt.blockBytes)], none⟩

end DynamoVerification.KvcrGuardFailover
