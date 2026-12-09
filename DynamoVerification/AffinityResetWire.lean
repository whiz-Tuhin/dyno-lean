import DynamoVerification.Artifact

namespace DynamoVerification.AffinityResetWire

open Lean Artifact

private structure Sample where
  atNs : Nat
  blocks : Nat
  deriving FromJson

private structure Batch where
  cursor : Nat
  rank : Nat
  capturedNs : Nat
  tags : List String
  storedTokenIds : List (List Nat)
  payloadSha256 : String
  deriving FromJson

private structure EngineEvent where
  stage : String
  atNs : Nat
  pid : Nat
  rank : Nat
  offer : String
  parentAttempt : String
  engineRequestId : String
  scheduledTokens : Nat
  deriving FromJson

private structure EngineRun where
  engineEvents : List EngineEvent
  completedOffer : String
  outputTokens : List Nat
  cachedOutputTokens : Nat
  deriving FromJson

private structure Row where
  arm : String
  workerId : Nat
  rank : Nat
  prompt : List Nat
  triggerPrompt : List Nat
  beforeResetBlocks : Nat
  resetBeginNs : Nat
  resetReturnedNs : Nat
  flushedTags : List String
  idleSamples : List Sample
  firstZeroNs : Option Nat
  idleWireCount : Nat
  triggerStartedNs : Nat
  afterTriggerBlocks : Nat
  seedWire : List Batch
  wire : List Batch
  warm : EngineRun
  cold : EngineRun
  deriving FromJson

private structure Receipt where
  schemaVersion : Nat
  kind : String
  blockSize : Nat
  idleNs : Nat
  rows : List Row
  deriving FromJson

private def reject (reason : String) : Verdict := ⟨.rejected, reason, [], none⟩

private def exactIssue (run : EngineRun) (rank cached issuedTokens : Nat)
    (parent : String) : Bool :=
  match run.engineEvents with
  | [enqueue, issue] =>
    run.cachedOutputTokens == cached && run.outputTokens.length == 2 &&
    enqueue.stage == "enqueue" && issue.stage == "issue" &&
    enqueue.atNs < issue.atNs && enqueue.pid > 0 && enqueue.pid == issue.pid &&
    enqueue.rank == rank && issue.rank == rank &&
    enqueue.offer == run.completedOffer && issue.offer == run.completedOffer &&
    enqueue.parentAttempt == parent && issue.parentAttempt == parent &&
    !enqueue.engineRequestId.isEmpty && enqueue.engineRequestId == issue.engineRequestId &&
    enqueue.scheduledTokens == 0 && issue.scheduledTokens == issuedTokens
  | _ => false

private def checkTiming (row : Row) (idleNs : Nat) : Bool :=
  row.resetBeginNs > 0 && row.resetBeginNs <= row.resetReturnedNs &&
  row.triggerStartedNs >= row.resetReturnedNs + idleNs && !row.idleSamples.isEmpty &&
  (row.idleSamples.all fun sample => row.resetReturnedNs <= sample.atNs &&
                                    sample.atNs < row.triggerStartedNs && sample.blocks <= 1) &&
  ((row.idleSamples.zip row.idleSamples.tail).all fun (a, b) =>
    a.atNs < b.atNs && a.blocks >= b.blocks)

private def checkWire (row : Row) (blockSize : Nat) : Bool :=
  let idle := row.wire.take row.idleWireCount
  let after := row.wire.drop row.idleWireCount
  row.idleWireCount <= row.wire.length &&
  (row.seedWire ++ row.wire).all (fun batch => batch.rank == row.rank && batch.payloadSha256.length == 64) &&
  (row.seedWire.flatMap (·.storedTokenIds)) == [row.prompt.take blockSize] &&
  ((row.wire.zip row.wire.tail).all fun (a, b) => b.cursor == a.cursor + 1 && a.capturedNs <= b.capturedNs) &&
  idle.all (fun batch => row.resetBeginNs <= batch.capturedNs && batch.capturedNs < row.triggerStartedNs) &&
  after.all (fun batch => row.triggerStartedNs <= batch.capturedNs) &&
  (row.wire.flatMap (·.tags)).count "AllBlocksCleared" == 1 &&
  (after.flatMap (·.storedTokenIds)) == [row.triggerPrompt.take blockSize] &&
  (row.wire.flatMap (·.tags)).head? == some "AllBlocksCleared"

private def matchesProtocol (row : Row) : Bool :=
  let firstZero := (row.idleSamples.find? fun sample => sample.blocks == 0).map (·.atNs)
  row.firstZeroNs == firstZero &&
  if row.arm == "stock" then
    row.idleWireCount == 0 && firstZero.isNone && row.flushedTags.isEmpty
  else
    row.idleWireCount == 1 && firstZero.isSome && row.flushedTags == ["AllBlocksCleared"] &&
    (row.wire.take row.idleWireCount).flatMap (·.tags) == ["AllBlocksCleared"]

private def checkRow (row : Row) (blockSize idleNs : Nat) : Option String :=
  if row.workerId == 0 || row.rank != 0 || row.beforeResetBlocks != 1 || row.afterTriggerBlocks != 0 ||
      row.prompt.length != blockSize + 1 || row.triggerPrompt.length != row.prompt.length ||
      row.prompt.take blockSize == row.triggerPrompt.take blockSize then
    some "wrong_prefix_geometry_or_index_states"
  else if !checkTiming row idleNs then some "invalid_idle_observation_order"
  else if !exactIssue row.warm row.rank blockSize 1 "warm" ||
      !exactIssue row.cold row.rank 0 (blockSize + 1) "cold" || row.warm.outputTokens != row.cold.outputTokens ||
      (row.warm.engineEvents.head?).map (·.pid) != (row.cold.engineEvents.head?).map (·.pid) ||
      !(row.warm.engineEvents.all fun event => event.atNs < row.resetBeginNs) ||
      !(row.cold.engineEvents.all fun event => row.triggerStartedNs < event.atNs) then
    some "engine_reuse_issue_or_output_mismatch"
  else if !checkWire row blockSize then some "native_wire_missing_ordered_rank_clear_or_expected_store"
  else if !matchesProtocol row then some "idle_clear_did_not_match_arm"
  else none

def check (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (receipt : Receipt) =>
    if receipt.schemaVersion != 1 || receipt.kind != "affinity-native-reset-wire" ||
        receipt.blockSize != 32 || receipt.idleNs != 300000000 then
      invalidInput "expected the native reset wire comparison with 32-token blocks and a 300 ms idle window"
    else match receipt.rows with
    | [a, b, c, d] =>
      if receipt.rows.map (·.arm) != ["stock", "flush-after-reset", "flush-after-reset", "stock"] ||
          (receipt.rows.map (·.workerId)).eraseDups.length != 1 ||
          a.prompt != b.prompt || c.prompt != d.prompt || a.prompt == c.prompt ||
          a.triggerPrompt != b.triggerPrompt || c.triggerPrompt != d.triggerPrompt ||
          a.cold.outputTokens != b.cold.outputTokens || c.cold.outputTokens != d.cold.outputTokens then
        reject "reset_wire_requires_matched_abba_on_one_worker"
      else if let some reason := (receipt.rows.filterMap fun row => checkRow row receipt.blockSize receipt.idleNs).head? then
        reject reason
      else
        let idleMatches := receipt.rows.filterMap fun row => row.firstZeroNs.map (· - row.resetReturnedNs)
        ⟨.accepted, "stock_reset_waits_for_a_step_while_immediate_flush_reaches_the_router_idle",
          [("runs", toJson receipt.rows.length), ("stockStaleForAtLeastNs", toJson receipt.idleNs),
           ("flushObservedNs", toJson idleMatches), ("warmReusedTokens", toJson receipt.blockSize),
           ("coldIssuedTokens", toJson (receipt.blockSize + 1))], none⟩
    | _ => reject "reset_wire_requires_matched_abba_on_one_worker"

end DynamoVerification.AffinityResetWire
