import DynamoVerification.Artifact

namespace DynamoVerification.KvcrG3Returning

open Lean Artifact

inductive Availability where
  | hit | fetchable (onDisk : Bool) | fetching | miss

inductive Lookup where
  | hit | retry | miss
  deriving DecidableEq

/-- The candidate changes how the adapter reports a fetchable disk key. A
pending transfer still asks the engine to retry, and peer and G2 hits remain. -/
def lookup (skipDisk : Bool) : Availability → Lookup
  | .hit => .hit
  | .fetchable disk => if skipDisk && disk then .miss else .hit
  | .fetching => .retry
  | .miss => .miss

theorem sameLookupOutsideFetchableDisk {state : Availability} (outside : state ≠ .fetchable true) :
    lookup true state = lookup false state := by
  cases state with
  | fetchable disk => cases disk <;> simp_all [lookup]
  | hit | fetching | miss => rfl

private structure Metrics where
  diskDeliveredBlocks : Nat
  diskDeliveredBytes : Nat
  tierReadBytes : Nat
  localRestoredBlocks : Nat
  gpuCachedPromptTokens : Nat
  externalPromptTokens : Nat
  computedPromptTokens : Nat
  promotionAllocationFailures : Nat
  deriving FromJson

private structure Probe where
  case : Nat
  prefixTokens : Nat
  diskKeys : Array String
  setupSha256 : String
  payloadSha256 : String
  outputIds : Array Nat
  ttftNs : Nat
  elapsedNs : Nat
  metrics : Metrics
  deriving FromJson

private structure Round where
  arm : String
  rows : Array Probe
  deriving FromJson

private structure Receipt where
  kind : String
  schemaVersion : Nat
  blockBytes : Nat
  rounds : Array Round
  deriving FromJson

private def checkRows (receipt : Receipt) : Except String Nat := do
  let prefixes := #[256, 768, 256, 768]
  if receipt.rounds.map (·.arm) != #["restore", "skip", "skip", "restore"] ||
      receipt.rounds.any (fun round => round.rows.size != prefixes.size) then
    throw "g3_returning_arm_or_offer_count_changed"
  let some first := receipt.rounds[0]? | throw "missing_stock_g3_returning_round"
  let mut reads := 0
  for round in receipt.rounds do
    for i in [:prefixes.size] do
      let some row := round.rows[i]? | throw "missing_g3_returning_case"
      let some stock := first.rows[i]? | throw "missing_g3_returning_reference"
      let span := prefixes[i]!
      let blocks := span / 64
      let want := if round.arm == "restore" then blocks else 0
      if row.case != i || row.prefixTokens != span || row.diskKeys.size != blocks ||
          row.diskKeys.toList.eraseDups.length != blocks || row.diskKeys.any (·.length != 64) ||
          row.diskKeys != stock.diskKeys || row.setupSha256 != stock.setupSha256 ||
          row.payloadSha256 != stock.payloadSha256 || row.outputIds.size != 2 || row.outputIds != stock.outputIds then
        throw "g3_returning_prefix_disk_keys_or_output_differ"
      if row.ttftNs == 0 || row.elapsedNs < row.ttftNs then throw "g3_returning_client_timing_invalid"
      let measured := row.metrics
      if measured.diskDeliveredBlocks != want || measured.diskDeliveredBytes != want * receipt.blockBytes ||
          measured.tierReadBytes != want * receipt.blockBytes || measured.localRestoredBlocks != 0 ||
          measured.promotionAllocationFailures != 0 || measured.gpuCachedPromptTokens != 0 ||
          measured.externalPromptTokens != want * 64 ||
          measured.computedPromptTokens + measured.externalPromptTokens != span + 32 then
        throw "g3_returning_native_bytes_or_prompt_sources_changed"
      reads := reads + want
  return reads

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error reason => invalidInput reason
  | .ok (receipt : Receipt) =>
    if receipt.kind != "kvcr-g3-returning-turn" || receipt.schemaVersion != 1 || receipt.blockBytes != 7340032 then
      invalidInput "expected the pinned whole-row G3 returning-turn comparison"
    else
      match checkRows receipt with
      | .error reason => ⟨.rejected, reason, [], none⟩
      | .ok blocks => ⟨.accepted, "same_disk_resident_prefix_output_and_measured_prompt_path",
                        [("checkedProbes", toJson (16 : Nat)), ("restoredDiskBlocks", toJson blocks),
                         ("restoredDiskBytes", toJson (blocks * receipt.blockBytes))], none⟩

end DynamoVerification.KvcrG3Returning
