import Lean.Data.Json

namespace DynamoVerification.DecodeWaitAudit

open Lean

/-- Scheduler-side timings. A positive fetch duration witnesses both reported transfer markers. -/
structure Decode where
  beforeCopyNs : Int
  copyNs : Int
  readyToScheduleNs : Int
  scheduleToTokenNs : Int
  deriving FromJson

def Decode.stages (row : Decode) : List Int :=
  [row.beforeCopyNs, row.copyNs, row.readyToScheduleNs, row.scheduleToTokenNs]

def Decode.witnessed (row : Decode) : Bool :=
  0 < row.copyNs && row.stages.all (0 ≤ ·)

/-- Remaining intervals in an exported client, prefill and decode timing join. -/
structure Other where
  ingressNs : Int
  prefillQueueLookupNs : Int
  storeCopyNs : Int
  prefillWaitNs : Int
  prefillWorkNs : Int
  handoffNs : Int
  egressNs : Int
  deriving FromJson

def Other.stages (row : Other) : List Int :=
  [row.ingressNs, row.prefillQueueLookupNs, row.storeCopyNs, row.prefillWaitNs,
   row.prefillWorkNs, row.handoffNs, row.egressNs]

structure Row where
  ttftNs : Nat
  decode : Option Decode
  other : Option Other
  deriving FromJson

private def quantile (sample : List Nat) (percent : Nat) : Option Nat :=
  let sorted := sample.mergeSort
  sorted[(percent * sorted.length + 99) / 100 - 1]?

def distribution (sample : List Nat) : Json :=
  Json.mkObj [("p50Ns", toJson (quantile sample 50)), ("p90Ns", toJson (quantile sample 90)),
    ("p99Ns", toJson (quantile sample 99)), ("maxNs", toJson (sample.max?))]

/-- Holding all other intervals fixed, removing part of one stage cannot save more than that stage. -/
theorem stageSavingBound (ttft stage removed : Nat) (allowed : removed ≤ stage) :
    ttft - (ttft - removed) ≤ stage := by
  omega

def summarize (rows : List Row) : List (String × Json) :=
  let decoded := rows.filterMap (·.decode)
  let localDecode := decoded.filter Decode.witnessed
  let both := rows.filterMap fun row => do
    let decode ← row.decode
    let other ← row.other
    if decode.witnessed then some (row.ttftNs, decode, other) else none
  let ordered := both.filter fun (_, _, other) => other.stages.all (0 ≤ ·)
  -- The archived CSV uses floating-point wall timestamps. Allow one microsecond
  -- for arithmetic consistency without making an assumption about clock sync.
  let balanced := ordered.filter fun (ttft, decode, other) =>
    ttft > 0 && (Int.ofNat ttft - (decode.stages ++ other.stages).sum).natAbs ≤ 1000
  let loseStage (stage : Decode → Other → Nat) :=
    quantile (balanced.map fun (ttft, decode, other) => ttft - stage decode other) 90
  let endToEnd := if balanced.isEmpty then Json.null else Json.mkObj [
    ("observedP90Ns", toJson (quantile (balanced.map (·.1)) 90)),
    ("p90WithoutReadyWaitNs", toJson (loseStage fun decode _ => decode.readyToScheduleNs.toNat)),
    ("p90WithoutPrefillWaitNs", toJson (loseStage fun _ other =>
      (other.prefillQueueLookupNs + other.prefillWaitNs).toNat))]
  let prefill := if balanced.isEmpty then Json.null else Json.mkObj [
    ("offersWithReportedStoreLoad", toJson (balanced.countP (fun (_, _, other) => 0 < other.storeCopyNs))),
    ("p90WithoutStoreLoadNs", toJson (loseStage fun _ other => other.storeCopyNs.toNat)),
    ("p90WithoutAdditionalPrefillWaitNs", toJson (loseStage fun _ other => other.prefillWaitNs.toNat)),
    ("p90WithoutStoreLoadAndAdditionalPrefillWaitNs", toJson (loseStage fun _ other =>
      (other.storeCopyNs + other.prefillWaitNs).toNat)),
    ("p90WithoutQueueAndLookupNs", toJson (loseStage fun _ other => other.prefillQueueLookupNs.toNat))]
  [ ("exportRows", toJson rows.length), ("completeDecodeRows", toJson decoded.length),
    ("decodeCopyWitnesses", toJson localDecode.length), ("completeJoinsWithCopy", toJson both.length),
    ("negativeCrossStageRows", toJson (both.length - ordered.length)),
    ("timingSumMismatchRows", toJson (ordered.length - balanced.length)),
    ("screenedJoins", toJson balanced.length),
    ("beforeCopy", distribution (localDecode.map (·.beforeCopyNs.toNat))),
    ("copy", distribution (localDecode.map (·.copyNs.toNat))),
    ("readyToSchedule", distribution (localDecode.map (·.readyToScheduleNs.toNat))),
    ("scheduleToToken", distribution (localDecode.map (·.scheduleToTokenNs.toNat))),
    ("screenedEndToEnd", endToEnd), ("screenedPrefill", prefill)]

end DynamoVerification.DecodeWaitAudit
