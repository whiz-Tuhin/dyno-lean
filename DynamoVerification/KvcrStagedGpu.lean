import DynamoVerification.Artifact

namespace DynamoVerification.KvcrStagedGpu

open Lean Artifact

private structure Read where
  slot : Nat
  layers : Array Nat
  issuedNs : Nat
  readReadyNs : Nat
  releasedNs : Nat
  fileBytes : Nat
  deriving FromJson

private structure Copy where
  layer : Nat
  copyIssuedNs : Nat
  gpuReadyNs : Nat
  deriving FromJson

private structure Arm where
  plan : String
  reads : Array Read
  layers : Array Copy
  bytesExact : Bool
  claimsDrained : Bool
  payloadSha256 : String
  deriving FromJson

private structure Arms where
  stock : Arm
  other : Arm
  deriving FromJson

private structure Pair where
  pair : Nat
  requestedLayers : Nat
  comparison : String
  order : Array String
  arms : Arms
  deriving FromJson

private structure Receipt where
  schemaVersion : Nat
  kind : String
  status : String
  backend : String
  destination : String
  keys : Nat
  layers : Nat
  window : Nat
  pairCount : Nat
  pageBytes : Nat
  pairs : Array Pair
  deriving FromJson

/-- After a native disk completion, the staging slot stays owned until
the CUDA copy has completed. Both completion times are native observations. -/
def validLifetime (issued diskReady copyIssued ready released : Nat) : Bool :=
  decide (issued ≤ diskReady ∧ diskReady ≤ copyIssued ∧ copyIssued ≤ ready ∧ ready ≤ released)

theorem readyBeforeRelease {issued diskReady copyIssued ready released : Nat}
    (valid : validLifetime issued diskReady copyIssued ready released = true) : ready ≤ released :=
  (of_decide_eq_true valid).2.2.2

private def checkArm (receipt : Receipt) (requested : Nat) (arm : Arm) (plan : String) : Except String Unit := do
  let (expectedGroups, slots) :=
    match plan with
    | "whole" => (#[(List.range receipt.layers).toArray], 1)
    | "layered" => ((List.range requested).toArray.map (fun i => #[i]), receipt.window)
    | "batched-tail" => (#[#[0], (List.range receipt.layers).toArray.extract 1 receipt.layers], 2)
    | _ => (#[], 0)
  if arm.plan != plan || arm.reads.map (·.layers) != expectedGroups ||
      arm.layers.map (·.layer) != (List.range requested).toArray ||
      !arm.bytesExact || !arm.claimsDrained || arm.payloadSha256.length != 64 then
    throw "unexpected_layer_plan_payload_or_claims"
  if plan == "batched-tail" then
    if arm.reads.map (·.slot) != #[0, 1] then
      throw "batched_tail_overlaps_head_staging_buffer"
    let some head := arm.reads[0]? | throw "missing_first_layer_read"
    let some tail := arm.reads[1]? | throw "missing_tail_read"
    if tail.issuedNs ≥ head.readReadyNs then
      throw "batched_tail_not_posted_before_first_observed_read_completion"
  let mut slots := Array.replicate slots 0
  let mut previousIssue := 0
  for read in arm.reads do
    let some freeAt := slots[read.slot]? | throw "unknown_staging_slot"
    if freeAt > read.issuedNs then throw "staging_slot_reused_before_cuda_completion"
    if previousIssue > read.issuedNs || read.issuedNs == 0 || read.issuedNs > read.readReadyNs ||
        read.readReadyNs > read.releasedNs || read.fileBytes != read.layers.size * receipt.keys * receipt.pageBytes then
      throw "unmatched_disk_timing_or_byte_count"
    for layer in read.layers do
      if layer < requested then
        let some copy := arm.layers[layer]? | throw "missing_gpu_layer"
        if !validLifetime read.issuedNs read.readReadyNs copy.copyIssuedNs copy.gpuReadyNs read.releasedNs then
          throw "gpu_copy_precedes_disk_completion_or_outlives_staging_slot"
    slots := slots.set! read.slot read.releasedNs
    previousIssue := read.issuedNs

private def checkPairs (receipt : Receipt) : Except String Unit := do
  let batched := receipt.schemaVersion == 2
  if receipt.pairs.size != receipt.pairCount * (if batched then 3 else 4) then throw "unmatched_trial_count"
  let mut row := 0
  for i in [:receipt.pairCount] do
    let counts := if batched then #[receipt.layers]
      else if i % 2 == 0 then #[1, receipt.layers] else #[receipt.layers, 1]
    let comparisons := if batched then
        match i % 3 with
        | 0 => #["AA", "AB", "AC"]
        | 1 => #["AB", "AC", "AA"]
        | _ => #["AC", "AA", "AB"]
      else if i % 4 == 0 || i % 4 == 3 then #["AA", "AB"] else #["AB", "AA"]
    let order := if i % 2 == 0 then #["stock", "other"] else #["other", "stock"]
    for count in counts do
      for comparison in comparisons do
        let some pair := receipt.pairs[row]? | throw "missing_pair"
        if pair.pair != i || pair.requestedLayers != count || pair.comparison != comparison || pair.order != order ||
            pair.arms.stock.payloadSha256 != pair.arms.other.payloadSha256 then
          throw "unmatched_workload_order_or_gpu_payload"
        checkArm receipt count pair.arms.stock "whole"
        checkArm receipt count pair.arms.other
          (if comparison == "AC" then "batched-tail" else if comparison == "AB" then "layered" else "whole")
        row := row + 1

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error reason => invalidInput reason
  | .ok (receipt : Receipt) =>
    if !((receipt.schemaVersion == 1 && receipt.kind == "kvcr-rubin-g3-staged") ||
        (receipt.schemaVersion == 2 && receipt.kind == "kvcr-rubin-g3-batched")) || receipt.status != "timed" ||
        receipt.backend != "POSIX" || receipt.destination != "pinned-host-to-VRAM" ||
        (receipt.keys, receipt.layers, receipt.window, receipt.pairCount, receipt.pageBytes) != (8, 16, 4, 6, 65536) then
      invalidInput "expected the pinned Rubin staged G3 comparison"
    else
      match checkPairs receipt with
      | .error reason => ⟨.rejected, reason, [], none⟩
      | .ok () => ⟨.accepted, "every_cuda_copy_follows_its_g3_read_and_preserves_staging_lifetime",
          [("checkedArms", toJson (2 * receipt.pairs.size)),
           ("checkedGpuLayers", toJson (2 * (receipt.pairs.foldl (fun n p => n + p.requestedLayers) 0)))], none⟩

end DynamoVerification.KvcrStagedGpu
