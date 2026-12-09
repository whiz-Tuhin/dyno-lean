import DynamoVerification.Artifact

namespace DynamoVerification.KvcrNvmeQueueDepth

open Lean Artifact

private structure Arm where
  samples : Array (Array Nat)
  peakOutstanding : Nat
  verifiedElapsedNs : Nat
  processReadBytes : Nat
  nvmeSectorsRead : Nat
  deriving FromJson

private structure Arms where
  stock : Arm
  other : Arm
  deriving FromJson

private structure Pair where
  pair : Nat
  comparison : String
  order : Array String
  arms : Arms
  deriving FromJson

private structure Receipt where
  schemaVersion : Nat
  kind : String
  backend : String
  backendOptions : Json
  oDirectConfirmed : Bool
  layers : Nat
  keys : Nat
  pageBytes : Nat
  bytesPerDelivery : Nat
  piecesPerDelivery : Nat
  queueDepth : Nat
  pairCount : Nat
  callsPerArm : Nat
  sampleColumns : Array String
  pairs : Array Pair
  deriving FromJson

/-- Rejoin each submitted layer to its destination slot. A slot stays held
until its byte check completes. Completion timestamps reflect the caller's
poll, so they can arrive in a different order from submission. -/
private def checkArm (receipt : Receipt) (pairIndex : Nat) (arm : Arm) : Except String Unit := do
  let bytes := receipt.callsPerArm * receipt.bytesPerDelivery
  if arm.samples.size != receipt.callsPerArm || arm.peakOutstanding != receipt.queueDepth ||
      arm.processReadBytes != bytes || arm.nvmeSectorsRead * 512 < bytes then
    throw "arm_count_depth_or_device_bytes_disagree"
  let mut slotVerified := Array.replicate receipt.queueDepth 0
  let mut previousIssue := 0
  let mut firstCompletion : Option Nat := none
  for index in [:arm.samples.size] do
    let #[layer, returned, observed, slot, issued, verified] := arm.samples[index]! |
      throw "invalid_sample_columns"
    if layer != (pairIndex * 7 + (index % receipt.layers) * 17) % receipt.layers then
      throw "unmatched_layer_sequence"
    let some freeAt := slotVerified[slot]? | throw "invalid_destination_slot"
    if freeAt > issued then
      throw "destination_reused_before_byte_verification"
    if returned == 0 || returned > observed || previousIssue > issued ||
        issued + observed > verified || verified > arm.verifiedElapsedNs then
      throw "invalid_issue_completion_or_verification_order"
    if index < receipt.queueDepth then
      let completed := issued + observed
      if (firstCompletion.map (fun completed => decide (completed < issued))).getD false then
        throw "configured_depth_was_not_observed"
      firstCompletion := some ((firstCompletion.map (min completed)).getD completed)
    slotVerified := slotVerified.set! slot verified
    previousIssue := issued

private def checkPairs (receipt : Receipt) : Except String Unit := do
  if receipt.pairs.size != 2 * receipt.pairCount then
    throw "wrong_comparison_count"
  for index in [:receipt.pairCount] do
    let some left := receipt.pairs[2 * index]? | throw "missing_first_comparison"
    let some right := receipt.pairs[2 * index + 1]? | throw "missing_second_comparison"
    let order := if index % 2 == 0 then #["stock", "other"] else #["other", "stock"]
    let aaFirst := index % 4 == 0 || index % 4 == 3
    if left.pair != index || right.pair != index || left.order != order || right.order != order ||
        left.comparison != (if aaFirst then "AA" else "AB") ||
        right.comparison != (if aaFirst then "AB" else "AA") then
      throw "unbalanced_or_unmatched_pair"
    checkArm receipt index left.arms.stock
    checkArm receipt index left.arms.other
    checkArm receipt index right.arms.stock
    checkArm receipt index right.arms.other

def check (json : Json) : Verdict :=
  let normalized := match json with
    | .obj _ => if (json.getObjVal? "piecesPerDelivery").toOption.isSome then json
                else json.setObjVal! "piecesPerDelivery" (toJson (1 : Nat))
    | _ => json
  match fromJson? normalized with
  | .error reason => invalidInput reason
  | .ok (receipt : Receipt) =>
    if receipt.schemaVersion != 1 || receipt.kind != "kvcr-nvme-queue-depth" ||
        receipt.backend != "POSIX" || !receipt.oDirectConfirmed ||
        (receipt.backendOptions.getObjValAs? String "use_aio").toOption != some "true" ||
        receipt.layers != 64 || receipt.keys == 0 || receipt.pageBytes == 0 ||
        receipt.piecesPerDelivery == 0 || receipt.piecesPerDelivery > receipt.layers ||
        receipt.bytesPerDelivery != receipt.keys * receipt.pageBytes * receipt.piecesPerDelivery || receipt.queueDepth == 0 ||
        receipt.callsPerArm < receipt.queueDepth || receipt.callsPerArm % receipt.layers != 0 ||
        receipt.pairCount < 2 || receipt.sampleColumns !=
          #["layer", "publicDeliverReturnNs", "publicCompletionNs", "slot", "issuedNs", "verifiedNs"] then
      invalidInput "expected a matched local NVMe depth comparison"
    else
      match checkPairs receipt with
      | .error reason => ⟨.rejected, reason, [], none⟩
      | .ok () =>
        let deliveries := receipt.callsPerArm * receipt.pairCount * 4
        ⟨.accepted, "matched_nvme_reads_preserve_destination_lifetimes",
          [("deliveries", toJson deliveries), ("queueDepth", toJson receipt.queueDepth),
           ("physicalReadBytes", toJson (deliveries * receipt.bytesPerDelivery))], none⟩

end DynamoVerification.KvcrNvmeQueueDepth
