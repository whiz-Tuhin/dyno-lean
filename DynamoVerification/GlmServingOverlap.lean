import DynamoVerification.RouteCalibration

namespace DynamoVerification.GlmServingOverlap

open Lean

structure QualityCase where
  id : String
  passed : Bool
  deriving FromJson

structure MeasuredWindow where
  startNs : Nat
  endNs : Nat
  deriving FromJson

structure MatchedOffers where
  planSha256 : String
  sendReceiptSha256 : String
  matchedOffers : Nat
  sendToleranceNs : Nat
  maxSendDeviationNs : Nat
  deriving FromJson

structure Arm where
  jobId : String
  overlapMode : Nat
  overlappedPeerPairs : Nat
  contractSha256 : String
  gpuInventorySha256 : String
  overlayManifestSha256 : String
  clientExportSha256 : String
  concurrency : Nat
  gpuCount : Nat
  completed : Nat
  errors : Nat
  warmup : Nat
  records : Nat
  durationNs : Nat
  ttftP90Ns : Nat
  itlP90Ns : Nat
  outputTokens : Nat
  qualifiedRequests : Option Nat := none
  evaluation : List QualityCase
  measuredWindow : Option MeasuredWindow := none
  matchedOffers : Option MatchedOffers := none
  deriving FromJson

structure Comparison where
  arms : List Arm
  reverseArms : Option (List Arm) := none
  requireBalancedOrder : Option Bool := none
  goodputContractSha256 : Option String := none
  deriving FromJson

private def identifiers (arm : Arm) := arm.evaluation.map (·.id) |>.mergeSort

private def Arm.valid (arm : Arm) : Bool :=
  !arm.jobId.isEmpty && arm.jobId.toList.all Char.isDigit &&
    [arm.contractSha256, arm.gpuInventorySha256, arm.overlayManifestSha256, arm.clientExportSha256].all
      RouteCalibration.isDigest &&
    ((arm.concurrency == 640 && arm.gpuCount == 48) || (arm.concurrency == 504 && arm.gpuCount == 28)) &&
    arm.records == arm.completed + arm.errors + arm.warmup && arm.completed > 0 &&
    arm.durationNs > 0 && arm.ttftP90Ns > 0 && arm.itlP90Ns > 0 && arm.outputTokens > 0 &&
    arm.qualifiedRequests.all (· ≤ arm.completed) &&
    arm.matchedOffers.all (fun proof =>
      [proof.planSha256, proof.sendReceiptSha256].all RouteCalibration.isDigest &&
        proof.matchedOffers == arm.records && proof.sendToleranceNs > 0 && proof.sendToleranceNs ≤ 10000000 &&
        proof.maxSendDeviationNs ≤ proof.sendToleranceNs) &&
    !arm.evaluation.isEmpty && arm.evaluation.all (fun test => !test.id.isEmpty) &&
    decide (identifiers arm).Nodup

private def Arm.matches (origin arm : Arm) : Bool :=
  arm.concurrency == origin.concurrency && arm.gpuCount == origin.gpuCount &&
    arm.contractSha256 == origin.contractSha256 && arm.gpuInventorySha256 == origin.gpuInventorySha256 &&
    arm.overlayManifestSha256 == origin.overlayManifestSha256 && identifiers arm == identifiers origin &&
    arm.matchedOffers.map (fun proof => (proof.planSha256, proof.matchedOffers, proof.sendToleranceNs)) ==
      origin.matchedOffers.map (fun proof => (proof.planSha256, proof.matchedOffers, proof.sendToleranceNs))

private def hasModes (arms : List Arm) : Bool :=
  match arms with
  | [before, first, second, after] =>
      [before.overlapMode, first.overlapMode, second.overlapMode, after.overlapMode] == [0, 1, 1, 0] &&
        before.overlappedPeerPairs == 0 && after.overlappedPeerPairs == 0
  | _ => false

private def beforeWindow (a b : Arm) : Bool :=
  a.measuredWindow.any fun first => b.measuredWindow.any fun next =>
    first.startNs < first.endNs && first.endNs ≤ next.startNs && next.startNs < next.endNs

private def checkedOrder (arms : List Arm) : Bool :=
  match arms with
  | [a, b, c, d] => beforeWindow a b && beforeWindow b c && beforeWindow c d
  | _ => false

private def checkedReverse (forward reverse : List Arm) : Bool :=
  match forward, reverse with
  | [a, b, c, d], [e, f, g, h] =>
      -- Both lists pair each serial arm with its adjacent overlap arm. The second run starts with overlap.
      checkedOrder [a, b, c, d] && checkedOrder [f, e, h, g] &&
        (beforeWindow d f || beforeWindow g a)
  | _, _ => false

def Comparison.valid (input : Comparison) : Bool :=
  input.arms.head?.any fun origin =>
    let all := input.arms ++ input.reverseArms.getD []
    hasModes input.arms && all.all Arm.valid && all.all (origin.matches ·) &&
      decide (all.map (·.jobId)).Nodup && decide (all.map (·.clientExportSha256)).Nodup &&
      decide (all.filterMap (fun arm => arm.matchedOffers.map (·.sendReceiptSha256))).Nodup &&
      input.goodputContractSha256.all RouteCalibration.isDigest &&
      all.all (fun a => a.qualifiedRequests.isSome == input.goodputContractSha256.isSome) &&
      (!input.requireBalancedOrder.getD false || checkedOrder input.arms) &&
      input.reverseArms.all (fun reverse => hasModes reverse && checkedReverse input.arms reverse)

private def spread (a b : Nat) : Nat := max a b - min a b

/-- A candidate that beats one control by more than the control spread also beats the other control. -/
theorem fasterThanBoth (a b candidate : Nat) (gain : candidate + (max a b - min a b) < a) :
    candidate < a ∧ candidate < b := by omega

private def tokensPerGpuSecMicro (a : Arm) : Nat := a.outputTokens * 10^15 / (a.durationNs * a.gpuCount)

private def goodputMicro (a : Arm) : Option Nat :=
  a.qualifiedRequests.map (fun count => count * 10^15 / a.durationNs)

private def noNewFailure (base candidate : Arm) : Bool :=
  candidate.evaluation.all fun current =>
    current.passed || !(base.evaluation.any fun prior => prior.id == current.id && prior.passed)

private def signedChange (before after : Nat) : Int := (after : Int) - before

private def scoreFour (arms : List Arm) : Option (Bool × List (String × Json)) := do
  let [before, first, second, after] := arms | none
  do
    let ttftDrift := spread before.ttftP90Ns after.ttftP90Ns
    let itlDrift := spread before.itlP90Ns after.itlP90Ns
    let rateDrift := spread (tokensPerGpuSecMicro before) (tokensPerGpuSecMicro after)
    let goodputDrift := (goodputMicro before).bind fun a => (goodputMicro after).map (spread a ·)
    let compare := fun (base candidate : Arm) =>
      let latencyGained := decide (candidate.ttftP90Ns + ttftDrift < base.ttftP90Ns)
      let itlHeld := decide (candidate.itlP90Ns ≤ base.itlP90Ns + itlDrift)
      let rateHeld := decide (tokensPerGpuSecMicro base ≤ tokensPerGpuSecMicro candidate + rateDrift)
      let qualityHeld := noNewFailure base candidate
      let errorsHeld := decide (candidate.errors ≤ base.errors)
      let goodputHeld :=
        match goodputMicro base, goodputMicro candidate, goodputDrift with
        | some a, some b, some drift => decide (a ≤ b + drift)
        | _, _, _ => false
      let engaged := decide (candidate.overlappedPeerPairs > 0)
      let checks := [("ttftBeyondControlSpread", latencyGained), ("itlWithinControlSpread", itlHeld),
        ("outputThroughputWithinControlSpread", rateHeld), ("goodputWithinControlSpread", goodputHeld),
        ("noAdditionalEvalFailures", qualityHeld), ("noAdditionalErrors", errorsHeld), ("overlapEngaged", engaged)]
      (checks.all (·.2), Json.mkObj [
        ("serialJobId", toJson base.jobId), ("overlapJobId", toJson candidate.jobId),
        ("overlapPairs", toJson candidate.overlappedPeerPairs),
        ("ttftChangeNs", toJson (signedChange base.ttftP90Ns candidate.ttftP90Ns)),
        ("itlChangeNs", toJson (signedChange base.itlP90Ns candidate.itlP90Ns)),
        ("outputThroughputChangeMicroTokensPerGpuSec",
          toJson (signedChange (tokensPerGpuSecMicro base) (tokensPerGpuSecMicro candidate))),
        ("goodputChangeMicroRequestsPerSec",
          toJson ((goodputMicro base).bind fun a => (goodputMicro candidate).map (signedChange a ·))),
        ("checks", Json.mkObj (checks.map fun (k, v) => (k, toJson v)))])
    let (ab, abRow) := compare before first
    let (ba, baRow) := compare after second
    some (ab && ba, [("serialTtftP90SpreadNs", toJson ttftDrift), ("serialItlP90SpreadNs", toJson itlDrift),
      ("serialOutputThroughputSpreadMicroTokensPerGpuSec", toJson rateDrift),
      ("serialGoodputSpreadMicroRequestsPerSec", toJson goodputDrift),
      ("pairs", toJson [abRow, baRow])])

def evaluate (input : Comparison) : Option (Bool × List (String × Json)) := do
  if !input.valid then none else
    let (forwardGain, details) ← scoreFour input.arms
    let reverse ← input.reverseArms.mapM scoreFour
    let matched := (input.arms ++ input.reverseArms.getD []).all (·.matchedOffers.isSome)
    let gain := matched && forwardGain && reverse.all Prod.fst && (!input.requireBalancedOrder.getD false || reverse.isSome)
    some (gain, details ++ [("balancedOrderChecked", toJson reverse.isSome),
                            ("fixedOffersChecked", toJson matched),
                            ("reverseOrder", toJson (reverse.map fun (_, rows) => Json.mkObj rows))])

end DynamoVerification.GlmServingOverlap
