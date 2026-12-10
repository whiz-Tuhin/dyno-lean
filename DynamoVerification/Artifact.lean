import Lean.Data.Json
import DynamoVerification.AdmissionExpiry
import DynamoVerification.AgentXPrimerBudget
import DynamoVerification.AffinityTail
import DynamoVerification.ColdPrefillReplay
import DynamoVerification.PrefillReuseShadow
import DynamoVerification.PrefillPoolTiming
import DynamoVerification.DecodeAdmissionCapacity
import DynamoVerification.DecodeCohortPacking
import DynamoVerification.DecodeReadiness
import DynamoVerification.DecodeWaitAudit
import DynamoVerification.DeviceTimeline
import DynamoVerification.EngineReplay
import DynamoVerification.Envelope
import DynamoVerification.Expiry
import DynamoVerification.GlmArrivalReplay
import DynamoVerification.HandoffReplay
import DynamoVerification.HandoffWake
import DynamoVerification.HashLayout
import DynamoVerification.Lease
import DynamoVerification.Pipeline
import DynamoVerification.Picker
import DynamoVerification.PressureAudit
import DynamoVerification.PrimaryResidency
import DynamoVerification.Projection
import DynamoVerification.QualityControls
import DynamoVerification.ResidencyAudit
import DynamoVerification.ResourceFloor
import DynamoVerification.ScalaNuma
import DynamoVerification.PrefillWorkspace
import DynamoVerification.KvReadDrain
import DynamoVerification.NativePeerOverlap
import DynamoVerification.GlmServingOverlap
import DynamoVerification.RouteCalibration
import DynamoVerification.RoutedLifecycle
import DynamoVerification.SessionRouting
import DynamoVerification.ServingTraceTail
import DynamoVerification.TransferChoice
import DynamoVerification.WindowReuse

namespace DynamoVerification.Artifact

open Lean

inductive Status where
  | accepted | rejected | invalidInput | inconclusive

def Status.label : Status → String
  | .accepted => "accepted"
  | .rejected => "rejected"
  | .invalidInput => "invalid_input"
  | .inconclusive => "inconclusive"

def Status.exitCode : Status → UInt32
  | .accepted => 0
  | .rejected => 1
  | .invalidInput => 2
  | .inconclusive => 3

structure Verdict where
  status : Status
  reason : String
  details : List (String × Json) := []
  reward : Option Nat := none

def Verdict.json (verdict : Verdict) : Json :=
  Json.mkObj [
    ("schemaVersion", toJson (1 : Nat)),
    ("status", toJson verdict.status.label),
    ("reason", toJson verdict.reason),
    ("details", Json.mkObj verdict.details),
    ("reward", toJson verdict.reward)]

def invalidInput (message : String) : Verdict :=
  ⟨.invalidInput, "invalid_input", [("message", toJson message)], none⟩

private def field [FromJson α] (json : Json) (key : String) : Except String α :=
  (json.getObjVal? key >>= fromJson?).mapError (fun message => s!"{key}: {message}")

private def optionalField [FromJson α] (json : Json) (key : String) : Except String (Option α) :=
  match json.getObjVal? key with
  | .error _ => pure none
  | .ok value => (fromJson? value).mapError (fun message => s!"{key}: {message}")

private def nonemptyField (json : Json) (key : String) : Except String String := do
  let value : String ← field json key
  if value.toList.all Char.isWhitespace then
    throw s!"{key}: expected a nonempty string"
  pure value

private def header (json : Json) (expectedKind : String) : Except String Unit := do
  let version : Nat ← field json "schemaVersion"
  unless version == 1 do
    throw s!"unsupported schemaVersion {version}; expected 1"
  let kind : String ← field json "kind"
  unless kind == expectedKind do
    throw s!"expected kind {expectedKind}; received {kind}"

private def rows (json : Json) (key : String) (decode : Json → Except String α) : Except String (List α) := do
  let values : Array Json ← field json key
  values.toList.zipIdx.mapM fun (value, index) =>
    (decode value).mapError (fun message => s!"{key}[{index}]: {message}")

def checkAgentXPrimerBudget (input : Json) : Verdict :=
  let decoded : Except String (List AgentXPrimerBudget.Arm) := do
    header input "vera-rubin-agentx-primer-budget"
    let reference : String ← field input "referenceManifestSha256"
    let protocol : String ← field input "protocolSha256"
    let image : String ← field input "imageSha256"
    unless reference == "62b172d73977869e6bb0ac6095345d2cfdca2bc5cb97a9783995e311f469970e" &&
        protocol == "9248a4b1de36547fae2320dd1ed2b297b7eafd4ade92c4ce2c1788983a3c6f7f" &&
        image == "129e810e29106f3466ccbaab3f5820f7f43d1e36303ed56a5813a0cfa5042caf" do
      throw "unexpected sealed Rubin AgentX stage, protocol or image"
    rows input "arms" fromJson?
  match decoded with
  | .error message => invalidInput message
  | .ok arms =>
    match AgentXPrimerBudget.compare arms with
    | .error reason => ⟨.inconclusive, "agentx_primer_budget_not_matched", [("reason", toJson reason)], none⟩
    | .ok contrasts =>
      let outcome := if contrasts.all (·.fasterBeyondDrift) then "faster_on_both_primers"
        else if contrasts.all (·.slowerBeyondDrift) then "slower_on_both_primers"
        else "flat_or_mixed"
      ⟨.accepted, "agentx_primer_budget_checked",
        [("outcome", toJson outcome), ("matchedPrimers", toJson contrasts.length),
         ("comparisons", toJson contrasts)], none⟩

def checkPrefillGpuTiming (input : Json) : Verdict :=
  let decoded : Except String (List PrefillPoolTiming.GpuRow) := do
    header input "prefill-gpu-timing"
    field input "rows"
  match decoded with
  | .error message => invalidInput message
  | .ok measurements =>
    if measurements.isEmpty || !(measurements.all PrefillPoolTiming.GpuRow.valid) then
      ⟨.rejected, "invalid_prefill_gpu_timing", [], none⟩
    else
      ⟨.accepted, "prefill_gpu_timing_checked", PrefillPoolTiming.summarizeGpu measurements, none⟩

def checkPrefillPoolTiming (input : Json) : Verdict :=
  let decoded : Except String (List PrefillPoolTiming.Row) := do
    header input "prefill-pool-timing"
    field input "rows"
  match decoded with
  | .error message => invalidInput message
  | .ok measurements =>
    if measurements.isEmpty || !(measurements.all PrefillPoolTiming.Row.valid) then
      ⟨.rejected, "invalid_prefill_pool_timing", [], none⟩
    else
      ⟨.accepted, "prefill_pool_timing_checked", PrefillPoolTiming.summarize measurements, none⟩

def checkServingTraceTail (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.Row × Option Nat × Option Nat) := do
    header input "serving-trace-tail"
    return (← field input "rows", ← optionalField input "p90TargetNs", ← optionalField input "hostPeerOverlapTargetNs")
  match decoded with
  | .error message => invalidInput message
  | .ok (measurements, target, hostTarget) =>
    if target == some 0 || hostTarget == some 0 || measurements.isEmpty || !(measurements.all ServingTraceTail.Row.valid) then
      ⟨.rejected, "invalid_serving_trace_intervals", [], none⟩
    else
      let details := ServingTraceTail.summarize measurements ++
        (target.map (fun cutoff => [("peerOverlapP90Decision", ServingTraceTail.peerOverlapP90Decision measurements cutoff)])).getD [] ++
        (hostTarget.map (fun cutoff => [("hostPeerOverlapCeiling", ServingTraceTail.hostPeerOverlapCeiling measurements cutoff)])).getD []
      if !(measurements.any (·.stages.isSome)) then
        ⟨.inconclusive, "no_joined_serving_trace", details, none⟩
      else
        ⟨.accepted, "serving_trace_tail_checked", details, none⟩

def checkFrontendWireTokens (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.WireFrame × List ServingTraceTail.WireFrame × List Nat) := do
    header input "frontend-wire-tokens"
    return (← field input "stock", ← field input "diagnostic", ← field input "expectedTokenIds")
  match decoded with
  | .error message => invalidInput message
  | .ok (stock, diagnostic, expected) =>
    if ServingTraceTail.checkedWireTokens stock diagnostic expected then
      ⟨.accepted, "frontend_wire_projection_and_tokens_checked",
        [("frames", toJson stock.length), ("tokens", toJson expected.length)], none⟩
    else
      ⟨.rejected, "frontend_wire_projection_or_token_mismatch", [], none⟩

def checkFirstTokenQueueVote (input : Json) : Verdict :=
  let decoded : Except String (Nat × Nat × List ServingTraceTail.FirstTokenQueueVoteCase) := do
    header input "glm-first-token-queue-vote"
    return (← field input "world", ← field input "maxBatch", ← field input "cases")
  match decoded with
  | .error message => invalidInput message
  | .ok (world, maxBatch, cases) =>
    if world != 32 || maxBatch != 5 || cases.isEmpty ||
        !(cases.map (·.name)).Nodup || !(cases.all (·.valid world maxBatch)) then
      ⟨.rejected, "invalid_first_token_queue_vote", [], none⟩
    else ⟨.accepted, "first_token_queue_vote_checked",
      [("cases", toJson cases.length), ("world", toJson world),
       ("casesAuthorizingGather", toJson (cases.countP (fun row => row.earlyGatherByRank.any id))),
       ("earlyResponses", toJson ((cases.map (fun row => row.earlyResponses.countP id)).sum)),
       ("lateResponses", toJson ((cases.map (fun row => row.lateResponses.countP id)).sum))], none⟩

def checkFirstTokenFlush (input : Json) : Verdict :=
  let decoded : Except String (Nat × List ServingTraceTail.FirstTokenFlushCase) := do
    header input "glm-first-token-flush"
    return (← field input "world", ← field input "cases")
  match decoded with
  | .error message => invalidInput message
  | .ok (world, cases) =>
    if world != 32 || cases.isEmpty || !(cases.map (·.name)).Nodup || !(cases.all (·.valid world)) then
      ⟨.rejected, "invalid_first_token_flush", [], none⟩
    else ⟨.accepted, "first_token_flush_checked",
      [("cases", toJson cases.length), ("world", toJson world),
       ("earlyResponses", toJson ((cases.map (fun row =>
          if row.authorized then (row.candidateDelivered.headD []).length else 0)).sum)),
       ("emptyEarlyGathers", toJson (cases.countP (fun row =>
          row.authorized && (row.candidateDelivered.headD []).isEmpty)))], none⟩

def checkJointHostCeiling (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.JointHostOffer × Nat) := do
    header input "serving-joint-host-ceiling"
    return (← field input "offers", ← field input "targetNs")
  match decoded with
  | .error message => invalidInput message
  | .ok (offers, target) =>
    if target == 0 || offers.isEmpty || !offers.all (·.valid) ||
        (Std.HashSet.ofList (offers.map (·.offerId))).size != offers.length then
      ⟨.rejected, "invalid_joint_host_ceiling_evidence", [], none⟩
    else ⟨.accepted, "joint_host_ceiling_checked", ServingTraceTail.jointHostCeiling offers target, none⟩

def checkServingFirstTokenChain (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.FirstTokenChain) := do
    header input "serving-first-token-chain"
    field input "rows"
  match decoded with
  | .error message => invalidInput message
  | .ok [] => ⟨.inconclusive, "no_independently_joined_first_token_chain", [], none⟩
  | .ok rows =>
    if !(rows.all ServingTraceTail.FirstTokenChain.valid) ||
        (Std.HashSet.ofList (rows.map (·.offerId))).size != rows.length ||
        (Std.HashSet.ofList (rows.map (fun row => (row.traceId, row.internalRequestId)))).size != rows.length then
      ⟨.rejected, "invalid_serving_first_token_chain", [], none⟩
    else
      ⟨.accepted, "serving_first_token_chain_checked", ServingTraceTail.firstTokenChainSummary rows, none⟩

def checkServingFirstToken (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.FirstTokenOffer × Nat × Option (List Nat)) := do
    header input "serving-first-token"
    return (← field input "offers", ← field input "targetNs", ← optionalField input "decodeAdvanceCapsNs")
  match decoded with
  | .error message => invalidInput message
  | .ok (offers, cutoff, advanceCaps) =>
    let caps := advanceCaps.getD []
    if cutoff == 0 || offers.isEmpty || !(offers.all ServingTraceTail.FirstTokenOffer.valid) ||
        caps.length > 16 || !caps.Nodup || !(caps.all (· > 0)) ||
        (Std.HashSet.ofList (offers.map (·.offerId))).size != offers.length then
      ⟨.rejected, "invalid_serving_first_token_evidence", [], none⟩
    else
      let details := ServingTraceTail.firstTokenReplay offers cutoff caps
      if !(offers.any (fun offer => offer.transfer.isSome || offer.localChain.isSome)) then
        ⟨.inconclusive, "no_joined_first_token_path", details, none⟩
      else
        ⟨.accepted, "serving_first_token_replay_checked", details, none⟩

def checkIdleBatchTrial (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.IdleBatchPair) := do
    header input "glm-idle-batch-trial"
    field input "pairs"
  match decoded with
  | .error message => invalidInput message
  | .ok pairs =>
    if !ServingTraceTail.idleBatchPlanValid pairs then
      ⟨.rejected, "invalid_idle_batch_plan", [], none⟩
    else
      let passes := pairs.map (·.passes)
      let details := [("pairPasses", toJson passes), ("passingPairs", toJson (passes.countP id))]
      if passes.all id then ⟨.accepted, "idle_batch_thresholds_met", details, none⟩
      else ⟨.rejected, "idle_batch_thresholds_missed", details, none⟩

def checkEarlyReceiveTrial (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.EarlyReceiveTrialPair) := do
    header input "glm-early-receive-trial"
    field input "pairs"
  match decoded with
  | .error message => invalidInput message
  | .ok pairs =>
    if !ServingTraceTail.earlyReceiveTrialPlanValid pairs then
      ⟨.rejected, "invalid_early_receive_plan", [], none⟩
    else
      let passes := pairs.map (·.passes)
      let fenced := pairs.filter (·.load == "burst") |>.map (·.early.checkedEarlyFences)
      let details := [("pairPasses", toJson passes), ("passingPairs", toJson (passes.countP id)),
                      ("earlyFencesPerBurst", toJson fenced)]
      if passes.all id then ⟨.accepted, "early_receive_thresholds_met", details, none⟩
      else if fenced.all (· == 0) then ⟨.inconclusive, "no_early_receive_engagement", details, none⟩
      else ⟨.rejected, "early_receive_thresholds_missed", details, none⟩

def checkAdpPaddingTrace (input : Json) : Verdict :=
  let decoded : Except String (String × Nat × List ServingTraceTail.AdpForwardPass × List ServingTraceTail.AdpIntakeOffer) := do
    header input "glm-adp-padding-trace"
    return (← field input "clock", ← field input "world", ← field input "passes", ← field input "offers")
  match decoded with
  | .error message => invalidInput message
  | .ok (clock, world, passes, offers) =>
    if ServingTraceTail.adpPaddingTraceValid clock world passes offers then
      ⟨.accepted, "adp_padding_intervals_checked", ServingTraceTail.adpPaddingTraceSummary passes offers, none⟩
    else ⟨.rejected, "invalid_adp_padding_trace", [], none⟩

def checkAdpElisionFixture (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.AdpElisionCase) := do
    header input "glm-adp-elision-cpu"
    field input "cases"
  match decoded with
  | .error message => invalidInput message
  | .ok rows =>
    let passed := rows.filter (·.valid)
    let skipped := passed.filter (fun row => ServingTraceTail.adpCanElide row.enabled row.ranks)
    let details := [("cases", toJson rows.length), ("passed", toJson passed.length),
                    ("elided", toJson (skipped.map (·.name))),
                    ("rejectedCases", toJson ((rows.filter (! ·.valid)).map (·.name)))]
    if !rows.isEmpty && passed.length == rows.length && !skipped.isEmpty then
      ⟨.accepted, "adp_elision_cpu_cases_checked", details, none⟩
    else ⟨.rejected, "adp_elision_cpu_cases_rejected", details, none⟩

def checkAdpElisionTrial (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.AdpElisionTrialPair) := do
    header input "glm-adp-elision-trial"
    field input "pairs"
  match decoded with
  | .error message => invalidInput message
  | .ok pairs =>
    if !ServingTraceTail.adpElisionTrialPlanValid pairs then
      ⟨.rejected, "invalid_adp_elision_trial", [], none⟩
    else
      let passes := pairs.map (·.passes)
      let engaged := pairs.map (·.engaged)
      let details := [("pairPasses", toJson passes), ("passingPairs", toJson (passes.countP id)),
                      ("intakeSavingsNs", toJson (pairs.map fun pair => pair.stock.intakeP90 - pair.skip.intakeP90)),
                      ("stockPassesOverlappingIntake", toJson (pairs.map (·.stock.engaged))),
                      ("skippedPassesDuringIntake", toJson (pairs.map (·.skip.engaged)))]
      if passes.all id then ⟨.accepted, "adp_elision_thresholds_met", details, none⟩
      else if !engaged.all id then ⟨.inconclusive, "adp_elision_engagement_incomplete", details, none⟩
      else ⟨.rejected, "adp_elision_thresholds_missed", details, none⟩

def checkDep16PaddingObserver (input : Json) : Verdict :=
  let decoded : Except String (Nat × Nat × List ServingTraceTail.Dep16VoteBlock × List ServingTraceTail.Dep16FenceSample) := do
    header input "glm-rubin-dep16-padding-observer"
    return (← field input "profileStartUnixNs", ← field input "profileEndUnixNs", ← field input "blocks",
            (← optionalField input "fenceSamples").getD [])
  match decoded with
  | .error message => invalidInput message
  | .ok (start, finish, blocks, samples) =>
    if blocks.isEmpty then ⟨.inconclusive, "dep16_observer_no_blocks", [], none⟩
    else if !ServingTraceTail.dep16VoteBlocksValid start finish blocks then
      ⟨.rejected, "invalid_dep16_observer_blocks", [], none⟩
    else if !(samples.all (·.valid)) || (samples.map (·.offerId)).eraseDups.length != samples.length then
      ⟨.rejected, "invalid_dep16_receive_fence_samples", [], none⟩
    else
      let pads := ServingTraceTail.dep16VoteBlockSummary start finish blocks
      let measured := blocks.filter (fun block => start ≤ block.startUnixNs && block.endUnixNs ≤ finish)
      let details := if samples.isEmpty then pads else
        pads ++ ServingTraceTail.dep16FenceSummary samples measured
      if !measured.isEmpty then
        ⟨.accepted, "dep16_padding_votes_checked", details, none⟩
      else ⟨.inconclusive, "dep16_observer_no_measured_blocks", details, none⟩

def checkServingAdvanceScreen (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.AdvanceOffer × Nat × List Nat) := do
    header input "serving-advance-screen"
    return (← field input "offers", ← field input "targetNs", ← field input "capsNs")
  match decoded with
  | .error message => invalidInput message
  | .ok (offers, target, caps) =>
    if offers.isEmpty || target == 0 || caps.isEmpty || caps.length > 16 || !caps.Nodup ||
        !(caps.all (· > 0)) || !(offers.all ServingTraceTail.AdvanceOffer.valid) then
      ⟨.rejected, "invalid_serving_advance_screen", [], none⟩
    else
      ⟨.accepted, "serving_advance_screen_checked",
        [("screen", ServingTraceTail.directAdvanceScreen offers target caps)], none⟩

def checkServingStageAdvance (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.StageAdvanceOffer × Nat × List Nat × List Nat) := do
    header input "serving-stage-advance"
    return (← field input "offers", ← field input "targetNs", ← field input "prefillCapsNs", ← field input "decodeCapsNs")
  match decoded with
  | .error message => invalidInput message
  | .ok (offers, target, prefill, decode) =>
    if offers.isEmpty || target == 0 || prefill.isEmpty || decode.isEmpty || prefill.length > 8 || decode.length > 8 ||
        !prefill.Nodup || !decode.Nodup || !(prefill.all (· > 0)) ||
        !(offers.all ServingTraceTail.StageAdvanceOffer.valid) ||
        (Std.HashSet.ofList (offers.map (·.offerId))).size != offers.length then
      ⟨.rejected, "invalid_serving_stage_advance", [], none⟩
    else
      ⟨.accepted, "serving_stage_advance_checked",
        [("screen", ServingTraceTail.jointStageAdvanceScreen offers target prefill decode)], none⟩

def checkWorkerPrefillWindows (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.WorkerPrefillOffer) := do
    header input "worker-prefill-windows"
    field input "offers"
  match decoded with
  | .error message => invalidInput message
  | .ok offers =>
    if offers.isEmpty || !offers.all ServingTraceTail.WorkerPrefillOffer.valid ||
        (Std.HashSet.ofList (offers.map (·.offerId))).size != offers.length then
      ⟨.rejected, "invalid_worker_prefill_spans", [], none⟩
    else
      ⟨.accepted, "worker_prefill_windows_checked", ServingTraceTail.workerPrefillWindows offers, none⟩

def checkCohortFirstTokenPath (input : Json) : Verdict :=
  let decoded : Except String (List HandoffWake.HostFirstTokenPath) := do
    header input "cohort-first-token-path"
    field input "samples"
  match decoded with
  | .error message => invalidInput message
  | .ok rows =>
    if rows.isEmpty || !rows.all HandoffWake.HostFirstTokenPath.valid ||
        !decide ((rows.map (·.offerId)).Nodup) || !decide ((rows.map (·.attemptId)).Nodup) then
      ⟨.rejected, "invalid_cohort_first_token_path", [], none⟩
    else
      ⟨.accepted, "cohort_first_token_path_checked", [("offers", toJson rows.length)], none⟩

def checkCohortWaitUpperBound (input : Json) : Verdict :=
  let decoded : Except String (DecodeCohortPacking.WaitLimits × List (List DecodeCohortPacking.WaitOffer)) := do
    header input "cohort-wait-upper-bound"
    return (← field input "limits", ← field input "arms")
  match decoded with
  | .error message => invalidInput message
  | .ok (limits, arms) =>
    if arms.isEmpty || !arms.all (fun rows => !rows.isEmpty && rows.all DecodeCohortPacking.WaitOffer.valid) ||
        limits.ttftUs == 0 || limits.responseUs == 0 || limits.meanItlUs == 0 then
      ⟨.rejected, "invalid_cohort_wait_budget", [], none⟩
    else
      ⟨.accepted, "cohort_wait_upper_bound_checked",
        [("arms", toJson (arms.map (DecodeCohortPacking.waitScreen · limits)))], none⟩

def checkKimiDecodeCapacity (input : Json) : Verdict :=
  let decoded : Except String (List DecodeAdmissionCapacity.Offer × List DecodeAdmissionCapacity.Turn ×
      List DecodeAdmissionCapacity.Claim × Option DecodeAdmissionCapacity.Cut) := do
    header input "kimi-decode-capacity"
    return (← field input "offers", ← field input "turns", ← field input "claims", ← optionalField input "cut")
  match decoded with
  | .error message => invalidInput message
  | .ok (offers, turns, claims, cut) =>
    match DecodeAdmissionCapacity.check offers turns claims cut with
    | none => ⟨.rejected, "invalid_kimi_decode_capacity_witness", [], none⟩
    | some replay => ⟨.accepted, "kimi_decode_capacity_witness_checked", [("replay", replay)], none⟩

def checkGlmArrivalReplay (input : Json) : Verdict :=
  let decoded : Except String (List (List GlmArrivalReplay.Turn) × Nat × List Nat) := do
    header input "glm-arrival-replay"
    return (← field input "chains", ← field input "sendToleranceNs", ← field input "addedServiceNs")
  match decoded with
  | .error message => invalidInput message
  | .ok (chains, tolerance, caps) =>
    if chains.isEmpty || !chains.all GlmArrivalReplay.validChain || tolerance == 0 || caps.head? != some 0 then
      ⟨.rejected, "invalid_glm_arrival_chains", [], none⟩
    else
      ⟨.accepted, "glm_arrival_replay_checked", [("scenarios", GlmArrivalReplay.screen chains tolerance caps)], none⟩

def checkPrefillObserverEnvelope (input : Json) : Verdict :=
  let decoded : Except String (List ServingTraceTail.PrefillObserverArm × Bool × Bool) := do
    header input "prefill-observer-envelope"
    return (← field input "arms", (← optionalField input "requireExactOutputs" : Option Bool).getD false,
            (← optionalField input "requireOfferTiming" : Option Bool).getD false)
  match decoded with
  | .error message => invalidInput message
  | .ok (arms, requireExactOutputs, requireOfferTiming) =>
    let valid := arms.all ServingTraceTail.PrefillObserverArm.valid &&
      (arms.map (·.jobId)).Nodup &&
      (arms.zip arms.tail).all fun (first, second) =>
        first.finishedNs ≤ second.begunNs && first.stackSha256 == second.stackSha256
    if !valid then
      ⟨.rejected, "invalid_prefill_observer_controls", [], none⟩
    else
      match arms with
      | [before, observed, after] =>
        if arms.map (·.phase) != ["stock-before", "host-trace", "stock-after"] then
          ⟨.rejected, "invalid_prefill_observer_controls", [], none⟩
        else
          let (classification, details) := ServingTraceTail.prefillObserverEnvelope before observed after
            (requireExactOutputs := requireExactOutputs) (requireOfferTiming := requireOfferTiming)
          if (requireExactOutputs || requireOfferTiming) && classification != "within_stock_repeat_range" then
            ⟨.inconclusive, "prefill_observer_comparison_unqualified", details, none⟩
          else
            ⟨.accepted, "prefill_observer_envelope_checked", details, none⟩
      | [before, observed, profile, after] =>
        if arms.map (·.phase) != ["stock-before", "host-trace", "gpu-profile", "stock-after"] then
          ⟨.rejected, "invalid_prefill_observer_controls", [], none⟩
        else
          let (classification, details) := ServingTraceTail.prefillObserverEnvelope before observed after (some profile)
            (requireOfferTiming := requireOfferTiming)
          if classification == "within_stock_repeat_range" then
            ⟨.accepted, "prefill_observer_envelope_checked", details, none⟩
          else
            ⟨.inconclusive, "prefill_observer_comparison_unqualified", details, none⟩
      | _ => ⟨.rejected, "invalid_prefill_observer_controls", [], none⟩

def checkAdmissionExpiry (input : Json) : Verdict :=
  let decoded : Except String (List AdmissionExpiry.Observation) := do
    header input "admission-expiry-observations"
    rows input "cases" fromJson?
  match decoded with
  | .error message => invalidInput message
  | .ok observed =>
    if observed = AdmissionExpiry.cases then
      ⟨.accepted, "admission_expiry_matches_oracle", [("casesChecked", toJson observed.length)], none⟩
    else
      ⟨.rejected, "admission_expiry_differs_from_oracle", [], none⟩

def checkAdmissionExpiryActor (input : Json) : Verdict :=
  let decoded : Except String (List AdmissionExpiry.ActorObservation) := do
    header input "admission-expiry-actor-observations"
    rows input "cases" fromJson?
  match decoded with
  | .error message => invalidInput message
  | .ok observed =>
    if observed = AdmissionExpiry.actorCases then
      ⟨.accepted, "admission_expiry_actor_matches_oracle", [("casesChecked", toJson observed.length)], none⟩
    else
      ⟨.rejected, "admission_expiry_actor_differs_from_oracle", [], none⟩

def checkAdmissionBudgetActor (input : Json) : Verdict :=
  let decoded : Except String (List AdmissionExpiry.BudgetObservation) := do
    header input "admission-budget-actor-observations"
    rows input "cases" fromJson?
  match decoded with
  | .error message => invalidInput message
  | .ok observed =>
    if observed = AdmissionExpiry.budgetCases then
      ⟨.accepted, "admission_budget_actor_matches_oracle", [("casesChecked", toJson observed.length)], none⟩
    else
      ⟨.rejected, "admission_budget_actor_differs_from_oracle", [], none⟩

def checkAdmissionBudgetHttp (input : Json) : Verdict :=
  let decoded : Except String (List AdmissionExpiry.HttpArm) := do
    header input "admission-budget-http-observations"
    rows input "arms" fromJson?
  match decoded with
  | .error message => invalidInput message
  | .ok [enabled, disabled] =>
    if enabled.valid true && disabled.valid false then
      ⟨.accepted, "admission_budget_http_checked",
        [("contenders", toJson (enabled.contenders.length + disabled.contenders.length)),
         ("enabledDeadlineRejections", toJson enabled.dueTimePassedCount),
         ("disabledDeadlineRejections", toJson disabled.dueTimePassedCount)], none⟩
    else
      ⟨.rejected, "invalid_admission_budget_http_observation", [], none⟩
  | .ok _ => ⟨.rejected, "invalid_admission_budget_http_observation", [], none⟩

def checkAdmissionBudgetHttpAb (input : Json) : Verdict :=
  let decoded : Except String (Nat × Nat × Nat × List (List AdmissionExpiry.TimedHttpArm) ×
      List (List AdmissionExpiry.TimedHttpArm)) := do
    header input "admission-budget-http-ab-observations"
    let budget : Nat ← field input "budgetMs"
    let count : Nat ← field input "contenders"
    let waveCount : Nat ← field input "waves"
    let maxSkew : Nat ← field input "maxDispatchSkewNs"
    unless budget == 150 && count > 0 && count <= 64 && waveCount > 0 && maxSkew == 50000000 do
      throw "unexpected deadline benchmark shape"
    return (count, waveCount, maxSkew, ← field input "controls", ← field input "comparisons")
  match decoded with
  | .error message => invalidInput message
  | .ok (count, waveCount, maxSkew, controls, comparisons) =>
    let arms := (controls ++ comparisons).flatten
    let controlOrder := controls.all (fun pair => pair.map (·.label) == ["baseline", "baseline"])
    let treatmentOrder := comparisons.zipIdx.all fun (pair, index) =>
      pair.map (·.label) == (if index % 2 == 0 then ["baseline", "candidate"] else ["candidate", "baseline"])
    match controls.head?.bind List.head? with
    | some reference =>
      let invalidArms := arms.zipIdx.filterMap fun (arm, index) =>
        if arm.valid reference count waveCount maxSkew then none else some index
      if controlOrder && treatmentOrder && invalidArms.isEmpty then
        ⟨.accepted, "admission_budget_http_ab_checked",
          [("deadlineRejections", toJson (arms.length * waveCount * count)),
           ("successfulStreams", toJson (arms.length * waveCount * 2)),
           ("arms", toJson (arms.map AdmissionExpiry.TimedHttpArm.summary))], none⟩
      else
        ⟨.rejected, "unmatched_admission_budget_http_ab",
          [("invalidArms", toJson invalidArms), ("controlOrder", toJson controlOrder),
           ("treatmentOrder", toJson treatmentOrder)], none⟩
    | none => ⟨.rejected, "missing_admission_budget_http_controls", [], none⟩

def checkPrefillWorkspace (input : Json) : Verdict :=
  let decoded : Except String (List PrefillWorkspace.Sample) := do
    header input "prefill-workspace"
    field input "rows"
  match decoded with
  | .error message => invalidInput message
  | .ok samples =>
    if samples.isEmpty || !(samples.all PrefillWorkspace.valid) then
      ⟨.rejected, "prefill_workspace_admission_mismatch", [], none⟩
    else
      ⟨.accepted, "prefill_workspace_policy_checked", PrefillWorkspace.summarize samples, none⟩

def checkKvReadDrain (input : Json) : Verdict :=
  let decoded : Except String (List KvReadDrain.Event) := do
    header input "kv-read-drain"
    field input "rows"
  match decoded with
  | .error message => invalidInput message
  | .ok events =>
    match KvReadDrain.check events with
    | none => ⟨.rejected, "invalid_kv_read_lease_or_publication_order", [], none⟩
    | some state =>
      ⟨.accepted, "kv_read_drained_before_release", [("submitted", toJson state.submitted.length)], some 1⟩

def checkNativePeerOverlap (input : Json) : Verdict :=
  let decoded : Except String NativePeerOverlap.Cell := do
    header input "native-peer-overlap"
    field input "cell"
  match decoded with
  | .error message => invalidInput message
  | .ok cell =>
    if cell.valid then
      ⟨.accepted, "native_peer_overlap_pair_checked", NativePeerOverlap.summarize cell, none⟩
    else
      ⟨.rejected, "invalid_native_peer_overlap_pair", [], none⟩

def checkNativePoolPoll (input : Json) : Verdict :=
  let decoded : Except String NativePeerOverlap.PollCell := do
    header input "native-pool-poll"
    field input "cell"
  match decoded with
  | .error e => ⟨.invalidInput, e, [], none⟩
  | .ok cell =>
    if cell.valid then
      ⟨.accepted, "native_pool_poll_pair_checked", NativePeerOverlap.summarizePoll cell, none⟩
    else
      ⟨.rejected, "invalid_native_pool_poll_pair", [], none⟩

def checkGlmServingOverlap (input : Json) : Verdict :=
  let decoded : Except String GlmServingOverlap.Comparison := do
    header input "glm-serving-overlap"
    fromJson? input
  match decoded with
  | .error message => invalidInput message
  | .ok comparison =>
    match GlmServingOverlap.evaluate comparison with
    | none => ⟨.rejected, "glm_overlap_unmatched_serving_evidence", [], none⟩
    | some (true, details) => ⟨.accepted, "glm_overlap_serving_gain_checked", details, none⟩
    | some (false, details) => ⟨.inconclusive, "glm_overlap_serving_gate_held", details, none⟩

def checkDecodeWaitAudit (input : Json) : Verdict :=
  let decoded : Except String (String × List DecodeWaitAudit.Row) := do
    header input "decode-wait-audit"
    let sourceSha ← field input "sourceSha256"
    let scope : String ← field input "joinMethod"
    unless scope == "prompt-length-and-time" do
      throw "joinMethod: expected the archived prompt-length and time join"
    return (sourceSha, ← rows input "rows" fromJson?)
  match decoded with
  | .error message => invalidInput message
  | .ok (sourceSha, measurements) =>
    if !RouteCalibration.isDigest sourceSha || measurements.isEmpty || measurements.any (·.ttftNs == 0) then
      ⟨.rejected, "decode_wait_source_or_ttft_invalid", [], none⟩
    else if !(measurements.any fun row => row.decode.any DecodeWaitAudit.Decode.witnessed) then
      ⟨.inconclusive, "no_witnessed_decode_copy", DecodeWaitAudit.summarize measurements, none⟩
    else
      ⟨.accepted, "archived_decode_wait_arithmetic_checked", DecodeWaitAudit.summarize measurements, none⟩

private structure DecodePeerRegistration where
  rank : Nat
  elapsedSeconds : Nat
  deriving FromJson

/-- Check one archived worker log, using its first peer registration as the time origin. -/
def checkDecodePeerRegistration (input : Json) : Verdict :=
  let decoded : Except String (String × Nat × List DecodePeerRegistration) := do
    header input "trtllm-decode-peer-registration"
    return (← field input "sourceSha256", ← field input "expectedRanks",
      ← rows input "registrations" fromJson?)
  match decoded with
  | .error message => invalidInput message
  | .ok (digest, expectedRanks, registrations) =>
    let observedRanks := registrations.map (·.rank)
    let elapsed := registrations.map (·.elapsedSeconds)
    if !RouteCalibration.isDigest digest || expectedRanks == 0 ||
        observedRanks.length != expectedRanks ||
        observedRanks.mergeSort != List.range expectedRanks || !elapsed.contains 0 then
      ⟨.rejected, "decode_peer_registration_coverage_invalid", [], none⟩
    else
      ⟨.accepted, "archived_decode_peer_registration_checked",
        [("observedRanks", toJson observedRanks.length),
         ("ranksWithin30Seconds", toJson (elapsed.countP (· ≤ 30))),
         ("registrationSpreadSeconds", toJson (elapsed.foldl max 0))], none⟩

def checkKimiStoreRankHoldout (input : Json) : Verdict :=
  let decoded : Except String (String × List ColdPrefillReplay.StoreRankOffer × List (Option Nat)) := do
    header input "kimi-store-rank-holdout"
    return (← field input "sourceSha256", ← field input "offers", ← field input "capsMs")
  match decoded with
  | .error message => invalidInput message
  | .ok (digest, offers, caps) =>
    let summary := if RouteCalibration.isDigest digest then ColdPrefillReplay.storeRankHoldout offers caps else none
    match summary with
    | none => ⟨.rejected, "invalid_kimi_store_rank_holdout", [], none⟩
    | some rows => ⟨.accepted, "kimi_store_rank_holdout_checked", [("scenarios", toJson rows)], none⟩

def checkKimiStoreWait (input : Json) : Verdict :=
  let decoded : Except String (String × List ColdPrefillReplay.StoreWaitRow) := do
    header input "kimi-store-exposed-wait"
    return (← field input "sourceSha256", ← field input "offers")
  match decoded with
  | .error message => invalidInput message
  | .ok (digest, offers) =>
    let summary := if RouteCalibration.isDigest digest then ColdPrefillReplay.storeWaitBounds offers else none
    match summary with
    | none => ⟨.rejected, "invalid_kimi_store_exposed_wait", [], none⟩
    | some details => ⟨.accepted, "kimi_store_exposed_wait_bounds_checked", details, none⟩

def checkColdPrefillReplay (input : Json) : Verdict :=
  let decoded : Except String (String × Nat × List ColdPrefillReplay.Window × List ColdPrefillReplay.Offer) := do
    header input "cold-prefill-replay"
    return (← field input "sourceSha256", ← field input "ranks", ← rows input "windows" fromJson?,
      ← rows input "offers" fromJson?)
  match decoded with
  | .error message => invalidInput message
  | .ok (digest, ranks, windows, offers) =>
    if RouteCalibration.isDigest digest && ColdPrefillReplay.valid offers windows ranks then
      ⟨.accepted, "cold_prefill_replay_checked", ColdPrefillReplay.summarize offers windows ranks, none⟩
    else
      ⟨.rejected, "invalid_cold_prefill_replay_inputs", [], none⟩

def checkColdPrefillSpill (input : Json) : Verdict :=
  let decoded : Except String (String × Nat × Nat × Nat × List ColdPrefillReplay.Window ×
      List ColdPrefillReplay.Offer × List ColdPrefillReplay.SpillMove) := do
    header input "cold-prefill-spill"
    return (← field input "sourceSha256", ← field input "ranks", ← field input "rate", ← field input "floorMs",
      ← field input "windows", ← field input "offers", ← field input "moves")
  match decoded with
  | .error message => invalidInput message
  | .ok (digest, ranks, rate, floorMs, windows, offers, moves) =>
    let summary := if RouteCalibration.isDigest digest then ColdPrefillReplay.checkSpill offers windows ranks rate floorMs moves
                   else none
    match summary with
    | none => ⟨.rejected, "invalid_cold_prefill_spill_schedule", [], none⟩
    | some details => ⟨.accepted, "cold_prefill_spill_schedule_checked", details, none⟩

def checkPrefillReuseShadow (input : Json) : Verdict :=
  let decoded : Except String (Bool × Option PrefillReuseShadow.StockProfilingWindow × List PrefillReuseShadow.Row) := do
    header input "prefill-reuse-shadow"
    let requireTiming : Option Bool ← optionalField input "requireStageTiming"
    return (requireTiming.getD false, ← optionalField input "stockProfilingWindow", ← rows input "offers" fromJson?)
  match decoded with
  | .error message => invalidInput message
  | .ok (requireTiming, profiling, offers) =>
    if !PrefillReuseShadow.valid offers profiling then
      ⟨.rejected, "invalid_prefill_reuse_shadow_evidence", [], none⟩
    else
      let summary := PrefillReuseShadow.summarize offers profiling
      if offers.any (·.prefillArrivalUs.isSome) then
        if offers.all (·.hasPrefillEndpoint profiling.isSome) then
          ⟨.accepted, "prefill_stock_screen_checked", summary, none⟩
        else
          ⟨.inconclusive, "prefill_stock_screen_incomplete", summary, none⟩
      else if requireTiming && !offers.all PrefillReuseShadow.Row.hasJoinedTiming then
        ⟨.inconclusive, "prefill_stage_timing_incomplete", summary, none⟩
      else if requireTiming then
        ⟨.accepted, "prefill_stage_timing_checked", summary, none⟩
      else if offers.any (fun row => row.routerSelectedTokens.isSome && row.native.isSome) then
        ⟨.accepted, "prefill_reuse_shadow_classification_checked", summary, none⟩
      else
        ⟨.inconclusive, "prefill_reuse_shadow_no_joined_router_and_native_stats", summary, none⟩

private structure Ht1HandoffObservation where
  scope : String
  role : String
  handoff : String
  identity : String
  deriving FromJson

def checkKimiHt1HandoffIdentity (input : Json) : Verdict :=
  let decoded : Except String (String × List String × List Ht1HandoffObservation) := do
    header input "kimi-ht1-handoff-identity"
    return (← nonemptyField input "scope", ← field input "offers", ← rows input "observations" fromJson?)
  match decoded with
  | .error message => invalidInput message
  | .ok (scope, offers, observations) =>
    let scheduled := Std.HashSet.ofList offers
    let wellFormed := fun (o : Ht1HandoffObservation) =>
      o.scope == scope && (["router", "prefill", "decode"].contains o.role) &&
        RouteCalibration.isDigest o.handoff && RouteCalibration.isDigest o.identity
    let router := observations.filter (·.role == "router")
    let prefill := observations.filter (·.role == "prefill")
    let decode := observations.filter (·.role == "decode")
    let unique := fun (samples : List Ht1HandoffObservation) =>
      (Std.HashSet.ofList (samples.map (·.handoff))).size == samples.length &&
      (Std.HashSet.ofList (samples.map (·.identity))).size == samples.length
    if offers.isEmpty || scheduled.size != offers.length || !offers.all RouteCalibration.isDigest ||
        !observations.all wellFormed || ![router, prefill, decode].all unique ||
        !router.all (fun o => scheduled.contains o.identity) then
      ⟨.rejected, "invalid_or_conflicting_ht1_handoff_identity", [], none⟩
    else
      let index := fun (items : List Ht1HandoffObservation) =>
        Std.HashMap.ofList (items.map fun o => (o.handoff, o.identity))
      let pf := index prefill
      let dc := index decode
      let joined := router.filterMap fun o => do
        let pfId ← pf[o.handoff]?
        let dcId ← dc[o.handoff]?
        return Json.mkObj [("offerId", toJson o.identity), ("handoff", toJson o.handoff),
          ("prefillAttempt", toJson pfId), ("decodeAttempt", toJson dcId)]
      let details := [("offered", toJson offers.length), ("router", toJson router.length),
        ("prefill", toJson prefill.length), ("decode", toJson decode.length), ("joinedCount", toJson joined.length),
        ("joins", toJson joined)]
      if [offers.length, router.length, prefill.length, decode.length].all (· == joined.length) then
        ⟨.accepted, "original_ht1_handoff_identity_checked", details, none⟩
      else
        ⟨.inconclusive, "incomplete_ht1_handoff_identity", details, none⟩

private def checkHardAffinitySmoke (input : Json) : Verdict :=
  let decoded : Except String SessionRouting.HardAffinityReceipt := do
    let sessionRoutes ← rows input "sessionRoutes" fun pair => do
      return SessionRouting.TurnPair.mk (← field pair "firstWorkerId") (← field pair "returnWorkerId")
    return ⟨← field input "workerIds", ← field input "directRoutes", sessionRoutes, ← field input "completed"⟩
  match decoded with
  | .error message => invalidInput message
  | .ok receipt =>
    if receipt.valid then
      ⟨.accepted, "hard_affinity_receipt_conforms", [("directWorkers", toJson receipt.directRoutes.length),
        ("retainedSessions", toJson receipt.sessionRoutes.length), ("completedRequests", toJson receipt.completed)], none⟩
    else
      ⟨.rejected, "hard_affinity_receipt_mismatch", [], none⟩

private def decodeFirstTokenObservation (row : Json) (label : String) :
    Except String (Option SessionRouting.FirstTokenObservation) := do
  let timing : Option Nat ← optionalField row (label ++ "FirstTokenNs")
  let cached : Option Nat ← optionalField row (label ++ "CachedPromptTokens")
  let digest : Option String ← optionalField row (label ++ "NativeOutputSha256")
  return do
    pure ⟨← timing, ← cached, ← digest⟩

private def checkHardAffinityCrossover (input : Json) : Verdict :=
  let decoded : Except String (SessionRouting.CrossoverReceipt × List (Option Int)) := do
    let cases ← rows input "sessionRoutes" fun row => do
      let route ← pure <| SessionRouting.CrossoverCase.mk ⟨← field row "firstWorkerId", ← field row "returnWorkerId"⟩
        (← field row "seededTargetId") (← field row "warmupWorkerId") (← field row "unboundWorkerId")
      let warm ← decodeFirstTokenObservation row "unbound"
      let cold ← decodeFirstTokenObservation row "return"
      let delta : Option Int := do
        let warm ← warm
        let cold ← cold
        warm.coldMinusWarmNs cold
      return (route, delta)
    let receipt : SessionRouting.CrossoverReceipt := ⟨← field input "workerIds", ← field input "directRoutes",
      cases.map Prod.fst, ← field input "completed"⟩
    return (receipt, cases.map Prod.snd)
  match decoded with
  | .error message => invalidInput message
  | .ok (receipt, deltas) =>
    if !receipt.valid then
      ⟨.rejected, "hard_affinity_crossover_accounting_mismatch", [], none⟩
    else
      let engaged := (receipt.cases.filter SessionRouting.CrossoverCase.controlEngaged).length
      let retained := (receipt.cases.filter (fun row => row.returnWorkerId == row.firstWorkerId)).length
      let details := [("directWorkers", toJson receipt.directRoutes.length), ("retainedSessions", toJson retained),
        ("engagedControls", toJson engaged), ("completedRequests", toJson receipt.completed)]
      if retained != receipt.cases.length then
        ⟨.rejected, "hard_affinity_moved_a_session", details, none⟩
      else if engaged != receipt.cases.length then
        ⟨.inconclusive, "hard_affinity_control_did_not_select_the_other_worker", details, none⟩
      else
        let eligible := deltas.filterMap id
        ⟨.accepted, "hard_affinity_crossover_conforms", details ++
          [("matchedCacheCostPairs", toJson eligible.length), ("coldMinusWarmFirstTokenNs", toJson eligible)], none⟩

def checkHardAffinityReceipt (input : Json) : Verdict :=
  match field input "kind" with
  | .ok "deepseek-v41-flash-two-worker-routing-qualification" => checkHardAffinitySmoke input
  | .ok "deepseek-v41-flash-affinity-crossover" => checkHardAffinityCrossover input
  | .ok (_ : String) => invalidInput "expected a DeepSeek hard-affinity receipt"
  | .error message => invalidInput message

private def decodeGuardTarget (json : Json) : Except String SessionRouting.Target := do
  return ⟨← field json "worker", ← field json "rank", ← field json "generation"⟩

private def decodeGuardObservation (json : Json) : Except String SessionRouting.Observation := do
  return ⟨← field json "target" >>= decodeGuardTarget, ← field json "requestKey", ← field json "sampledNs",
    ← field json "lowerNs", ← field json "upperNs", ← field json "residencyVerified"⟩

private def decodeGuardDecision (json : Json) : Except String SessionRouting.Decision := do
  return ⟨← field json "requestKey", ← field json "nowNs", ← field json "maxAgeNs", ← field json "minSavingsNs",
    ← field json "explicitlyPinned", ← field json "preferred" >>= decodeGuardTarget,
    ← field json "alternative" >>= decodeGuardTarget⟩

def checkAffinityTail (input : Json) (requireNativeQueue : Bool := false) : Verdict :=
  let decoded : Except String AffinityTail.Cohort := do
    header input (if requireNativeQueue then "affinity-native-tail-screen" else "affinity-tail-screen")
    let observations ← rows input "observations" fun row => do
      let home : Option Json ← field row "homeCost"
      let peer : Option Json ← field row "peerCost"
      let exposed ← if requireNativeQueue then pure none else field row "exposedQueueNs"
      let native ← if requireNativeQueue then field row "nativeQueue" else pure none
      return AffinityTail.Replay.mk (← nonemptyField row "offerId") (← field row "returning")
        (← field row "promptTokens") (← field row "homeCachedTokens") (← field row "peerCachedTokens")
        (← field row "decision" >>= decodeGuardDecision) (← home.mapM decodeGuardObservation)
        (← peer.mapM decodeGuardObservation) (← field row "lookupStartedNs") (← field row "homeLoad")
        (← field row "peerLoad") (← field row "homeCacheVersion") (← field row "peerCacheVersion")
        (← field row "fence") exposed native
    return ⟨← field input "offers", ← field input "stock", ← field input "repeatStock", observations⟩
  match decoded with
  | .error message => invalidInput message
  | .ok cohort =>
    if cohort.valid && (!requireNativeQueue || cohort.nativeQueueDistinct) then
      ⟨.accepted, if requireNativeQueue then "affinity_native_tail_screen_checked" else "affinity_tail_screen_checked",
        cohort.assess requireNativeQueue, none⟩
    else ⟨.rejected, "affinity_tail_cohort_not_matched", [], none⟩

def checkAffinityStockObservation (input : Json) : Verdict :=
  let decoded : Except String (List AffinityTail.StockObservation) := do
    header input "retained-stock-observations"
    field input "observations"
  match decoded with
  | .error message => invalidInput message
  | .ok observations =>
    if AffinityTail.stockObservationsValid observations then
      ⟨.accepted, "affinity_stock_observations_checked", [
        ("checkedObservations", toJson observations.length),
        ("peerBusyAtAdmission", toJson (observations.countP (·.status == "peer_busy"))),
        ("warmIdlePeerAtAdmission", toJson (observations.countP (·.warmIdlePeer)))], none⟩
    else ⟨.rejected, "invalid_affinity_stock_observations", [], none⟩

def checkOneTurnGuardReplay (input : Json) : Verdict :=
  let decoded : Except String SessionRouting.GuardReplay := do
    header input "native-one-turn-affinity-guard-replay"
    let cases ← rows input "cases" fun row => do
      let rawHome : Option Json ← field row "homeCost"
      let rawPeer : Option Json ← field row "peerCost"
      return SessionRouting.GuardReplayTurn.mk (← field row "label") (← field row "decision" >>= decodeGuardDecision)
        (← rawHome.mapM decodeGuardObservation) (← rawPeer.mapM decodeGuardObservation)
        (← field row "selectedWorker") (← field row "selectedRank") (← field row "tokens")
        (← field row "bindingWorkerAfter") (← field row "bindingRankAfter")
    return ⟨cases, ← field input "unauthorizedWorker", ← field input "unauthorizedResponseRejected",
      ← field input "unauthorizedWorkerStopped", ← field input "liveBookings"⟩
  match decoded with
  | .error message => invalidInput message
  | .ok replay =>
    if !replay.controlled then
      ⟨.rejected, "one_turn_guard_replay_controls_missing_or_failed", [], none⟩
    else if !replay.cases.all SessionRouting.GuardReplayTurn.conforms then
      ⟨.rejected, "one_turn_guard_replay_diverged_from_verified_decision", [], none⟩
    else
      ⟨.accepted, "one_turn_guard_replay_matches_verified_decisions", [("checkedReplayCases", toJson replay.cases.length),
        ("authorizedMoves", toJson ((replay.cases.filter (·.moves)).length)),
        ("liveBookings", toJson replay.liveBookings)], none⟩

def checkNormalGuardReplay (input : Json) : Verdict :=
  let decoded : Except String (List SessionRouting.NormalGuardTurn) := do
    header input "native-one-turn-affinity-normal-replay"
    rows input "cases" fun row => do
      let optionalTarget (key : String) := do
        let raw : Option Json ← field row key
        raw.mapM decodeGuardTarget
      let peerCost : Option Json ← field row "peerCost"
      return ⟨← field row "label", ← field row "requestId", ← field row "attempt", ← field row "observedAttempt",
        ← field row "sentAttempt", ← field row "commitAttempt", ← field row "decision" >>= decodeGuardDecision,
        ← field row "homeCost" >>= decodeGuardObservation, ← peerCost.mapM decodeGuardObservation,
        ← optionalTarget "held", ← optionalTarget "authorized", ← field row "sent" >>= decodeGuardTarget,
        ← field row "commitTarget" >>= decodeGuardTarget, ← field row "committed",
        ← field row "bindingAfter" >>= decodeGuardTarget, ← field row "tokens", ← field row "stopped", ← field row "bookings"⟩
  match decoded with
  | .error message => invalidInput message
  | .ok cases =>
    if !SessionRouting.normalGuardReplayControls cases then
      ⟨.rejected, "normal_affinity_replay_controls_missing_or_failed", [], none⟩
    else if !cases.all (·.conforms) then
      ⟨.rejected, "normal_affinity_replay_dispatch_or_commit_mismatch", [], none⟩
    else
      ⟨.accepted, "normal_affinity_replay_matches_verified_decisions",
        [("checkedReplayCases", toJson cases.length),
         ("committedMoves", toJson (cases.filter fun turn => turn.wouldMove && turn.committed).length),
         ("rejectedWrongRank", toJson (cases.filter fun turn => turn.label == "wrong_rank" && !turn.committed).length),
         ("liveBookings", toJson (cases.map (·.bookings)).sum)], none⟩

private def decodeResidencySnapshot (json : Json) : Except String ResidencyAudit.Snapshot := do
  let workers ← rows json "workers" fun row => do
    return ResidencyAudit.RankPrefix.mk (← field row "workerId") (← field row "rank") (← field row "deviceBlocks")
  return ⟨← field json "blockSize", ← field json "numBlocks", ← field json "seenNs", workers⟩

def checkEventResidency (input : Json) : Verdict :=
  let decoded : Except String ResidencyAudit.Receipt := do
    let kind : String ← field input "kind"
    unless kind == "deepseek-v41-event-residency-audit" do
      throw "expected a DeepSeek event residency audit"
    let cases ← rows input "cases" fun row => do
      let replays ← rows row "replays" fun replay => do
        return ResidencyAudit.Replay.mk (← field replay "targetWorkerId") (← field replay "workerId")
          (← field replay "cachedPromptTokens")
      let before ← field row "before" >>= decodeResidencySnapshot
      let after ← field row "after" >>= decodeResidencySnapshot
      return ResidencyAudit.Case.mk (← field row "seedTargetWorkerId") (← field row "seedWorkerId") before after replays
    return ⟨← field input "useKvEvents", ← field input "workerIds", ← field input "blockSize",
      ← field input "expectedWarmBlocks", cases⟩
  match decoded with
  | .error message => invalidInput message
  | .ok receipt =>
    if !receipt.useKvEvents then
      ⟨.inconclusive, "event_residency_observer_has_events_disabled", [], none⟩
    else if !receipt.controlled then
      ⟨.rejected, "event_residency_worker_or_rank_accounting_mismatch", [], none⟩
    else if !receipt.cases.all (·.indicesReady receipt.workerIds receipt.blockSize receipt.expectedWarmBlocks) then
      ⟨.inconclusive, "event_residency_incomplete_index_observation", [], none⟩
    else if !receipt.cases.all (·.hasIsolatedPrefix receipt.expectedWarmBlocks) then
      let missed := (receipt.cases.filter (·.indexMissedReuse receipt.expectedWarmBlocks)).length
      if missed == receipt.cases.length then
        ⟨.rejected, "event_residency_index_missed_engine_reuse", [("missedWarmPrefixes", toJson missed),
          ("engineWarmCachedTokens", toJson (receipt.blockSize * receipt.expectedWarmBlocks))], none⟩
      else
        ⟨.rejected, "event_residency_prefix_not_isolated", [("missedWarmPrefixes", toJson missed)], none⟩
    else if !(receipt.cases.all fun row => row.replays.all (·.cachedPromptTokens.isSome)) then
      ⟨.inconclusive, "event_residency_missing_engine_cache_accounting", [], none⟩
    else if !receipt.cases.all (·.engineAgrees) then
      ⟨.rejected, "event_residency_engine_cache_mismatch", [], none⟩
    else
      ⟨.accepted, "event_residency_index_matches_pinned_engine_reuse",
        [("checkedPrefixes", toJson receipt.cases.length), ("checkedPinnedReplays", toJson (receipt.cases.length * 2)),
         ("blockSize", toJson receipt.blockSize), ("warmCachedTokens", toJson (receipt.blockSize * receipt.expectedWarmBlocks))], none⟩

private def decodePressureSnapshot (json : Json) : Except String PressureAudit.Snapshot := do
  let workers ← rows json "workers" fun row => do
    return PressureAudit.RankPressure.mk (← field row "workerId") (← field row "rank") (← field row "prefillTokens")
  return ⟨← field json "startedNs", ← field json "seenNs", workers⟩

private def decodePressureProbe (json : Json) : Except String PressureAudit.Probe := do
  let timing : Option Nat ← field json "firstTokenNs"
  let cached : Option Nat ← field json "cachedPromptTokens"
  let digest : Option String ← field json "nativeOutputSha256"
  let observation : Option SessionRouting.FirstTokenObservation := do
    pure ⟨← timing, ← cached, ← digest⟩
  return ⟨← field json "offeredNs", ← field json "workerId", observation⟩

def checkFrontendPressure (input : Json) : Verdict :=
  let decoded : Except String (PressureAudit.Receipt × List PressureAudit.CacheControl) := do
    header input "dynamo-frontend-pressure-audit"
    let cases ← rows input "cases" fun row => do
      return PressureAudit.Contrast.mk (← field row "loadedWorkerId") (← field row "backgroundWorkers")
        (← field row "promptSha256") (← field row "before" >>= decodePressureSnapshot)
        (← field row "during" >>= decodePressureSnapshot) (← field row "after" >>= decodePressureSnapshot)
        (← field row "loadedProbe" >>= decodePressureProbe) (← field row "idleProbe" >>= decodePressureProbe)
    let controls ← match input.getObjVal? "sameWorkerCacheControls" with
      | .error _ => pure []
      | .ok _ => rows input "sameWorkerCacheControls" fun row => do
        return PressureAudit.CacheControl.mk (← field row "targetWorkerId")
          (← field row "cold" >>= decodePressureProbe) (← field row "warm" >>= decodePressureProbe)
    return (⟨← field input "workerIds", ← field input "sampleBudgetNs", cases⟩, controls)
  match decoded with
  | .error message => invalidInput message
  | .ok (receipt, controls) =>
    let cacheDeltas := controls.filterMap (·.coldMinusWarmNs receipt.workers)
    let cacheDetails := if controls.isEmpty then [] else [("sameWorkerCacheControls", toJson controls.length),
      ("sameWorkerMatchedCachePairs", toJson cacheDeltas.length), ("sameWorkerColdMinusWarmFirstTokenNs", toJson cacheDeltas)]
    if !receipt.controlled then
      ⟨.rejected, "frontend_pressure_worker_or_workload_mismatch", [], none⟩
    else if !receipt.cases.all (·.observed receipt.workers receipt.sampleBudgetNs) then
      ⟨.inconclusive, "frontend_pressure_missing_fresh_isolated_contrast", cacheDetails, none⟩
    else
      let deltas := receipt.cases.filterMap PressureAudit.Contrast.loadedMinusIdleNs
      let details := [("checkedPressureContrasts", toJson receipt.cases.length),
        ("matchedTimingPairs", toJson deltas.length), ("loadedMinusIdleFirstTokenNs", toJson deltas)] ++ cacheDetails
      if deltas.length == receipt.cases.length then
        ⟨.accepted, "frontend_pressure_and_matched_timing_observed", details, none⟩
      else
        ⟨.inconclusive, "frontend_pressure_timing_pairs_not_comparable", details, none⟩

def checkRouterLocalObservation (input : Json) : Verdict :=
  let decoded : Except String (Bool × List Nat × List PressureAudit.RouterObservation) := do
    header input "dynamo-router-local-observation"
    let cases ← rows input "cases" fun row => do
      return PressureAudit.RouterObservation.mk (← field row "target") (← field row "activeBefore")
        (← field row "activeDuring") (← field row "activeAfterCacheRead") (← field row "activeAfter")
        (← field row "cacheBefore") (← field row "cacheDuring") (← field row "outputTokenCounts")
    return (← field input "routerReplicaSync", ← field input "workerIds", cases)
  match decoded with
  | .error message => invalidInput message
  | .ok (replicaSync, [first, second], cases) =>
    if replicaSync || first == 0 || first >= second || cases.map (·.target) != [first, second, first, second] then
      ⟨.rejected, "router_observation_controls_mismatched", [], none⟩
    else if cases.all (·.servingOnlyBookings [first, second]) then
      ⟨.accepted, "cache_visible_to_both_routers_bookings_only_visible_to_serving_router",
        [("checkedObservationCases", toJson cases.length)], none⟩
    else
      ⟨.inconclusive, "router_observation_pattern_not_reproduced", [], none⟩
  | .ok _ => ⟨.rejected, "router_observation_expected_two_workers", [], none⟩

def checkLiveRoutePairObservation (input : Json) : Verdict :=
  let controlNames := ["unchangedMatched", "bookingChanged", "evictionChanged", "restoredFenced",
    "wrongAttempt", "wrongRouter", "eventsDisabled", "expired", "sameRestoredHash"]
  let decoded : Except String (List Bool × List Nat × List Nat × List Nat) := do
    header input "live-route-pair-observation"
    let controls ← controlNames.mapM (field input ·)
    return (controls, ← field input "peerBookings", ← field input "peerCachedBlocks", ← field input "peerVersions")
  match decoded with
  | .error message => invalidInput message
  | .ok (controls, bookings, cached, [beforeVersion, afterVersion]) =>
    let failed := (controlNames.zip controls).filterMap fun (name, passed) =>
      if passed then none else some name
    let details := [("peerBookings", toJson bookings), ("peerCachedBlocks", toJson cached),
      ("peerVersions", toJson [beforeVersion, afterVersion]), ("checkedControls", toJson controls.length),
      ("failedControls", toJson failed)]
    if failed.isEmpty && bookings == [0, 1, 0] && cached == [2, 0, 2] && beforeVersion < afterVersion then
      ⟨.accepted, "live_route_pair_observation_controls_matched", details, none⟩
    else
      ⟨.rejected, "live_route_pair_observation_controls_mismatched", details, none⟩
  | .ok _ => ⟨.rejected, "live_route_pair_observation_expected_two_residency_versions", [], none⟩

def checkPrimaryRouteResidency (input : Json) : Verdict :=
  let decoded : Except String (List (Nat × Bool)) := do
    header input "primary-route-residency-pair"
    rows input "indexers" fun row => do
      header row "primary-route-residency"
      let controls ← ["sessionIndexAbsent", "unchangedMatched", "bookingChanged", "evictionChanged",
        "restoredFenced", "wrongAttempt", "wrongRouter", "eventsDisabled", "expired"].mapM (field row ·)
      let bookings : List Nat ← field row "peerBookings"
      let cached : List Nat ← field row "peerCachedBlocks"
      let checked := PrimaryResidency.restoresAreFenced (← field row "localRankVersions")
        (← field row "workerVersions") (← field row "homeVersions")
        (← field row "prefixHashes") (← field row "rejectedPriorSnapshots")
      return (← field row "indexerThreads", controls.all id && bookings == [0, 1, 0] &&
        cached == [2, 0, 2] && checked)
  match decoded with
  | .error message => invalidInput message
  | .ok [(1, true), (2, true)] =>
    ⟨.accepted, "both_primary_indexers_fenced_same_hash_restores",
      [("checkedIndexerThreads", toJson ([1, 2] : List Nat)),
        ("staleSnapshotsRejected", toJson (10 : Nat))], none⟩
  | .ok indexers =>
    ⟨.rejected, "primary_route_residency_controls_mismatched",
      [("indexers", toJson (indexers.map fun (threads, passed) =>
        Json.mkObj [("threads", toJson threads), ("passed", toJson passed)]))], none⟩

private def liveAffinityTurns (input : Json) (key : String) : Except String (List SessionRouting.LivePolicyTurn) :=
  rows input key fun row => do
    let inputs ← rows row "inputs" fun item => do
      return SessionRouting.LivePolicySample.mk (← field item "worker") (← field item "active")
        (← field item "cachedBlocks") (← field item "lowerMs") (← field item "upperMs")
    return SessionRouting.LivePolicyTurn.mk (← field row "label") (← field row "sent")
      (← field row "rank") (← field row "bound") (← field row "tokens") (← field row "nativeBookings") inputs

private def liveAffinityControlsPass (cases : List SessionRouting.LivePolicyTurn) : Bool :=
  cases.map (·.label) == ["baseline_busy", "candidate_busy", "explicit_pin", "next_turn"] &&
    cases.map (·.sent) == [1, 2, 1, 1] && cases.map (·.inputs.length) == [0, 2, 0, 2] &&
    cases.all (·.conforms 2)

def checkLiveRetainedAffinity (input : Json) : Verdict :=
  let decoded : Except String (List SessionRouting.LivePolicyTurn × Nat × List Nat) := do
    header input "live-retained-affinity"
    let cases ← liveAffinityTurns input "cases"
    let late ← ["stalePlannedWorker", "staleObservedWorkerSends", "remainingBookings", "bindingAfterStale"].mapM
      (field input ·)
    return (cases, ← field input "marginMs", late)
  match decoded with
  | .error message => invalidInput message
  | .ok (cases, margin, late) =>
    let details := [("checkedTurns", toJson cases.length),
      ("peerTurns", toJson (cases.filter (·.sent == 2)).length),
      ("lateEviction", toJson late)]
    if margin == 2 && late == [2, 0, 0, 1] && liveAffinityControlsPass cases then
      ⟨.accepted, "native_affinity_inputs_and_late_eviction_conform", details, none⟩
    else
      ⟨.rejected, "native_affinity_inputs_or_late_eviction_mismatched", details, none⟩

private structure AffinityDispatchLoadCase where
  label : String
  before : List Nat
  after : List Nat
  unchangedResidency : Bool
  sent : List (List Nat)
  tokens : List Nat
  staleError : Bool
  remaining : List Nat
  boundHome : Bool
  deriving BEq, FromJson

def checkAffinityDispatchLoad (input : Json) : Verdict :=
  let decoded : Except String (Bool × List (List AffinityDispatchLoadCase × Status) ×
      List (List AffinityDispatchLoadCase × Status)) := do
    header input "native-affinity-dispatch-load"
    let arch : String ← field input "architecture"
    let revision : String ← field input "dynamoCommit"
    let patchSha : String ← field input "loadFencePatchSha256"
    let stackMatches := arch == "x86_64" && revision == "e78fed08a42ecde86725f316bb15991086b98f75" &&
      RouteCalibration.isDigest patchSha
    let read (key : String) := rows input key fun run => do
      let controls : Json ← field run "controls"
      return (← field run "cases", (checkLiveRetainedAffinity controls).status)
    return (stackMatches, ← read "unfenced", ← read "fenced")
  match decoded with
  | .error message => invalidInput message
  | .ok (true, [(old, .accepted), (oldRepeat, .accepted)], [(new, .accepted), (newRepeat, .accepted)]) =>
    let expected (stale : Bool) (label : String) (after : List Nat) : AffinityDispatchLoadCase :=
      ⟨label, [1, 1], after, true, (if stale then [] else [[2, 0]]),
        (if stale then [] else [5, 6]), stale, [0, 0], true⟩
    let cases (stale : Bool) :=
      [expected stale "home_drained" [0, 1], expected stale "peer_became_busy" [1, 2]]
    if old == cases false && new == cases true && oldRepeat == old && newRepeat == new then
      ⟨.accepted, "dispatch_load_fence_rejects_changed_loads", [("casesPerStart", toJson new.length),
        ("freshStartsPerBuild", toJson (2 : Nat)), ("candidatePeerSends", toJson (0 : Nat))], none⟩
    else
      ⟨.rejected, "dispatch_load_race_or_repeat_mismatched", [], none⟩
  | .ok _ => ⟨.rejected, "dispatch_load_build_controls_or_start_count_mismatched", [], none⟩

private structure AffinityHomeRecoveryCase where
  label : String
  before : List Nat
  after : List Nat
  unchangedResidency : Bool
  sent : List (List Nat)
  tokens : List Nat
  sendRequestIds : List String
  oldBookingReleased : Bool
  liveAtResponse : List Nat
  clientCancelled : Bool
  terminalEvents : Nat
  classifications : Nat
  remaining : List Nat
  boundHome : Bool
  deriving BEq, FromJson

private structure AffinityTransportBoundaryCase where
  offer : String
  promptTokens : Nat
  indexedBlocks : List Nat
  initiallySelected : Nat
  sendTarget : List Nat
  sendCount : Nat
  wireOffer : String
  tokens : List Nat
  boundaryLoads : Option (List Nat × List Nat)
  originalBookingStillHeldAtResponse : Bool
  primaryResidencyUnchanged : Bool
  remainingBookings : List Nat
  boundHome : Bool
  trackerMatches : Bool
  deriving BEq, FromJson

private structure AffinityTcpBinding where
  instanceId : Nat
  address : String
  deriving FromJson

private structure AffinityTcpSend where
  offer : String
  address : String
  rank : Nat
  deriving FromJson

private structure AffinityTcpReceive where
  offer : String
  instanceId : Nat
  rank : Nat
  deriving FromJson

private structure AffinityTcpDelivery where
  bindings : List AffinityTcpBinding
  sends : List AffinityTcpSend
  received : List AffinityTcpReceive
  deriving FromJson

private structure AffinityBookingIdentity where
  offer : String
  instanceId : Nat
  rank : Nat
  attempt : String
  deriving FromJson

private structure AffinityBookingInQueue where
  depth : Nat
  offer : String
  instanceId : Nat
  rank : Nat
  activeAttempt : String
  declinedLive : Bool
  replacementLive : Bool
  deriving FromJson

private structure AffinityBookingAtWorker where
  offer : String
  instanceId : Nat
  rank : Nat
  parentAttempt : String
  declinedLive : Bool
  replacementLive : Bool
  deriving FromJson

private structure AffinityBookingAncestry where
  attempts : List AffinityBookingIdentity
  inQueue : AffinityBookingInQueue
  atWorker : AffinityBookingAtWorker
  releasedAfterResponse : Bool
  deriving FromJson

private structure AffinityTransportBoundaryRun where
  cases : List AffinityTransportBoundaryCase
  recoveryControls : Option (List AffinityTransportBoundaryCase)
  nativeDelivery : Option AffinityTcpDelivery
  bookingAncestry : Option AffinityBookingAncestry
  deriving FromJson

private def AffinityTransportBoundaryRun.tcpMatches (run : AffinityTransportBoundaryRun) : Bool :=
  match run.nativeDelivery with
  | some trace =>
    match trace.bindings with
    | [home, peer] =>
      let listener := (home.address.splitOn "/").head?
      let cases := run.cases ++ run.recoveryControls.getD []
      home.instanceId > 0 && peer.instanceId > 0 && home.instanceId != peer.instanceId &&
      home.address != peer.address && (home.address.splitOn "/").length > 1 &&
      (peer.address.splitOn "/").length > 1 && listener.any (·.startsWith "127.0.0.1:") &&
      listener == (peer.address.splitOn "/").head? &&
      trace.sends.length == (cases.map (·.sendCount)).sum &&
      trace.received.length == cases.countP (! ·.tokens.isEmpty) &&
      cases.all (fun row =>
        let sent := trace.sends.filter (·.offer == row.offer)
        let received := trace.received.filter (·.offer == row.offer)
        match row.sendTarget, sent with
        | [], [] => received.isEmpty
        | [target, rank], [wire] =>
          let binding := if target == 1 then home else peer
          wire.address == binding.address && wire.rank == rank &&
          if row.tokens.isEmpty then received.isEmpty
          else match received with
            | [worker] => worker.instanceId == binding.instanceId && worker.rank == rank
            | _ => false
        | _, _ => false)
    | _ => false
  | none => false

private def AffinityTransportBoundaryRun.bookingAncestryMatches (run : AffinityTransportBoundaryRun) : Bool :=
  match run.nativeDelivery, run.bookingAncestry with
  | some trace, some proof =>
    match trace.bindings, proof.attempts with
    | [home, peer], [declined, replacement] =>
      let offer := "late-home-drain"
      let queued := proof.inQueue
      let worker := proof.atWorker
      let liveParent := replacement.attempt
      let distinctAttempts := match declined.attempt.toNat?, liveParent.toNat? with
        | some before, some after => before > 0 && before < after
        | _, _ => false
      declined.offer == offer && replacement.offer == offer && distinctAttempts &&
      declined.instanceId == peer.instanceId && replacement.instanceId == home.instanceId &&
      declined.rank == 0 && replacement.rank == 0 &&
      queued.depth == 1 && queued.offer == offer && queued.instanceId == home.instanceId &&
      queued.rank == 0 && queued.activeAttempt == liveParent && !queued.declinedLive && queued.replacementLive &&
      worker.offer == offer && worker.instanceId == home.instanceId && worker.rank == 0 &&
      worker.parentAttempt == liveParent && !worker.declinedLive && worker.replacementLive &&
      proof.releasedAfterResponse &&
      (trace.received.filter (·.offer == offer)).any (fun received =>
        received.instanceId == worker.instanceId && received.rank == worker.rank)
    | _, _ => false
  | _, _ => false

private def affinityTransportExpected (offer : String) (selected sent : Nat)
    (counts : Option (List Nat × List Nat)) (originalBookingHeld : Bool) :
    AffinityTransportBoundaryCase :=
  ⟨offer, 33, [2, 2], selected, [sent, 0], 1, offer, [5, 6], counts,
    originalBookingHeld, true, [0, 0], true, true⟩

def checkAffinityTransportBoundary (input : Json) : Verdict :=
  let decoded : Except String
      (Bool × Bool × Bool × Option String × Bool × Option String × List AffinityTransportBoundaryRun) := do
    header input "native-affinity-transport-boundary"
    let revision : String ← field input "dynamoSourceRevision"
    let arch : String ← field input "architecture"
    let stackSha : String ← field input "baseSourceManifestSha256"
    let fixtureSha : String ← field input "fixturePatchSha256"
    let scope : Option String ← optionalField input "scope"
    let tcpFixture : Option String ← optionalField input "tcpDeliveryFixturePatchSha256"
    let ancestryFixture : Option String ← optionalField input "bookingAncestryFixturePatchSha256"
    let queued := scope == some "native-router-scheduler-queued-shared-tcp-with-scripted-workers"
    let patched ← match input.getObjVal? "candidatePatchSha256" with
      | .ok value => do
        let digest : String ← fromJson? value
        if RouteCalibration.isDigest digest then pure true
        else throw "invalid transport candidate patch digest"
      | .error _ => pure false
    return (revision == "e78fed08a42ecde86725f316bb15991086b98f75" && arch == "x86_64" &&
      RouteCalibration.isDigest stackSha && RouteCalibration.isDigest fixtureSha, patched,
      queued || scope == some "native-router-scheduler-shared-tcp-with-scripted-workers", tcpFixture,
      queued, ancestryFixture,
      ← rows input "runs" fromJson?)
  match decoded with
  | .error message => invalidInput message
  | .ok (true, patched, requireTcp, tcpFixture, requireAncestry, ancestryFixture, [first, second]) =>
    let controls := [affinityTransportExpected "busy-control" 2 2 none true]
    let following := [affinityTransportExpected "next-turn" 1 1 none true]
    let loadChange := some ([1, 1], [0, 1])
    let observed target held :=
      controls ++ [affinityTransportExpected "late-home-drain" 2 target loadChange held] ++ following
    let recoveryControls := [
      affinityTransportExpected "transport-without-fence" 2 1 none false,
      ⟨"late-cancel", 33, [2, 2], 2, [], 0, "", [], loadChange, false, true, [0, 0], true, true⟩,
      ⟨"ambiguous-send-error", 33, [2, 2], 2, [2, 0], 1, "ambiguous-send-error", [],
        none, false, true, [0, 0], true, true⟩]
    let sameCases := first.cases == second.cases && first.recoveryControls == second.recoveryControls
    let usesTcp := requireTcp || tcpFixture.isSome || first.nativeDelivery.isSome || second.nativeDelivery.isSome
    let usesAncestry := requireAncestry || ancestryFixture.isSome || first.bookingAncestry.isSome || second.bookingAncestry.isSome
    if usesTcp && !(tcpFixture.any RouteCalibration.isDigest && first.tcpMatches && second.tcpMatches) then
      ⟨.rejected, "affinity_tcp_address_or_receiving_handler_mismatch", [], none⟩
    else if usesAncestry && !(patched && usesTcp && ancestryFixture.any RouteCalibration.isDigest &&
        first.bookingAncestryMatches && second.bookingAncestryMatches) then
      ⟨.rejected, "affinity_replacement_booking_ancestry_mismatch", [], none⟩
    else if !patched && sameCases && first.cases == observed 2 true && first.recoveryControls.isNone then
      ⟨.accepted, "stale_affinity_peer_send_reproduced_after_response_association",
        [("freshStarts", toJson (2 : Nat)), ("stalePeerSends", toJson (2 : Nat))], none⟩
    else if patched && sameCases && first.cases == observed 1 false
        && first.recoveryControls == some recoveryControls then
      let reason := if usesAncestry then "late_affinity_replacement_booking_checked_on_shared_tcp"
        else if usesTcp then "late_affinity_home_delivery_checked_on_shared_tcp"
        else "late_affinity_home_dispatch_reproduced_after_response_association"
      ⟨.accepted, reason,
        [("freshStarts", toJson (2 : Nat)), ("homeSendsAfterLateDrain", toJson (2 : Nat)),
         ("cancelledWithoutSending", toJson (2 : Nat)), ("ambiguousSendsWithoutHomeRetry", toJson (2 : Nat)),
         ("unsupportedTransportHomeSends", toJson (2 : Nat))], none⟩
    else
      ⟨.rejected, "affinity_transport_boundary_controls_or_bookings_mismatched", [], none⟩
  | .ok _ => ⟨.rejected, "affinity_transport_boundary_build_or_restarts_mismatched", [], none⟩

private def expectedHomeRecovery (label : String) (after live : List Nat)
    (unchanged cancelled : Bool) : AffinityHomeRecoveryCase :=
  ⟨label, [1, 1], after, unchanged, (if cancelled then [] else [[1, 0]]),
    (if cancelled then [] else [5, 6]), (if cancelled then [] else [label]), true, live,
    cancelled, 1, 1, [0, 0], true⟩

def checkAffinityHomeRecovery (input : Json) : Verdict :=
  let decoded : Except String (Bool × List AffinityDispatchLoadCase ×
      List (List AffinityHomeRecoveryCase × Bool)) := do
    header input "native-affinity-home-recovery"
    let arch : String ← field input "architecture"
    let patchSha : String ← field input "homeRecoveryPatchSha256"
    let runs ← rows input "runs" fun run => do
      let stable := liveAffinityControlsPass (← liveAffinityTurns run "stableRoutes")
      let next : Json ← field run "nextTurn"
      let nextFields : List (List Nat) ← ["sent", "tokens", "remaining"].mapM (field next)
      return (← field run "recoveries", stable && nextFields == [[1, 0], [5, 6], [0, 0]])
    return (arch == "x86_64" && RouteCalibration.isDigest patchSha, ← field input "rejectionControl", runs)
  match decoded with
  | .error message => invalidInput message
  | .ok (true, control, [(first, true), (second, true)]) =>
    let rejected (label : String) (after : List Nat) : AffinityDispatchLoadCase :=
      ⟨label, [1, 1], after, true, [], [], true, [0, 0], true⟩
    let expected := [expectedHomeRecovery "home_drained" [0, 1] [1, 0] true false,
      expectedHomeRecovery "peer_became_busy" [1, 2] [2, 1] true false,
      expectedHomeRecovery "cancelled" [0, 1] [0, 0] true true,
      expectedHomeRecovery "eviction_after_booking" [1, 1] [2, 0] false false]
    if control == [rejected "home_drained" [0, 1], rejected "peer_became_busy" [1, 2]] &&
        first == expected && second == expected then
      ⟨.accepted, "stale_affinity_turn_recovers_at_home_once", [("freshStarts", toJson (2 : Nat)),
        ("recoveredRequests", toJson (6 : Nat)), ("cancelledWithoutDispatch", toJson (2 : Nat))], none⟩
    else
      ⟨.rejected, "home_recovery_does_not_match_the_observed_queue_or_request", [], none⟩
  | .ok _ => ⟨.rejected, "home_recovery_build_controls_or_start_count_mismatched", [], none⟩

def checkAffinityHomeTracking (input : Json) : Verdict :=
  let decoded : Except String (Bool × List (List (Option (List Nat)))) := do
    header input "native-affinity-home-tracking"
    let patchSha : String ← field input "trackerPatchSha256"
    let previousSend : List Nat ← field input "previousSend"
    let previousTracker : List Nat ← field input "previousTracker"
    let recovery : Json ← field input "recovery"
    let workers ← rows recovery "runs" (rows · "recoveries" (field · "tracked"))
    let accepted := match (checkAffinityHomeRecovery recovery).status with
      | .accepted => true
      | _ => false
    return (accepted && RouteCalibration.isDigest patchSha && previousSend == [1, 0] &&
      previousTracker == [2, 0], workers)
  match decoded with
  | .error message => invalidInput message
  | .ok (accepted, workers) =>
    let expected : List (Option (List Nat)) := [some [1, 0], some [1, 0], none, some [1, 0]]
    if accepted && workers == [expected, expected] then
      ⟨.accepted, "home_recovery_reports_the_worker_that_served", [("correctedWorkerReports", toJson (6 : Nat)),
        ("cancelledWithoutWorkerReport", toJson (2 : Nat))], none⟩
    else
      ⟨.rejected, "home_recovery_worker_report_or_controls_mismatched", [], none⟩

def checkAffinityCalibration (input : Json) : Verdict :=
  let decoded : Except String RouteCalibration.Plan := do
    header input "dyno-lean-affinity-calibration"
    let probe (json : Json) : Except String RouteCalibration.Probe := do
      let cell : RouteCalibration.Cell := ⟨← field json "promptTokens", ← field json "deviceBlocks",
        ← field json "activeRequests", ← field json "activePrefillTokens", ← field json "activeDecodeBlocks"⟩
      return ⟨← field json "slot", ← field json "targetedWorker", ← field json "responseWorker",
        ← field json "rank", cell, ← field json "snapshotStartedNs", ← field json "snapshotSeenNs",
        ← field json "offeredNs", ← field json "cacheTokens", ← field json "firstTokenNs",
        ← field json "nativeOutputSha256"⟩
    let pair (json : Json) : Except String RouteCalibration.Pair := do
      return ⟨← field json "promptSha256", ← field json "loaded" >>= probe, ← field json "idle" >>= probe⟩
    let witnesses ← rows input "slotWitnesses" fun row => do
      let counter (key : String) := rows row key fun entry =>
        Prod.mk <$> field entry "port" <*> field entry "completed"
      return RouteCalibration.SlotWitness.mk (← field row "targetWorkerId") (← field row "responseWorkerId")
        (← field row "port") (← counter "before") (← counter "after")
    return ⟨← field input "stackId", ← field input "servedModel", ← field input "blockSize",
      ← field input "maxAgeNs", ← field input "minSavingsNs", ← field input "paddingNs",
      ← rows input "training" pair, ← rows input "holdout" pair, witnesses⟩
  match decoded with
  | .error message => invalidInput message
  | .ok plan =>
    let counts := [("trainingPairs", toJson plan.training.length), ("heldOutPairs", toJson plan.holdout.length)]
    match plan.build with
    | .error reason => ⟨.rejected, reason, counts, none⟩
    | .ok profile =>
      ⟨.accepted, "held_out_affinity_bounds_conform", ("profile", profile.json plan) :: counts, none⟩

private structure AffinityHttpLoad where
  activeRequests : Nat
  activePrefillTokens : Nat
  activeDecodeBlocks : Nat
  deriving BEq, FromJson

private structure AffinityHttpArm where
  mode : String
  profileLoaded : Bool
  homeSlot : Nat
  workers : List Nat
  seedWorker : Nat
  peerInitWorker : Nat
  backgroundWorkers : List Nat
  busyLoad : AffinityHttpLoad
  idleLoad : AffinityHttpLoad
  snapshotAgeNs : Nat
  returnWorker : Nat
  followingWorker : Nat
  cachedPromptTokens : Nat
  nativeOutputTokens : List Nat
  firstTokenNs : Nat
  deriving FromJson

private def AffinityHttpArm.valid (arm : AffinityHttpArm) (homeSlot : Nat) : Bool :=
  match arm.workers with
  | [first, second] =>
    let (home, peer) := if homeSlot == 0 then (first, second) else (second, first)
    let candidate := arm.mode == "B"
    decide (0 < first ∧ first < second ∧ arm.snapshotAgeNs ≤ 100000000) && arm.homeSlot == homeSlot &&
    arm.profileLoaded == candidate && arm.seedWorker == home && arm.peerInitWorker == peer &&
    arm.backgroundWorkers == List.replicate 4 home && arm.followingWorker == home &&
    arm.returnWorker == (if candidate then peer else home) &&
    arm.busyLoad == ⟨4, 243, 20⟩ && arm.idleLoad == ⟨0, 0, 0⟩ && arm.cachedPromptTokens == 0 &&
    arm.nativeOutputTokens == List.range' 22 8 &&
    (if candidate then decide (0 < arm.firstTokenNs ∧ arm.firstTokenNs ≤ 400000000)
     else decide (1000000000 ≤ arm.firstTokenNs ∧ arm.firstTokenNs ≤ 7000000000))
  | _ => false

private def affinityHttpChange (stock candidate : AffinityHttpArm) : Int :=
  Int.ofNat stock.firstTokenNs - Int.ofNat candidate.firstTokenNs

def checkAffinityHttpCrossover (input : Json) : Verdict :=
  let decoded : Except String (List (List AffinityHttpArm) × Bool) := do
    header input "deepseek-affinity-http-cpu"
    let arch : String ← field input "architecture"
    let version : String ← field input "dynamoVersion"
    let digests ← ["nativeCoreSha256", "runtimeWheelSha256", "frontendWheelSha256"].mapM (field input)
    let orders ← field input "orders"
    return (orders, arch == "x86_64" && version == "1.8.0" && digests.all RouteCalibration.isDigest &&
      decide digests.Nodup)
  match decoded with
  | .error message => invalidInput message
  | .ok ([[controlA, controlB, a, b, c, d], [controlC, controlD, e, f, g, h]], true) =>
    let orders := [[controlA, controlB, a, b, c, d], [controlC, controlD, e, f, g, h]]
    if orders.map (List.map AffinityHttpArm.mode) !=
        [["A", "A", "A", "B", "B", "A"], ["A", "A", "B", "A", "A", "B"]] ||
        !(orders.zipIdx.all fun (arms, slot) => arms.all (·.valid slot)) then
      ⟨.rejected, "http_crossover_route_load_output_or_timing_mismatch", [], none⟩
    else
      let noise := [(affinityHttpChange controlA controlB).natAbs, (affinityHttpChange controlC controlD).natAbs]
      let gains := [affinityHttpChange a b, affinityHttpChange d c, affinityHttpChange f e, affinityHttpChange g h]
      let passed := gains.all fun gain => noise.all fun delta => gain > Int.ofNat (max delta 10000000)
      let details := [("absoluteAaDeltaNs", toJson noise), ("stockMinusCandidateNs", toJson gains),
        ("firstTokenNsByOrder", toJson (orders.map (List.map AffinityHttpArm.firstTokenNs))),
        ("positiveInBothOrders", toJson passed)]
      if passed then ⟨.accepted, "cpu_mocker_http_override_beats_controls", details, none⟩
      else ⟨.inconclusive, "http_crossover_within_repeatability_control", details, none⟩
  | .ok _ => ⟨.rejected, "http_crossover_wheel_or_order_mismatch", [], none⟩

def checkAffinityWheelReadback (input : Json) (expectedArchitecture : String) : Verdict :=
  let decoded : Except String (String × String × List String × List Bool) := do
    header input "deepseek-affinity-wheel-readback"
    let digests ← ["nativeCoreSha256", "runtimeWheelSha256", "frontendWheelSha256"].mapM (field input ·)
    let smoke ← ["stockServed", "profileLoadedAndServed", "mismatchedStackRejected"].mapM (field input ·)
    return (← field input "architecture", ← field input "dynamoVersion", digests, smoke)
  match decoded with
  | .error message => invalidInput message
  | .ok (arch, version, digests, smoke) =>
    if ["aarch64", "x86_64"].contains expectedArchitecture && arch == expectedArchitecture &&
        version == "1.8.0" && digests.all RouteCalibration.isDigest && decide digests.Nodup &&
        smoke == [true, true, true] then
      ⟨.accepted, "affinity_wheels_and_frontend_startup_checked",
        [("architecture", toJson arch), ("checkedStartupCases", toJson smoke.length)], none⟩
    else
      ⟨.rejected, "affinity_wheel_or_startup_readback_mismatched",
        [("architecture", toJson arch), ("expectedArchitecture", toJson expectedArchitecture)], none⟩

private def decodeQualityReceipt (input : Json) : Except String QualityControls.Receipt := do
  header input "deepseek-same-worker-quality-controls"
  let trials ← rows input "cases" fun trial => do
    let samples ← rows trial "samples" fun sample => do
      return QualityControls.Sample.mk (← field sample "expectedCache") (← field sample "salt")
        (← field sample "workerId") (← field sample "cachedPromptTokens") (← field sample "nativeTokens")
    return QualityControls.Case.mk (← field trial "targetWorkerId") (← field trial "promptTokens") (← field trial "seed") samples
  return ⟨← field input "workerIds", trials⟩

def checkSameWorkerQuality (input : Json) : Verdict :=
  let decoded := decodeQualityReceipt input
  match decoded with
  | .error message => invalidInput message
  | .ok receipt =>
    if !receipt.controlled then
      ⟨.rejected, "same_worker_quality_controls_mismatched", [], none⟩
    else
      let checked := receipt.cases.filterMap fun trial => (trial.comparison.map fun result => (trial, result))
      let outcomes := checked.map fun (trial, result) => Json.mkObj [
        ("workerId", toJson trial.worker), ("promptTokens", toJson trial.promptTokens), ("seed", toJson trial.seed),
        ("coldRepeatable", toJson result.coldRepeatable), ("warmRepeatable", toJson result.warmRepeatable),
        ("coldWarmEqual", toJson result.coldWarmEqual),
        ("coldWarmFirstTokenDifferences", toJson result.coldWarmFirstTokenDifferences),
        ("sameSaltFirstTokenDifferences", toJson result.sameSaltFirstTokenDifferences)]
      let details := [("offeredQualityCases", toJson receipt.cases.length), ("checkedQualityCases", toJson checked.length),
        ("coldRepeatableCases", toJson (checked.filter (·.2.coldRepeatable)).length),
        ("warmRepeatableCases", toJson (checked.filter (·.2.warmRepeatable)).length),
        ("coldWarmEqualCases", toJson (checked.filter (·.2.coldWarmEqual)).length),
        ("coldWarmFirstTokenDifferences", toJson (checked.map (·.2.coldWarmFirstTokenDifferences)).sum),
        ("sameSaltFirstTokenDifferences", toJson (checked.map (·.2.sameSaltFirstTokenDifferences)).sum),
        ("qualityCases", toJson outcomes)]
      if checked.length == receipt.cases.length then
        ⟨.accepted, "same_worker_quality_cases_checked", details, none⟩
      else
        ⟨.inconclusive, "same_worker_quality_missing_cache_or_native_tokens", details, none⟩

def checkDsparkCrossover (input : Json) : Verdict :=
  let decoded : Except String (List QualityControls.DraftPhase) := do
    header input "deepseek-dspark-crossover"
    rows input "phases" fun phase => do
      let workers ← rows phase "workers" fun worker => do
        return QualityControls.DraftWorker.mk (← field worker "workerId") (← field worker "slot")
          (← field worker "gpuHashes") (← field worker "effectiveDraft")
      return ⟨← field phase "offSlot", workers, ← field phase "quality" >>= decodeQualityReceipt⟩
  match decoded with
  | .error message => invalidInput message
  | .ok phases =>
    match QualityControls.draftPairs phases with
    | none => ⟨.rejected, "dspark_crossover_worker_slots_or_observed_modes_differ", [], none⟩
    | some pairs =>
      let compared := pairs.filterMap QualityControls.DraftPair.comparison
      let on := compared.map Prod.fst
      let off := compared.map Prod.snd
      let details := [("matchedDraftPairs", toJson compared.length),
        ("dsparkRepeatableCases", toJson (on.filter (·.fullyRepeatable)).length),
        ("noDraftRepeatableCases", toJson (off.filter (·.fullyRepeatable)).length),
        ("dsparkFirstTokenDifferences", toJson (on.map (·.sameSaltFirstTokenDifferences)).sum),
        ("noDraftFirstTokenDifferences", toJson (off.map (·.sameSaltFirstTokenDifferences)).sum)]
      if compared.length == 8 then
        ⟨.accepted, "dspark_crossover_matched_output_controls", details, none⟩
      else
        ⟨.inconclusive, "dspark_crossover_missing_matched_cache_or_native_tokens", details, none⟩

def checkDecodeReadinessArtifacts (workload observations : Json) : Verdict :=
  let decoded : Except String (List String × List DecodeReadiness.Observation) := do
    header workload "decode-readiness-workload"
    header observations "decode-readiness-observations"
    let offers : List String ← field workload "offerIds"
    let samples ← rows observations "samples" fun row => do
      return ⟨← nonemptyField row "offerId", ← nonemptyField row "engineAttemptId",
        ← field row "readyNs", ← field row "firstScheduledNs"⟩
    return (offers, samples)
  match decoded with
  | .error message => invalidInput message
  | .ok (offers, samples) =>
    match DecodeReadiness.check offers samples with
    | none => ⟨.rejected, "invalid_decode_readiness_ledger", [], none⟩
    | some waits => ⟨.accepted, "decode_readiness_ledger_conforms",
      [("offers", toJson offers.length), ("waitsNs", toJson waits)], some offers.length⟩

def checkReceiveBoundaryArtifacts (workload observations : Json) : Verdict :=
  let decoded : Except String (List String × List HandoffWake.ReceiveBoundaries × Option (List HandoffWake.QueueBoundaries)) := do
    header workload "decode-readiness-workload"
    header observations "nixl-receive-to-schedule-join"
    let offers : List String ← field workload "offerIds"
    let samples ← rows observations "samples" fun row => do
      return ⟨← nonemptyField row "offerId", ← nonemptyField row "engineAttemptId",
        ← field row "workerPublishNs", ← field row "modelOutputRetrievedNs", ← field row "schedulerUpdateEnteredNs",
        ← field row "connectorConsumeNs", ← field row "readyNs"⟩
    let queuePhases ← match observations.getObjVal? "queuePhases" with
      | .error _ => pure none
      | .ok value => do
        let enabled : Bool ← fromJson? value
        unless enabled do
          throw "expected queuePhases to be true when present"
        let queued ← rows observations "samples" fun row => do
          let path : String ← field row "engineStepPath"
          unless path == "batch-queue" do
            throw "expected a batch-queue sample"
          let queue : Json ← field row "queuePhases"
          return HandoffWake.QueueBoundaries.mk (← field row "workerPublishNs") (← field queue "submitStepNs")
            (← field queue "submitExecuteReturnedNs") (← field queue "futureEnqueuedNs") (← field queue "consumeStepNs")
            (← field queue "consumeScheduleReturnedNs") (← field queue "consumeExecuteReturnedNs")
            (← field queue "futureDequeuedNs") (← field queue "outputWaitStartedNs") (← field row "modelOutputRetrievedNs")
        pure (some queued)
    return (offers, samples, queuePhases)
  match decoded with
  | .error message => invalidInput message
  | .ok (offers, samples, queuePhases) =>
    match HandoffWake.checkReceiveBoundaries offers samples with
    | none => ⟨.rejected, "invalid_receive_boundary_ledger", [], none⟩
    | some phases =>
      let details := [("offers", toJson offers.length), ("partitionNs", toJson phases)]
      match queuePhases with
      | none => ⟨.accepted, "receive_boundary_ledger_conforms", details, some offers.length⟩
      | some queued =>
        if queued.all HandoffWake.QueueBoundaries.valid then
          ⟨.accepted, "receive_boundary_ledger_conforms",
            details ++ [("queuePartitionNs", toJson (queued.map HandoffWake.QueueBoundaries.partitionNs))], some offers.length⟩
        else ⟨.rejected, "invalid_batch_queue_ledger", [], none⟩

def checkResourceFloorArtifact (input : Json) : Verdict :=
  let decoded : Except String (Nat × Nat × Nat × Nat) := do
    header input "resource-floor"
    let bytes : Nat ← field input "bytes"
    let rate : Nat ← field input "peakBytesPerSecond"
    let claimed : Nat ← field input "claimedFloorNs"
    let elapsed : Nat ← field input "elapsedNs"
    unless 0 < bytes && 0 < rate do
      throw "expected positive byte count and rate ceiling"
    pure (bytes, rate, claimed, elapsed)
  match decoded with
  | .error message => invalidInput message
  | .ok (bytes, rate, claimed, elapsed) =>
    let floor := ResourceFloor.floorNs bytes rate
    let details := [("floorNs", toJson floor), ("elapsedNs", toJson elapsed)]
    if claimed != floor then
      ⟨.rejected, "resource_floor_mismatch", details, none⟩
    else if ¬ResourceFloor.fits bytes rate elapsed then
      ⟨.rejected, "observation_exceeds_rate_ceiling", details, none⟩
    else
      ⟨.accepted, "resource_floor_conforms", details, some 1⟩

def checkScalaNumaArtifact (input : Json) : Verdict :=
  let decoded : Except String ScalaNuma.Pair := do
    header input "scala-numa-pair"
    fromJson? input
  match decoded with
  | .error message => invalidInput message
  | .ok pair =>
    if pair.valid then
      ⟨.accepted, "scala_numa_pair_accounting_checked", ScalaNuma.summarize pair, none⟩
    else ⟨.rejected, "scala_numa_pair_accounting_mismatch", [], none⟩

def checkScalaCopyExperimentArtifact (input : Json) : Verdict :=
  let decoded : Except String ScalaNuma.CopyExperiment := do
    header input "scala-copy-concurrency"
    fromJson? input
  match decoded with
  | .error message => invalidInput message
  | .ok experiment =>
    if experiment.valid then
      ⟨.accepted, "scala_copy_concurrency_checked", experiment.summarize, none⟩
    else ⟨.rejected, "scala_copy_concurrency_mismatch", [], none⟩

def checkScalaResidencyArtifact (input : Json) : Verdict :=
  let decoded : Except String ScalaNuma.ResidencyPair := do
    header input "scala-residency-pair"
    fromJson? input
  match decoded with
  | .error message => invalidInput message
  | .ok pair =>
    if pair.valid then
      ⟨.accepted, "scala_residency_pair_checked", pair.summarize, none⟩
    else ⟨.rejected, "scala_residency_workload_mismatch", [], none⟩

def checkSchedulerBudgetArtifact (input : Json) : Verdict :=
  let decoded : Except String (Nat × Nat × Nat × Array Nat) := do
    header input "scheduler-budget"
    let cap : Nat ← field input "cap"
    let count : Nat ← field input "recordedPositiveReturns"
    let work : Nat ← field input "recordedIssuedTokens"
    let steps : Array Nat ← field input "positiveStepTokens"
    unless cap > 0 && !steps.isEmpty do throw "expected a positive cap and observed positive returns"
    pure (cap, count, work, steps)
  match decoded with
  | .error message => invalidInput message
  | .ok (cap, count, work, steps) =>
    if steps.size != count || steps.toList.sum != work || steps.any (· == 0) then
      ⟨.rejected, "scheduler_budget_accounting_mismatch", [], none⟩
    else if steps.any (· > cap) then
      ⟨.rejected, "scheduler_budget_cap_exceeded", [], none⟩
    else
      let minimum := ResourceFloor.minimumSteps cap work
      let details := [("minimumPositiveReturns", toJson minimum), ("observedPositiveReturns", toJson count),
        ("issuedTokens", toJson work), ("cap", toJson cap)]
      ⟨.accepted, "scheduler_budget_conforms", details, some 1⟩

private def engineRequest (row : Json) : Except String EngineReplay.Request := do
  return ⟨← nonemptyField row "id", ← field row "arrivalUs", ← field row "inputTokens",
    ← field row "outputTokens"⟩

def checkLiveServingArtifact (input : Json) : Verdict :=
  let decoded : Except String (LiveServing.Workload × List LiveServing.Request × Option Bool) := do
    header input "fixed-offer-http"
    let workload : LiveServing.Workload := ⟨← field input "requests", ← field input "outputTokens",
      ← field input "ttftSloNs", ← field input "responseSloNs"⟩
    unless 0 < workload.requests && 0 < workload.outputTokens &&
        0 < workload.ttftSloNs && workload.ttftSloNs ≤ workload.responseSloNs do
      throw "expected a nonempty fixed workload and positive ordered SLOs"
    let rawReference : Option Json ← optionalField input "reference"
    let reference ← rawReference.mapM fun expected => do
      let digest ← nonemptyField expected "outputSha256"
      unless RouteCalibration.isDigest digest do throw "invalid completion reference digest"
      let finish ← nonemptyField expected "finish"
      pure (digest, finish)
    let observations ← rows input "observations" fun row => do
      let observation : LiveServing.Request := ⟨← field row "ordinal", ← field row "dispatchDelayNs",
        ← field row "ttftNs", ← field row "elapsedNs", ← field row "completionTokens"⟩
      let matched ← reference.mapM fun (digest, finish) => do
        pure ((← nonemptyField row "outputSha256") == digest && (← nonemptyField row "finish") == finish)
      pure (observation, matched.getD true)
    pure (workload, observations.map Prod.fst, reference.map fun _ => observations.all Prod.snd)
  match decoded with
  | .error message => invalidInput message
  | .ok (workload, observations, referenceMatched) =>
    if referenceMatched == some false then ⟨.rejected, "completion_reference_mismatch", [], none⟩
    else
      match LiveServing.check workload observations with
      | none => ⟨.rejected, "invalid_completion_ledger", [], none⟩
      | some qualified =>
        let detail := (referenceMatched.map fun result => [("referenceMatched", toJson result)]).getD []
        ⟨.accepted, "fixed_offer_ledger_conforms",
          [("offered", toJson workload.requests), ("qualified", toJson qualified)] ++ detail, some qualified⟩

private def handoffEvent (expectedKeys : Array String) (row : Json) : Except String HandoffReplay.TimedEvent := do
  let timeNs : Nat ← field row "timeNs"
  let attempt : Nat ← field row "attempt"
  let name ← nonemptyField row "event"
  let event : HandoffReplay.Event ← match name with
    | "reserve" => pure (.reserve attempt)
    | "issue" => pure (.issue attempt (← field row "block"))
    | "complete" | "localReady" => do
      let block : Nat ← field row "block"
      let observed ← nonemptyField row "blockKey"
      let validBlock := expectedKeys[block]? == some observed
      if name == "localReady" then pure (.localReady attempt block validBlock)
      else pure (.complete attempt block validBlock)
    | "launchDecode" => pure (.launchDecode attempt)
    | "finishDecode" => pure (.finishDecode attempt)
    | "cancel" => pure (.cancel attempt)
    | "retire" => pure (.retire attempt)
    | "release" => pure (.release attempt)
    | other => throw s!"unknown handoff event {other}"
  return ⟨timeNs, event⟩

private def checkHandoff (workload observations : Json) : Except String Verdict := do
  header workload "handoff-workload"
  header observations "handoff-observations"
  let requests ← rows workload "requests" fun row => do
    let id ← nonemptyField row "id"
    let blocks : Array String ← field row "expectedBlockKeys"
    let capacity : Nat ← field row "maxReservations"
    unless !blocks.isEmpty && blocks.all (fun key => !key.toList.all Char.isWhitespace) && capacity > 0 do
      throw "expected nonempty block keys and a positive reservation limit"
    pure (id, blocks, capacity)
  let ids := requests.map (·.1)
  if ids.isEmpty || !decide (ids.Nodup) then
    throw "expected nonempty workload with unique request IDs"
  let traces ← rows observations "requests" fun row => do
    pure (← nonemptyField row "id", row)
  if traces.map (·.1) != ids then
    return ⟨.rejected, "handoff_request_ledger_mismatch", [], none⟩
  let mut attempts := 0
  let mut events := 0
  let mut retired := 0
  let mut dmaIssues := 0
  for ((id, blocks, capacity), (_, row)) in requests.zip traces do
    let complete : Bool ← field row "captureComplete"
    if !complete then
      return ⟨.inconclusive, "handoff_incomplete_capture", [("requestId", toJson id)], none⟩
    let trace ← (rows row "events" (handoffEvent blocks)).mapError (fun error => s!"request {id}: {error}")
    match HandoffReplay.check blocks.size capacity trace with
    | .ok _ =>
      attempts := attempts + trace.countP (fun row => match row.event with | .reserve _ => true | _ => false)
      retired := retired + trace.countP (fun row => match row.event with | .retire _ => true | _ => false)
      dmaIssues := dmaIssues + trace.countP (fun row => match row.event with | .issue _ _ => true | _ => false)
      events := events + trace.length
    | .error error =>
      let details := [("requestId", toJson id)]
      let (reason, details) := match error with
        | .timestampRegressed index => ("handoff_timestamp_regressed", details ++ [("eventIndex", toJson index)])
        | .invalidTransition index => ("handoff_invalid_transition", details ++ [("eventIndex", toJson index)])
        | .noReservation => ("handoff_no_reservation", details)
        | .openReservation => ("handoff_open_reservation", details)
      return ⟨.rejected, reason, details, none⟩
  return ⟨.accepted, "handoff_ledger_conforms", [("requests", toJson requests.length),
    ("attempts", toJson attempts), ("retired", toJson retired), ("events", toJson events),
    ("dmaIssues", toJson dmaIssues)], none⟩

def checkHandoffArtifacts (workload observations : Json) : Verdict :=
  match checkHandoff workload observations with
  | .ok verdict => verdict
  | .error message => invalidInput message

private def replayQueue (row : Json) : Except String (Option EngineReplay.QueueInterval) := do
  match ← field (α := Json) row "queue" with
  | .null => pure none
  | interval => pure (some (EngineReplay.QueueInterval.mk
    (← field interval "enteredUs") (← field interval "releasedUs") (← field interval "reportedWaitUs")))

private def replayAdmissions (row : Json) : Except String EngineReplay.AdmissionHistory := do
  let history ← rows row "admissions" fun event => do
    pure (EngineReplay.Admission.mk (← field event "ordinal") (← field event "atUs")
      (← field event "isReadmission"))
  return ⟨← field row "firstAdmittedUs", ← field row "admissionCount", ← field row "readmissionCount", history⟩

private def checkEngineReplay (workload observations : Json) : Except String Verdict := do
  header workload "engine-replay-workload"
  let kind : String ← field observations "kind"
  let checkAdmissions := kind == "engine-replay-admission-completions"
  let checkQueue := checkAdmissions || kind == "engine-replay-queue-completions"
  header observations (if checkQueue then kind else "engine-replay-completions")
  let limits : EngineReplay.Limits := ⟨← field workload "ttftUs", ← field workload "meanItlUs"⟩
  let offered ← rows workload "requests" engineRequest
  if offered.isEmpty then throw "expected at least one offered request"
  let completed : List (EngineReplay.Completion × Option EngineReplay.QueueInterval ×
      Option EngineReplay.AdmissionHistory) ←
    rows observations "requests" fun row => do
      let completion : EngineReplay.Completion :=
        ⟨← engineRequest row, ← field row "firstTokenUs", ← field row "lastTokenUs",
          ← field row "terminalUs"⟩
      let queue ← if checkQueue then replayQueue row else pure none
      let admissions ← if checkAdmissions then some <$> replayAdmissions row else pure none
      return (completion, queue, admissions)
  let counts := [("offered", toJson offered.length), ("completed", toJson completed.length)]
  match EngineReplay.check limits offered (completed.map Prod.fst) with
  | none => return ⟨.rejected, "invalid_completion_ledger", counts, none⟩
  | some qualifying =>
    let details := counts ++ [("qualifying", toJson qualifying)]
    if !checkQueue then
      return ⟨.accepted, "completion_ledger_checked", details, none⟩
    let mut queued := 0
    let mut residence := 0
    let mut readmittedRequests := 0
    let mut readmissions := 0
    for (completion, interval, admissions) in completed do
      if let some interval := interval then
        unless interval.consistent completion do
          return ⟨.rejected, "invalid_queue_ledger", [("requestId", toJson completion.request.id)], none⟩
        queued := queued + 1
        residence := residence + interval.reportedWaitUs
      if let some history := admissions then
        unless history.consistent completion interval do
          return ⟨.rejected, "invalid_admission_ledger", [("requestId", toJson completion.request.id)], none⟩
        readmittedRequests := readmittedRequests + if history.reportedReadmissions > 0 then 1 else 0
        readmissions := readmissions + history.reportedReadmissions
    let queueDetails := details ++ [("queued", toJson queued), ("queueWaitUs", toJson residence)]
    if checkAdmissions then
      return ⟨.accepted, "completion_queue_and_admissions_checked", queueDetails ++ [
        ("readmittedRequests", toJson readmittedRequests), ("readmissions", toJson readmissions)], none⟩
    return ⟨.accepted, "completion_and_queue_ledger_checked",
      queueDetails, none⟩

def checkEngineReplayArtifacts (workload observations : Json) : Verdict :=
  match checkEngineReplay workload observations with
  | .ok verdict => verdict
  | .error message => invalidInput message

private def optionalDigest (json : Json) (key : String) : Except String (Option String) := do
  match json.getObjVal? key with
  | .error _ | .ok .null => return none
  | .ok value =>
    let digest : String ← (fromJson? value).mapError (fun message => s!"{key}: {message}")
    unless digest.length == 64 && digest.toList.all (fun c => c.isDigit || ('a' ≤ c && c ≤ 'f')) do
      throw s!"{key}: expected a lowercase hexadecimal SHA-256 digest"
    return some digest

private def checkCoDesign (workload observations : Json) : Except String Verdict := do
  let kind := (workload.getObjVal? "kind").toOption
  let replicated := kind == some (toJson "router-replication-workload")
  let replicatedEngine := kind == some (toJson "engine-replication-workload")
  let calibration := kind == some (toJson "router-calibration-workload")
  let calibrationEngine := kind == some (toJson "engine-calibration-workload")
  header workload (if calibration then "router-calibration-workload" else if replicated then "router-replication-workload"
    else if replicatedEngine then "engine-replication-workload" else if calibrationEngine then "engine-calibration-workload"
    else "codesign-workload")
  header observations "codesign-observations"
  let limits : EngineReplay.Limits := ⟨← field workload "ttftUs", ← field workload "meanItlUs"⟩
  let work : CoDesign.Workload := ⟨limits, ← field workload "responseUs", ← field workload "windowUs",
    ← field workload "gpuCount", ← rows workload "requests" engineRequest⟩
  let references ← rows workload "requests" (fun row => optionalDigest row "expectedTokenSha256")
  let requireChunks ← match workload.getObjVal? "captureStreamDetails" with
    | .ok _ => field (α := Bool) workload "captureStreamDetails"
    | .error _ => pure false
  let completeReference := references.all Option.isSome
  let hasReference := references.any Option.isSome
  unless work.gpuCount > 0 && work.windowUs > 0 && limits.ttftUs > 0 && limits.meanItlUs > 0 &&
      limits.ttftUs ≤ work.responseUs && !work.offered.isEmpty && decide ((work.offered.map (·.id)).Nodup) &&
      work.offered.all (fun offer => offer.arrivalUs < work.windowUs && offer.inputTokens > 0 && offer.outputTokens > 0) do
    throw "expected a nonempty fixed workload with unique offers, positive GPU and time budgets, and ordered SLOs"
  let routerBase ← nonemptyField workload "routerBaseline"
  let routerChange ← nonemptyField workload "routerCandidate"
  let engineBase ← nonemptyField workload "engineBaseline"
  let engineChange ← nonemptyField workload "engineCandidate"
  if (routerBase == routerChange) != (replicatedEngine || calibrationEngine) ||
    (if replicated || calibration then engineBase != engineChange else engineBase == engineChange) then
    throw "invalid router and engine identities for the declared design"
  let arms : List (String × String × String) := if calibration then [
    ("baseline", routerBase, engineBase), ("engineOnly", routerBase, engineBase)] else if calibrationEngine then [
    ("baseline", routerBase, engineBase), ("routerOnly", routerBase, engineBase)] else [
    ("baseline", routerBase, engineBase), ("routerOnly", routerChange, engineBase),
    ("engineOnly", routerBase, engineChange), ("joint", routerChange, engineChange)]
  let mut counted : List Int := []
  let mut breakdown := []
  for (name, router, engine) in arms do
    let arm ← field (α := Json) observations name
    if (← nonemptyField arm "router") != router || (← nonemptyField arm "engine") != engine then
      return ⟨.rejected, "codesign_arm_mismatch", [("arm", toJson name)], none⟩
    let entries ← rows arm "outcomes" fun row => do
      let state ← nonemptyField row "status"
      unless ["completed", "failed", "cancelled", "timeout"].contains state do
        throw s!"unexpected terminal status {state}"
      let result : CoDesign.Outcome := ⟨← engineRequest row, state != "completed", ← field row "emittedTokens",
        ← field row "firstTokenUs", ← field row "lastTokenUs", ← field row "terminalUs",
        ← optionalDigest row "tokenSha256"⟩
      let chunksValid ← if requireChunks then do
        let chunks ← rows row "tokenChunks" fun chunk => do
          let result : CoDesign.TokenChunk := ⟨← field chunk "atUs", ← field chunk "count"⟩
          pure result
        pure (CoDesign.validChunks result chunks)
      else pure true
      pure (result, chunksValid)
    if !(entries.all Prod.snd) then
      return ⟨.rejected, "codesign_invalid_stream_chunks", [("arm", toJson name)], none⟩
    let entries := entries.map Prod.fst
    let some score := CoDesign.score work entries
      | return ⟨.rejected, "codesign_invalid_ledger", [("arm", toJson name)], none⟩
    counted := counted ++ [Int.ofNat score]
    let detail := [("qualified", toJson score), ("failed", toJson (entries.countP (·.failed)))] ++
      if requireChunks then [("streamObservationsChecked", toJson entries.length)] else []
    let quality := if hasReference then
      let compared := (entries.zip references).filter fun (row, reference) => !row.failed && reference.isSome
      let mismatches := compared.countP fun (row, reference) => row.tokenSha256 != reference
      [("qualityCompared", toJson compared.length), ("qualityMismatches", toJson mismatches),
        ("qualityQualified", toJson (CoDesign.referenceValidatedCount completeReference mismatches score))]
      else []
    breakdown := breakdown ++ [(name, Json.mkObj (detail ++ quality))]
  if calibration || calibrationEngine then
    let [first, second] := counted | throw "expected two same-policy calibration arms"
    return ⟨.accepted, "same_policy_ledgers_conform", [
      ("offeredPerArm", toJson work.offered.length), ("gpuMicrosecondsPerArm", toJson (work.windowUs * work.gpuCount)),
      ("qualityReferenceComplete", toJson completeReference), ("arms", Json.mkObj breakdown),
      ("secondMinusFirst", toJson (second - first))], none⟩
  let [base, router, engine, both] := counted
    | throw "expected four arms"
  if replicated then
    return ⟨.accepted, "replicated_router_ledgers_conform", [
      ("offeredPerArm", toJson work.offered.length), ("gpuMicrosecondsPerArm", toJson (work.windowUs * work.gpuCount)),
      ("qualityReferenceComplete", toJson completeReference), ("arms", Json.mkObj breakdown),
      ("firstRouterContrast", toJson (router - base)), ("secondRouterContrast", toJson (both - engine))], none⟩
  if replicatedEngine then
    return ⟨.accepted, "replicated_engine_ledgers_conform", [
      ("offeredPerArm", toJson work.offered.length), ("gpuMicrosecondsPerArm", toJson (work.windowUs * work.gpuCount)),
      ("qualityReferenceComplete", toJson completeReference), ("arms", Json.mkObj breakdown),
      ("firstEngineContrast", toJson (engine - base)), ("secondEngineContrast", toJson (both - router))], none⟩
  return ⟨.accepted, "codesign_ledgers_conform", [
    ("offeredPerArm", toJson work.offered.length), ("gpuMicrosecondsPerArm", toJson (work.windowUs * work.gpuCount)),
    ("qualityReferenceComplete", toJson completeReference),
    ("arms", Json.mkObj breakdown), ("routerEffect", toJson (router - base)), ("engineEffect", toJson (engine - base)),
    ("jointEffect", toJson (both - base)), ("interaction", toJson (CoDesign.interaction base router engine both))], none⟩

def checkCoDesignArtifacts (workload observations : Json) : Verdict :=
  match checkCoDesign workload observations with
  | .ok verdict => verdict
  | .error message => invalidInput message

private def decodeDeviceObservation (row : Json) : Except String DeviceTimeline.Observation := do
  return ⟨← field row "offerId", ← field row "attemptId", ← field row "batchId", ← field row "kvUsableNs",
    ← field row "scheduledNs", ← field row "launchNs", ← field row "deviceStartNs", ← field row "deviceEndNs"⟩

private def checkScopedDeviceTimeline (workload observations : Json) : Except String Verdict := do
  header workload "decode-device-scoped-workload"
  header observations "decode-device-scoped-observations"
  let offers ← rows workload "offers" fun row => do
    return (← nonemptyField row "offerId", ← nonemptyField row "clockDomain")
  let samples ← rows observations "samples" fun row => do
    return DeviceTimeline.ScopedObservation.mk (← nonemptyField row "clockDomain") (← decodeDeviceObservation row)
  if !DeviceTimeline.checkScoped offers samples then
    return ⟨.rejected, "invalid_scoped_decode_device_timeline", [], none⟩
  let scopes := (offers.map Prod.snd).eraseDups
  let summaries := scopes.map fun domain =>
    let domainRows := samples.filterMap fun sample =>
      if sample.clockDomain == domain then some sample.row else none
    Json.mkObj [("clockDomain", toJson domain), ("count", toJson domainRows.length),
      ("kvToSchedule", DecodeWaitAudit.distribution (domainRows.map fun row => row.scheduledNs - row.kvUsableNs)),
      ("scheduleToLaunch", DecodeWaitAudit.distribution (domainRows.map fun row => row.launchNs - row.scheduledNs)),
      ("launchToDevice", DecodeWaitAudit.distribution (domainRows.map fun row => row.deviceStartNs - row.launchNs))]
  return ⟨.accepted, "scoped_decode_device_timeline_conforms", [("checkedOffers", toJson samples.length),
    ("clockDomains", toJson scopes.length), ("scopes", toJson summaries)], none⟩

private def checkRankedDeviceTimeline (workload observations : Json) : Except String Verdict := do
  header workload "ranked-first-decode-workload"
  header observations "ranked-first-decode-observations"
  let offers : List DeviceTimeline.RankedOffer ← rows workload "offers" fromJson?
  let samples : List DeviceTimeline.RankedSample ← rows observations "samples" fromJson?
  let requirePushReceive : Option Bool ← optionalField observations "requirePushReceive"
  if !DeviceTimeline.checkRanked offers samples then
    return ⟨.rejected, "invalid_ranked_first_decode_timeline", [], none⟩
  let receives := samples.filterMap DeviceTimeline.RankedSample.pushReceive
  if requirePushReceive.getD false && receives.length != samples.length then
    return ⟨.inconclusive, "missing_ranked_nixl_push_receive", [
      ("expectedRankObservations", toJson samples.length),
      ("pushReceiveRankObservations", toJson receives.length)], none⟩
  let byOffer := ((offers.map (·.ranks.length)).foldl
    (fun (groups, rest) count => (rest.take count :: groups, rest.drop count)) ([], samples)).fst.reverse
  let onePerOffer := byOffer.filterMap List.head?
  let reportLag := byOffer.filterMap DeviceTimeline.lastRankReadyToReport
  let sameClock := samples.filter DeviceTimeline.RankedSample.sameHostClock
  return ⟨.accepted, "ranked_first_decode_timeline_conforms", [
    ("checkedOffers", toJson offers.length), ("rankObservations", toJson samples.length),
    ("sameHostClockObservations", toJson sameClock.length),
    ("pushReceiveRankObservations", toJson receives.length),
    ("lastRankReadyToReportComparableOffers", toJson reportLag.length),
    ("nixlNotificationsToConnectorReady", DecodeWaitAudit.distribution
      (receives.map fun receive => receive.connectorReadyNs - receive.notificationsNs)),
    ("lastRankReadyToSchedulerReport", DecodeWaitAudit.distribution reportLag),
    ("reportToSchedulerPrepared", DecodeWaitAudit.distribution (onePerOffer.map fun row => row.preparedNs - row.readyNs)),
    ("schedulerPreparedToWorkerForward", DecodeWaitAudit.distribution (sameClock.map fun row => row.forwardNs - row.preparedNs)),
    ("workerForwardToLaunch", DecodeWaitAudit.distribution (samples.map fun row => row.launchProfilerNs - row.forwardProfilerNs)),
    ("launchToKernel", DecodeWaitAudit.distribution (samples.map fun row => row.kernelProfilerNs - row.launchProfilerNs))], none⟩

private def checkRankedForwardEvents (workload observations : Json) : Except String Verdict := do
  header workload "ranked-first-decode-workload"
  header observations "ranked-native-forward-observations"
  let offers : List DeviceTimeline.RankedOffer ← rows workload "offers" fromJson?
  let captures : List DeviceTimeline.ForwardEventCapture ← rows observations "captures" fromJson?
  if !DeviceTimeline.checkForwardEvents offers captures then
    return ⟨.rejected, "invalid_ranked_native_forward_windows", [], none⟩
  let batches := captures.flatMap (·.batches)
  let pairs := captures.flatMap fun capture => capture.batches.zip (capture.batches.drop 1)
  let preparedToForward := captures.flatMap fun capture => capture.batches.filterMap fun batch => do
    let dispatch ← batch.dispatch
    if capture.workerClock.isSome && capture.workerClock == dispatch.schedulerClock then
      some (batch.forwardBeginNs - dispatch.preparedNs)
    else none
  return ⟨.accepted, "ranked_native_forward_windows_checked", [
    ("checkedOffers", toJson offers.length),
    ("checkedOfferRanks", toJson ((offers.map (·.ranks.length)).sum)),
    ("forwardWindows", toJson batches.length),
    ("sameHostDispatchWindows", toJson preparedToForward.length),
    ("preparedToHostForward", DecodeWaitAudit.distribution preparedToForward),
    ("hostForwardCall", DecodeWaitAudit.distribution (batches.map fun row => row.forwardEndNs - row.forwardBeginNs)),
    ("deviceForwardSpan", DecodeWaitAudit.distribution
      (batches.map fun row => row.deviceEndOffsetNs - row.deviceBeginOffsetNs)),
    ("betweenDeviceForwards", DecodeWaitAudit.distribution
      (pairs.map fun (first, second) => second.deviceBeginOffsetNs - first.deviceEndOffsetNs)),
    ("betweenHostForwards", DecodeWaitAudit.distribution
      (pairs.map fun (first, second) => second.forwardBeginNs - first.forwardEndNs))], none⟩

private def checkDeviceTimeline (workload observations : Json) : Except String Verdict := do
  let kind : String ← field workload "kind"
  if kind == "decode-device-scoped-workload" then
    return ← checkScopedDeviceTimeline workload observations
  if kind == "ranked-first-decode-workload" then
    let evidenceKind : String ← field observations "kind"
    if evidenceKind == "ranked-native-forward-observations" then
      return ← checkRankedForwardEvents workload observations
    return ← checkRankedDeviceTimeline workload observations
  header workload "decode-device-workload"
  header observations "decode-device-observations"
  let offers : List String ← field workload "offerIds"
  let samples ← rows observations "samples" decodeDeviceObservation
  if DeviceTimeline.check offers samples then
    return ⟨.accepted, "decode_device_timeline_conforms", [("checkedOffers", toJson samples.length)], none⟩
  return ⟨.rejected, "invalid_decode_device_timeline", [], none⟩

def checkDeviceTimelineArtifacts (workload observations : Json) : Verdict :=
  match checkDeviceTimeline workload observations with
  | .ok verdict => verdict
  | .error message => invalidInput message

private def summarizeDeviceSubmission (windows : List DeviceTimeline.ActivityWindow) : List (String × Json) :=
  let byBatch := windows.filterMap (·.submissionGaps)
  if byBatch.isEmpty then [] else
    let gaps := byBatch.flatten
    let before := byBatch.map fun batch => (batch.map DeviceTimeline.SubmissionGap.beforeEntry).sum
    [("submissionGaps", Json.mkObj [
      ("batchesWithGapLedger", toJson byBatch.length), ("checkedGaps", toJson gaps.length),
      ("matchedGapNs", toJson ((gaps.map fun gap => gap.interval.endNs - gap.interval.startNs).sum)),
      ("totalBeforeApiEntryNs", toJson before.sum),
      ("totalDuringApiNs", toJson ((gaps.map DeviceTimeline.SubmissionGap.duringApi).sum)),
      ("totalAfterApiExitNs", toJson ((gaps.map DeviceTimeline.SubmissionGap.afterExit).sum)),
      ("beforeApiEntryPerBatch", DecodeWaitAudit.distribution before)])]

def checkDeviceActivity (input : Json) : Verdict :=
  let decoded : Except String (String × String × List DeviceTimeline.ActivityWindow) := do
    header input "decode-device-activity"
    return (← field input "sourceSha256", ← field input "scope", ← rows input "windows" fromJson?)
  match decoded with
  | .error message => invalidInput message
  | .ok (digest, scope, windows) =>
    let coverage := windows.filterMap fun window => do
      let (correlated, observed) ← window.coverage
      some (window.spanNs, correlated, observed)
    if !RouteCalibration.isDigest digest || !["decode-step", "ranked-model-forward"].contains scope ||
        windows.isEmpty || !(windows.all DeviceTimeline.ActivityWindow.valid) ||
        !decide ((windows.map (·.batch)).Nodup) || coverage.length != windows.length then
      ⟨.rejected, "invalid_decode_device_activity_windows", [], none⟩
    else
      ⟨.accepted, "decode_device_activity_partition_checked", ([
        ("checkedBatches", toJson windows.length),
        ("scope", toJson scope),
        ("span", DecodeWaitAudit.distribution (coverage.map fun (span, _, _) => span)),
        ("correlatedKernel", DecodeWaitAudit.distribution (coverage.map fun (_, correlated, _) => correlated)),
        ("otherObservedActivity", DecodeWaitAudit.distribution (coverage.map fun (_, correlated, observed) =>
          observed - correlated)),
        ("noObservedActivity", DecodeWaitAudit.distribution (coverage.map fun (span, _, observed) =>
          span - observed)),
        ("totalSpanNs", toJson ((coverage.map fun (span, _, _) => span).sum)),
        ("totalCorrelatedKernelNs", toJson ((coverage.map fun (_, correlated, _) => correlated).sum)),
        ("totalObservedActivityNs", toJson ((coverage.map fun (_, _, observed) => observed).sum))]
        ++ summarizeDeviceSubmission windows), none⟩

def checkHybridWindowReuse (input : Json) : Verdict :=
  let decoded : Except String (WindowReuse.Setup × List WindowReuse.Opportunity) := do
    header input "hybrid-window-reuse"
    return (⟨← field input "pageTokens", ← field input "windowTokens", ← field input "maxAgeNs"⟩,
      ← field input "offers")
  match decoded with
  | .error message => invalidInput message
  | .ok (setup, offers) =>
    if setup.pageTokens == 0 || setup.windowTokens == 0 || setup.maxAgeNs == 0 || offers.isEmpty ||
        !decide ((offers.map (·.offerId)).Nodup) || !(offers.all (·.valid setup)) then
      ⟨.rejected, "invalid_hybrid_window_reuse", [], none⟩
    else
      let observations := offers.flatMap fun row => [row.home.observation, row.peer.observation].filterMap id
      ⟨.accepted, "hybrid_window_reuse_checked", [
        ("checkedOffers", toJson offers.length), ("checkedObservations", toJson observations.length),
        ("preferredPeer", toJson (offers.countP (·.preferPeer setup.maxAgeNs))),
        ("hostExpandedBoundary", toJson (observations.countP fun observed =>
          observed.reported.deviceTokens < observed.reported.includingHostTokens))], none⟩

def checkErgoPrefillTrace (input : Json) : Verdict :=
  let decoded : Except String (List WindowReuse.ExpectedTrace × List WindowReuse.NativeTrace) := do
    header input "ergo-prefill-trace"
    return (← field input "expected", ← field input "observed")
  match decoded with
  | .error message => invalidInput message
  | .ok (expected, observed) =>
    if WindowReuse.checkedNativeTraces expected observed then
      ⟨.accepted, "ergo_prefill_trace_checked", [
        ("checkedOffers", toJson expected.length),
        ("fullHitExceedsDevicePrefix", toJson (observed.countP (fun row =>
          row.beforeLoad.devicePrefixTokens < row.beforeLoad.fullHitTokens))),
        ("offersUsingHost", toJson (observed.countP (fun row => row.firstPrepared.loadedHostTokens > 0)))], none⟩
    else ⟨.rejected, "invalid_ergo_prefill_trace", [], none⟩

def checkNativeForwardCadence (input : Json) : Verdict :=
  let decoded : Except String (List String × Nat × DeviceTimeline.NativeForwardCadenceArm ×
      DeviceTimeline.NativeForwardCadenceArm) := do
    header input "native-forward-cadence"
    return (← field input "tailOfferIds", ← field input "tokensPerOffer",
      ← field input "baseline", ← field input "candidate")
  match decoded with
  | .error message => invalidInput message
  | .ok (offers, tokens, baseline, candidate) =>
    if baseline.tail.map (·.tokenIds) != candidate.tail.map (·.tokenIds) then
      ⟨.rejected, "native_forward_cadence_tokens_differ", [], none⟩
    else
      match baseline.gaps offers tokens, candidate.gaps offers tokens with
      | some before, some after =>
        let sums (gaps : List DeviceTimeline.NativeTokenGap) :=
          gaps.foldl (fun acc gap =>
            ⟨acc.totalNs + gap.totalNs, acc.producingNs + gap.producingNs,
             acc.interveningNs + gap.interveningNs, acc.outsideNs + gap.outsideNs⟩) ⟨0, 0, 0, 0⟩
        let old := sums before
        let new := sums after
        let components := [("total", DeviceTimeline.NativeTokenGap.totalNs),
                           ("producingForward", DeviceTimeline.NativeTokenGap.producingNs),
                           ("interveningForwards", DeviceTimeline.NativeTokenGap.interveningNs),
                           ("outsideRecordedForwards", DeviceTimeline.NativeTokenGap.outsideNs)]
        ⟨.accepted, "native_forward_cadence_partition_checked", [
          ("checkedOffers", toJson offers.length), ("gapsPerArm", toJson before.length),
          ("baselineTotalsNs", Json.mkObj (components.map fun (key, select) => (key, toJson (select old)))),
          ("candidateTotalsNs", Json.mkObj (components.map fun (key, select) => (key, toJson (select new)))),
          ("reductionTotalsNs", Json.mkObj (components.map fun (key, select) =>
            (key, toJson (Int.ofNat (select old) - Int.ofNat (select new)))))], none⟩
      | _, _ => ⟨.rejected, "invalid_native_forward_cadence_windows", [], none⟩

def checkPassiveHandoffArtifacts (workload observations : Json) : Verdict :=
  let decoded : Except String (List String × List (HandoffWake.PassiveTimeline × Option HandoffWake.ForwardWindow ×
      Option HandoffWake.FirstOutput)) := do
    header workload "passive-handoff-workload"
    header observations "passive-handoff-observations"
    let offers : List String ← field workload "offerIds"
    let samples ← rows observations "samples" fun row => do
      let sample : HandoffWake.PassiveTimeline := ⟨← nonemptyField row "offerId", ← nonemptyField row "attemptId", ← field row "arrivalNs",
        ← field row "publishedNs", ← field row "consumedNs", ← field row "submittedNs",
        ← field row "firstTokenNs", ← field row "publishedPass", ← field row "consumedPass", ← field row "submittedPass"⟩
      let window ← match row.getObjVal? "forwardTiming" with
        | .error _ => pure none
        | .ok value => do
          let window : HandoffWake.ForwardWindow := ⟨← field value "pass", ← field value "startLowerNs",
            ← field value "startUpperNs", ← field value "endLowerNs", ← field value "endUpperNs"⟩
          pure (some window)
      let firstOutput ← match row.getObjVal? "outputTiming" with
        | .error _ => pure none
        | .ok value => do
          let out : HandoffWake.FirstOutput := ⟨← field value "producerPass", ← field value "resultPass",
            ← field value "copyBeginNs", ← field value "copyLowerNs", ← field value "copyUpperNs",
            ← field value "waitStartNs", ← field value "waitEndNs", ← field value "retrievedNs",
            ← field value "schedulerNs", ← field value "queuedNs", ← field value "socketNs"⟩
          pure (some out)
      return (sample, window, firstOutput)
    return (offers, samples)
  match decoded with
  | .error message => invalidInput message
  | .ok (offers, samples) =>
    if HandoffWake.checkPassiveTimeline offers (samples.map Prod.fst) &&
        samples.all (fun (row, window, out) => window.all (fun timing => timing.valid row) &&
          out.all (fun first => window.any (fun timing => first.valid row timing))) then
      let details := [("checkedOffers", toJson samples.length)]
      let forwardCount := (samples.filter (fun (_, window, _) => window.isSome)).length
      let outputCount := (samples.filter (fun (_, _, out) => out.isSome)).length
      let details := if forwardCount > 0 then details ++ [("checkedForwardOffers", toJson forwardCount)] else details
      let details := if outputCount > 0 then details ++ [("checkedOutputOffers", toJson outputCount)] else details
      ⟨.accepted, "passive_handoff_timeline_conforms", details, none⟩
    else ⟨.rejected, "invalid_passive_handoff_timeline", [], none⟩

private def checkLatencyComparison (observations : Json) (graph : Bool) : Verdict :=
  let decoded : Except String Bool := do
    header observations (if graph then "decode-graph-comparison" else "ready-first-token-comparison")
    let runtime : Bool ← field observations "runtimeClear"
    let tails : Bool ← field observations "tailsClear"
    let latency : List Int ← field observations (if graph then "meanItlControlsNs" else "firstTokenControlsUs")
    let goodput : List Int ← field observations "goodputControls"
    let pairs ← rows observations "contrasts" fun row => do
      let contrast : HandoffWake.LatencyContrast := ⟨← field row (if graph then "fullGraphBatches" else "emitted"),
        ← field row (if graph then "meanItlDeltaNs" else "firstTokenDeltaUs"),
        ← field row "goodputDelta"⟩
      pure contrast
    return HandoffWake.checkPairedLatency runtime tails latency goodput pairs
  match decoded with
  | .error message => invalidInput message
  | .ok true => ⟨.accepted, if graph then "decode_graph_qualifies" else "first_token_priority_qualifies", [], none⟩
  | .ok false => ⟨.inconclusive, if graph then "decode_graph_did_not_clear_gate" else "first_token_priority_did_not_clear_gate", [], none⟩

def checkReadyFirstArtifacts (observations : Json) : Verdict := checkLatencyComparison observations false

def checkDecodeGraphArtifacts (observations : Json) : Verdict := checkLatencyComparison observations true

def checkDecodeGraphBoundArtifacts (observations : Json) : Verdict :=
  let decoded : Except String (Nat × List HandoffWake.DecodeGraphStep) := do
    header observations "decode-graph-context-bound"
    let bound : Nat ← field observations "captureContextTokens"
    let batches ← rows observations "batches" fun batch => do
      let requests ← rows batch "requests" fun row => do
        return ⟨← field row "computedUpperBound", ← field row "scheduled"⟩
      return ⟨← field batch "replayed", requests⟩
    return (bound, batches)
  match decoded with
  | .error message => invalidInput message
  | .ok (bound, batches) =>
    if HandoffWake.checkDecodeGraphBounds bound batches then
      ⟨.accepted, "decode_graph_context_bound_holds", [("checkedBatches", toJson batches.length)], none⟩
    else
      ⟨.rejected, "invalid_decode_graph_context_bound", [], none⟩

def checkDecodeLengthBatchArtifacts (observations : Json) : Verdict :=
  let decoded : Except String (Nat × Bool × Bool × List HandoffWake.DecodeLengthStep) := do
    header observations "decode-length-batches"
    let limit : Nat ← field observations "activeLimit"
    let enabled : Bool ← field observations "enabled"
    let readyPolicy : Bool ← match observations.getObjVal? "readyPolicy" with
      | .ok value => fromJson? value
      | .error _ => pure false
    let steps ← rows observations "steps" fun row => do
      let readyShort : Bool ← if readyPolicy then field row "readyShort" else pure false
      let readyLong : Bool ← if readyPolicy then field row "readyLong" else pure false
      return ⟨← field row "step", ← field row "shortScheduled", ← field row "longScheduled",
        ← field row "shortActive", ← field row "longActive", readyShort, readyLong⟩
    return (limit, enabled, readyPolicy, steps)
  match decoded with
  | .error message => invalidInput message
  | .ok (limit, enabled, readyPolicy, steps) =>
    if HandoffWake.checkDecodeLengthBatches limit enabled steps readyPolicy then
      ⟨.accepted, "decode_length_batch_policy_conforms", [("checkedSteps", toJson steps.length)], none⟩
    else
      ⟨.rejected, "invalid_decode_length_batch_policy", [], none⟩

private def checkPickerCases (json : Json) : Except String Verdict := do
  header json "worker-picker-sampling"
  let cases ← rows json "cases" fun value => do
    let weights : List Nat ← field value "weights"
    let sample : Nat ← field value "sample"
    let selected : Nat ← field value "selected"
    unless !weights.isEmpty && (sample :: weights).all (· < 2 ^ 64) do
      throw "expected nonempty weights and unsigned 64-bit binary64 values"
    unless selected < weights.length do
      throw "selected row lies outside the weights"
    pure (weights, sample, selected)
  if cases.isEmpty then
    throw "expected at least one picker case"
  for ((weights, sample, selected), index) in cases.zipIdx do
    let values := weights.map (Float.ofBits ∘ Nat.toUInt64)
    let predicted := Picker.normalizedPick values (Float.ofBits sample.toUInt64)
    if predicted != selected then
      return ⟨.rejected, "picker_row_mismatch", [
        ("case", toJson index), ("expectedRow", toJson predicted), ("observedRow", toJson selected)], none⟩
  return ⟨.accepted, "picker_rows_match", [("checked", toJson cases.length)], none⟩

def checkPickerArtifact (json : Json) : Verdict :=
  match checkPickerCases json with
  | .ok verdict => verdict
  | .error message => invalidInput message

private structure HashObservation where
  tokenCount : Nat
  blockSize : Nat
  eagle : Bool
  blocks : List Nat
  sequence : List Nat
  referenceBlocks : List Nat
  referenceSequence : List Nat

private def decodeHashObservation (value : Json) : Except String HashObservation := do
  let observation : HashObservation := ⟨← field value "tokenCount", ← field value "blockSize",
    ← field value "eagle", ← field value "blocks", ← field value "sequence",
    ← field value "referenceBlocks", ← field value "referenceSequence"⟩
  let lists := [observation.blocks, observation.sequence,
    observation.referenceBlocks, observation.referenceSequence]
  unless lists.all (fun hashes => hashes.all (· < 2 ^ 64)) do
    throw "expected unsigned 64-bit hash values"
  pure observation

private def checkHashCases (json : Json) : Except String Verdict := do
  header json "request-hash-layout"
  let cases ← rows json "cases" decodeHashObservation
  if cases.isEmpty then
    throw "expected at least one hash case"
  let mut checked := 0
  for (observation, index) in cases.zipIdx do
    let expected := HashLayout.completeWindows observation.tokenCount observation.blockSize observation.eagle
    for (label, actual) in [("blocks", observation.blocks), ("sequence", observation.sequence),
        ("referenceBlocks", observation.referenceBlocks), ("referenceSequence", observation.referenceSequence)] do
      if actual.length != expected then
        return ⟨.rejected, "hash_window_count_mismatch", [("case", toJson index), ("stream", toJson label),
          ("expected", toJson expected), ("observed", toJson actual.length)], none⟩
    for (label, actual, oracle) in [("blocks", observation.blocks, observation.referenceBlocks),
        ("sequence", observation.sequence, observation.referenceSequence)] do
      if let some ((observed, reference), mismatch) :=
          (actual.zip oracle).zipIdx.find? (fun ((a, b), _) => a != b) then
        return ⟨.rejected, "hash_value_mismatch", [
          ("case", toJson index), ("stream", toJson label), ("window", toJson mismatch),
          ("expected", toJson reference), ("observed", toJson observed)], none⟩
    checked := checked + expected
  return ⟨.accepted, "request_hashes_match", [
    ("cases", toJson cases.length), ("windows", toJson checked)], none⟩

def checkHashArtifact (json : Json) : Verdict :=
  match checkHashCases json with
  | .ok verdict => verdict
  | .error message => invalidInput message

private structure TransferAnswer where
  localPrefix : Nat
  selected : Option Nat
  prefixBlocks : Option Nat

private def decodeTransferSource (json : Json) : Except String TransferChoice.Source := do
  let source : TransferChoice.Source := ⟨← field json "id", ← field json "start", ← field json "end"⟩
  unless source.start < source.endBlock do
    throw "expected a nonempty source interval"
  pure source

private def decodeTransferAnswer (json : Json) : Except String TransferAnswer := do
  let answer : TransferAnswer := ⟨← field json "localPrefix", ← field json "selected",
    ← field json "prefixBlocks"⟩
  unless answer.selected.isSome == answer.prefixBlocks.isSome do
    throw "source and resulting prefix must appear together"
  pure answer

private def checkTransferCases (json : Json) : Except String Verdict := do
  header json "kv-transfer-source-choices"
  let cases ← rows json "cases" fun value => do
    let sources ← rows value "sources" decodeTransferSource
    let answers ← rows value "answers" decodeTransferAnswer
    unless decide (sources.map TransferChoice.Source.id).Nodup do
      throw "duplicate source id"
    unless !answers.isEmpty && decide (answers.map TransferAnswer.localPrefix).Nodup do
      throw "expected at least one answer with unique local prefixes"
    pure (sources, answers)
  if cases.isEmpty then
    throw "expected at least one transfer case"
  let mut checked := 0
  for ((sources, answers), index) in cases.zipIdx do
    for answer in answers do
      let predicted := TransferChoice.sourceFor sources answer.localPrefix
      let expectedId := predicted.map TransferChoice.Source.id
      let expectedPrefix := predicted.map TransferChoice.Source.endBlock
      if expectedId != answer.selected || expectedPrefix != answer.prefixBlocks then
        return ⟨.rejected, "transfer_source_mismatch", [
          ("case", toJson index), ("localPrefix", toJson answer.localPrefix),
          ("predictedId", toJson expectedId), ("observedId", toJson answer.selected),
          ("predictedPrefixBlocks", toJson expectedPrefix),
          ("observedPrefixBlocks", toJson answer.prefixBlocks)], none⟩
      checked := checked + 1
  return ⟨.accepted, "transfer_sources_match", [
    ("cases", toJson cases.length), ("checked", toJson checked)], none⟩

def checkTransferArtifact (json : Json) : Verdict :=
  match checkTransferCases json with
  | .ok verdict => verdict
  | .error message => invalidInput message

private structure ProjectionObservation where
  workerRank : Projection.WorkerRank
  blocks : Projection.Blocks

private structure ProjectionCase where
  registeredRanks : List Projection.WorkerRank
  activePrompts : List Projection.ActivePrompt
  query : Option (List Nat)
  projections : List ProjectionObservation

private def decodeProjectionRank (json : Json) : Except String Projection.WorkerRank := do
  let workerRank : Projection.WorkerRank := ⟨← field json "workerId", ← field json "rank"⟩
  unless workerRank.workerId < 2 ^ 64 do
    throw "workerId must fit in an unsigned 64-bit integer"
  unless workerRank.rank < 2 ^ 32 do
    throw "rank must fit in an unsigned 32-bit integer"
  pure workerRank

private def validateProjectionSequence (key : String) (hashes : List Nat) : Except String Unit := do
  unless hashes.all (· < 2 ^ 64) do
    throw s!"{key}: expected unsigned 64-bit sequence hashes"

private def decodeProjectionCase (json : Json) : Except String ProjectionCase := do
  let registeredRanks ← rows json "registeredRanks" decodeProjectionRank
  let registered := Std.HashSet.ofList registeredRanks
  unless registered.size == registeredRanks.length do
    throw "registeredRanks contains a duplicate worker rank"
  let activePrompts ← rows json "activePrompts" fun value => do
    let workerRank ← decodeProjectionRank value
    unless registered.contains workerRank do
      throw "expected a registered worker rank"
    let sequence ← field value "sequence"
    validateProjectionSequence "sequence" sequence
    pure (⟨workerRank, sequence⟩ : Projection.ActivePrompt)
  let query ← field json "query"
  validateProjectionSequence "query" (query.getD [])
  let projections ← rows json "projections" fun value => do
    let workerRank ← decodeProjectionRank value
    let blocks : Projection.Blocks := ⟨← field value "overlapBlocks", ← field value "additionalActiveBlocks"⟩
    pure (⟨workerRank, blocks⟩ : ProjectionObservation)
  pure ⟨registeredRanks, activePrompts, query, projections⟩

private def projectionRankDetails (index : Nat) (workerRank : Projection.WorkerRank) : List (String × Json) :=
  [("case", toJson index), ("workerId", toJson workerRank.workerId), ("rank", toJson workerRank.rank)]

private def projectionBlocksJson (blocks : Projection.Blocks) : Json :=
  Json.mkObj [
    ("overlapBlocks", toJson blocks.overlapBlocks), ("additionalActiveBlocks", toJson blocks.additionalActiveBlocks)]

private def checkProjectionCases (json : Json) : Except String Verdict := do
  header json "slot-tracker-projections"
  let cases ← rows json "cases" decodeProjectionCase
  if cases.isEmpty then
    throw "expected at least one projection case"
  let mut checked := 0
  for (observation, index) in cases.zipIdx do
    let registered := Std.HashSet.ofList observation.registeredRanks
    let mut seen : Std.HashSet Projection.WorkerRank := {}
    for actual in observation.projections do
      let workerRank := actual.workerRank
      let details := projectionRankDetails index workerRank
      unless registered.contains workerRank do
        return ⟨.rejected, "unexpected_projection_rank", details, none⟩
      if seen.contains workerRank then
        return ⟨.rejected, "duplicate_projection_rank", details, none⟩
      seen := seen.insert workerRank
      let expected := Projection.project observation.activePrompts workerRank observation.query
      if actual.blocks != expected then
        return ⟨.rejected, "projection_blocks_mismatch", details ++ [
          ("expected", projectionBlocksJson expected), ("observed", projectionBlocksJson actual.blocks)], none⟩
      checked := checked + 1
    if let some missing := observation.registeredRanks.find? (fun workerRank => !seen.contains workerRank) then
      return ⟨.rejected, "missing_projection_rank", projectionRankDetails index missing, none⟩
  return ⟨.accepted, "slot_tracker_projections_match", [
    ("cases", toJson cases.length), ("checked", toJson checked)], none⟩

def checkProjectionArtifact (json : Json) : Verdict :=
  match checkProjectionCases json with
  | .ok verdict => verdict
  | .error message => invalidInput message

private structure TraceRow (α : Type) where
  sequence : Nat
  observation : α

private def decodeLeaseRow (json : Json) : Except String (TraceRow Lease.Observation) := do
  let sequence ← field json "sequence"
  let kind : String ← field json "event"
  let attempt ← field json "attempt"
  let event ← match kind with
    | "book" => pure (Lease.Event.book attempt)
    | "progress" => pure (.progress attempt)
    | "reap" => pure (.reap attempt)
    | "claim" => pure (.claim attempt)
    | "applyRelease" => pure (.applyRelease attempt)
    | "retryReleaseAcknowledged" => pure (.retryReleaseAcknowledged attempt)
    | _ => throw s!"unknown lease event {kind}"
  let bookingAfter ← field json "bookingAfter"
  pure ⟨sequence, ⟨event, bookingAfter⟩⟩

private def replayTrace (json : Json) (kind : String) (decode : Json → Except String (TraceRow α))
    (verify : List α → List (String × Json) → Verdict) : Except String Verdict := do
  header json kind
  let capture : Json ← field json "capture"
  let source ← nonemptyField capture "source"
  let revision ← nonemptyField capture "revision"
  let initialState : String ← field capture "initialState"
  unless initialState == "empty" do
    throw s!"{kind} schema 1 requires initialState=empty"
  let complete : Bool ← field capture "complete"
  let key : Json ← field json "key"
  let requestId ← nonemptyField key "requestId"
  let workerId : Nat ← field key "workerId"
  let rank : Nat ← field key "rank"
  let provenance ← match capture.getObjVal? "trackedChanges" with
    | .ok _ => do
      let changed : Bool ← field capture "trackedChanges"
      pure [("trackedChanges", toJson changed)]
    | .error _ => pure []
  let details := [
    ("kind", toJson kind), ("source", toJson source), ("revision", toJson revision),
    ("requestId", toJson requestId), ("workerId", toJson workerId), ("rank", toJson rank)] ++ provenance
  if !complete then
    return ⟨.inconclusive, "capture_incomplete", details, none⟩
  let expectedEvents : Option Nat ← match capture.getObjVal? "expectedEvents" with
    | .ok _ => (field capture "expectedEvents").map some
    | .error _ => pure none
  let records ← rows json "events" decode
  if let some expected := expectedEvents then
    if records.length != expected then
      return ⟨.inconclusive, "event_count_mismatch", details ++ [
        ("expectedEvents", toJson expected), ("recordedEvents", toJson records.length)], none⟩
  if records.isEmpty then
    return ⟨.inconclusive, "empty_trace", details, none⟩
  if let some (row, expected) := records.zipIdx.find? (fun (row, index) => row.sequence != index) then
    return ⟨.inconclusive, "noncontiguous_sequence", details ++ [
      ("expectedSequence", toJson expected), ("observedSequence", toJson row.sequence)], none⟩
  return verify (records.map TraceRow.observation) details

private def verifyLease (records : List Lease.Observation) (details : List (String × Json)) : Verdict :=
  match Lease.checkObservations .fixed records with
  | .ok state =>
    ⟨.accepted, "trace_conforms", details ++ [
      ("eventsChecked", toJson records.length), ("finalBooking", toJson state.booking)], none⟩
  | .error (.rejectedEvent index) =>
    ⟨.rejected, "event_rejected", details ++ [("sequence", toJson index)], none⟩
  | .error (.bookingMismatch index predicted observed) =>
    ⟨.rejected, "booking_mismatch", details ++ [
      ("sequence", toJson index), ("predictedBooking", toJson predicted),
      ("observedBooking", toJson observed)], none⟩

private def decodeExpiryRow (json : Json) : Except String (TraceRow Expiry.Observation) := do
  let sequence ← field json "sequence"
  let kind : String ← field json "event"
  let attempt ← field json "attempt"
  let event ← match kind with
    | "book" => pure (Expiry.Event.book attempt)
    | "expireLocal" => pure (.expireLocal attempt)
    | "free" => pure (.free attempt)
    | _ => throw s!"unknown expiry event {kind}"
  let label : String ← field json "outcome"
  let outcome ← match label with
    | "applied" => pure Expiry.Mutation.applied
    | "no_change" => pure Expiry.Mutation.noChange
    | _ => throw s!"unknown expiry outcome {label}"
  return ⟨sequence, ⟨event, ⟨← field json "bookingAfter", outcome, ← field json "publishedFreeCount"⟩⟩⟩

private def snapshotJson (snapshot : Expiry.Snapshot) : Json :=
  Json.mkObj [("booking", toJson snapshot.booking), ("publishedFreeCount", toJson snapshot.publishedFreeCount),
    ("outcome", toJson (match snapshot.outcome with | .applied => "applied" | .noChange => "no_change"))]

private def verifyExpiry (records : List Expiry.Observation) (details : List (String × Json)) : Verdict :=
  match Trace.check Expiry.protocol records {} with
  | .ok state =>
    ⟨.accepted, "trace_conforms", details ++ [
      ("eventsChecked", toJson records.length), ("finalBooking", toJson state.booking),
      ("publishedFreeCount", toJson state.publishedFreeCount)], none⟩
  | .error (.rejectedEvent index) =>
    ⟨.rejected, "event_rejected", details ++ [("sequence", toJson index)], none⟩
  | .error (.mismatch index predicted observed) =>
    ⟨.rejected, "expiry_snapshot_mismatch", details ++ [
      ("sequence", toJson index), ("predicted", snapshotJson predicted), ("observed", snapshotJson observed)], none⟩

private def decodeRoutedExpiryRow (json : Json) : Except String (TraceRow RoutedLifecycle.Observation) := do
  let row ← decodeExpiryRow json
  let worker ← field json "workerId"
  let bookingWorker ← field json "bookingWorkerAfter"
  let freeWorkers ← field json "publishedFreeWorkers"
  let activeCounts ← field json "activeWorkerCounts"
  let snapshot := row.observation.snapshot
  return ⟨row.sequence, ⟨⟨worker, row.observation.event⟩,
    ⟨snapshot.booking, bookingWorker, snapshot.outcome, freeWorkers, activeCounts⟩⟩⟩

private def verifyRoutedExpiry (records : List RoutedLifecycle.Observation) (details : List (String × Json)) : Verdict :=
  match Trace.check RoutedLifecycle.protocol records {} with
  | .ok state =>
    ⟨.accepted, "routed_lifecycle_conforms", details ++ [
      ("eventsChecked", toJson records.length), ("finalState", RoutedLifecycle.snapshotJson (RoutedLifecycle.observe state))], none⟩
  | .error (.rejectedEvent index) =>
    ⟨.rejected, "event_rejected", details ++ [("sequence", toJson index)], none⟩
  | .error (.mismatch index predicted observed) =>
    ⟨.rejected, "routed_lifecycle_snapshot_mismatch", details ++ [
      ("sequence", toJson index), ("predicted", RoutedLifecycle.snapshotJson predicted),
      ("observed", RoutedLifecycle.snapshotJson observed)], none⟩

private def replayArtifact (json : Json) : Except String Verdict := do
  let kind : String ← field json "kind"
  match kind with
  | "router-lease" => replayTrace json kind decodeLeaseRow verifyLease
  | "router-expiry" => replayTrace json kind decodeExpiryRow verifyExpiry
  | "router-expiry-routed" => replayTrace json kind decodeRoutedExpiryRow verifyRoutedExpiry
  | _ => throw s!"unsupported trace kind {kind}"

def checkTraceArtifact (json : Json) : Verdict :=
  match replayArtifact json with
  | .ok verdict => verdict
  | .error message => invalidInput message

/-- JSONL batches retain every line's verdict so one bad capture cannot hide the others. -/
def checkTraceBatch (input : String) : Verdict := Id.run do
  if input.toList.all Char.isWhitespace then
    return invalidInput "expected at least one trace"
  let lines := input.splitOn "\n"
  let lines := if input.endsWith "\n" then lines.dropLast else lines
  let results := lines.zipIdx.map fun (line, index) =>
    (index + 1, match Json.parse line with
      | .ok artifact => checkTraceArtifact artifact
      | .error message => invalidInput message)
  let count := fun label => (results.filter (fun (_, verdict) => verdict.status.label == label)).length
  let accepted := count "accepted"
  let rejected := count "rejected"
  let invalid := count "invalid_input"
  let inconclusive := count "inconclusive"
  let status := if invalid > 0 then Status.invalidInput else if rejected > 0 then .rejected
    else if inconclusive > 0 then .inconclusive else .accepted
  return ⟨status, "batch_checked", [
    ("counts", Json.mkObj [("accepted", toJson accepted), ("rejected", toJson rejected),
      ("invalid_input", toJson invalid), ("inconclusive", toJson inconclusive)]),
    ("results", Json.arr ((results.map fun (line, verdict) =>
      Json.mkObj [("line", toJson line), ("verdict", verdict.json)]).toArray))], none⟩

def checkLeaseArtifact (json : Json) : Verdict :=
  match replayTrace json "router-lease" decodeLeaseRow verifyLease with
  | .ok verdict => verdict
  | .error message => invalidInput message

private def decodeArrival (json : Json) : Except String (Nat × Nat) := do
  return (← field json "request", ← field json "arrival")

private def decodeJob (json : Json) : Except String Pipeline.ScheduledRequest := do
  let worker : Nat ← field json "decodeWorker"
  if within : worker < 2 then
    return ⟨← field json "request", ← field json "arrival", ← field json "prefill",
      ← field json "transfer", ← field json "decode", ⟨worker, within⟩⟩
  else
    throw "decodeWorker: expected 0 or 1"

private def decodeSchedule (candidate : Json) : Except String (List Pipeline.ScheduledRequest) := do
  header candidate "pipeline-schedule"
  rows candidate "jobs" decodeJob

private def firstConflict (jobs : List α) (violates : α → α → Bool) : Option (α × α) :=
  match jobs with
  | [] => none
  | job :: rest => match rest.find? (violates job) with
    | some other => some (job, other)
    | none => firstConflict rest violates

private def explainConflicts (jobs : List α) (request : α → Nat)
    (checks : List (String × (α → α → Bool))) : List (String × Json) := Id.run do
  for (label, violates) in checks do
    if let some (a, b) := firstConflict jobs violates then
      return [("constraint", toJson label), ("requests", toJson [request a, request b])]
  return []

private def explainSchedule (workload : List (Nat × Nat)) (horizon : Nat)
    (jobs : List Pipeline.ScheduledRequest) : List (String × Json) := Id.run do
  if let some job := jobs.find? (fun job => !decide ((job.request, job.arrival) ∈ workload)) then
    return [("constraint", toJson "workload_membership"), ("request", toJson job.request)]
  if let some job := jobs.find? (fun job => !decide (Pipeline.OnTime horizon job)) then
    return [("constraint", toJson "stage_timing"), ("request", toJson job.request)]
  return explainConflicts jobs Pipeline.ScheduledRequest.request [
    ("duplicate_request", fun a b => a.request == b.request),
    ("prefill_order_or_overlap", fun a b => decide (b.prefill ≤ a.prefill)),
    ("transfer_overlap", fun a b => a.transfer == b.transfer),
    ("decode_overlap", fun a b => !decide (Pipeline.DecodeDisjoint a b))]

private def scoreSchedule (challenge : Json) (candidate : Except String Json) : Except String Verdict := do
  header challenge "pipeline-workload"
  let workloadId ← nonemptyField challenge "workloadId"
  let horizon ← field challenge "horizon"
  let target ← field challenge "minCompletions"
  let workload ← rows challenge "arrivals" decodeArrival
  unless (workload.map Prod.fst).Nodup do
    throw "arrivals: duplicate request IDs"
  if target > min workload.length (horizon - 3) then
    throw "minCompletions exceeds the workload size or the model's upper bound"
  let details := [
    ("workloadId", toJson workloadId), ("model", toJson "unit-pipeline-v1"),
    ("horizon", toJson horizon), ("minCompletions", toJson target),
    ("upperBound", toJson (horizon - 3))]
  match candidate >>= decodeSchedule with
  | .error message =>
    return ⟨.rejected, "invalid_candidate", details ++ [("message", toJson message)], some 0⟩
  | .ok jobs =>
    if Pipeline.qualifies workload horizon target jobs then
      return ⟨.accepted, "schedule_qualifies", details ++ [("completions", toJson jobs.length)], some 1⟩
    if decide (Pipeline.Feasible workload horizon jobs) then
      return ⟨.rejected, "below_target", details ++ [("completions", toJson jobs.length)], some 0⟩
    return ⟨.rejected, "schedule_infeasible", details ++ explainSchedule workload horizon jobs, some 0⟩

private def decodeEnvelopeJob (json : Json) : Except String Envelope.Job := do
  return ⟨← field json "request", ← field json "arrival", ← field json "prefill",
    ← field json "transfer", ← field json "decode", ← field json "decodeWorker"⟩

private def explainEnvelope (offered : List (Nat × Nat)) (profile : Envelope.Profile)
    (jobs : List Envelope.Job) : List (String × Json) := Id.run do
  if let some job := jobs.find? (fun job => !decide ((job.request, job.arrival) ∈ offered)) then
    return [("constraint", toJson "workload_membership"), ("request", toJson job.request)]
  if let some job := jobs.find? (fun job => decide (profile.decodeWorkers ≤ job.decodeWorker)) then
    return [("constraint", toJson "decode_worker"), ("request", toJson job.request)]
  if let some job := jobs.find? (fun job => !decide (Envelope.OnTime profile job)) then
    return [("constraint", toJson "stage_timing"), ("request", toJson job.request)]
  return explainConflicts jobs Envelope.Job.request [
    ("duplicate_request", fun a b => a.request == b.request),
    ("prefill_overlap", fun a b => a.prefill == b.prefill),
    ("transfer_overlap", fun a b => profile.handoffSlots != 0 &&
      !decide (a.transfer + profile.handoffSlots ≤ b.transfer ∨ b.transfer + profile.handoffSlots ≤ a.transfer)),
    ("decode_overlap", fun a b => a.decodeWorker == b.decodeWorker &&
      !decide (a.decode + profile.decodeSlots ≤ b.decode ∨ b.decode + profile.decodeSlots ≤ a.decode))]

private def scoreEnvelope (challenge : Json) (candidate : Except String Json) : Except String Verdict := do
  header challenge "pipeline-envelope-workload"
  let workloadId ← nonemptyField challenge "workloadId"
  let profile : Envelope.Profile := ⟨← field challenge "horizon", ← field challenge "handoffSlots",
    ← field challenge "decodeSlots", ← field challenge "decodeWorkers"⟩
  if profile.decodeSlots == 0 || profile.decodeWorkers == 0 then
    throw "decodeSlots and decodeWorkers must be positive"
  let target : Nat ← field challenge "minCompletions"
  let offered ← rows challenge "arrivals" decodeArrival
  unless (offered.map Prod.fst).Nodup do
    throw "arrivals: duplicate request IDs"
  let cap := Envelope.upperBound offered profile
  if target > cap then
    throw "minCompletions exceeds the model's upper bound"
  let bounds := [("offered", offered.length), ("prefill", Envelope.prefillCap profile),
    ("decode", Envelope.decodeCap profile)] ++
    (if profile.handoffSlots == 0 then [] else [("handoff", Envelope.handoffCap profile)])
  let details := [("workloadId", toJson workloadId), ("model", toJson "pipeline-envelope-v1"),
    ("horizon", toJson profile.horizon), ("minCompletions", toJson target), ("upperBound", toJson cap),
    ("handoffSlots", toJson profile.handoffSlots), ("decodeSlots", toJson profile.decodeSlots),
    ("decodeWorkers", toJson profile.decodeWorkers),
    ("bounds", Json.mkObj (bounds.map fun (name, value) => (name, toJson value))),
    ("limitingBounds", toJson ((bounds.filter fun (_, value) => value == cap).map Prod.fst))]
  let decoded := candidate >>= fun json => do
    header json "pipeline-schedule"
    rows json "jobs" decodeEnvelopeJob
  match decoded with
  | .error message =>
    return ⟨.rejected, "invalid_candidate", details ++ [("message", toJson message)], some 0⟩
  | .ok jobs =>
    if decide (Envelope.Feasible offered profile jobs) then
      let details := details ++ [("completions", toJson jobs.length), ("boundTight", toJson (jobs.length == cap))]
      if jobs.length ≥ target then
        return ⟨.accepted, "schedule_qualifies", details, some 1⟩
      return ⟨.rejected, "below_target", details, some 0⟩
    return ⟨.rejected, "schedule_infeasible", details ++ explainEnvelope offered profile jobs, some 0⟩

def checkScheduleArtifacts (challenge : Json) (candidate : Except String Json) : Verdict :=
  let verdict := do
    let kind : String ← field challenge "kind"
    if kind == "pipeline-envelope-workload" then scoreEnvelope challenge candidate
    else scoreSchedule challenge candidate
  match verdict with
  | .ok verdict => verdict
  | .error message => invalidInput message

end DynamoVerification.Artifact
