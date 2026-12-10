import Lean.Data.Json
import DynamoVerification.RouteCalibration

namespace DynamoVerification.PrefillReuseShadow

open Lean

inductive StoreLookupEvidence where
  | checkedMiss
  | hit (tokens : Nat)
  | unavailable

def StoreLookupEvidence.legacyHitLength : StoreLookupEvidence → Nat
  | .checkedMiss | .unavailable => 0
  | .hit tokens => tokens

def StoreLookupEvidence.confirmsMiss : StoreLookupEvidence → Bool
  | .checkedMiss => true
  | _ => false

/-- A length-only observer cannot distinguish an observed miss from lookup failure. -/
theorem noSoundAndCompleteLegacyMissClassifier :
    ¬ ∃ classify : Nat → Bool, ∀ evidence : StoreLookupEvidence,
      classify evidence.legacyHitLength = evidence.confirmsMiss := by
  rintro ⟨classify, correct⟩
  have miss := correct .checkedMiss
  have unavailable := correct .unavailable
  simp [StoreLookupEvidence.legacyHitLength, StoreLookupEvidence.confirmsMiss] at miss unavailable
  simp [miss] at unavailable

structure StoreLookup where
  outcome : String
  hitTokens : Nat
  deriving FromJson

def StoreLookup.valid (lookup : StoreLookup) (promptTokens : Nat) : Bool :=
  lookup.hitTokens ≤ promptTokens &&
  match lookup.outcome with
  | "checked_miss" | "skipped" | "lease_lost" => lookup.hitTokens == 0
  | "checked_hit" => lookup.hitTokens > 0
  | "unavailable" => true
  | _ => false

def StoreLookup.checkedMiss (lookup : StoreLookup) : Bool :=
  lookup.outcome == "checked_miss" && lookup.hitTokens == 0

structure TimingSpan where
  kind : String
  startNs : Nat
  endNs : Nat
  deriving FromJson

def TimingSpan.elapsedNs (span : TimingSpan) : Nat := span.endNs - span.startNs

private def spansValid (scheduledNs : Nat) (previousNs : Nat) : List TimingSpan → Bool
  | [] => true
  | span :: rest =>
      (span.kind == "localLookup" || span.kind == "externalLookup" || span.kind == "remotePending") &&
      previousNs ≤ span.startNs && span.startNs ≤ span.endNs && span.endNs ≤ scheduledNs &&
      spansValid scheduledNs span.endNs rest

structure StoreLookupTiming where
  submittedNs : Nat
  startedNs : Nat
  returnedNs : Nat
  observedNs : Nat
  consumedNs : Nat
  deriving FromJson

def StoreLookupTiming.valid (lookup : StoreLookupTiming) (createdNs scheduledNs : Nat) : Bool :=
  createdNs ≤ lookup.submittedNs && lookup.submittedNs ≤ lookup.startedNs &&
  lookup.startedNs ≤ lookup.returnedNs && lookup.returnedNs ≤ lookup.observedNs &&
  lookup.observedNs ≤ lookup.consumedNs && lookup.consumedNs ≤ scheduledNs

theorem StoreLookupTiming.elapsedBreakdown (lookup : StoreLookupTiming) (createdNs scheduledNs : Nat)
    (checked : lookup.valid createdNs scheduledNs = true) :
    (lookup.startedNs - lookup.submittedNs) + (lookup.returnedNs - lookup.startedNs) +
      (lookup.observedNs - lookup.returnedNs) + (lookup.consumedNs - lookup.observedNs) =
      lookup.consumedNs - lookup.submittedNs := by
  simp only [StoreLookupTiming.valid, Bool.and_eq_true_iff, decide_eq_true_eq] at checked
  obtain ⟨⟨⟨⟨⟨_, queue⟩, operation⟩, observation⟩, consume⟩, _⟩ := checked
  omega

structure PendingGateSample where
  observedNs : Nat
  reason : String
  activeCount : Nat
  activeLimit : Nat
  tokenBudget : Int
  inputBudget : Int
  draftSlots : Nat
  undrainedOutput : Bool
  priorLoadReportPending : Bool
  loraLimit : Bool
  deriving FromJson

private def PendingGateSample.noComputeBudget (s : PendingGateSample) : Bool :=
  s.activeLimit ≤ s.activeCount || s.tokenBudget ≤ 0 || s.inputBudget ≤ (s.draftSlots : Int)

def PendingGateSample.classify (s : PendingGateSample) : String :=
  if s.noComputeBudget then "no_compute_budget"
  else if s.undrainedOutput then "undrained_output"
  else if s.priorLoadReportPending then "prior_load_report_pending"
  else if s.loraLimit then "lora_limit"
  else "initial_gates_clear"

theorem PendingGateSample.clearHasComputeBudget (s : PendingGateSample)
    (clear : s.classify = "initial_gates_clear") :
    s.activeCount < s.activeLimit ∧ 0 < s.tokenBudget ∧ (s.draftSlots : Int) < s.inputBudget := by
  have budget : s.noComputeBudget = false := by
    cases h : s.noComputeBudget
    · rfl
    · simp [classify, h] at clear
  simp only [noComputeBudget, Bool.or_eq_false_iff, decide_eq_false_iff_not] at budget
  omega

private def validPendingGates (samples : List PendingGateSample) (spans : List TimingSpan) : Bool :=
  decide (samples.map (·.reason)).Nodup &&
  (samples.zip samples.tail).all (fun (a, b) => a.observedNs ≤ b.observedNs) &&
  samples.all (fun s =>
    s.reason == s.classify && spans.any (fun span =>
      span.kind == "remotePending" && span.startNs ≤ s.observedNs && s.observedNs ≤ span.endNs))

structure StageTiming where
  createdNs : Nat
  enqueuedNs : Nat
  consideredNs : Nat
  scheduledNs : Nat
  spans : List TimingSpan
  storeLookupTiming : Option StoreLookupTiming
  pendingGates : Option (List PendingGateSample)
  schedulerClock : Option String
  deriving FromJson

def StageTiming.valid (timing : StageTiming) : Bool :=
  timing.createdNs ≤ timing.enqueuedNs && timing.enqueuedNs ≤ timing.consideredNs &&
  timing.consideredNs ≤ timing.scheduledNs && timing.spans.length ≤ 64 &&
  timing.storeLookupTiming.all (·.valid timing.createdNs timing.scheduledNs) &&
  timing.pendingGates.all (validPendingGates · timing.spans) &&
  timing.schedulerClock.all RouteCalibration.isDigest &&
  spansValid timing.scheduledNs timing.consideredNs timing.spans

def StageTiming.totalFor (timing : StageTiming) (kind : String) : Nat :=
  ((timing.spans.filter (·.kind == kind)).map TimingSpan.elapsedNs).sum

private theorem orderedSpansFit (scheduledNs previousNs : Nat) (spans : List TimingSpan)
    (ordered : spansValid scheduledNs previousNs spans = true) :
    (spans.map TimingSpan.elapsedNs).sum ≤ scheduledNs - previousNs := by
  induction spans generalizing previousNs with
  | nil => simp
  | cons span rest ih =>
      simp only [spansValid, Bool.and_eq_true_iff, decide_eq_true_eq] at ordered
      obtain ⟨⟨⟨⟨_, startsAfter⟩, nonnegative⟩, endsBefore⟩, restOrdered⟩ := ordered
      have restBound := ih span.endNs restOrdered
      simp only [List.map_cons, List.sum_cons, TimingSpan.elapsedNs]
      omega

theorem StageTiming.spanBudget (timing : StageTiming) (checked : timing.valid = true) :
    (timing.spans.map TimingSpan.elapsedNs).sum ≤ timing.scheduledNs - timing.consideredNs :=
  orderedSpansFit _ _ _ (Bool.and_eq_true_iff.mp checked).2

private def StageTiming.singleRemoteWait (timing : StageTiming) : Option TimingSpan :=
  match timing.spans.filter (·.kind == "remotePending") with
  | [span] => some span
  | _ => none

structure WorkerStoreLoad where
  index : Nat
  clock : Option String
  submittedNs : Nat
  startedNs : Nat
  returnedNs : Nat
  keys : Nat
  deriving FromJson

structure StoreTransfers where
  expectedWorkers : Nat
  loads : List WorkerStoreLoad
  deriving FromJson

private def StoreTransfers.complete (capture : StoreTransfers) : Bool :=
  capture.expectedWorkers == capture.loads.length && capture.loads.any (·.keys > 0)

private def StoreTransfers.valid (capture : StoreTransfers) (timing : StageTiming) : Bool :=
  0 < capture.expectedWorkers && decide (capture.loads.map (·.index)).Nodup &&
  capture.loads.all (fun load =>
    load.index < capture.expectedWorkers && load.clock.all RouteCalibration.isDigest &&
    load.submittedNs ≤ load.startedNs && load.startedNs ≤ load.returnedNs &&
    (timing.singleRemoteWait.all fun wait =>
      if timing.schedulerClock.isSome && load.clock == timing.schedulerClock
      then wait.startNs ≤ load.submittedNs && load.returnedNs ≤ wait.endNs
      else true))

private def StoreTransfers.localDeliveryNs (capture : StoreTransfers) (timing : StageTiming) : Option Nat := do
  if !capture.complete || timing.schedulerClock.isNone ||
      !capture.loads.all (fun load => load.clock == timing.schedulerClock) then none
  else
    let wait ← timing.singleRemoteWait
    let last := capture.loads.foldl (fun last load => max last load.returnedNs) 0
    some (wait.endNs - last)

theorem StoreTransfers.otherClockPreventsDelivery (capture : StoreTransfers) (timing : StageTiming)
    (load : WorkerStoreLoad) (member : load ∈ capture.loads)
    (different : load.clock ≠ timing.schedulerClock) :
    capture.localDeliveryNs timing = none := by
  have unequal : capture.loads.all (fun worker => worker.clock == timing.schedulerClock) = false := by
    cases h : capture.loads.all (fun worker => worker.clock == timing.schedulerClock)
    · rfl
    · exact False.elim (different (beq_iff_eq.mp (List.all_eq_true.mp h load member)))
  simp [StoreTransfers.localDeliveryNs, unequal]

structure NativeReuse where
  localTokens : Nat
  externalTokens : Nat
  storeLookup : Option StoreLookup
  timing : Option StageTiming
  storeTransfers : Option StoreTransfers
  deriving FromJson

def NativeReuse.total (native : NativeReuse) : Nat := native.localTokens + native.externalTokens

def NativeReuse.zeroWithCheckedStoreMiss (native : NativeReuse) : Bool :=
  native.total == 0 && native.storeLookup.any StoreLookup.checkedMiss

theorem nativeZeroWithoutLookupIsUnconfirmed (native : NativeReuse) (missing : native.storeLookup = none) :
    native.zeroWithCheckedStoreMiss = false := by
  simp [NativeReuse.zeroWithCheckedStoreMiss, missing]

theorem unavailableStoreCannotConfirmMiss (lookup : StoreLookup) (unavailable : lookup.outcome = "unavailable") :
    lookup.checkedMiss = false := by
  simp [StoreLookup.checkedMiss, unavailable]

structure Row where
  offerId : String
  promptTokens : Nat
  routerSelectedTokens : Option Nat
  routerBestTokens : Option Nat
  workerReportedTokens : Option Nat
  native : Option NativeReuse
  deriving FromJson

def Row.valid (row : Row) : Bool :=
  !row.offerId.isEmpty && row.promptTokens > 0 &&
  row.native.all (fun native =>
    native.total ≤ row.promptTokens && native.storeLookup.all (·.valid row.promptTokens) &&
    native.timing.all StageTiming.valid &&
    native.storeTransfers.all (fun capture => native.timing.any capture.valid)) &&
  match row.routerSelectedTokens, row.routerBestTokens with
  | some selected, some best => selected ≤ best && best ≤ row.promptTokens
  | none, none => true
  | _, _ => false

/-- Both zeroes are required for corroboration after execution. This is not a pre-dispatch certificate. -/
def Row.corroboratedZero (row : Row) : Bool :=
  row.routerSelectedTokens == some 0 && row.native.any (fun native => native.total == 0)

theorem routerZeroWithoutNativeIsUnconfirmed (row : Row) (missing : row.native = none) :
    row.corroboratedZero = false := by
  simp [Row.corroboratedZero, missing]

def valid (rows : List Row) : Bool :=
  !rows.isEmpty && decide ((rows.map (·.offerId)).Nodup) && rows.all Row.valid

def Row.hasJoinedTiming (row : Row) : Bool :=
  row.routerSelectedTokens.isSome && row.native.any (·.timing.isSome)

private def p90 (sample : List Nat) : Json :=
  let sorted := sample.mergeSort
  toJson (sorted[(90 * sorted.length + 99) / 100 - 1]?)

private def storeTimingSummary (sample : List StageTiming) : List (String × Json) :=
  let inspections := sample.filterMap (fun t => t.storeLookupTiming.map (fun job => (job, t.consideredNs)))
  let jobs := inspections.map Prod.fst
  if jobs.isEmpty then []
  else [("storeLookupPipeline", Json.mkObj [
    ("timedLookups", toJson jobs.length),
    ("returnedByFirstConsideration", toJson (inspections.countP (fun (job, consideredNs) =>
      job.returnedNs ≤ consideredNs))),
    ("returnAfterFirstConsiderationP90Ns", p90 (inspections.map (fun (job, consideredNs) =>
      job.returnedNs - consideredNs))),
    ("executorQueueP90Ns", p90 (jobs.map fun job => job.startedNs - job.submittedNs)),
    ("clientOperationP90Ns", p90 (jobs.map fun job => job.returnedNs - job.startedNs)),
    ("returnToFirstObservedP90Ns", p90 (jobs.map fun job => job.observedNs - job.returnedNs)),
    ("firstObservedToConsumeP90Ns", p90 (jobs.map fun job => job.consumedNs - job.observedNs))])]

private def pendingGatesSummary (sample : List StageTiming) : List (String × Json) :=
  let byOffer := sample.filterMap (·.pendingGates)
  if byOffer.isEmpty then []
  else
    let reasons := ["no_compute_budget", "undrained_output", "prior_load_report_pending", "lora_limit",
      "initial_gates_clear"]
    let coverage := [("observerOffers", toJson byOffer.length),
      ("sampledOffers", toJson (byOffer.countP (!·.isEmpty)))]
    [("pendingQueueGates", Json.mkObj (coverage ++ reasons.map (fun reason =>
      (reason, toJson (byOffer.countP (fun samples => samples.any (·.reason == reason)))))))]

private def storeTransferSummary (natives : List NativeReuse) : List (String × Json) :=
  let captures := natives.filterMap fun native => do
    let timings ← native.timing
    let transfers ← native.storeTransfers
    return (transfers, timings)
  if captures.isEmpty then []
  else
    let loads := captures.flatMap (·.1.loads)
    let delivery := captures.filterMap (fun (transfer, timing) => transfer.localDeliveryNs timing)
    [("storeTransferTiming", Json.mkObj [
      ("offers", toJson captures.length), ("completeOffers", toJson (captures.countP (·.1.complete))),
      ("workerLoads", toJson loads.length), ("sameClockDeliveryOffers", toJson delivery.length),
      ("workerSubmitToReadStartP90Ns", p90 (loads.map fun l => l.startedNs - l.submittedNs)),
      ("workerReadStartToReturnP90Ns", p90 (loads.filterMap fun l =>
        if l.keys > 0 then some (l.returnedNs - l.startedNs) else none)),
      ("lastRankReturnToSchedulerP90Ns", p90 delivery)])]

private def timingSummary (natives : List NativeReuse) : Json :=
  let sample := natives.filterMap (·.timing)
  let stageP90 := fun (duration : StageTiming → Nat) => p90 (sample.map duration)
  Json.mkObj <| [
    ("nativeOffers", toJson natives.length),
    ("timedOffers", toJson sample.length),
    ("remotePendingOffers", toJson (sample.countP (fun t => t.spans.any (·.kind == "remotePending")))),
    ("createdToScheduleP90Ns", stageP90 (fun t => t.scheduledNs - t.createdNs)),
    ("createdToEnqueueP90Ns", stageP90 (fun t => t.enqueuedNs - t.createdNs)),
    ("enqueueToFirstConsiderationP90Ns", stageP90 (fun t => t.consideredNs - t.enqueuedNs)),
    ("firstConsiderationToScheduleP90Ns", stageP90 (fun t => t.scheduledNs - t.consideredNs)),
    ("localLookupP90Ns", stageP90 (·.totalFor "localLookup")),
    ("externalLookupP90Ns", stageP90 (·.totalFor "externalLookup")),
    ("remotePendingP90Ns", stageP90 (·.totalFor "remotePending")),
    ("otherAfterConsiderationP90Ns", stageP90 (fun t =>
      t.scheduledNs - t.consideredNs - (t.spans.map TimingSpan.elapsedNs).sum))] ++
    storeTimingSummary sample ++ pendingGatesSummary sample ++ storeTransferSummary natives

def summarize (rows : List Row) : List (String × Json) :=
  let routerZeros := rows.filter (fun row => row.routerSelectedTokens == some 0)
  let verified := rows.filter (fun row => row.native.isSome)
  let natives := rows.filterMap (·.native)
  [("checkedOffers", toJson rows.length),
   ("routerEstimateMissing", toJson (rows.countP (·.routerSelectedTokens.isNone))),
   ("nativeStatsPresent", toJson verified.length),
   ("routerZeroOffers", toJson routerZeros.length),
   ("routerZerosWithNativeZero", toJson (routerZeros.countP Row.corroboratedZero)),
   ("routerZerosWithNativeZeroAndCheckedStoreMiss", toJson (routerZeros.countP fun row =>
     row.native.any NativeReuse.zeroWithCheckedStoreMiss)),
   ("routerZerosWithNativeZeroWithoutCheckedStoreMiss", toJson (routerZeros.countP fun row =>
     row.native.any (fun native => native.total == 0 && !native.zeroWithCheckedStoreMiss))),
   ("routerZerosWithCheckedStoreHit", toJson (routerZeros.countP fun row =>
     row.native.any (fun native => native.storeLookup.any (fun lookup => lookup.outcome == "checked_hit")))),
   ("routerZerosWithoutNativeStats", toJson (routerZeros.countP (·.native.isNone))),
   ("routeZeroWorkerZeroWithoutNativeStats", toJson (routerZeros.countP fun row =>
     row.native.isNone && row.workerReportedTokens == some 0)),
   ("routerZerosWithNativeReuse", toJson (routerZeros.countP fun row =>
     row.native.any (fun native => native.total > 0))),
   ("routerZerosWithExternalReuse", toJson (routerZeros.countP fun row =>
     row.native.any (fun native => native.externalTokens > 0))),
   ("workerReportsMissing", toJson (rows.countP (·.workerReportedTokens.isNone))),
   ("wireReuseDisagreesWithNative", toJson (verified.countP fun row =>
     row.native.any (fun native => row.workerReportedTokens.any (· != native.total)))),
   ("joinedTimingOffers", toJson (rows.countP Row.hasJoinedTiming)),
   ("timingByReuse", Json.mkObj [
     ("cacheHit", timingSummary (natives.filter (·.total > 0))),
     ("checkedMiss", timingSummary (natives.filter NativeReuse.zeroWithCheckedStoreMiss)),
     ("unconfirmedZero", timingSummary (natives.filter (fun native =>
       native.total == 0 && !native.zeroWithCheckedStoreMiss)))])]

end DynamoVerification.PrefillReuseShadow
