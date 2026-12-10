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

structure LookupCapacity where
  poll : Nat
  observedNs : Nat
  running : Nat
  activeLimit : Nat
  tokenBudget : Int
  inputBudget : Int
  draftSlots : Nat
  stepLoads : Nat
  stepLoadLimit : Option Nat
  admitsInflight : Bool
  deriving FromJson

def LookupCapacity.computeBlocked (g : LookupCapacity) : Bool :=
  g.activeLimit ≤ g.running || g.tokenBudget ≤ 0 || g.inputBudget ≤ (g.draftSlots : Int)

def LookupCapacity.loadBlocked (g : LookupCapacity) : Bool :=
  !g.admitsInflight || g.stepLoadLimit.any (· ≤ g.stepLoads)

def LookupCapacity.blocksProgress (g : LookupCapacity) (asyncLoad : Bool) : Bool :=
  if asyncLoad then g.loadBlocked else g.computeBlocked

theorem LookupCapacity.bothBlocked (g : LookupCapacity) (compute : g.computeBlocked = true)
    (load : g.loadBlocked = true) (asyncLoad : Bool) : g.blocksProgress asyncLoad = true := by
  cases asyncLoad <;> simp [blocksProgress, compute, load]

private def LookupCapacity.blocksMode (gate : LookupCapacity) (mode : Option Bool) : Bool :=
  mode.elim (gate.computeBlocked && gate.loadBlocked) gate.blocksProgress

private def earliestLookupCapacity (stockConsumeNs : Nat) (mode : Option Bool) : List LookupCapacity → Nat
  | [] => stockConsumeNs
  | gate :: rest =>
    let later := earliestLookupCapacity stockConsumeNs mode rest
    if gate.blocksMode mode then later else min gate.observedNs later

/-- An examined poll open for the chosen mode is no earlier than the bound. -/
theorem earliestLookupCapacity_le_possiblePoll (stockConsumeNs : Nat) (mode : Option Bool)
    (samples : List LookupCapacity) (gate : LookupCapacity) (observed : gate ∈ samples)
    (canProgress : gate.blocksMode mode = false) :
    earliestLookupCapacity stockConsumeNs mode samples ≤ gate.observedNs := by
  induction samples with
  | nil => simp at observed
  | cons first rest ih =>
    rcases List.mem_cons.mp observed with same | later
    · subst first
      simp only [earliestLookupCapacity, canProgress, Bool.false_eq_true, if_false]
      exact Nat.min_le_left ..
    · have bound := ih later
      unfold earliestLookupCapacity
      split
      · exact bound
      · exact Nat.le_trans (Nat.min_le_right ..) bound

/-- Holding the admission mode fixed cannot expose an earlier poll than allowing both modes. -/
theorem earliestLookupCapacity_either_le_stockMode (stockConsumeNs : Nat) (asyncLoad : Bool)
    (samples : List LookupCapacity) :
    earliestLookupCapacity stockConsumeNs none samples ≤
      earliestLookupCapacity stockConsumeNs (some asyncLoad) samples := by
  induction samples with
  | nil => simp [earliestLookupCapacity]
  | cons gate rest ih =>
    cases both : gate.blocksMode none with
    | false =>
      cases chosen : gate.blocksMode (some asyncLoad) with
      | false =>
        simp only [earliestLookupCapacity, both, chosen, Bool.false_eq_true, if_false]
        exact Nat.le_min_of_le_of_le (Nat.min_le_left ..) (Nat.le_trans (Nat.min_le_right ..) ih)
      | true =>
        simp only [earliestLookupCapacity, both, chosen, Bool.false_eq_true, if_false, if_true]
        exact Nat.le_trans (Nat.min_le_right ..) ih
    | true =>
      have bothClosed : gate.computeBlocked = true ∧ gate.loadBlocked = true := by
        simpa [LookupCapacity.blocksMode] using both
      have chosen : gate.blocksMode (some asyncLoad) = true := by
        exact gate.bothBlocked bothClosed.1 bothClosed.2 asyncLoad
      simpa only [earliestLookupCapacity, both, chosen, if_true] using ih

structure LookupPending where
  firstNs : Nat
  lastNs : Nat
  polls : Nat
  gates : Option (List LookupCapacity)
  deriving FromJson

private def LookupPending.validGates (pending : LookupPending) (gates : List LookupCapacity) : Bool :=
  gates.length ≤ 8 &&
  gates.all (fun g => 0 < g.poll && g.poll ≤ pending.polls && pending.firstNs ≤ g.observedNs &&
    g.observedNs ≤ pending.lastNs && (g.poll != 1 || g.observedNs == pending.firstNs) &&
    (g.poll != pending.polls || g.observedNs == pending.lastNs) &&
    g.stepLoadLimit.all (0 < ·)) &&
  decide (gates.Pairwise fun earlier later => earlier.poll < later.poll ∧ earlier.observedNs ≤ later.observedNs)

structure LookupAdmission where
  observedNs : Nat
  loadAsync : Bool
  externalTokens : Nat
  deriving FromJson

structure StoreLookupTiming where
  submittedNs : Nat
  startedNs : Nat
  returnedNs : Nat
  observedNs : Nat
  consumedNs : Nat
  origin : Option String
  pending : Option LookupPending
  admission : Option LookupAdmission
  deriving FromJson

def StoreLookupTiming.valid (lookup : StoreLookupTiming) (createdNs scheduledNs : Nat) : Bool :=
  createdNs ≤ lookup.submittedNs && lookup.submittedNs ≤ lookup.startedNs &&
  lookup.startedNs ≤ lookup.returnedNs && lookup.returnedNs ≤ lookup.observedNs &&
  lookup.observedNs ≤ lookup.consumedNs && lookup.consumedNs ≤ scheduledNs &&
  lookup.origin.all (fun origin => origin == "prefetch" || origin == "admission") &&
  lookup.pending.all (fun pending => lookup.origin.isSome && pending.polls > 0 &&
    lookup.submittedNs ≤ pending.firstNs && pending.firstNs ≤ pending.lastNs && pending.lastNs ≤ lookup.observedNs &&
    pending.gates.all pending.validGates) &&
  lookup.admission.all (fun step => lookup.origin.isSome && lookup.consumedNs ≤ step.observedNs &&
    step.observedNs ≤ scheduledNs && (!step.loadAsync || 0 < step.externalTokens))

theorem StoreLookupTiming.elapsedBreakdown (lookup : StoreLookupTiming) (createdNs scheduledNs : Nat)
    (checked : lookup.valid createdNs scheduledNs = true) :
    (lookup.startedNs - lookup.submittedNs) + (lookup.returnedNs - lookup.startedNs) +
      (lookup.observedNs - lookup.returnedNs) + (lookup.consumedNs - lookup.observedNs) =
      lookup.consumedNs - lookup.submittedNs := by
  simp only [StoreLookupTiming.valid, Bool.and_eq_true_iff, decide_eq_true_eq] at checked
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨_, queue⟩, operation⟩, observation⟩, consume⟩, _⟩, _⟩, _⟩, _⟩ := checked
  omega

theorem StoreLookupTiming.pendingBreakdown (lookup : StoreLookupTiming) (first : Nat)
    (starts : lookup.startedNs ≤ lookup.returnedNs) (returns : lookup.returnedNs ≤ lookup.consumedNs)
    (pending : first ≤ lookup.consumedNs) :
    (lookup.startedNs - first) + (lookup.returnedNs - max lookup.startedNs first) +
      (lookup.consumedNs - max lookup.returnedNs first) = lookup.consumedNs - first := by
  by_cases beforeStart : first ≤ lookup.startedNs
  · rw [Nat.max_eq_left beforeStart, Nat.max_eq_left (Nat.le_trans beforeStart starts)]
    omega
  · rw [Nat.max_eq_right (by omega : lookup.startedNs ≤ first)]
    by_cases beforeReturn : first ≤ lookup.returnedNs
    · rw [Nat.max_eq_left beforeReturn]
      omega
    · rw [Nat.max_eq_right (by omega : lookup.returnedNs ≤ first)]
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

structure AllocationFingerprint where
  counts : List Nat
  slots : String
  generations : String
  deriving FromJson, BEq

private def AllocationFingerprint.valid (a : AllocationFingerprint) : Bool :=
  a.counts.any (· > 0) && RouteCalibration.isDigest a.slots && RouteCalibration.isDigest a.generations

structure DestinationObservation where
  reserved : AllocationFingerprint
  scheduled : Option AllocationFingerprint
  deriving FromJson

private def DestinationObservation.retained (d : DestinationObservation) : Bool :=
  d.scheduled == some d.reserved

private def DestinationObservation.valid (d : DestinationObservation) : Bool :=
  d.reserved.valid && d.scheduled.all (fun a => a.valid && a.counts == d.reserved.counts)

structure StageTiming where
  createdNs : Nat
  enqueuedNs : Nat
  consideredNs : Nat
  scheduledNs : Nat
  spans : List TimingSpan
  storeLookupTiming : Option StoreLookupTiming
  pendingGates : Option (List PendingGateSample)
  schedulerClock : Option String
  destination : Option DestinationObservation
  destinationAtResult : Option AllocationFingerprint
  completedNs : Option Nat
  deriving FromJson

def StageTiming.valid (timing : StageTiming) : Bool :=
  timing.createdNs ≤ timing.enqueuedNs && timing.enqueuedNs ≤ timing.consideredNs &&
  timing.consideredNs ≤ timing.scheduledNs && timing.spans.length ≤ 64 &&
  timing.storeLookupTiming.all (fun lookup => lookup.valid timing.createdNs timing.scheduledNs &&
    lookup.pending.all (fun pending => timing.consideredNs ≤ pending.firstNs)) &&
  timing.pendingGates.all (validPendingGates · timing.spans) &&
  timing.schedulerClock.all RouteCalibration.isDigest &&
  timing.destination.all DestinationObservation.valid &&
  timing.destinationAtResult.all (fun f => f.valid && timing.completedNs.isSome &&
    timing.destination.any (fun d => f.counts == d.reserved.counts)) &&
  timing.completedNs.all (fun endNs => timing.schedulerClock.isSome && timing.scheduledNs ≤ endNs &&
    timing.enqueuedNs < endNs) &&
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

structure StoreReference where
  offerId : String
  workerIndex : Nat
  deriving FromJson, BEq, Hashable

structure CausalStoreWitness where
  lower : StoreReference
  upper : StoreReference
  deriving FromJson

structure DeviceForwardBounds where
  streamStartEnqueuedNs : Nat
  streamStartSeenNs : Nat
  streamEndSeenNs : Nat
  deriving FromJson

def DeviceForwardBounds.valid (b : DeviceForwardBounds) (hostIssueNs : Nat) : Bool :=
  hostIssueNs ≤ b.streamStartEnqueuedNs && b.streamStartEnqueuedNs ≤ b.streamStartSeenNs &&
  b.streamStartSeenNs ≤ b.streamEndSeenNs

/-- An ordered CUDA-stream operation between the two markers is inside the host bracket. -/
theorem DeviceForwardBounds.encloses
    (b : DeviceForwardBounds) (startEvent operation endEvent : Nat)
    (recorded : b.streamStartEnqueuedNs ≤ startEvent)
    (afterBegin : startEvent ≤ operation) (beforeEnd : operation ≤ endEvent)
    (seenComplete : endEvent ≤ b.streamEndSeenNs) :
    b.streamStartEnqueuedNs ≤ operation ∧ operation ≤ b.streamEndSeenNs :=
  ⟨Nat.le_trans recorded afterBegin, Nat.le_trans beforeEnd seenComplete⟩

structure DestinationForward where
  installedSlots : String
  hostIssueNs : Nat
  mode : String
  scheduledTokens : Nat
  device : Option DeviceForwardBounds
  deriving FromJson

structure WorkerStoreLoad where
  index : Nat
  tpRank : Option Nat
  pid : Option Nat
  clock : Option String
  submittedNs : Nat
  startedNs : Nat
  returnedNs : Nat
  keys : Nat
  getBatches : Option Nat
  reportedNs : Option Nat
  readToken : Option String
  reportedReadToken : Option String
  causalWitness : Option CausalStoreWitness
  loadedSlots : Option String
  firstForward : Option DestinationForward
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
    load.getBatches.all (fun batches => 0 < batches && batches ≤ load.keys) &&
    load.readToken.all (fun token => RouteCalibration.isDigest token &&
      (load.reportedNs.isNone || load.reportedReadToken == some token)) &&
    load.reportedReadToken.all (fun token => load.reportedNs.isSome && load.readToken == some token) &&
    load.loadedSlots.all RouteCalibration.isDigest &&
    load.firstForward.all (fun f =>
      load.loadedSlots.isSome && RouteCalibration.isDigest f.installedSlots &&
      ["full", "eager", "piecewise", "ubatch"].contains f.mode && 0 < f.scheduledTokens &&
      load.returnedNs ≤ f.hostIssueNs &&
      f.device.all (fun b => load.clock.isSome && f.mode != "ubatch" && b.valid f.hostIssueNs) &&
      (timing.schedulerClock.isNone || timing.schedulerClock != load.clock || timing.scheduledNs ≤ f.hostIssueNs)) &&
    load.reportedNs.all (fun reported =>
      timing.schedulerClock.isSome && timing.singleRemoteWait.any (fun wait =>
        wait.startNs ≤ reported && reported ≤ wait.endNs &&
        (load.clock != timing.schedulerClock || load.returnedNs ≤ reported))) &&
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

/-- Message causality and monotone local clocks suffice, regardless of clock offset or rate. -/
theorem causalReturnBounds (mappedLow mappedReturn mappedHigh coordinatorLow coordinatorHigh : Nat)
    (precedes : coordinatorLow ≤ mappedLow) (follows : mappedHigh ≤ coordinatorHigh)
    (localLow : mappedLow ≤ mappedReturn) (localHigh : mappedReturn ≤ mappedHigh) :
    coordinatorLow ≤ mappedReturn ∧ mappedReturn ≤ coordinatorHigh :=
  ⟨Nat.le_trans precedes localLow, Nat.le_trans localHigh follows⟩

structure PrefixReplayDecision where
  contextTokens : Nat
  windowTokens : Nat
  hitTokens : Nat
  windowLoaded : Bool
  replayTokens : Nat
  samplingTokens : Nat
  remote : Bool
  loadFailed : Bool
  firstScheduledPosition : Nat
  scheduledTokens : Nat
  placeholderTokens : Option Nat
  deriving FromJson

def PrefixReplayDecision.valid (d : PrefixReplayDecision) (promptTokens : Nat) : Bool :=
  let replay := if d.windowLoaded then 0 else min d.windowTokens d.hitTokens
  let sampling := if d.remote && replay == 0 && d.hitTokens == d.contextTokens then 1 else 0
  let placeholders := d.placeholderTokens.getD 0
  d.contextTokens == promptTokens && 0 < d.contextTokens && d.hitTokens ≤ d.contextTokens &&
    (!d.loadFailed || (d.remote && !d.windowLoaded)) &&
    d.replayTokens == replay && d.samplingTokens == sampling &&
    d.firstScheduledPosition + replay + sampling == d.hitTokens && 0 < d.scheduledTokens &&
    (placeholders == 0 || (d.scheduledTokens == 1 + placeholders && d.firstScheduledPosition + 1 == promptTokens))

def PrefixReplayDecision.overlapTokens (d : PrefixReplayDecision) : Nat :=
  min (d.scheduledTokens - d.placeholderTokens.getD 0) (d.hitTokens - d.firstScheduledPosition)

theorem PrefixReplayDecision.overlapBound (d : PrefixReplayDecision) :
    d.overlapTokens ≤ d.scheduledTokens ∧ d.overlapTokens ≤ d.hitTokens - d.firstScheduledPosition := by
  exact ⟨Nat.le_trans (Nat.min_le_left _ _) (Nat.sub_le ..), Nat.min_le_right _ _⟩

structure PrefixForwardRank where
  tpRank : Nat
  dcpRank : Nat
  pid : Nat
  clock : String
  batchDigest : String
  mode : String
  firstScheduledPosition : Nat
  scheduledTokens : Nat
  batchTokens : Nat
  hostIssueNs : Nat
  streamStartEnqueuedNs : Nat
  streamStartSeenNs : Nat
  streamEndSeenNs : Nat
  installedStoreSlots : Option String
  promptTokens : Option Nat
  placeholderTokens : Option Nat
  deriving FromJson

private def PrefixForwardRank.validCheckpoint (rank : PrefixForwardRank) : Bool :=
  rank.tpRank < 8 && rank.dcpRank < 8 && 0 < rank.pid &&
    RouteCalibration.isDigest rank.clock && RouteCalibration.isDigest rank.batchDigest &&
    rank.installedStoreSlots.all RouteCalibration.isDigest &&
    (rank.mode == "eager" || rank.mode == "piecewise" || rank.mode == "full") &&
    0 < rank.scheduledTokens && rank.scheduledTokens ≤ rank.batchTokens &&
    (rank.placeholderTokens.getD 0 == 0 || rank.scheduledTokens == 1 + rank.placeholderTokens.getD 0) &&
    rank.hostIssueNs ≤ rank.streamStartEnqueuedNs && rank.streamStartEnqueuedNs ≤ rank.streamStartSeenNs &&
    rank.streamStartSeenNs ≤ rank.streamEndSeenNs

private def PrefixForwardRank.endsPrompt (rank : PrefixForwardRank) (promptTokens : Nat) : Bool :=
  rank.promptTokens == some promptTokens &&
    rank.firstScheduledPosition + (rank.scheduledTokens - rank.placeholderTokens.getD 0) == promptTokens

theorem PrefixForwardRank.checkedEndReachesPrompt (rank : PrefixForwardRank) (promptTokens : Nat)
    (checked : rank.endsPrompt promptTokens = true) :
    rank.firstScheduledPosition + (rank.scheduledTokens - rank.placeholderTokens.getD 0) = promptTokens := by
  exact beq_iff_eq.mp (Bool.and_eq_true_iff.mp checked).2

private def PrefixForwardRank.sameBatch (rank first : PrefixForwardRank) : Bool :=
  rank.batchDigest == first.batchDigest && rank.batchTokens == first.batchTokens && rank.mode == first.mode &&
  rank.firstScheduledPosition == first.firstScheduledPosition && rank.scheduledTokens == first.scheduledTokens &&
  rank.placeholderTokens.getD 0 == first.placeholderTokens.getD 0

private def forwardGroupValid (ranks : List PrefixForwardRank) : Bool :=
  (Std.HashSet.ofList (ranks.map (·.tpRank))).size == ranks.length &&
    (Std.HashSet.ofList (ranks.map (·.dcpRank))).size == ranks.length &&
    ranks.all (·.validCheckpoint) && ranks.head?.all (fun first => ranks.all (·.sameBatch first))

private def prefixForwardValid (ranks : List PrefixForwardRank) (decision : PrefixReplayDecision) : Bool :=
  forwardGroupValid ranks && ranks.head?.all (fun rank =>
    rank.firstScheduledPosition == decision.firstScheduledPosition && rank.scheduledTokens == decision.scheduledTokens &&
      rank.placeholderTokens.getD 0 == decision.placeholderTokens.getD 0)

private def PrefixForwardRank.followsFirst (last first : PrefixForwardRank) : Bool :=
  last.dcpRank == first.dcpRank && last.pid == first.pid && last.clock == first.clock &&
    (if last.firstScheduledPosition == first.firstScheduledPosition then
      last.sameBatch first && last.hostIssueNs == first.hostIssueNs &&
        last.streamStartEnqueuedNs == first.streamStartEnqueuedNs &&
        last.streamStartSeenNs == first.streamStartSeenNs && last.streamEndSeenNs == first.streamEndSeenNs
    else first.streamStartEnqueuedNs ≤ last.hostIssueNs)

structure DecodeNixlReturn where
  decodeAttempt : String
  decodeEngine : String
  prefillAttempt : String
  prefillEngine : String
  clock : String
  tpRank : Nat
  dcpRank : Nat
  pid : Nat
  returnedNs : Nat
  deriving FromJson

structure DecodeDeviceForward where
  decodeAttempt : String
  decodeEngine : String
  prefillAttempt : String
  prefillEngine : String
  clock : String
  tpRank : Nat
  dcpRank : Nat
  pid : Nat
  batch : String
  mode : String
  streamStartEnqueuedNs : Nat
  streamStartSeenNs : Nat
  streamEndSeenNs : Nat
  deriving FromJson

structure DecodeHandoff where
  decodeAttempt : String
  decodeEngine : String
  prefillAttempt : String
  prefillEngine : String
  clock : String
  pendingNs : Nat
  readyNs : Nat
  admittedNs : Nat
  firstResultNs : Nat
  externalTokens : Nat
  reportExpectedRanks : Option Nat
  workers : List DecodeNixlReturn
  deviceForwards : Option (List DecodeDeviceForward)
  deriving FromJson

private def DecodeDeviceForward.matches (gpu : DecodeDeviceForward) (rank : DecodeNixlReturn) : Bool :=
  gpu.decodeAttempt == rank.decodeAttempt && gpu.decodeEngine == rank.decodeEngine &&
    gpu.prefillAttempt == rank.prefillAttempt && gpu.prefillEngine == rank.prefillEngine &&
    gpu.clock == rank.clock && gpu.pid == rank.pid && gpu.tpRank == rank.tpRank && gpu.dcpRank == rank.dcpRank

private def DecodeHandoff.deviceValid (d : DecodeHandoff) (gpu : DecodeDeviceForward) (ttft : Option Nat) : Bool :=
  RouteCalibration.isDigest gpu.batch && ["eager", "full", "piecewise"].contains gpu.mode &&
    gpu.streamStartEnqueuedNs ≤ gpu.streamStartSeenNs && gpu.streamStartSeenNs ≤ gpu.streamEndSeenNs &&
    (gpu.clock != d.clock || (d.admittedNs ≤ gpu.streamStartEnqueuedNs && gpu.streamStartEnqueuedNs ≤ d.firstResultNs)) &&
    d.workers.any (fun rank => gpu.matches rank && rank.returnedNs ≤ gpu.streamStartEnqueuedNs &&
      ttft.all (fun elapsed => gpu.streamStartEnqueuedNs - rank.returnedNs ≤ elapsed))

def DecodeHandoff.valid (d : DecodeHandoff) (prefillAttempt : String) (ttft : Option Nat) : Bool :=
  [d.prefillAttempt, d.prefillEngine, d.decodeAttempt, d.decodeEngine, d.clock].all RouteCalibration.isDigest &&
    d.prefillAttempt == prefillAttempt && d.prefillEngine != d.decodeEngine && 0 < d.externalTokens &&
    d.pendingNs ≤ d.readyNs && d.readyNs ≤ d.admittedNs && d.admittedNs ≤ d.firstResultNs &&
    ttft.all (fun elapsed => d.firstResultNs - d.pendingNs ≤ elapsed) &&
    (Std.HashSet.ofList (d.workers.map (·.tpRank))).size == d.workers.length &&
    (Std.HashSet.ofList (d.workers.map (fun rank => (rank.clock, rank.pid)))).size == d.workers.length &&
    d.workers.all (fun rank => rank.tpRank < 8 && rank.dcpRank == rank.tpRank && 0 < rank.pid &&
      RouteCalibration.isDigest rank.clock && rank.prefillAttempt == d.prefillAttempt &&
      rank.prefillEngine == d.prefillEngine && rank.decodeAttempt == d.decodeAttempt && rank.decodeEngine == d.decodeEngine &&
      (rank.clock != d.clock || (d.pendingNs ≤ rank.returnedNs && rank.returnedNs ≤ d.readyNs))) &&
    d.deviceForwards.all (fun forwards =>
      (Std.HashSet.ofList (forwards.map (·.tpRank))).size == forwards.length &&
      (Std.HashSet.ofList (forwards.map (·.batch))).size ≤ 1 && forwards.all (fun gpu => d.deviceValid gpu ttft))

private def DecodeHandoff.allRankDeviceForwards (d : DecodeHandoff) : Bool :=
  d.reportExpectedRanks == some 8 && d.deviceForwards.any (·.length == 8)

private def DecodeHandoff.maxRankReturnToEnqueue (d : DecodeHandoff) : Nat :=
  (d.deviceForwards.getD []).foldl (fun longest gpu =>
    match d.workers.find? gpu.matches with
    | none => longest
    | some rank => max longest (gpu.streamStartEnqueuedNs - rank.returnedNs)) 0

theorem DecodeHandoff.readyWaitWithinLocalInterval (d : DecodeHandoff)
    (ordered : d.pendingNs ≤ d.readyNs) (result : d.admittedNs ≤ d.firstResultNs) :
    d.admittedNs - d.readyNs ≤ d.firstResultNs - d.pendingNs := by omega

structure NativeReuse where
  localTokens : Nat
  externalTokens : Nat
  storeLookup : Option StoreLookup
  timing : Option StageTiming
  storeTransfers : Option StoreTransfers
  prefixReplay : Option PrefixReplayDecision
  prefixForward : Option (List PrefixForwardRank)
  promptEndForward : Option (List PrefixForwardRank)
  prefillAttempt : Option String
  decodeHandoff : Option DecodeHandoff
  deriving FromJson

def NativeReuse.total (native : NativeReuse) : Nat := native.localTokens + native.externalTokens

private def NativeReuse.promptEndValid (native : NativeReuse) (ranks : List PrefixForwardRank)
    (promptTokens : Nat) : Bool :=
  forwardGroupValid ranks && ranks.all (fun rank => rank.endsPrompt promptTokens &&
    (rank.placeholderTokens.getD 0 == 0 || native.prefixReplay.any (fun first =>
      first.firstScheduledPosition == rank.firstScheduledPosition &&
      first.placeholderTokens.getD 0 == rank.placeholderTokens.getD 0)) &&
    native.prefixReplay.all (fun first =>
      if first.firstScheduledPosition == rank.firstScheduledPosition then
        first.scheduledTokens == rank.scheduledTokens && first.placeholderTokens.getD 0 == rank.placeholderTokens.getD 0
      else first.firstScheduledPosition + (first.scheduledTokens - first.placeholderTokens.getD 0) ≤
        rank.firstScheduledPosition) &&
    (native.prefixForward.bind (·.find? (fun first => first.tpRank == rank.tpRank))).all rank.followsFirst &&
    native.timing.any (fun timing => timing.completedNs.any fun completed =>
      timing.schedulerClock != some rank.clock ||
        (timing.scheduledNs ≤ rank.hostIssueNs && rank.streamStartEnqueuedNs ≤ completed)))

private def WorkerStoreLoad.installedMatches (load : WorkerStoreLoad) (slots : String) : Bool :=
  load.loadedSlots == some slots && load.firstForward.any (·.installedSlots == slots)

private def NativeReuse.destinationForwardMatches (native : NativeReuse) : Bool :=
  (native.timing.bind (·.destination)).any fun observed =>
    observed.retained && native.storeTransfers.any (fun capture =>
      capture.complete && capture.loads.all (·.installedMatches observed.reserved.slots))

private def NativeReuse.destinationDeviceMatches (native : NativeReuse) : Bool :=
  native.destinationForwardMatches && native.storeTransfers.any (fun capture =>
    capture.loads.all (fun load => load.firstForward.any (·.device.isSome)))

private def NativeReuse.prefixDestinationMatches (native : NativeReuse) : Bool :=
  native.prefixReplay.any (fun d => d.remote && !d.loadFailed) &&
    native.timing.any (fun t => t.destination.any (fun d => t.destinationAtResult == some d.reserved)) &&
    native.destinationForwardMatches &&
    native.prefixForward.any (fun ranks => ranks.length == 8 &&
      native.storeTransfers.any (fun stores => stores.expectedWorkers == 8 &&
        ranks.all (fun rank => stores.loads.any (fun load => load.tpRank == some rank.tpRank &&
          load.clock == some rank.clock && load.pid == some rank.pid &&
          load.loadedSlots.isSome && load.loadedSlots == rank.installedStoreSlots &&
          load.firstForward.any (fun forward => forward.hostIssueNs == rank.hostIssueNs &&
            forward.scheduledTokens == rank.scheduledTokens && forward.mode == rank.mode)))))

theorem loadedSlotsAgreeThroughObservedForward (native : NativeReuse) (d : DestinationObservation)
    (capture : StoreTransfers) (admitted : (native.timing.bind (·.destination)) = some d)
    (loaded : native.storeTransfers = some capture) (matched : native.destinationForwardMatches = true)
    (worker : WorkerStoreLoad) (present : worker ∈ capture.loads) :
    worker.loadedSlots = some d.reserved.slots := by
  simp only [NativeReuse.destinationForwardMatches, admitted, loaded, Option.any_some, Bool.and_eq_true_iff] at matched
  exact beq_iff_eq.mp ((Bool.and_eq_true_iff.mp (List.all_eq_true.mp matched.2.2 worker present)).1)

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
  promptTokens : Option Nat
  routerSelectedTokens : Option Nat
  routerBestTokens : Option Nat
  workerReportedTokens : Option Nat
  native : Option NativeReuse
  prefillArrivalUs : Option Nat
  frontendTtftNs : Option Nat
  deriving FromJson

def Row.valid (row : Row) : Bool :=
  !row.offerId.isEmpty && match row.promptTokens with
  | none =>
      row.prefillArrivalUs.isSome && row.native.isNone && row.routerSelectedTokens.isNone &&
        row.routerBestTokens.isNone && row.workerReportedTokens.isNone && row.frontendTtftNs.isNone
  | some promptTokens =>
      promptTokens > 0 &&
      row.native.all (fun native =>
        native.total ≤ promptTokens && native.storeLookup.all (·.valid promptTokens) &&
        native.prefixReplay.all (·.valid promptTokens) &&
        native.prefixForward.all (fun ranks => native.prefixReplay.any (prefixForwardValid ranks)) &&
        native.promptEndForward.all (fun ranks => native.promptEndValid ranks promptTokens) &&
        native.prefillAttempt.all RouteCalibration.isDigest &&
        native.decodeHandoff.all (fun d => native.prefillAttempt.any (fun attempt => d.valid attempt row.frontendTtftNs)) &&
        native.timing.all StageTiming.valid &&
        native.storeTransfers.all (fun capture => native.timing.any capture.valid)) &&
      match row.routerSelectedTokens, row.routerBestTokens with
      | some selected, some best => selected ≤ best && best ≤ promptTokens
      | none, none => true
      | _, _ => false

/-- Both zeroes are required for corroboration after execution. This is not a pre-dispatch certificate. -/
def Row.corroboratedZero (row : Row) : Bool :=
  row.routerSelectedTokens == some 0 && row.native.any (fun native => native.total == 0)

theorem routerZeroWithoutNativeIsUnconfirmed (row : Row) (missing : row.native = none) :
    row.corroboratedZero = false := by
  simp [Row.corroboratedZero, missing]

private structure StoreAnchor where
  workerClock : String
  schedulerClock : String
  dispatchedNs : Nat
  submittedNs : Nat
  returnedNs : Nat
  reportedNs : Nat
  deriving BEq

private def Row.anchor (r : Row) (load : WorkerStoreLoad) : Option StoreAnchor := do
  let workerClock ← load.clock
  let reported ← load.reportedNs
  let n ← r.native
  let t ← n.timing
  let schedulerClock ← t.schedulerClock
  let wait ← t.singleRemoteWait
  return ⟨workerClock, schedulerClock, wait.startNs, load.submittedNs, load.returnedNs, reported⟩

private def storeAnchors (rows : List Row) : Std.HashMap StoreReference StoreAnchor :=
  rows.foldl (fun byRef row =>
    let loads := (row.native.bind (·.storeTransfers)).map (·.loads) |>.getD []
    loads.foldl (fun byRef load =>
      match row.anchor load with
      | some anchor => byRef.insert ⟨row.offerId, load.index⟩ anchor
      | none => byRef) byRef) {}

private def causalBounds (anchors : Std.HashMap StoreReference StoreAnchor) (target : StoreReference)
    (witness : CausalStoreWitness) : Option (Nat × Nat) := do
  let goal ← anchors[target]?
  let low ← anchors[witness.lower]?
  let high ← anchors[witness.upper]?
  let agrees := fun anchor : StoreAnchor =>
    anchor.workerClock == goal.workerClock && anchor.schedulerClock == goal.schedulerClock
  if !agrees low || !agrees high ||
      !(witness.lower == target || low.submittedNs < goal.returnedNs) ||
      !(witness.upper == target || goal.returnedNs < high.returnedNs) then none
  else
    let lo := max low.dispatchedNs goal.dispatchedNs
    let hi := min high.reportedNs goal.reportedNs
    if lo ≤ hi then some (lo, hi) else none

private def Row.hasValidCausalWitnesses (row : Row) (anchors : Std.HashMap StoreReference StoreAnchor) : Bool :=
  (row.native.bind (·.storeTransfers)).all fun capture =>
    capture.loads.all fun load => load.causalWitness.all fun witness =>
      (causalBounds anchors ⟨row.offerId, load.index⟩ witness).isSome

structure StockProfilingWindow where
  durationUs : Nat
  burstOffsetUs : Nat
  lookupCapacity : Option Bool
  deriving FromJson

private def StockProfilingWindow.inOpening (window : StockProfilingWindow) (arrival : Nat) : Bool :=
  window.burstOffsetUs ≤ arrival && arrival < window.burstOffsetUs + 20000000

private def StockProfilingWindow.inHeldOut (window : StockProfilingWindow) (arrival : Nat) : Bool :=
  window.burstOffsetUs + 20000000 ≤ arrival && arrival < window.burstOffsetUs + 120000000

def valid (rows : List Row) (profiling : Option StockProfilingWindow := none) : Bool :=
  let decodeIds := rows.filterMap (fun row => (row.native.bind (·.decodeHandoff)).map (fun d => (d.decodeEngine, d.decodeAttempt)))
  if rows.isEmpty || (Std.HashSet.ofList (rows.map (·.offerId))).size != rows.length ||
      (Std.HashSet.ofList decodeIds).size != decodeIds.length ||
      !rows.all Row.valid then false
  else
    let anchors := storeAnchors rows
    let arrivals := rows.filterMap (·.prefillArrivalUs)
    (match profiling with
    | none => arrivals.isEmpty || (arrivals.length == rows.length && arrivals.all (· < 120000000) &&
        arrivals.any (· < 20000000) && arrivals.any (· ≥ 20000000))
    | some window => arrivals.length == rows.length && window.burstOffsetUs + 120000000 ≤ window.durationUs &&
        arrivals.all (· < window.durationUs) && arrivals.any window.inOpening && arrivals.any window.inHeldOut) &&
    rows.all (·.hasValidCausalWitnesses anchors)

def Row.hasJoinedTiming (row : Row) : Bool :=
  row.routerSelectedTokens.isSome && row.native.any (·.timing.isSome)

private def Row.screenDuration (row : Row) (frontend : Bool) : Option Nat := do
  let timing ← row.native.bind (·.timing)
  let done ← timing.completedNs
  let duration := done - timing.enqueuedNs
  if frontend then
    let ttft ← row.frontendTtftNs
    if ttft > 0 && duration ≤ ttft then some ttft else none
  else some duration

def Row.hasPrefillEndpoint (row : Row) (frontend : Bool := false) : Bool :=
  (row.screenDuration frontend).isSome

private def p90 (sample : List Nat) : Json :=
  let sorted := sample.mergeSort
  toJson (sorted[(90 * sorted.length + 99) / 100 - 1]?)

/-- If each of the parallel returns advances by at most cap, their last return cannot advance further. -/
theorem lastReturnAdvanceBound (returns : List (Nat × Nat)) (cap : Nat)
    (bounded : ∀ entry, entry ∈ returns → entry.1 ≤ entry.2 + cap) :
    (returns.map Prod.fst).foldr max 0 - (returns.map Prod.snd).foldr max 0 ≤ cap := by
  have latest : (returns.map Prod.fst).foldr max 0 ≤ (returns.map Prod.snd).foldr max 0 + cap := by
    induction returns with
    | nil => simp
    | cons first rest ih =>
      have head := bounded first (by simp)
      have tail := ih (fun entry mem => bounded entry (List.mem_cons_of_mem _ mem))
      simp only [List.map_cons, List.foldr_cons]
      omega
  omega

private def Row.readCeiling (row : Row) (anchors : Std.HashMap StoreReference StoreAnchor) :
    Option Nat := do
  let native ← row.native
  let timing ← native.timing
  let clock ← timing.schedulerClock
  let wait ← timing.singleRemoteWait
  let transfers ← native.storeTransfers
  let matched := if native.prefixReplay.isSome then native.prefixDestinationMatches else native.destinationForwardMatches
  if !matched then none
  else
    let caps ← transfers.loads.mapM fun load => do
      if load.clock == some clock then some (load.returnedNs - load.startedNs)
      else
        let witness ← load.causalWitness
        let (_, hi) ← causalBounds anchors ⟨row.offerId, load.index⟩ witness
        -- The scheduler entered its wait before the rank could start its read.
        some (hi - wait.startNs)
    some (caps.foldl max 0)

private structure PrefillScreenRow where
  durationNs : Nat
  readCap : Nat
  pendingCap : Nat
  qualifiedRead : Bool
  nativeZeroReuse : Bool
  enqueueToScheduleNs : Nat
  scheduleToResultNs : Nat

private def Row.prefillScreenRow (row : Row) (anchors : Std.HashMap StoreReference StoreAnchor) (frontend : Bool) :
    Option PrefillScreenRow := do
  let native ← row.native
  let timing ← native.timing
  let completed ← timing.completedNs
  let duration ← row.screenDuration frontend
  let cap := min (timing.scheduledNs - timing.enqueuedNs) (timing.totalFor "remotePending")
  let known := row.readCeiling anchors
  return ⟨duration, min cap (known.getD cap), cap, known.isSome, native.total == 0,
    timing.scheduledNs - timing.enqueuedNs, completed - timing.scheduledNs⟩

private def prefillWindowScreen (offers : List Row) (anchors : Std.HashMap StoreReference StoreAnchor)
    (frontend : Bool := false) : Json :=
  let sample := offers.filterMap (·.prefillScreenRow anchors frontend)
  if sample.length != offers.length then Json.mkObj [
    ("offers", toJson offers.length), ("completeOffers", toJson sample.length),
    ("decision", toJson "inconclusive_missing_native_endpoints")]
  else
    let initial := sample.map (·.durationNs)
    let rank := (90 * sample.length + 99) / 100 - 1
    let p90Ns := fun (values : List Nat) => values.mergeSort[rank]?.getD 0
    let baseline := p90Ns initial
    let target := baseline * 90 / 100
    let evaluate := fun (cap : PrefillScreenRow → Nat) =>
      let revised := sample.map fun r => r.durationNs - cap r
      let p := p90Ns revised
      Json.mkObj [("optimisticP90Ns", toJson p),
        ("additionalCrossings", toJson ((initial.zip revised).countP (fun (a, b) => target < a && b ≤ target))),
        ("decision", toJson (if p > target then "even_optimistic_ceiling_misses_target" else "headroom_unresolved"))]
    let zeroStages := if frontend then
      let zero := sample.filter (·.nativeZeroReuse)
      [("nativeZeroReuse", Json.mkObj [
        ("offers", toJson zero.length), ("enqueueToScheduleP90Ns", p90 (zero.map (·.enqueueToScheduleNs))),
        ("scheduleToResultP90Ns", p90 (zero.map (·.scheduleToResultNs))),
        ("removeEnqueueToSchedule", evaluate (fun row => if row.nativeZeroReuse then row.enqueueToScheduleNs else 0)),
        ("removeScheduleToResult", evaluate (fun row => if row.nativeZeroReuse then row.scheduleToResultNs else 0))])]
      else []
    Json.mkObj ([("offers", toJson sample.length), ("completeOffers", toJson sample.length),
      ("qualifiedReadOffers", toJson (sample.countP (·.qualifiedRead))),
      ("observedP90Ns", toJson baseline), ("targetP90Ns", toJson target),
      ("crossingsNeeded", toJson (rank + 1 - initial.countP (· ≤ target))),
      ("readService", evaluate (·.readCap)), ("wholePendingInterval", evaluate (·.pendingCap))] ++ zeroStages)

private structure LookupScreenRow where
  ttftNs : Nat
  maxAdvanceNs : Nat
  coverage : String
  stockModeAdvanceNs : Option Nat

private def Row.lookupScreenRow (row : Row) : Option LookupScreenRow := do
  let timing ← row.native.bind (·.timing)
  let ttft ← row.screenDuration true
  let pending := timing.storeLookupTiming.bind (·.pending)
  let (earliest, coverage) := match timing.storeLookupTiming, pending with
    | some lookup, some wait =>
      match wait.gates with
      | some gates =>
        if gates.length == wait.polls then
          (earliestLookupCapacity lookup.consumedNs none gates,
            if gates.all (fun g => g.computeBlocked && g.loadBlocked) then "all_closed" else "open_poll")
        else (wait.firstNs, "partial")
      | none => (wait.firstNs, "partial")
    | _, _ => (timing.enqueuedNs, "unresolved")
  let cap := fun ns => timing.scheduledNs - max timing.enqueuedNs ns
  let stockMode := do
    let lookup ← timing.storeLookupTiming
    let admission ← lookup.admission
    let wait ← pending
    let gates ← wait.gates
    if gates.length == wait.polls then some (cap (earliestLookupCapacity lookup.consumedNs (some admission.loadAsync) gates))
    else none
  return ⟨ttft, cap earliest, coverage, stockMode⟩

private def lookupWindowScreen (offers : List Row) : Json :=
  let sample := offers.filterMap Row.lookupScreenRow
  let counts := [("offers", toJson offers.length), ("completeOffers", toJson sample.length)]
  if sample.length != offers.length then
    Json.mkObj (counts ++ [("decision", toJson "inconclusive_missing_native_endpoints")])
  else
    let initial := sample.map (·.ttftNs)
    let revised := sample.map (fun row => row.ttftNs - row.maxAdvanceNs)
    let rank := (90 * sample.length + 99) / 100 - 1
    let baseline := initial.mergeSort[rank]?.getD 0
    let target := baseline * 90 / 100
    let optimistic := revised.mergeSort[rank]?.getD 0
    let stockModeOffers := sample.countP (·.stockModeAdvanceNs.isSome)
    let modeReport := if stockModeOffers == 0 then [] else
      let byMode := sample.map (fun row => row.ttftNs - row.stockModeAdvanceNs.getD row.maxAdvanceNs)
      let byModeP90 := byMode.mergeSort[rank]?.getD 0
      [("stockMode", Json.mkObj [("offersWithObservedModeAndCompletePolls", toJson stockModeOffers),
        ("optimisticP90Ns", toJson byModeP90),
        ("additionalCrossings", toJson ((initial.zip byMode).countP (fun (a, b) => target < a && b ≤ target))),
        ("decision", toJson (if byModeP90 > target then "even_optimistic_ceiling_misses_target" else "headroom_unresolved"))])]
    Json.mkObj (counts ++ [
      ("observedP90Ns", toJson baseline), ("targetP90Ns", toJson target),
      ("crossingsNeeded", toJson (rank + 1 - initial.countP (· ≤ target))),
      ("optimisticP90Ns", toJson optimistic),
      ("additionalCrossings", toJson ((initial.zip revised).countP (fun (a, b) => target < a && b ≤ target))),
      ("allClosedOffers", toJson (sample.countP (·.coverage == "all_closed"))),
      ("openPollOffers", toJson (sample.countP (·.coverage == "open_poll"))),
      ("partialOffers", toJson (sample.countP (·.coverage == "partial"))),
      ("unresolvedOffers", toJson (sample.countP (·.coverage == "unresolved"))),
      ("decision", toJson (if optimistic > target then "even_optimistic_ceiling_misses_target" else "headroom_unresolved"))] ++ modeReport)

private def stockPrefillScreen (rows : List Row) (profiling : Option StockProfilingWindow) : List (String × Json) :=
  let anchors := storeAnchors rows
  match profiling with
  | some window =>
    let discovery := rows.filter (fun row => row.prefillArrivalUs.any window.inOpening)
    let heldOut := rows.filter (fun row => row.prefillArrivalUs.any window.inHeldOut)
    [("stockFrontendTtftScreen", Json.mkObj [
      ("fullRun", prefillWindowScreen rows anchors true),
      ("discovery", prefillWindowScreen discovery anchors true), ("heldOut", prefillWindowScreen heldOut anchors true)])] ++
    (if window.lookupCapacity == some true then [("lookupFrontendTtftScreen", Json.mkObj [
      ("fullRun", lookupWindowScreen rows), ("discovery", lookupWindowScreen discovery),
      ("heldOut", lookupWindowScreen heldOut)])] else [])
  | none =>
    if !rows.any (·.prefillArrivalUs.isSome) then [] else
    let discovery := rows.filter (fun r => r.prefillArrivalUs.any (· < 20000000))
    let heldOut := rows.filter (fun r => r.prefillArrivalUs.any (· ≥ 20000000))
    [("stockPrefillScreen", Json.mkObj [
      ("discovery", prefillWindowScreen discovery anchors), ("heldOut", prefillWindowScreen heldOut anchors)])]

private structure StoreReadiness where
  schedulerClock : String
  schedulerNotifiedNs : Nat
  lastReturnEarliestNs : Nat
  lastReturnLatestNs : Nat

private def Row.causalReadiness (row : Row) (anchors : Std.HashMap StoreReference StoreAnchor) :
    Option StoreReadiness := do
  let n ← row.native
  let t ← n.timing
  let wait ← t.singleRemoteWait
  let transfers ← n.storeTransfers
  let clock ← t.schedulerClock
  if !transfers.complete || !transfers.loads.any (·.causalWitness.isSome) then none
  else
    let bounds ← transfers.loads.mapM fun load =>
      if load.clock == t.schedulerClock then some (load.returnedNs, load.returnedNs)
      else load.causalWitness.bind (causalBounds anchors ⟨row.offerId, load.index⟩)
    let (low, high) := bounds.foldl (fun (lo, hi) (rlo, rhi) => (max lo rlo, max hi rhi)) (0, 0)
    some ⟨clock, wait.endNs, low, high⟩

private def causalDeliverySummary (rows : List Row) : List (String × Json) :=
  let anchors := storeAnchors rows
  let observed := rows.filterMap fun row => (row.causalReadiness anchors).map (row.offerId, ·)
  if observed.isEmpty then []
  else [("causalStoreDelivery", Json.mkObj [
    ("offers", toJson observed.length),
    ("lowerP90Ns", p90 (observed.map fun (_, b) => b.schedulerNotifiedNs - b.lastReturnLatestNs)),
    ("upperP90Ns", p90 (observed.map fun (_, b) => b.schedulerNotifiedNs - b.lastReturnEarliestNs)),
    ("offerBounds", toJson (observed.map fun (offer, b) => Json.mkObj [
      ("offerId", toJson offer), ("schedulerClock", toJson b.schedulerClock),
      ("schedulerNotifiedNs", toJson b.schedulerNotifiedNs),
      ("lastReturnEarliestNs", toJson b.lastReturnEarliestNs), ("lastReturnLatestNs", toJson b.lastReturnLatestNs)]))])]

private def storeTimingSummary (sample : List StageTiming) : List (String × Json) :=
  let inspections := sample.filterMap (fun t => t.storeLookupTiming.map (fun job => (job, t.consideredNs)))
  let jobs := inspections.map Prod.fst
  if jobs.isEmpty then []
  else
    let classified := jobs.filter (·.origin.isSome)
    let pending := classified.filterMap fun job => job.pending.map (job, ·)
    let capacity := pending.filterMap fun (_, p) => p.gates.map (p.polls, ·)
    let blocked := fun (g : LookupCapacity) => g.computeBlocked && g.loadBlocked
    let gates := capacity.flatMap Prod.snd
    let capacityDetail := if capacity.isEmpty then [] else [
      ("capacitySamples", toJson gates.length),
      ("pollsWithBothCapacityGatesClosed", toJson (gates.countP blocked)),
      ("fullySampledLookupsBlockedAtAllPolls", toJson (capacity.countP fun (polls, samples) =>
        polls == samples.length && samples.all blocked)),
      ("lookupsWithAnOpenCapacityGate", toJson (capacity.countP fun (_, samples) => samples.any (!blocked ·))),
      ("lookupsWithIncompleteCapacitySamples", toJson (capacity.countP fun (polls, samples) =>
        polls != samples.length))]
    let detail := if classified.isEmpty then [] else [
      ("prefetchedLookups", toJson (classified.countP fun job => job.origin == some "prefetch")),
      ("admissionLookups", toJson (classified.countP fun job => job.origin == some "admission")),
      ("observedPendingLookups", toJson pending.length),
      ("pendingPolls", toJson ((pending.map fun (_, p) => p.polls).sum)),
      ("executorQueueAfterFirstPendingP90Ns", p90 (pending.map fun (job, p) => job.startedNs - p.firstNs)),
      ("clientOperationAfterFirstPendingP90Ns", p90 (pending.map fun (job, p) =>
        job.returnedNs - max job.startedNs p.firstNs)),
      ("schedulerPickupAfterFirstPendingP90Ns", p90 (pending.map fun (job, p) =>
        job.consumedNs - max job.returnedNs p.firstNs)),
      ("firstPendingToConsumeP90Ns", p90 (pending.map fun (job, p) => job.consumedNs - p.firstNs))]
    [("storeLookupPipeline", Json.mkObj ([
    ("timedLookups", toJson jobs.length),
    ("returnedByFirstConsideration", toJson (inspections.countP (fun (job, consideredNs) =>
      job.returnedNs ≤ consideredNs))),
    ("returnAfterFirstConsiderationP90Ns", p90 (inspections.map (fun (job, consideredNs) =>
      job.returnedNs - consideredNs))),
    ("executorQueueP90Ns", p90 (jobs.map fun job => job.startedNs - job.submittedNs)),
    ("clientOperationP90Ns", p90 (jobs.map fun job => job.returnedNs - job.startedNs)),
    ("returnToFirstObservedP90Ns", p90 (jobs.map fun job => job.observedNs - job.returnedNs)),
    ("firstObservedToConsumeP90Ns", p90 (jobs.map fun job => job.consumedNs - job.observedNs))] ++ detail ++ capacityDetail))]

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

private def destinationSummary (natives : List NativeReuse) : List (String × Json) :=
  let captured := natives.filter (fun n => n.timing.any (·.destination.isSome))
  if captured.isEmpty then []
  else
    let kept := captured.countP (fun n => n.timing.any (fun t => t.destination.any (·.retained)))
    let anyDevice := captured.any (fun n => n.storeTransfers.any (fun capture =>
      capture.loads.any (fun load => load.firstForward.any (·.device.isSome))))
    let deviceCounts := if anyDevice then
      [("allRanksMatchedDeviceForward", toJson (captured.countP (·.destinationDeviceMatches)))] else []
    [("storeDestination", Json.mkObj ([
      ("offers", toJson captured.length), ("retainedAtSchedule", toJson kept),
      ("allRanksMatchedFirstHostForward", toJson (captured.countP (·.destinationForwardMatches)))] ++ deviceCounts))]

private def deviceStreamEvidence (rows : List Row) : List (String × Json) :=
  let bounded := rows.filterMap fun row => do
    let native ← row.native
    let transfers ← native.storeTransfers
    if !native.destinationDeviceMatches then none
    else
      let ranks := transfers.loads.filterMap fun load => do
        let forward ← load.firstForward
        let b ← forward.device
        return Json.mkObj [
          ("workerIndex", toJson load.index), ("workerClock", toJson load.clock),
          ("hostIssueNs", toJson forward.hostIssueNs), ("streamStartEnqueuedNs", toJson b.streamStartEnqueuedNs),
          ("streamStartSeenNs", toJson b.streamStartSeenNs), ("streamEndSeenNs", toJson b.streamEndSeenNs)]
      return Json.mkObj [("offerId", toJson row.offerId), ("ranks", toJson ranks)]
  if bounded.isEmpty then [] else [("deviceStreamBounds", toJson bounded)]

private def prefixReplaySummary (natives : List NativeReuse) : List (String × Json) :=
  let records := natives.filterMap (·.prefixReplay)
  if records.isEmpty then [] else
    [("prefixReplay", Json.mkObj [
      ("schedulerDecisions", toJson records.length), ("restoredWindow", toJson (records.countP (·.windowLoaded))),
      ("boundedReplay", toJson (records.countP (fun d => d.replayTokens > 0))),
      ("samplingToken", toJson (records.countP (fun d => d.samplingTokens > 0))),
      ("failedRemoteLoad", toJson (records.countP (·.loadFailed))),
      ("firstBatchPrefixOverlapTokens", toJson ((records.map (·.overlapTokens)).sum))])]

private def prefixForwardSummary (natives : List NativeReuse) : List (String × Json) :=
  let checked := natives.filter (·.prefixForward.isSome)
  let allRanks := checked.filter (fun native => native.prefixForward.any (·.length == 8))
  if checked.isEmpty then [] else
    [("prefixForward", Json.mkObj [
      ("checkedAttempts", toJson checked.length), ("allEightRanksCompleted", toJson allRanks.length),
      ("missingRankEvidence", toJson (checked.length - allRanks.length)),
      ("allRankFirstBatchPrefixOverlapTokens",
        toJson ((allRanks.filterMap (·.prefixReplay)).map (·.overlapTokens)).sum)])]

private def promptEndForwardSummary (natives : List NativeReuse) : List (String × Json) :=
  let checked := natives.filter (·.promptEndForward.isSome)
  let withResult := checked.filter (fun native => (native.timing.bind (·.completedNs)).isSome)
  let allRanks := withResult.filter (fun native => native.promptEndForward.any (·.length == 8))
  if checked.isEmpty then [] else
    [("promptEndForward", Json.mkObj [
      ("checkedAttempts", toJson checked.length), ("allEightRanksCompleted", toJson allRanks.length),
      ("allEightRanksCompletedWithPlaceholders", toJson (allRanks.countP (fun native =>
        (native.promptEndForward.bind (·.head?)).any (fun rank => rank.placeholderTokens.getD 0 > 0)))),
      ("missingFirstResult", toJson (checked.length - withResult.length)),
      ("missingRankEvidence", toJson (withResult.length - allRanks.length))])]

private def decodeHandoffSummary (natives : List NativeReuse) : List (String × Json) :=
  let eligible := natives.filter (·.prefillAttempt.isSome)
  let matched := eligible.filterMap (·.decodeHandoff)
  let ranked := matched.filter (fun d => d.workers.length == 8)
  let instrumented := matched.filter (·.deviceForwards.isSome)
  let completeDevice := instrumented.filter DecodeHandoff.allRankDeviceForwards
  let device := if instrumented.isEmpty then [] else [
    ("deviceAttemptCoverage", toJson instrumented.length),
    ("allEightDeviceForwards", toJson completeDevice.length),
    ("missingCompleteDeviceEvidence", toJson (instrumented.length - completeDevice.length)),
    ("maxRankReturnToStreamEnqueueP90Ns", p90 (completeDevice.map DecodeHandoff.maxRankReturnToEnqueue))]
  if eligible.isEmpty then [] else
    [("decodeHandoff", Json.mkObj <| [
      ("prefillAttempts", toJson eligible.length), ("matchedDecodeAttempts", toJson matched.length),
      ("allEightNixlReturns", toJson ranked.length),
      ("pendingToReadyP90Ns", p90 (ranked.map (fun d => d.readyNs - d.pendingNs))),
      ("readyToAdmissionP90Ns", p90 (ranked.map (fun d => d.admittedNs - d.readyNs))),
      ("admissionToFirstResultP90Ns", p90 (ranked.map (fun d => d.firstResultNs - d.admittedNs)))] ++ device)]

private def prefixDestinationSummary (natives : List NativeReuse) : List (String × Json) :=
  let observed := natives.filter (fun n => n.prefixReplay.any (·.remote) && n.prefixForward.isSome)
  let matched := observed.filter NativeReuse.prefixDestinationMatches
  if observed.isEmpty then [] else
    [("prefixDestination", Json.mkObj [
      ("observedRemoteAttempts", toJson observed.length),
      ("sameLeaseAndAllRankSlots", toJson matched.length),
      ("restoredReplayWindow", toJson (matched.countP (fun n => n.prefixReplay.any (·.windowLoaded)))),
      ("matchedSplitLoads", toJson (matched.countP (fun n =>
        n.storeTransfers.any (fun stores => stores.loads.any (fun load => load.getBatches.any (· > 1))))))])]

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
    storeTimingSummary sample ++ pendingGatesSummary sample ++ storeTransferSummary natives ++ destinationSummary natives

def summarize (rows : List Row) (profiling : Option StockProfilingWindow := none) : List (String × Json) :=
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
       native.total == 0 && !native.zeroWithCheckedStoreMiss)))])] ++
    prefixReplaySummary natives ++ prefixForwardSummary natives ++ promptEndForwardSummary natives ++
    decodeHandoffSummary natives ++
    prefixDestinationSummary natives ++
    causalDeliverySummary rows ++ deviceStreamEvidence rows ++ stockPrefillScreen rows profiling

end DynamoVerification.PrefillReuseShadow
