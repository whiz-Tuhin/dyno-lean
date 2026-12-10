import DynamoVerification.HandoffReplay
import Lean.Data.Json

namespace DynamoVerification.HandoffWake

open HandoffReplay

def attemptReady (blocks : Nat) (state : State) (attempt : Nat) : Bool :=
  (state.current == some attempt) && (state.reservations.lookup attempt).any (ready blocks)

def notifyOnCompletion (blocks : Nat) (before after : State) (attempt : Nat) : Bool :=
  !attemptReady blocks before attempt && attemptReady blocks after attempt

theorem notifyRequiresNewReadiness (blocks : Nat) (before after : State) (attempt : Nat)
    (notification : notifyOnCompletion blocks before after attempt = true) :
    attemptReady blocks before attempt = false ∧ attemptReady blocks after attempt = true := by
  simpa [notifyOnCompletion] using notification

theorem noWakeForInactiveAttempt (blocks : Nat) (before after : State) (attempt : Nat)
    (inactive : after.current ≠ some attempt) :
    notifyOnCompletion blocks before after attempt = false := by
  simp [notifyOnCompletion, attemptReady, inactive]

theorem noWakeAfterReadiness (blocks : Nat) (before after : State) (attempt : Nat)
    (alreadyReady : attemptReady blocks before attempt = true) :
    notifyOnCompletion blocks before after attempt = false := by
  simp [notifyOnCompletion, alreadyReady]

/-- A completed copy permits early consumption only for a ready, current reservation. -/
def canConsumeEarly (blocks : Nat) (state : State) (attempt : Nat) (copyComplete : Bool) : Bool :=
  copyComplete && attemptReady blocks state attempt

theorem earlyConsumeNeedsCopyAndAttempt (blocks : Nat) (state : State) (attempt : Nat) (copied : Bool)
    (eligible : canConsumeEarly blocks state attempt copied = true) :
    copied = true ∧ state.current = some attempt := by
  have guard : copied = true ∧ attemptReady blocks state attempt = true := by
    simpa [canConsumeEarly] using eligible
  exact ⟨guard.1, (Bool.and_eq_true_iff.mp guard.2).1 |> beq_iff_eq.mp⟩

/-- Upper bound on new admissions for one step, with the other scheduling constraints omitted. -/
def admittedReadyBound (running activeLimit ready : Nat) : Nat :=
  min ready (activeLimit - running)

theorem aFullStepCannotAdmit (running activeLimit ready : Nat) (full : activeLimit ≤ running) :
    admittedReadyBound running activeLimit ready = 0 := by
  simp [admittedReadyBound, Nat.sub_eq_zero_of_le full]

theorem admittedReadyBoundPreservesLimit (running activeLimit ready : Nat) (fits : running ≤ activeLimit) :
    running + admittedReadyBound running activeLimit ready ≤ activeLimit := by
  have bounded := Nat.min_le_right ready (activeLimit - running)
  unfold admittedReadyBound
  omega

example : admittedReadyBound 16 16 48 = 0 ∧ admittedReadyBound 16 24 48 = 8 := by decide

/-- Check the whole trace, then identify verified receives that make the current prefix ready. -/
def notifications (blocks capacity : Nat) (events : List TimedEvent) : Option (List (Nat × Nat)) := do
  let _ ← (check blocks capacity events).toOption
  let (_, emitted) ← events.foldlM (fun (before, emitted) entry => do
    let after ← step blocks capacity before entry.event
    match entry.event with
    | .complete attempt _ true =>
        if notifyOnCompletion blocks before after attempt then
          return (after, (attempt, entry.timeNs) :: emitted)
        else return (after, emitted)
    | _ => return (after, emitted)) ({}, [])
  return emitted.reverse

/-- A notification can advance scheduling only when both the prefix and execution capacity are ready. -/
def earliestLaunch (prefixReady capacityReady schedulerNotified : Nat) : Nat :=
  max prefixReady (max capacityReady schedulerNotified)

theorem launchAtOrAfterPrefix (prefixReady capacityReady schedulerNotified : Nat) :
    prefixReady ≤ earliestLaunch prefixReady capacityReady schedulerNotified :=
  Nat.le_max_left _ _

/-- If a completion-status transition lies between two poll observations, the corresponding elapsed time
    to scheduling lies between the reversed differences. A completed poll alone establishes the lower bound. -/
theorem completionToScheduleBounds (lastPendingPoll actualDone firstDonePoll scheduled : Nat)
    (pending : lastPendingPoll ≤ actualDone) (done : actualDone ≤ firstDonePoll) :
    scheduled - firstDonePoll ≤ scheduled - actualDone ∧
    scheduled - actualDone ≤ scheduled - lastPendingPoll := by
  omega

structure ReceiveBoundaries where
  offerId : String
  engineAttemptId : String
  publishedNs : Nat
  retrievedNs : Nat
  schedulerEntryNs : Nat
  consumedNs : Nat
  readyNs : Nat

def ReceiveBoundaries.valid (row : ReceiveBoundaries) : Bool :=
  !row.offerId.isEmpty && !row.engineAttemptId.isEmpty &&
    decide (0 < row.publishedNs ∧ row.publishedNs ≤ row.retrievedNs ∧
      row.retrievedNs ≤ row.schedulerEntryNs ∧ row.schedulerEntryNs ≤ row.consumedNs ∧ row.consumedNs ≤ row.readyNs)

def ReceiveBoundaries.partitionNs (row : ReceiveBoundaries) : List Nat :=
  [row.retrievedNs - row.publishedNs, row.schedulerEntryNs - row.retrievedNs,
   row.consumedNs - row.schedulerEntryNs, row.readyNs - row.consumedNs]

theorem ReceiveBoundaries.partition_preserves_total (row : ReceiveBoundaries) (valid : row.valid = true) :
    row.partitionNs.sum = row.readyNs - row.publishedNs := by
  simp [ReceiveBoundaries.valid] at valid
  simp only [ReceiveBoundaries.partitionNs, List.sum_cons, List.sum_nil]
  omega

def checkReceiveBoundaries (offers : List String) (samples : List ReceiveBoundaries) : Option (List (List Nat)) :=
  if !offers.isEmpty && decide (offers.Nodup ∧ (samples.map ReceiveBoundaries.engineAttemptId).Nodup) &&
      samples.map ReceiveBoundaries.offerId == offers && samples.all ReceiveBoundaries.valid then
    some (samples.map ReceiveBoundaries.partitionNs)
  else none

example : checkReceiveBoundaries ["r"] [⟨"r", "retry", 10, 16, 17, 19, 20⟩] = some [[6, 1, 2, 1]] := by decide
example : checkReceiveBoundaries ["r"] [⟨"r", "retry", 10, 20, 17, 19, 21⟩] = none := by decide

structure QueueBoundaries where
  publishedNs : Nat
  submittedNs : Nat
  submitExecutedNs : Nat
  enqueuedNs : Nat
  consumeStepNs : Nat
  consumeScheduledNs : Nat
  consumeExecutedNs : Nat
  dequeuedNs : Nat
  waitStartedNs : Nat
  retrievedNs : Nat

def QueueBoundaries.valid (row : QueueBoundaries) : Bool :=
  decide (0 < row.submittedNs ∧ row.submittedNs ≤ row.publishedNs ∧ row.publishedNs ≤ row.enqueuedNs ∧
    row.submittedNs ≤ row.submitExecutedNs ∧ row.submitExecutedNs ≤ row.enqueuedNs ∧
    row.submittedNs ≤ row.consumeStepNs ∧ row.consumeStepNs ≤ row.consumeScheduledNs ∧
    row.consumeScheduledNs ≤ row.consumeExecutedNs ∧ row.consumeExecutedNs ≤ row.dequeuedNs ∧
    row.enqueuedNs ≤ row.dequeuedNs ∧ row.dequeuedNs ≤ row.waitStartedNs ∧ row.waitStartedNs ≤ row.retrievedNs ∧
    (if row.submittedNs = row.consumeStepNs then row.submitExecutedNs = row.consumeExecutedNs
      else row.enqueuedNs ≤ row.consumeStepNs))

/-- Consume-step work can precede enqueue when both happen in one engine step. Count each interval only once. -/
def QueueBoundaries.partitionNs (row : QueueBoundaries) : List Nat :=
  let submittedResult := max row.publishedNs row.submitExecutedNs
  let consumeStart := max row.enqueuedNs row.consumeStepNs
  let consumeScheduled := max row.enqueuedNs row.consumeScheduledNs
  let consumeExecuted := max row.enqueuedNs row.consumeExecutedNs
  [submittedResult - row.publishedNs, row.enqueuedNs - submittedResult, consumeStart - row.enqueuedNs,
   consumeScheduled - consumeStart, consumeExecuted - consumeScheduled, row.dequeuedNs - consumeExecuted,
   row.waitStartedNs - row.dequeuedNs]

theorem QueueBoundaries.partition_preserves_total (row : QueueBoundaries) (valid : row.valid = true) :
    row.partitionNs.sum = row.waitStartedNs - row.publishedNs := by
  simp [QueueBoundaries.valid] at valid
  simp only [QueueBoundaries.partitionNs, List.sum_cons, List.sum_nil]
  omega

example : (QueueBoundaries.mk 12 10 14 16 20 21 35 37 38 40).partitionNs = [2, 2, 4, 1, 14, 2, 1] := by decide
example : (QueueBoundaries.mk 12 10 14 16 10 11 14 17 19 21).partitionNs = [2, 2, 0, 0, 0, 1, 2] := by decide

private def retry : List TimedEvent :=
  [⟨1, .reserve 0⟩, ⟨2, .issue 0 0⟩, ⟨3, .cancel 0⟩, ⟨4, .reserve 1⟩,
   ⟨5, .issue 1 0⟩, ⟨5, .issue 1 1⟩, ⟨6, .complete 1 1 true⟩,
   ⟨7, .complete 1 1 true⟩, ⟨8, .complete 0 0 true⟩, ⟨9, .release 0⟩]

private def completeRetry (launchTime : Nat) : List TimedEvent :=
  retry ++ [⟨10, .complete 1 0 true⟩, ⟨11, .complete 1 0 true⟩,
            ⟨launchTime, .launchDecode 1⟩, ⟨launchTime + 4, .finishDecode 1⟩,
            ⟨launchTime + 4, .retire 1⟩, ⟨launchTime + 4, .release 1⟩]

-- The duplicate, the late old receive and the first retry block all produce zero wakes.
example : notifications 2 2 (completeRetry 20) = some [(1, 10)] := by decide
example : notifications 2 2 (completeRetry (earliestLaunch 10 12 10)) = some [(1, 10)] := by decide
example : notifications 2 2 (retry ++ [⟨9, .launchDecode 1⟩]) = none := by decide
example : notifications 2 2 (completeRetry 20 ++ [⟨25, .release 1⟩]) = none := by decide

-- Same data readiness, capacity and compute duration under both notification policies.
example : earliestLaunch 10 12 20 + 4 = 24 ∧ earliestLaunch 10 12 10 + 4 = 16 := by decide
example : earliestLaunch 10 20 20 = earliestLaunch 10 20 10 := by decide

structure PassiveTimeline where
  offerId : String
  attemptId : String
  arrivalNs : Nat
  publishedNs : Nat
  consumedNs : Nat
  submittedNs : Nat
  firstTokenNs : Nat
  publishedPass : Nat
  consumedPass : Nat
  submittedPass : Nat

def PassiveTimeline.valid (row : PassiveTimeline) : Bool :=
  decide (0 < row.publishedPass ∧ row.publishedPass ≤ row.consumedPass ∧ row.consumedPass ≤ row.submittedPass ∧
    row.arrivalNs ≤ row.publishedNs ∧ row.publishedNs ≤ row.consumedNs ∧ row.consumedNs ≤ row.submittedNs ∧
    row.submittedNs ≤ row.firstTokenNs)

theorem PassiveTimeline.accountsForFirstToken (row : PassiveTimeline) (valid : row.valid = true) :
    (row.publishedNs - row.arrivalNs) + (row.consumedNs - row.publishedNs) +
      (row.submittedNs - row.consumedNs) + (row.firstTokenNs - row.submittedNs) =
      row.firstTokenNs - row.arrivalNs := by
  simp [PassiveTimeline.valid] at valid
  omega

structure HostFirstTokenPath where
  offerId : String
  attemptId : String
  arrivalNs : Nat
  publishedNs : Nat
  receiptNs : Nat
  issueNs : Nat
  resultNs : Nat
  queuedNs : Nat
  socketNs : Nat
  clientNs : Nat
  tokenId : Nat
  expectedTokenId : Nat
  deriving Lean.FromJson

def HostFirstTokenPath.valid (row : HostFirstTokenPath) : Bool :=
  !row.offerId.isEmpty && !row.attemptId.isEmpty && row.tokenId == row.expectedTokenId &&
    row.arrivalNs ≤ row.publishedNs && row.publishedNs ≤ row.receiptNs && row.receiptNs ≤ row.issueNs &&
    row.issueNs ≤ row.resultNs && row.resultNs ≤ row.queuedNs && row.queuedNs ≤ row.socketNs &&
    row.socketNs ≤ row.clientNs

theorem HostFirstTokenPath.accountsForObservedLatency (row : HostFirstTokenPath) (valid : row.valid = true) :
    row.receiptNs - row.publishedNs + (row.issueNs - row.receiptNs) + (row.resultNs - row.issueNs) +
      (row.queuedNs - row.resultNs) + (row.socketNs - row.queuedNs) + (row.clientNs - row.socketNs) =
      row.clientNs - row.publishedNs := by
  simp [HostFirstTokenPath.valid] at valid
  omega

def checkPassiveTimeline (offers : List String) (samples : List PassiveTimeline) : Bool :=
  decide (offers.Nodup ∧ samples.map PassiveTimeline.offerId = offers ∧
    (samples.map PassiveTimeline.attemptId).Nodup) && samples.all PassiveTimeline.valid

structure ForwardWindow where
  pass : Nat
  startLowerNs : Nat
  startUpperNs : Nat
  endLowerNs : Nat
  endUpperNs : Nat

def ForwardWindow.valid (window : ForwardWindow) (row : PassiveTimeline) : Bool :=
  decide (window.pass = row.submittedPass ∧
    row.submittedNs ≤ window.startLowerNs ∧ window.startLowerNs ≤ window.startUpperNs ∧
    row.submittedNs ≤ window.endLowerNs ∧ window.endLowerNs ≤ window.endUpperNs ∧
    window.startLowerNs ≤ window.endUpperNs ∧
    window.startUpperNs ≤ row.firstTokenNs ∧ window.endUpperNs ≤ row.firstTokenNs)

/-- These bounds account for the observed token latency whenever the actual GPU
    boundaries lie within the clock estimates and in stream order. -/
theorem ForwardWindow.contains_partition (window : ForwardWindow) (row : PassiveTimeline)
    (valid : window.valid row = true) {start finish : Nat}
    (beginRange : window.startLowerNs ≤ start ∧ start ≤ window.startUpperNs)
    (endRange : window.endLowerNs ≤ finish ∧ finish ≤ window.endUpperNs)
    (ordered : start ≤ finish) :
    (start - row.submittedNs) + (finish - start) + (row.firstTokenNs - finish) =
      row.firstTokenNs - row.submittedNs ∧
    (window.endLowerNs : Int) - window.startUpperNs ≤ (finish : Int) - start ∧
    (finish : Int) - start ≤ (window.endUpperNs : Int) - window.startLowerNs := by
  simp [ForwardWindow.valid] at valid
  omega

structure FirstOutput where
  producerPass : Nat
  resultPass : Nat
  copyBeginNs : Nat
  copyLowerNs : Nat
  copyUpperNs : Nat
  waitStartNs : Nat
  waitEndNs : Nat
  retrievedNs : Nat
  schedulerNs : Nat
  queuedNs : Nat
  socketNs : Nat

def FirstOutput.valid (out : FirstOutput) (row : PassiveTimeline) (forward : ForwardWindow) : Bool :=
  decide (row.submittedPass ≤ out.producerPass ∧ out.producerPass ≤ out.resultPass ∧
    row.submittedNs ≤ out.copyBeginNs ∧ out.copyBeginNs ≤ out.waitStartNs ∧ out.waitStartNs ≤ out.waitEndNs ∧
    out.copyBeginNs ≤ out.copyLowerNs ∧ forward.endLowerNs ≤ out.copyLowerNs ∧
    out.copyLowerNs ≤ out.copyUpperNs ∧ out.copyUpperNs ≤ out.waitEndNs ∧
    out.waitEndNs ≤ out.retrievedNs ∧ out.retrievedNs ≤ out.schedulerNs ∧ out.schedulerNs ≤ out.queuedNs ∧
    out.queuedNs ≤ out.socketNs ∧ out.socketNs ≤ row.firstTokenNs)

theorem FirstOutput.accountsForPostForward (out : FirstOutput) (row : PassiveTimeline) (forward : ForwardWindow)
    (valid : out.valid row forward = true) {finish copy : Nat}
    (clock : out.copyLowerNs ≤ copy ∧ copy ≤ out.copyUpperNs) (ordered : finish ≤ copy) :
    (copy - finish) + (out.retrievedNs - copy) + (out.queuedNs - out.retrievedNs) +
      (out.socketNs - out.queuedNs) + (row.firstTokenNs - out.socketNs) = row.firstTokenNs - finish := by
  simp [FirstOutput.valid] at valid
  omega

structure LatencyContrast where
  matchedOperations : Nat
  latencyDelta : Int
  goodputDelta : Int

def controlDrift (controls : List Int) : Int :=
  Int.ofNat (controls.foldl (fun worst delta => max worst delta.natAbs) 0)

def LatencyContrast.withinGate (row : LatencyContrast) (latencyDrift goodputDrift : Int) : Bool :=
  decide (0 < row.matchedOperations ∧ row.latencyDelta < -latencyDrift ∧ -goodputDrift ≤ row.goodputDelta)

theorem LatencyContrast.keepsGoodput (row : LatencyContrast) (latencyDrift goodputDrift : Int)
    (qualified : row.withinGate latencyDrift goodputDrift = true) : -goodputDrift ≤ row.goodputDelta := by
  simp [LatencyContrast.withinGate] at qualified
  exact qualified.2.2

def checkPairedLatency (runtimeClear tailsClear : Bool) (latencyControls goodputControls : List Int)
    (contrasts : List LatencyContrast) : Bool :=
  runtimeClear && tailsClear && latencyControls.length == 2 && goodputControls.length == 2 &&
    contrasts.length == 4 && contrasts.all (fun row =>
      row.withinGate (controlDrift latencyControls) (controlDrift goodputControls))

example : checkPairedLatency true true [12, -18] [1, -4] (List.replicate 4 ⟨6, -19, -4⟩) = true := by decide
example : checkPairedLatency true true [12, -18] [1, -4] (List.replicate 4 ⟨6, -18, -4⟩) = false := by decide
example : checkPairedLatency true true [12, -18] [1, -4] (List.replicate 4 ⟨0, -19, -4⟩) = false := by decide

structure DecodeGraphRequest where
  computedUpperBound : Nat
  scheduled : Nat

/-- A graph captured at `bound` can only replay when every live row fits. -/
def decodeGraphFits (bound : Nat) (requests : List DecodeGraphRequest) : Bool :=
  !requests.isEmpty && requests.all (fun row => decide (0 < row.scheduled ∧ row.computedUpperBound + row.scheduled ≤ bound))

theorem graphReplayFitsContext (bound : Nat) (requests : List DecodeGraphRequest)
    (fits : decodeGraphFits bound requests = true) (row : DecodeGraphRequest) (present : row ∈ requests)
    (computed : Nat) (upper : computed ≤ row.computedUpperBound) :
    computed + row.scheduled ≤ bound := by
  have rowFits := (List.all_eq_true.mp (Bool.and_eq_true_iff.mp fits).2) row present
  exact Nat.le_trans (Nat.add_le_add_right upper _) (of_decide_eq_true rowFits).2

structure DecodeGraphStep where
  replayed : Bool
  requests : List DecodeGraphRequest

def checkDecodeGraphBounds (bound : Nat) (batches : List DecodeGraphStep) : Bool :=
  decide (0 < bound) && !batches.isEmpty && batches.all (fun step => !step.replayed || decodeGraphFits bound step.requests)

example : checkDecodeGraphBounds 272 [⟨true, [⟨271, 1⟩]⟩, ⟨false, [⟨272, 1⟩]⟩] = true := by decide
example : checkDecodeGraphBounds 272 [⟨true, [⟨16, 1⟩, ⟨272, 1⟩]⟩] = false := by decide

structure DecodeLengthStep where
  step : Nat
  shortScheduled : Nat
  longScheduled : Nat
  shortActive : Nat
  longActive : Nat
  readyShort : Bool
  readyLong : Bool

def DecodeLengthStep.prefersShort (row : DecodeLengthStep) (readyPolicy : Bool) : Bool :=
  if readyPolicy && row.readyShort != row.readyLong then row.readyShort else row.step % 2 == 0

def DecodeLengthStep.valid (limit : Nat) (enabled : Bool) (row : DecodeLengthStep)
    (readyPolicy : Bool := false) : Bool :=
  decide (0 < row.shortScheduled + row.longScheduled ∧ row.shortScheduled ≤ row.shortActive ∧
          row.longScheduled ≤ row.longActive ∧ row.shortActive + row.longActive ≤ limit) &&
    (!enabled || decide (row.shortActive < limit ∧ row.longActive < limit ∧
      (if row.prefersShort readyPolicy then row.longScheduled = 0 else row.shortScheduled = 0)))

theorem lengthBatchSeparatesCohorts (limit : Nat) (row : DecodeLengthStep)
    (readyPolicy : Bool) (valid : row.valid limit true readyPolicy = true) :
    row.shortScheduled = 0 ∨ row.longScheduled = 0 := by
  simp [DecodeLengthStep.valid] at valid
  have cohort := valid.2.2.2
  by_cases short : row.prefersShort readyPolicy = true
  · exact Or.inr (by simpa [short] using cohort)
  · exact Or.inl (by simpa [short] using cohort)

def checkDecodeLengthBatches (limit : Nat) (enabled : Bool) (steps : List DecodeLengthStep)
    (readyPolicy : Bool := false) : Bool :=
  decide (1 < limit) && !steps.isEmpty && steps.all (fun row => row.valid limit enabled readyPolicy)

example : checkDecodeLengthBatches 16 true [⟨2, 3, 0, 4, 1, false, false⟩,
    ⟨3, 0, 2, 4, 3, false, false⟩] = true := by decide
example : checkDecodeLengthBatches 16 true [⟨2, 3, 1, 4, 1, false, false⟩] = false := by decide
example : checkDecodeLengthBatches 16 true [⟨2, 3, 0, 16, 0, false, false⟩] = false := by decide
example : checkDecodeLengthBatches 16 true [⟨3, 3, 0, 4, 1, true, false⟩] true = true := by decide
example : checkDecodeLengthBatches 16 true [⟨3, 3, 0, 4, 1, true, true⟩] true = false := by decide

end DynamoVerification.HandoffWake
