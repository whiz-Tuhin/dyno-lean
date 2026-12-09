import Lean.Data.Json

namespace DynamoVerification.DeviceTimeline

structure Observation where
  offerId : String
  attemptId : String
  batchId : Nat
  kvUsableNs : Nat
  scheduledNs : Nat
  launchNs : Nat
  deviceStartNs : Nat
  deviceEndNs : Nat

def ordered (row : Observation) : Prop :=
  0 < row.batchId ∧
  row.kvUsableNs ≤ row.scheduledNs ∧ row.scheduledNs ≤ row.launchNs ∧
  row.launchNs ≤ row.deviceStartNs ∧ row.deviceStartNs < row.deviceEndNs

instance (row : Observation) : Decidable (ordered row) := by
  unfold ordered
  infer_instance

theorem deviceWaitPartitions (row : Observation) (valid : ordered row) :
    (row.scheduledNs - row.kvUsableNs) + (row.launchNs - row.scheduledNs) +
        (row.deviceStartNs - row.launchNs) = row.deviceStartNs - row.kvUsableNs := by
  unfold ordered at valid
  omega

def check (offers : List String) (rows : List Observation) : Bool :=
  decide ((offers.Nodup) ∧ rows.map Observation.offerId = offers ∧
    (rows.map Observation.attemptId).Nodup ∧ rows.Pairwise (fun first second =>
      first.batchId = second.batchId → first.scheduledNs = second.scheduledNs ∧
        first.launchNs = second.launchNs ∧ first.deviceStartNs = second.deviceStartNs ∧
        first.deviceEndNs = second.deviceEndNs)) &&
  rows.all (fun row => !row.offerId.isEmpty && !row.attemptId.isEmpty && decide (ordered row))

structure ScopedObservation where
  clockDomain : String
  row : Observation

/-- Batch and engine-attempt IDs are compared only within their own worker clock domain. -/
def checkScoped (offers : List (String × String)) (samples : List ScopedObservation) : Bool :=
  !offers.isEmpty && decide ((offers.map Prod.fst).Nodup) &&
    samples.map (fun sample => (sample.row.offerId, sample.clockDomain)) == offers &&
    (offers.map Prod.snd).eraseDups.all (fun domain =>
      !domain.isEmpty &&
      let domainOffers := offers.filterMap fun (offer, expected) => if expected == domain then some offer else none
      let domainRows := samples.filterMap fun sample =>
        if sample.clockDomain == domain then some sample.row else none
      check domainOffers domainRows)

structure Rank where
  dpRank : Nat
  workerRank : Nat
  decodeScope : Option String
  deriving BEq, DecidableEq, Lean.FromJson

structure RankedOffer where
  offerId : String
  frontendId : String
  ranks : List Rank
  deriving Lean.FromJson

structure PushReceive where
  notificationsNs : Nat
  connectorReadyNs : Nat
  deriving Lean.FromJson

structure RankedSample where
  offerId : String
  frontendId : String
  rank : Rank
  attemptId : String
  epoch : String
  batch : Nat
  receivers : Nat
  tokens : Nat
  readyNs : Nat
  preparedNs : Nat
  schedulerClock : Option String
  forwardNs : Nat
  workerClock : Option String
  forwardProfilerNs : Nat
  launchProfilerNs : Nat
  kernelProfilerNs : Nat
  kernelEndProfilerNs : Nat
  pushReceive : Option PushReceive
  deriving Lean.FromJson

def RankedSample.sameHostClock (sample : RankedSample) : Bool :=
  sample.schedulerClock.isSome && sample.schedulerClock == sample.workerClock

def RankedSample.valid (sample : RankedSample) : Bool :=
  !sample.epoch.isEmpty && !sample.attemptId.isEmpty &&
  sample.rank.decodeScope.all (! ·.isEmpty) &&
  sample.schedulerClock.all (! ·.isEmpty) && sample.workerClock.all (! ·.isEmpty) &&
  sample.pushReceive.all (fun receive =>
    decide (0 < receive.notificationsNs ∧ receive.notificationsNs ≤ receive.connectorReadyNs ∧
      receive.connectorReadyNs ≤ sample.forwardNs ∧
      (sample.sameHostClock → receive.connectorReadyNs ≤ sample.readyNs))) &&
  decide (0 < sample.batch ∧ 0 < sample.receivers ∧ 0 < sample.tokens ∧
    0 < sample.readyNs ∧ sample.readyNs ≤ sample.preparedNs ∧
    0 < sample.forwardNs ∧ (sample.sameHostClock → sample.preparedNs ≤ sample.forwardNs) ∧
    sample.forwardProfilerNs ≤ sample.launchProfilerNs ∧
    sample.launchProfilerNs ≤ sample.kernelProfilerNs ∧ sample.kernelProfilerNs < sample.kernelEndProfilerNs)

def RankedSample.sameDispatch (first second : RankedSample) : Bool :=
  first.epoch == second.epoch && first.batch == second.batch && first.attemptId == second.attemptId &&
  first.rank.decodeScope == second.rank.decodeScope &&
  first.rank.dpRank == second.rank.dpRank && first.receivers == second.receivers && first.tokens == second.tokens &&
  first.readyNs == second.readyNs && first.preparedNs == second.preparedNs && first.schedulerClock == second.schedulerClock

def checkRanked (offers : List RankedOffer) (samples : List RankedSample) : Bool :=
  let expected := offers.flatMap fun offer => offer.ranks.map fun rank => (offer.offerId, offer.frontendId, rank)
  !offers.isEmpty && decide ((offers.map RankedOffer.offerId).Nodup ∧ (offers.map RankedOffer.frontendId).Nodup) &&
  offers.all (fun offer => !offer.offerId.isEmpty && !offer.frontendId.isEmpty &&
    !offer.ranks.isEmpty && decide offer.ranks.Nodup) &&
  samples.map (fun sample => (sample.offerId, sample.frontendId, sample.rank)) == expected &&
  samples.all RankedSample.valid &&
  decide (samples.Pairwise fun first second =>
    (first.offerId = second.offerId → first.sameDispatch second) ∧
    (first.epoch = second.epoch → first.attemptId = second.attemptId → first.offerId = second.offerId))

/-- Use the last expected rank only when every receive and the scheduler share a clock. -/
def lastRankReadyToReport (samples : List RankedSample) : Option Nat := do
  let first ← samples.head?
  let clocksMatch := samples.all (fun sample => sample.sameHostClock && first.sameDispatch sample)
  if !clocksMatch then none else
    let receipts ← samples.mapM RankedSample.pushReceive
    let lastReady := receipts.foldl (fun latest receive => max latest receive.connectorReadyNs) 0
    some (first.readyNs - lastReady)

theorem reportWaitPartitions (connectorReady reported prepared : Nat)
    (afterReceive : connectorReady ≤ reported) (afterReport : reported ≤ prepared) :
    (reported - connectorReady) + (prepared - reported) = prepared - connectorReady := by
  omega

structure ForwardMember where
  frontendId : String
  attemptId : String
  readyNs : Nat
  receivers : Nat
  tokens : Nat
  deriving BEq, Lean.FromJson

structure ForwardDispatch where
  epoch : String
  batch : Nat
  schedulerClock : Option String
  preparedNs : Nat
  members : List ForwardMember
  deriving Lean.FromJson

structure ForwardEvents where
  ordinal : Nat
  mode : String
  dispatch : Option ForwardDispatch
  forwardBeginNs : Nat
  forwardEndNs : Nat
  deviceBeginOffsetNs : Nat
  deviceEndOffsetNs : Nat
  deriving Lean.FromJson

structure ForwardEventCapture where
  rank : Rank
  workerClock : Option String
  batches : List ForwardEvents
  deriving Lean.FromJson

def ForwardEventCapture.valid (capture : ForwardEventCapture) : Bool :=
  let members := capture.batches.flatMap fun row => row.dispatch.map (·.members) |>.getD []
  capture.rank.decodeScope.any (! ·.isEmpty) && capture.workerClock.all (! ·.isEmpty) &&
  !capture.batches.isEmpty &&
  decide ((members.map (·.frontendId)).Nodup ∧ (members.map (·.attemptId)).Nodup) &&
  capture.batches.map (·.ordinal) == (List.range capture.batches.length).map (· + 1) &&
  capture.batches.all (fun row =>
    ["eager", "piecewise", "full"].contains row.mode && row.forwardBeginNs > 0 &&
    row.forwardBeginNs ≤ row.forwardEndNs && row.deviceBeginOffsetNs < row.deviceEndOffsetNs &&
    row.dispatch.all (fun dispatch =>
      !dispatch.epoch.isEmpty && dispatch.batch > 0 && dispatch.schedulerClock.all (! ·.isEmpty) &&
      !(dispatch.members.isEmpty) &&
      (if capture.workerClock.isSome && capture.workerClock == dispatch.schedulerClock
       then dispatch.preparedNs ≤ row.forwardBeginNs else true) &&
      dispatch.members.all (fun member => !member.frontendId.isEmpty && !member.attemptId.isEmpty &&
        member.receivers > 0 && member.tokens > 0 && 0 < member.readyNs && member.readyNs ≤ dispatch.preparedNs))) &&
  decide (capture.batches.Pairwise fun first second =>
    first.forwardEndNs ≤ second.forwardBeginNs ∧ first.deviceEndOffsetNs ≤ second.deviceBeginOffsetNs)

structure ForwardClaim where
  rank : Rank
  dispatch : ForwardDispatch
  member : ForwardMember

def ForwardEventCapture.claims (capture : ForwardEventCapture) : List ForwardClaim :=
  capture.batches.flatMap fun batch =>
    batch.dispatch.map (fun dispatch => dispatch.members.map (ForwardClaim.mk capture.rank dispatch)) |>.getD []

def ForwardClaim.sameDispatch (first second : ForwardClaim) : Bool :=
  first.rank.decodeScope == second.rank.decodeScope && first.rank.dpRank == second.rank.dpRank &&
  first.dispatch.epoch == second.dispatch.epoch && first.dispatch.batch == second.dispatch.batch &&
  first.dispatch.preparedNs == second.dispatch.preparedNs &&
  first.dispatch.schedulerClock == second.dispatch.schedulerClock && first.member == second.member

def checkForwardEvents (offers : List RankedOffer) (captures : List ForwardEventCapture) : Bool :=
  let claims := captures.flatMap ForwardEventCapture.claims
  let expectedRanks := (offers.flatMap (·.ranks)).eraseDups
  !offers.isEmpty && decide ((offers.map RankedOffer.offerId).Nodup ∧ (offers.map RankedOffer.frontendId).Nodup) &&
  decide ((captures.map (·.rank)).Nodup) && captures.all ForwardEventCapture.valid &&
  captures.length == expectedRanks.length && expectedRanks.all (fun rank => captures.any (·.rank == rank)) &&
  offers.all (fun offer =>
    let rows := claims.filter (fun row => row.member.frontendId == offer.frontendId)
    !offer.offerId.isEmpty && !offer.frontendId.isEmpty && !offer.ranks.isEmpty && decide offer.ranks.Nodup &&
    rows.length == offer.ranks.length && offer.ranks.all (fun rank => rows.any (·.rank == rank)) &&
    rows.head?.any (fun first => rows.all (first.sameDispatch ·)))

structure NativeForwardStep where
  batch : Nat
  beginNs : Nat
  endNs : Nat
  deriving Lean.FromJson

structure NativeTokenPath where
  offerId : String
  tokenIds : List Nat
  batchIds : List Nat
  deriving Lean.FromJson

structure NativeForwardCadenceArm where
  steps : List NativeForwardStep
  tail : List NativeTokenPath
  deriving Lean.FromJson

structure NativeTokenGap where
  totalNs : Nat
  producingNs : Nat
  interveningNs : Nat
  outsideNs : Nat

private def splitNativeTokenGap (steps : Array NativeForwardStep) (before after : Nat) :
    Option NativeTokenGap := do
  if before == 0 || before ≥ after then none else
    let previous ← steps[before - 1]?
    let next ← steps[after - 1]?
    let intervening ← (List.range (after - before - 1)).mapM fun offset =>
      steps[before + offset]?.map fun step => step.endNs - step.beginNs
    let total := next.beginNs - previous.beginNs
    let producing := previous.endNs - previous.beginNs
    let other := intervening.sum
    if producing + other ≤ total then some ⟨total, producing, other, total - producing - other⟩ else none

def NativeForwardCadenceArm.gaps (arm : NativeForwardCadenceArm) (offers : List String) (tokens : Nat) :
    Option (List NativeTokenGap) := do
  if offers.isEmpty || offers.any (·.isEmpty) || !decide offers.Nodup || tokens < 2 ||
      arm.tail.map (·.offerId) != offers ||
      arm.steps.map (·.batch) != (List.range arm.steps.length).map (· + 1) ||
      !(arm.steps.all fun step => step.beginNs < step.endNs) ||
      !((arm.steps.zip (arm.steps.drop 1)).all fun (first, second) => first.endNs ≤ second.beginNs) then none
  else
    let steps := arm.steps.toArray
    let gaps ← arm.tail.mapM fun path => do
      if path.tokenIds.length != tokens || path.batchIds.length != tokens then none
      else (path.batchIds.zip (path.batchIds.drop 1)).mapM fun (before, after) =>
        splitNativeTokenGap steps before after
    some gaps.flatten

theorem nativeTokenGapPartition (total producing intervening : Nat)
    (contained : producing + intervening ≤ total) :
    producing + intervening + (total - producing - intervening) = total := by
  omega

structure ActivityInterval where
  startNs : Nat
  endNs : Nat
  deriving BEq, DecidableEq, Lean.FromJson

structure SubmissionGap where
  interval : ActivityInterval
  apiEntryNs : Int
  apiExitNs : Int
  deriving Lean.FromJson

def SubmissionGap.clip (gap : SubmissionGap) (time : Int) : Nat :=
  min gap.interval.endNs (max gap.interval.startNs time.toNat)

def SubmissionGap.beforeEntry (gap : SubmissionGap) : Nat :=
  gap.clip gap.apiEntryNs - gap.interval.startNs

def SubmissionGap.duringApi (gap : SubmissionGap) : Nat :=
  gap.clip gap.apiExitNs - gap.clip gap.apiEntryNs

def SubmissionGap.afterExit (gap : SubmissionGap) : Nat :=
  gap.interval.endNs - gap.clip gap.apiExitNs

/-- Count overlapping streams once by extending the rightmost covered boundary. -/
def coveredNs (intervals : List ActivityInterval) : Nat :=
  let ordered := intervals.mergeSort fun first second => first.startNs ≤ second.startNs
  (ordered.foldl (fun (endNs, busy) interval =>
    (max endNs interval.endNs, busy + (interval.endNs - max endNs interval.startNs))) (0, 0)).2

private def uncovered (intervals : List ActivityInterval) : List ActivityInterval :=
  let ordered := intervals.mergeSort fun first second => first.startNs ≤ second.startNs
  (ordered.foldl (fun (endNs, gaps) interval =>
    (max endNs interval.endNs,
      if endNs < interval.startNs then ⟨endNs, interval.startNs⟩ :: gaps else gaps)) (0, [])).2

structure ActivityWindow where
  batch : Nat
  spanNs : Nat
  correlatedKernels : List ActivityInterval
  observedActivity : List ActivityInterval
  submissionGaps : Option (List SubmissionGap)
  deriving Lean.FromJson

def ActivityWindow.validGaps (window : ActivityWindow) : Bool :=
  window.submissionGaps.all fun gaps =>
    let actual := uncovered (window.correlatedKernels ++ window.observedActivity)
    decide ((gaps.map (·.interval)).Nodup) &&
    gaps.all (fun gap => actual.contains gap.interval &&
      gap.apiEntryNs ≤ gap.apiExitNs && gap.apiEntryNs ≤ Int.ofNat gap.interval.endNs)

def ActivityWindow.valid (window : ActivityWindow) : Bool :=
  let contained (interval : ActivityInterval) :=
    interval.startNs < interval.endNs && interval.endNs ≤ window.spanNs
  window.batch > 0 && window.spanNs > 0 &&
  window.correlatedKernels.all contained && window.observedActivity.all contained &&
  window.correlatedKernels.any (·.startNs == 0) &&
  window.correlatedKernels.any (·.endNs == window.spanNs) && window.validGaps

def ActivityWindow.coverage (window : ActivityWindow) : Option (Nat × Nat) :=
  let correlated := coveredNs window.correlatedKernels
  let observed := coveredNs (window.correlatedKernels ++ window.observedActivity)
  if correlated ≤ observed ∧ observed ≤ window.spanNs then some (correlated, observed) else none

theorem activityPartition (correlated observed span : Nat)
    (included : correlated ≤ observed) (bounded : observed ≤ span) :
    correlated + (observed - correlated) + (span - observed) = span := by
  omega

theorem submissionGapPartition (start entry exit finish : Nat)
    (entered : start ≤ entry) (returned : entry ≤ exit) (finished : exit ≤ finish) :
    (entry - start) + (exit - entry) + (finish - exit) = finish - start := by
  omega

end DynamoVerification.DeviceTimeline
