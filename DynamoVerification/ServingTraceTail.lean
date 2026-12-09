import DynamoVerification.DecodeWaitAudit
import DynamoVerification.PrefillPoolTiming

namespace DynamoVerification.ServingTraceTail

open Lean

structure Stages where
  serverTtftNs : Nat
  prefillGenerateNs : Nat
  decodeGenerateNs : Nat
  decodeAdmissionNs : Nat
  prefillAdmissionNs : Option Nat := none
  deriving FromJson

structure ReportedPrompt where
  tokens : Nat
  cacheReadTokens : Nat
  deriving FromJson

structure Row where
  clientTtftNs : Nat
  stages : Option Stages
  reportedPrompt : Option ReportedPrompt := none
  prefillNative : Option (List PrefillPoolTiming.Row) := none
  deriving FromJson

def Row.valid (row : Row) : Bool :=
  row.clientTtftNs > 0 &&
    row.reportedPrompt.all (fun usage => 0 < usage.tokens && usage.cacheReadTokens ≤ usage.tokens) &&
    row.prefillNative.all (fun ranks =>
      ranks.map (·.rank) == [some 0, some 1, some 2, some 3] && row.stages.any fun s =>
        ranks.all fun rank => rank.valid && rank.peerReads.isSome &&
          rank.forwardNs - rank.queuedNs ≤ s.prefillGenerateNs) &&
    row.stages.all fun s =>
    let total := s.prefillGenerateNs + s.decodeGenerateNs + s.decodeAdmissionNs +
      s.prefillAdmissionNs.getD 0
    0 < s.prefillGenerateNs && 0 < s.decodeGenerateNs &&
      total ≤ s.serverTtftNs && total ≤ row.clientTtftNs

private def percentile (p : Nat) (sorted : List Nat) : Option Nat :=
  sorted[(p * sorted.length + 99) / 100 - 1]?

private def p90 (values : List Nat) : Option Nat :=
  percentile 90 values.mergeSort

/-- Removing an observed interval can save at most that interval, with all other times held fixed. -/
theorem removable (ttft stage : Nat) : ttft - (ttft - stage) ≤ stage := by omega

/-- Progress on another dependency cannot advance readiness while the unmodified latest one remains. -/
theorem unchanged_last_poll (last others advanced : Nat) (previous : others ≤ last)
    (faster : advanced ≤ others) : max last others - max last advanced = 0 := by omega

/-- With earlier work held fixed, the observed stream floor can only reduce modeled savings. -/
theorem stream_floor_caps_advance (before after floor : Nat) :
    max before floor - max after floor ≤ before - after := by omega

theorem stream_floor_hides_advance (before after floor : Nat) (fixed : before ≤ floor) :
    max before floor - max after floor = 0 := by omega

/-- If the fixed dependency finishes later, advancing KV readiness can save less time. -/
theorem later_dependency_caps_advance (before after earlier later : Nat) (ordered : earlier ≤ later) :
    max before later - max after later ≤ max before earlier - max after earlier := by omega

private def summarizeLongPromptHeadroom (rows : List Row) : List (String × Json) := Id.run do
  if !(rows.any (·.reportedPrompt.isSome)) then return []
  let byCohort (isLongPrompt : ReportedPrompt → Bool) :=
    let cohort := rows.filter fun row => row.reportedPrompt.any isLongPrompt
    let adjusted (divisor : Nat) :=
      (rows.map fun row =>
        let measuredPrefill := (row.stages.map (·.prefillGenerateNs)).getD 0
        row.clientTtftNs - if row.reportedPrompt.any isLongPrompt then measuredPrefill / divisor else 0).mergeSort
    let excluded := adjusted 1
    let halved := adjusted 2
    Json.mkObj [("offers", toJson cohort.length),
      ("joinedOffers", toJson (cohort.countP (·.stages.isSome))),
      ("p90WithoutPrefillNs", toJson (percentile 90 excluded)),
      ("p99WithoutPrefillNs", toJson (percentile 99 excluded)),
      ("p90WithHalfPrefillNs", toJson (percentile 90 halved))]
  return [("reportedPromptOffers", toJson (rows.countP (·.reportedPrompt.isSome))),
    ("wholeRunP99Ns", toJson (percentile 99 (rows.map (·.clientTtftNs)).mergeSort)),
    ("longPromptPrefillHeadroom", Json.mkObj [
      ("halfOrMoreCacheRead", byCohort (fun r => r.tokens ≥ 65536 && 2 * r.cacheReadTokens ≥ r.tokens)),
      ("lessThanHalfCacheRead", byCohort (fun r => r.tokens ≥ 65536 && 2 * r.cacheReadTokens < r.tokens))])]

private def maxNat (values : List Nat) : Nat := values.foldl max 0

private structure TransferReplay where
  before : Nat
  after : Nat
  schedule : Nat
  stream : Option (Nat × Nat)
  attestedReaders : Bool
  readerDependency : Option (Nat × Nat)

private def transferReplay (ranks : List PrefillPoolTiming.Row) : Option TransferReplay := do
  if !(ranks.any fun rank => rank.peerReads.any (fun reads => reads.groups.any (·.observedTransfers.isSome))) then
    none
  else
    let earlierPolls ← ranks.mapM fun rank => do
      let advance ← rank.observedRemoteOverlap
      return rank.polledNs - advance
    let commonBounds (dependency : PrefillPoolTiming.Row → Option (Nat × Nat)) :=
      (ranks.mapM dependency).map fun bounds => (maxNat (bounds.map Prod.fst), maxNat (bounds.map Prod.snd))
    let readers := ranks.all fun rank => rank.gpuIssue.any (·.profiler.kvReader.isSome)
    return ⟨maxNat (ranks.map (·.polledNs)), maxNat earlierPolls, maxNat (ranks.map (·.scheduledNs)),
      commonBounds PrefillPoolTiming.Row.sameStreamCompletion, readers,
      commonBounds PrefillPoolTiming.Row.kvReaderDependencyCompletion⟩

private def TransferReplay.advance (replay : TransferReplay) (floor : Nat) : Nat :=
  max replay.before floor - max replay.after floor

private def summarizeTransferReplay (rows : List Row) (tailCut : Nat) : List (String × Json) := Id.run do
  let estimates := rows.map fun row => (row.clientTtftNs, row.prefillNative.bind transferReplay)
  let covered := estimates.filterMap Prod.snd
  if covered.isEmpty then return []
  let withStreams := covered.filterMap fun replay => replay.stream.map fun (lo, hi) =>
    (replay.advance (max replay.schedule hi), replay.advance (max replay.schedule lo))
  let replayP90 (saved : TransferReplay → Nat) :=
    p90 (estimates.map fun (measured, estimate) => measured - (estimate.map saved).getD 0)
  let withFixedSchedule := replayP90 fun estimate => estimate.advance estimate.schedule
  let withFixedDependency (field : TransferReplay → Option (Nat × Nat)) (choose : Nat × Nat → Nat) :=
    replayP90 fun estimate => ((field estimate).map fun span => estimate.advance (max estimate.schedule (choose span))).getD 0
  let readers := covered.countP (·.attestedReaders)
  let readerFloors := covered.filterMap fun estimate => estimate.readerDependency.map fun (lo, hi) =>
    (estimate.advance (max estimate.schedule hi), estimate.advance (max estimate.schedule lo))
  return [("nativeTransferDependencyReplay", Json.mkObj ([
    ("offersWithCompleteFourRankTransferCoverage", toJson covered.length),
    ("tailOffersWithCompleteFourRankTransferCoverage",
      toJson (estimates.countP fun (ttft, estimate) => ttft ≥ tailCut && estimate.isSome)),
    ("advanceOfLatestPollNs", DecodeWaitAudit.distribution (covered.map fun estimate => estimate.before - estimate.after)),
    ("p90IfScheduleMovesWithReadinessNs", toJson (replayP90 fun estimate => estimate.before - estimate.after)),
    ("advanceWithObservedScheduleFixedNs", DecodeWaitAudit.distribution (covered.map fun estimate => estimate.advance estimate.schedule)),
    ("offersWithPollSavingsHiddenByFixedSchedule", toJson (covered.countP fun estimate =>
      estimate.before > estimate.after && estimate.advance estimate.schedule == 0)),
    ("p90WithObservedScheduleFixedNs", toJson withFixedSchedule),
    ("offersWithAllFourStreamPredecessors", toJson withStreams.length),
    ("tailOffersWithAllFourStreamPredecessors", toJson (estimates.countP fun (ttft, estimate) =>
      ttft ≥ tailCut && estimate.any (·.stream.isSome)))] ++
    (if withStreams.isEmpty then [] else [
      ("advanceLowerWithFixedScheduleAndStreamNs", DecodeWaitAudit.distribution (withStreams.map Prod.fst)),
      ("advanceUpperWithFixedScheduleAndStreamNs", DecodeWaitAudit.distribution (withStreams.map Prod.snd)),
      ("p90LowerWithFixedScheduleAndStreamNs", toJson (withFixedDependency (·.stream) Prod.fst)),
      ("p90UpperWithFixedScheduleAndStreamNs", toJson (withFixedDependency (·.stream) Prod.snd))]) ++
    (if readers == 0 then [] else [
      ("offersWithAllFourAttestedKvReaders", toJson readers),
      ("offersWithAllFourObservedReaderDependencies", toJson readerFloors.length),
      ("tailOffersWithAllFourObservedReaderDependencies", toJson (estimates.countP fun (ttft, estimate) =>
        ttft ≥ tailCut && estimate.any (·.readerDependency.isSome)))] ++
      if readerFloors.isEmpty then [] else [
        ("advanceLowerWithFixedReaderDependenciesNs", DecodeWaitAudit.distribution (readerFloors.map Prod.fst)),
        ("advanceUpperWithFixedReaderDependenciesNs", DecodeWaitAudit.distribution (readerFloors.map Prod.snd)),
        ("p90LowerWithFixedReaderDependenciesNs", toJson (withFixedDependency (·.readerDependency) Prod.fst)),
        ("p90UpperWithFixedReaderDependenciesNs", toJson (withFixedDependency (·.readerDependency) Prod.snd))])))]

private def summarizeNative (rows : List Row) : List (String × Json) := Id.run do
  let observed := rows.filterMap (·.prefillNative)
  if observed.isEmpty then return []
  let maxRank (ranks : List PrefillPoolTiming.Row) (interval : PrefillPoolTiming.Row → Nat) :=
    (ranks.map interval).foldl max 0
  let dist (interval : PrefillPoolTiming.Row → Nat) :=
    DecodeWaitAudit.distribution (observed.map (maxRank · interval))
  let replay (advance : List PrefillPoolTiming.Row → Nat) :=
    p90 (rows.map fun row => row.clientTtftNs - (row.prefillNative.map advance).getD 0)
  let readyWait (rank : PrefillPoolTiming.Row) := rank.forwardNs - rank.polledNs
  let earlierPoll (rank : PrefillPoolTiming.Row) := rank.polledNs - rank.peerOverlapBound
  let advanceLatestPoll (ranks : List PrefillPoolTiming.Row) :=
    maxRank ranks (·.polledNs) - maxRank ranks earlierPoll
  let checkedStreamWork (ranks : List PrefillPoolTiming.Row) :=
    ranks.all (·.gpuIssue.isSome) && ranks.any (·.sameStreamFloor.isSome)
  let afterStreamFloor (ranks : List PrefillPoolTiming.Row) :=
    let floor := maxRank ranks (fun rank => rank.sameStreamFloor.getD 0)
    max (maxRank ranks (·.polledNs)) floor - max (maxRank ranks earlierPoll) floor
  let streamRows := observed.filter checkedStreamWork
  let streamDetails := if streamRows.isEmpty then [] else
    [("offersWithObservedSameStreamWork", toJson streamRows.length),
     ("offersWithAllModeledPollSavingsHiddenBySameStreamWork", toJson (streamRows.countP fun ranks =>
       advanceLatestPoll ranks > 0 && afterStreamFloor ranks == 0)),
     ("advanceAfterObservedSameStreamWorkNs", DecodeWaitAudit.distribution (streamRows.map afterStreamFloor)),
     ("p90ApplyingIdealOverlapAfterSameStreamWorkNs", toJson (replay fun ranks =>
       if checkedStreamWork ranks then afterStreamFloor ranks else 0))]
  let tailCut := (p90 (rows.map (·.clientTtftNs))).getD 0
  let tail := rows.filter fun row => row.clientTtftNs ≥ tailCut
  let device := observed.flatMap (fun ranks => ranks.filterMap PrefillPoolTiming.Row.pollToKernelBounds)
  let deviceDetails := if device.isEmpty then [] else [
    ("rankLoadsWithDeviceIssue", toJson device.length),
    ("offersWithAllFourDeviceIssues", toJson (observed.countP fun ranks =>
      ranks.all fun rank => rank.gpuIssue.isSome)),
    ("pollToFirstKernelLowerNs", DecodeWaitAudit.distribution (device.map Prod.fst)),
    ("pollToFirstKernelUpperNs", DecodeWaitAudit.distribution (device.map Prod.snd)),
    ("markerHostBracketWidthNs", DecodeWaitAudit.distribution (device.map fun (lower, upper) => upper - lower))]
  return [("nativePrefill", Json.mkObj ([
    ("offersWithAllFourRanks", toJson observed.length),
    ("offersWithoutAllFourRanks", toJson (rows.length - observed.length)),
    ("offersAtOrAboveClientP90", toJson tail.length),
    ("tailOffersWithAllFourRanks", toJson (tail.countP (·.prefillNative.isSome))),
    ("tailOffersWithObservedSameStreamWork", toJson (tail.countP fun row => row.prefillNative.any checkedStreamWork)),
    ("maxRankReadNs", dist (fun rank => rank.readFinishedNs - rank.slotReadyNs)),
    ("maxRankSlotFenceNs", dist (fun rank => rank.slotReadyNs - rank.dequeuedNs)),
    ("maxRankHostReadyToForwardNs", dist readyWait),
    ("maxRankIdealPeerOverlapNs", dist PrefillPoolTiming.Row.peerOverlapBound),
    ("latestPollAdvanceWithIdealPeerOverlapNs", DecodeWaitAudit.distribution (observed.map advanceLatestPoll)),
    ("p90ApplyingIdealPeerOverlapToLatestPollNs", toJson (replay advanceLatestPoll)),
    ("p90RemovingObservedHostReadyToForwardNs", toJson (replay (maxRank · readyWait)))] ++ deviceDetails ++ streamDetails ++
      PrefillPoolTiming.summarizeTransferWindows observed.flatten ++ summarizeTransferReplay rows tailCut))]

def summarize (rows : List Row) : List (String × Json) :=
  let matched := rows.filterMap (·.stages)
  let total := p90 (rows.map (·.clientTtftNs))
  let withoutStage (interval : Stages → Nat) :=
    p90 (rows.map fun row => row.clientTtftNs - (row.stages.map interval).getD 0)
  let observedPrefillAdmission := matched.filterMap (·.prefillAdmissionNs)
  [("profiledRequests", toJson rows.length), ("joinedRequests", toJson matched.length),
   ("clientP90Ns", toJson total),
   ("prefillGenerateNs", DecodeWaitAudit.distribution (matched.map (·.prefillGenerateNs))),
   ("decodeGenerateNs", DecodeWaitAudit.distribution (matched.map (·.decodeGenerateNs))),
   ("decodeAdmissionNs", DecodeWaitAudit.distribution (matched.map (·.decodeAdmissionNs))),
   ("p90WithoutPrefillGenerateNs", toJson (withoutStage (·.prefillGenerateNs))),
   ("p90WithoutDecodeGenerateNs", toJson (withoutStage (·.decodeGenerateNs))),
   ("p90WithoutDecodeAdmissionNs", toJson (withoutStage (·.decodeAdmissionNs)))] ++
  summarizeLongPromptHeadroom rows ++
  summarizeNative rows ++
  (if observedPrefillAdmission.isEmpty then [] else
    [("prefillAdmissionRequests", toJson observedPrefillAdmission.length),
     ("prefillAdmissionNs", DecodeWaitAudit.distribution observedPrefillAdmission),
     ("p90WithoutPrefillAdmissionNs", toJson (withoutStage fun s => s.prefillAdmissionNs.getD 0))])

end DynamoVerification.ServingTraceTail
