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
  let advanceLatestPoll (ranks : List PrefillPoolTiming.Row) :=
    maxRank ranks (·.polledNs) - maxRank ranks (fun rank => rank.polledNs - rank.peerOverlapBound)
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
    ("maxRankReadNs", dist (fun rank => rank.readFinishedNs - rank.slotReadyNs)),
    ("maxRankSlotFenceNs", dist (fun rank => rank.slotReadyNs - rank.dequeuedNs)),
    ("maxRankHostReadyToForwardNs", dist readyWait),
    ("maxRankIdealPeerOverlapNs", dist PrefillPoolTiming.Row.peerOverlapBound),
    ("latestPollAdvanceWithIdealPeerOverlapNs", DecodeWaitAudit.distribution (observed.map advanceLatestPoll)),
    ("p90ApplyingIdealPeerOverlapToLatestPollNs", toJson (replay advanceLatestPoll)),
    ("p90RemovingObservedHostReadyToForwardNs", toJson (replay (maxRank · readyWait)))] ++ deviceDetails))]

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
