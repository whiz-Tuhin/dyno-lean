import DynamoVerification.DecodeWaitAudit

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
  deriving FromJson

def Row.valid (row : Row) : Bool :=
  row.clientTtftNs > 0 &&
    row.reportedPrompt.all (fun usage => 0 < usage.tokens && usage.cacheReadTokens ≤ usage.tokens) &&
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
  (if observedPrefillAdmission.isEmpty then [] else
    [("prefillAdmissionRequests", toJson observedPrefillAdmission.length),
     ("prefillAdmissionNs", DecodeWaitAudit.distribution observedPrefillAdmission),
     ("p90WithoutPrefillAdmissionNs", toJson (withoutStage fun s => s.prefillAdmissionNs.getD 0))])

end DynamoVerification.ServingTraceTail
