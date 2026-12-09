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

structure Row where
  clientTtftNs : Nat
  stages : Option Stages
  deriving FromJson

def Row.valid (row : Row) : Bool :=
  row.clientTtftNs > 0 && row.stages.all fun s =>
    let total := s.prefillGenerateNs + s.decodeGenerateNs + s.decodeAdmissionNs +
      s.prefillAdmissionNs.getD 0
    0 < s.prefillGenerateNs && 0 < s.decodeGenerateNs &&
      total ≤ s.serverTtftNs && total ≤ row.clientTtftNs

private def p90 (values : List Nat) : Option Nat :=
  (values.mergeSort)[(90 * values.length + 99) / 100 - 1]?

/-- Removing an observed interval can save at most that interval, with all other times held fixed. -/
theorem removable (ttft stage : Nat) : ttft - (ttft - stage) ≤ stage := by omega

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
  if observedPrefillAdmission.isEmpty then [] else
    [("prefillAdmissionRequests", toJson observedPrefillAdmission.length),
     ("prefillAdmissionNs", DecodeWaitAudit.distribution observedPrefillAdmission),
     ("p90WithoutPrefillAdmissionNs", toJson (withoutStage fun s => s.prefillAdmissionNs.getD 0))]

end DynamoVerification.ServingTraceTail
