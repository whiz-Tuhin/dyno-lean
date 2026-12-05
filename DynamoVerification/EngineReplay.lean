import Std

namespace DynamoVerification.EngineReplay

structure Request where
  id : String
  arrivalUs : Nat
  inputTokens : Nat
  outputTokens : Nat
  deriving DecidableEq

structure Completion where
  request : Request
  firstTokenUs : Nat
  lastTokenUs : Nat
  terminalUs : Nat

structure Limits where
  ttftUs : Nat
  meanItlUs : Nat

def chronological (completion : Completion) : Bool :=
  let request := completion.request
  !request.id.isEmpty && decide (0 < request.inputTokens ∧ 2 ≤ request.outputTokens ∧
    request.arrivalUs ≤ completion.firstTokenUs ∧ completion.firstTokenUs ≤ completion.lastTokenUs ∧
    completion.lastTokenUs ≤ completion.terminalUs)

/-- Mean inter-token latency is computed from the elapsed time between the first and last token. -/
def qualifies (limits : Limits) (completion : Completion) : Bool :=
  decide (completion.firstTokenUs - completion.request.arrivalUs ≤ limits.ttftUs ∧
    completion.lastTokenUs - completion.firstTokenUs ≤
      limits.meanItlUs * (completion.request.outputTokens - 1))

/-- The completion ledger must cover the trusted requests in order with their original budgets. -/
def check (limits : Limits) (offered : List Request) (completed : List Completion) : Option Nat :=
  if (offered.map Request.id).Nodup ∧ completed.map Completion.request = offered ∧
      completed.all chronological then
    some (completed.countP (qualifies limits))
  else none

theorem accepted_count_le_offered (limits : Limits) (offered : List Request)
    (completed : List Completion) (count : Nat) (accepted : check limits offered completed = some count) :
    count ≤ offered.length := by
  unfold check at accepted
  split at accepted
  · rename_i complete
    have length := congrArg List.length complete.2.1
    have size : completed.length = offered.length := by simpa using length
    rw [← Option.some.inj accepted, ← size]
    exact List.countP_le_length
  · simp at accepted

end DynamoVerification.EngineReplay

namespace DynamoVerification.LiveServing

structure Request where
  ordinal : Nat
  dispatchDelayNs : Nat
  ttftNs : Nat
  elapsedNs : Nat
  completionTokens : Nat

structure Workload where
  requests : Nat
  outputTokens : Nat
  ttftSloNs : Nat
  responseSloNs : Nat

def qualifies (workload : Workload) (row : Request) : Bool :=
  decide (row.dispatchDelayNs + row.ttftNs ≤ workload.ttftSloNs ∧
    row.dispatchDelayNs + row.elapsedNs ≤ workload.responseSloNs)

/-- A valid observation contains one ordered, well-formed stream for every offer. -/
def check (workload : Workload) (rows : List Request) : Option Nat :=
  if rows.map Request.ordinal = List.range workload.requests ∧
      rows.all (fun row => decide (0 < row.ttftNs ∧ row.ttftNs ≤ row.elapsedNs ∧
        row.completionTokens = workload.outputTokens)) then
    some (rows.countP (qualifies workload))
  else none

theorem accepted_count_le_offered (workload : Workload) (rows : List Request)
    (count : Nat) (accepted : check workload rows = some count) : count ≤ workload.requests := by
  unfold check at accepted
  split at accepted
  · rename_i ledger
    have size : rows.length = workload.requests := by
      simpa using congrArg List.length ledger.1
    rw [← Option.some.inj accepted, ← size]
    exact List.countP_le_length
  · simp at accepted

end DynamoVerification.LiveServing
