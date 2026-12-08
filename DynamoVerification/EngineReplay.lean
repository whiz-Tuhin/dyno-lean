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

structure QueueInterval where
  enteredUs : Nat
  releasedUs : Nat
  reportedWaitUs : Nat

def QueueInterval.consistent (interval : QueueInterval) (completion : Completion) : Prop :=
  completion.request.arrivalUs ≤ interval.enteredUs ∧ interval.enteredUs ≤ interval.releasedUs ∧
    interval.releasedUs ≤ completion.firstTokenUs ∧
    interval.reportedWaitUs = interval.releasedUs - interval.enteredUs

instance (interval : QueueInterval) (completion : Completion) : Decidable (interval.consistent completion) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _))

theorem QueueInterval.wait_le_first_token (interval : QueueInterval) (completion : Completion)
    (checked : interval.consistent completion) :
    interval.reportedWaitUs ≤ completion.firstTokenUs - completion.request.arrivalUs := by
  unfold consistent at checked
  omega

structure Admission where
  ordinal : Nat
  atUs : Nat
  isReadmission : Bool

structure AdmissionHistory where
  firstAdmittedUs : Nat
  reportedAdmissions : Nat
  reportedReadmissions : Nat
  engine : List Admission

def AdmissionHistory.consistent (history : AdmissionHistory) (completion : Completion)
    (queue : Option QueueInterval) : Bool :=
  let availableUs := (queue.map (·.releasedUs)).getD completion.request.arrivalUs
  match history.engine with
  | [] => false
  | initial :: subsequent =>
    decide (availableUs ≤ initial.atUs ∧ initial.atUs ≤ completion.firstTokenUs) &&
      initial.atUs == history.firstAdmittedUs &&
      history.engine.length == history.reportedAdmissions &&
      subsequent.length == history.reportedReadmissions &&
      (history.engine.zipIdx).all (fun (event, index) =>
        event.ordinal == index && event.isReadmission == (index != 0) &&
          decide (event.atUs ≤ completion.terminalUs)) &&
      decide ((history.engine.map (·.atUs)).Pairwise (· ≤ ·))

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

namespace DynamoVerification.CoDesign

structure Workload where
  limits : EngineReplay.Limits
  responseUs : Nat
  windowUs : Nat
  gpuCount : Nat
  offered : List EngineReplay.Request

structure Outcome where
  request : EngineReplay.Request
  failed : Bool
  emittedTokens : Nat
  firstTokenUs : Option Nat
  lastTokenUs : Option Nat
  terminalUs : Nat
  tokenSha256 : Option String := none

structure TokenChunk where
  atUs : Nat
  count : Nat

/-- Client chunk observations retain all emitted tokens in arrival order. Multiple
tokens in one chunk share an observed arrival time. -/
def validChunks (row : Outcome) (chunks : List TokenChunk) : Bool :=
  let times := chunks.map TokenChunk.atUs
  chunks.all (fun chunk => chunk.count > 0) &&
    (chunks.map TokenChunk.count).sum == row.emittedTokens &&
    decide (times.Pairwise (· ≤ ·)) &&
    times.head? == row.firstTokenUs && times.getLast? == row.lastTokenUs

theorem checkedChunkCount (row : Outcome) (chunks : List TokenChunk)
    (checked : validChunks row chunks = true) : (chunks.map TokenChunk.count).sum = row.emittedTokens := by
  simp [validChunks] at checked
  exact checked.1.1.1.2

def valid (work : Workload) (row : Outcome) : Bool :=
  let offer := row.request
  let timestampsValid := match row.firstTokenUs, row.lastTokenUs with
    | none, none => row.emittedTokens == 0
    | some first, some last => decide (0 < row.emittedTokens ∧ offer.arrivalUs ≤ first ∧ first ≤ last ∧
        last ≤ row.terminalUs ∧ (row.emittedTokens = 1 → first = last))
    | _, _ => false
  timestampsValid && decide (offer.arrivalUs ≤ row.terminalUs ∧ row.terminalUs ≤ work.windowUs ∧
    row.emittedTokens ≤ offer.outputTokens ∧ (row.failed = false → row.emittedTokens = offer.outputTokens))

def qualifies (work : Workload) (row : Outcome) : Bool :=
  match row.firstTokenUs, row.lastTokenUs with
  | some first, some last => !row.failed &&
      EngineReplay.qualifies work.limits ⟨row.request, first, last, row.terminalUs⟩ &&
      decide (row.terminalUs - row.request.arrivalUs ≤ work.responseUs)
  | _, _ => false

/-- Every scheduled offer appears, including failures and timeouts. -/
def score (work : Workload) (rows : List Outcome) : Option Nat :=
  if rows.map Outcome.request = work.offered ∧ rows.all (valid work) then
    some (rows.countP (qualifies work))
  else none

theorem qualified_le_offered (work : Workload) (rows : List Outcome) (n : Nat)
    (accepted : score work rows = some n) : n ≤ work.offered.length := by
  unfold score at accepted
  split at accepted
  · rename_i ledger
    have size : rows.length = work.offered.length := by
      simpa using congrArg List.length ledger.1
    rw [← Option.some.inj accepted, ← size]
    exact List.countP_le_length
  · contradiction

/-- A reference must cover every offer. A completed output with a missing or different digest
    prevents the arm from reporting reference-validated goodput. -/
def referenceValidatedCount (completeReference : Bool) (mismatches latencyQualified : Nat) : Option Nat :=
  if completeReference = true ∧ mismatches = 0 then some latencyQualified else none

theorem reference_validated_count_iff (completeReference : Bool) (mismatches latencyQualified n : Nat) :
    referenceValidatedCount completeReference mismatches latencyQualified = some n ↔
      completeReference = true ∧ mismatches = 0 ∧ latencyQualified = n := by
  unfold referenceValidatedCount
  split <;> simp_all

def interaction (baseline router engine joint : Int) : Int := joint - router - engine + baseline

/-- Under the same exposure, adding the two single-layer effects and their interaction
    recovers the joint effect exactly, even when one or more effects are negative. -/
theorem joint_effect (baseline router engine joint : Int) :
    joint - baseline = (router - baseline) + (engine - baseline) +
      interaction baseline router engine joint := by
  unfold interaction
  omega

/-- Set the configured fraction to numerator / (denominator * capacity) to keep
    the exact rational prefill threshold fixed when the engine budget changes. -/
theorem fixed_threshold_is_independent_of_engine_capacity
    (active capacity numerator denominator : Nat) (positive : 0 < capacity) :
    capacity * numerator < active * (denominator * capacity) ↔ numerator < active * denominator := by
  rw [Nat.mul_comm capacity numerator, ← Nat.mul_assoc, Nat.mul_lt_mul_right positive]

end DynamoVerification.CoDesign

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
