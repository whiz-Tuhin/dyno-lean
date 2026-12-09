import DynamoVerification.Artifact

namespace DynamoVerification.GeneratedKvRead

open Lean Artifact

structure Fault where
  stage : String
  transfer : Option Nat := none
  deriving FromJson, ToJson

private def submissionStages : List String :=
  ["local-descriptor", "remote-descriptor", "request", "submit"]

private def completionStages : List String := ["terminal-failure", "poll-interruption"]

structure Plan where
  schemaVersion : Nat := 1
  kind : String := "kv-read-drain-test"
  caseId : String
  leaseId : Nat
  requestId : Nat
  pendingPolls : List Nat
  fault : Fault
  deriving FromJson, ToJson

private def pollSchedules : Nat → List (List Nat)
  | 0 => [[]]
  | n + 1 => (pollSchedules n).flatMap fun tail => [0 :: tail, 1 :: tail]

private def faults (chunks : Nat) : List Fault :=
  ⟨"none", none⟩ :: (List.range chunks).flatMap fun index =>
    (submissionStages ++ completionStages).map fun stage => ⟨stage, some (index + 1)⟩

def plans (maxTransfers : Nat) : List Plan :=
  ((List.range maxTransfers).map (· + 1)).flatMap fun chunks =>
    ((pollSchedules chunks).flatMap fun polls =>
      (faults chunks).map (fun fault => (polls, fault))).zipIdx.map fun ((polls, fault), index) =>
        { caseId := s!"lean-kv-read-{chunks}-{index}", leaseId := 10000 + 1000 * chunks + index,
          requestId := 500 * chunks + index, pendingPolls := polls, fault := fault }

def emit (maxTransfers : Nat) : IO Unit := do
  for plan in plans maxTransfers do
    IO.println (toJson plan).compress

private def Plan.valid (plan : Plan) : Bool :=
  plan.schemaVersion == 1 && plan.kind == "kv-read-drain-test" && !plan.caseId.isEmpty &&
    plan.leaseId > 0 && plan.requestId > 0 && plan.leaseId != plan.requestId &&
    !plan.pendingPolls.isEmpty && plan.pendingPolls.length ≤ 4 && plan.pendingPolls.all (· ≤ 1) &&
    match plan.fault.transfer with
    | none => plan.fault.stage == "none"
    | some id => id > 0 && id ≤ plan.pendingPolls.length &&
        (submissionStages ++ completionStages).contains plan.fault.stage

structure ObservedEvent where
  event : String
  transfer : Option Nat := none
  failed : Option Bool := none
  leaseId : Option Nat := none
  requestId : Option Nat := none
  deriving BEq, FromJson, ToJson

def ObservedEvent.toDrainEvent (event : ObservedEvent) : KvReadDrain.Event :=
  ⟨event.event, event.transfer, event.failed⟩

structure Completion where
  requestId : Nat
  failed : Bool
  deriving FromJson, ToJson

structure Capture where
  plan : Plan
  events : List ObservedEvent
  done : List Completion
  injectedFaults : List Fault
  destination : List Nat
  publishedBytes : Nat
  loads : Nat
  failedLoads : Nat
  pendingRequests : Nat
  waitingLoads : Nat
  deriving FromJson

structure Batch where
  schemaVersion : Nat
  kind : String
  rows : List Capture
  deriving FromJson

private def eventMismatch (index : Nat) (event : ObservedEvent) (state : KvReadDrain.State) : Verdict :=
  let reason := if event.event == "leaseReleased" && !state.pending.isEmpty then
    "lease_released_while_transfers_pending" else "invalid_kv_read_event_order"
  ⟨.rejected, reason, [("sequence", toJson index), ("observed", toJson event),
    ("pendingTransfers", toJson state.pending.reverse)], none⟩

private def checkEvents (plan : Plan) (events : List ObservedEvent) (state : KvReadDrain.State) (index : Nat) :
    Except Verdict KvReadDrain.State :=
  match events with
  | [] => if state.published then .ok state else .error ⟨.rejected, "kv_read_completion_missing", [], none⟩
  | event :: tail => do
    let expectedLease := if event.event == "leaseReleased" then some plan.leaseId else none
    let expectedRequest := if event.event == "published" then some plan.requestId else none
    if event.leaseId != expectedLease || event.requestId != expectedRequest then
      throw ⟨.rejected, "kv_read_event_identity_mismatch", [("sequence", toJson index), ("observed", toJson event),
        ("expectedLeaseId", toJson expectedLease), ("expectedRequestId", toJson expectedRequest)], none⟩
    let next ← if event.event == "inProgress" || event.event == "pollInterrupted" then
        if !state.published && event.failed.isNone &&
            (event.transfer.any fun id => state.pending.contains id) then .ok state
        else .error (eventMismatch index event state)
      else match KvReadDrain.step state event.toDrainEvent with
        | some next => .ok next
        | none => .error (eventMismatch index event state)
    checkEvents plan tail next (index + 1)

private def details (key : String) (expected observed : Json) : List (String × Json) :=
  [("field", toJson key), ("expected", expected), ("observed", observed)]

private def checkObservations (capture : Capture) (state : KvReadDrain.State) : Verdict := Id.run do
  let plan := capture.plan
  let chunks := plan.pendingPolls.length
  let failed := plan.fault.stage != "none"
  let submissionFailed := submissionStages.contains plan.fault.stage
  let submittedCount := if submissionFailed then plan.fault.transfer.getD 0 - 1 else chunks
  let ids := (List.range submittedCount).map (· + 1)
  let transferFailed := fun id => plan.fault.stage == "terminal-failure" && plan.fault.transfer == some id
  let eventsFor := fun name => capture.events.filter (·.event == name)
  let expectedDestination := ((List.range chunks).map (· + 1)).flatMap fun id =>
    List.replicate 4 (if id ≤ submittedCount && !transferFailed id then id else 0)
  let expectedPolls := fun id count =>
    let progress : List KvReadDrain.Event := List.replicate count ⟨"inProgress", some id, none⟩
    let interruption : List KvReadDrain.Event :=
      if plan.fault.stage == "poll-interruption" && plan.fault.transfer == some id then
        [⟨"pollInterrupted", some id, none⟩] else []
    progress ++ interruption ++ [⟨"terminal", some id, some (transferFailed id)⟩]
  let observedPolls := fun id => capture.events.filter (fun event =>
    event.transfer == some id && event.event != "submitted") |>.map ObservedEvent.toDrainEvent
  let published := eventsFor "published"
  let checks : List (String × Json × Json) := [
    ("submittedTransfers", toJson ids, toJson state.submitted.reverse),
    ("pollSequences", toJson (List.zipWith expectedPolls ids plan.pendingPolls), toJson (ids.map observedPolls)),
    ("injectedFaults", toJson (if failed then [plan.fault] else []), toJson capture.injectedFaults),
    ("submissionFailures", toJson (if submissionFailed then 1 else 0 : Nat),
      toJson (eventsFor "submissionFailed").length),
    ("publishedFailure", toJson [some failed], toJson (published.map (·.failed))),
    ("completionMap", toJson ([⟨plan.requestId, failed⟩] : List Completion), toJson capture.done),
    ("publishedBytes", toJson (if failed then 0 else chunks * 4), toJson capture.publishedBytes),
    ("destination", toJson expectedDestination, toJson capture.destination),
    ("loads", toJson (1 : Nat), toJson capture.loads),
    ("failedLoads", toJson (if failed then 1 else 0 : Nat), toJson capture.failedLoads),
    ("pendingRequests", toJson (0 : Nat), toJson capture.pendingRequests),
    ("waitingLoads", toJson (0 : Nat), toJson capture.waitingLoads)]
  for (key, expected, observed) in checks do
    unless expected == observed do
      return ⟨.rejected, "kv_read_observation_differs_from_plan", details key expected observed, none⟩
  return ⟨.accepted, "kv_read_drained_before_release", [], some 1⟩

private def checkCapture (capture : Capture) : Verdict :=
  let ready : ObservedEvent := { event := "ready" }
  let head := capture.events.head?
  if !capture.plan.valid then invalidInput "invalid generated KV read plan"
  else if head != some ready then
    ⟨.rejected, "destination_readiness_missing", details "firstEvent" (toJson ready) (toJson head), none⟩
  else match checkEvents capture.plan capture.events.tail {} 1 with
    | .ok state => checkObservations capture state
    | .error failure => failure

def checkBatch (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (batch : Batch) =>
    if batch.schemaVersion != 1 || batch.kind != "kv-read-drain-captures" || batch.rows.isEmpty then
      invalidInput "expected a nonempty kv-read-drain-captures batch with schemaVersion 1"
    else
      let results := batch.rows.map fun capture => (capture.plan.caseId, checkCapture capture)
      let verdicts := results.map fun (id, verdict) =>
        Json.mkObj [("caseId", toJson id), ("verdict", verdict.json)]
      let status := if results.any (fun (_, verdict) => verdict.status.label == "invalid_input") then
          Status.invalidInput
        else if results.any (fun (_, verdict) => verdict.status.label == "rejected") then Status.rejected
        else Status.accepted
      ⟨status, "kv_read_batch_checked", [("results", toJson verdicts)], none⟩

end DynamoVerification.GeneratedKvRead
