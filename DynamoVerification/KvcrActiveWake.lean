import DynamoVerification.Artifact

namespace DynamoVerification.KvcrActiveWake

open Lean Artifact

structure Plan where
  schemaVersion : Nat := 1
  kind : String := "kvcr-active-wake-test"
  caseId : String
  timeoutUs : Nat
  events : List String
  deriving BEq, FromJson, ToJson

structure Wait where
  mode : String
  timeoutUs : Nat
  result : String
  deriving BEq, FromJson, ToJson

structure Arm where
  waits : List Wait
  events : List String
  deriving BEq, FromJson, ToJson

structure Capture where
  plan : Plan
  stock : Arm
  candidate : Arm
  deriving FromJson

structure Batch where
  schemaVersion : Nat
  kind : String
  rows : List Capture
  deriving FromJson

/-- Readiness before the active wait's timeout. Pipe bytes are notifications.
The submission queue and peer channel are the authorities for actual work. -/
structure Readiness where
  pipeBytes : Nat := 0
  peerReadable : Bool := false

private def activeWaitBudgetUs : Nat := 1000

def waitOutcome (interruptible : Bool) (readiness : Readiness) : Wait :=
  { mode := if interruptible then "poll" else "sleep"
    timeoutUs := activeWaitBudgetUs
    result := if interruptible && (readiness.pipeBytes != 0 || readiness.peerReadable)
      then "ready" else "timeout" }

theorem activeWaitKeepsPollBudget (interruptible : Bool) (readiness : Readiness) :
    (waitOutcome interruptible readiness).timeoutUs = 1000 := rfl

theorem activeWaitStillPollsWithoutSignal (interruptible : Bool) :
    (waitOutcome interruptible {}).result = "timeout" := by
  cases interruptible <;> rfl

theorem activeWaitRespondsToPipe (readiness : Readiness)
    (readable : readiness.pipeBytes ≠ 0) :
    (waitOutcome true readiness).result = "ready" := by
  simp [waitOutcome, readable]

theorem activeWaitRespondsToPeer (readiness : Readiness)
    (readable : readiness.peerReadable = true) :
    (waitOutcome true readiness).result = "ready" := by
  simp [waitOutcome, readable]

private structure Scenario where
  plan : Plan
  readiness : List Readiness

private def testCase (caseId : String) (events : List String)
    (readiness : List Readiness) : Scenario :=
  { plan := { caseId, timeoutUs := activeWaitBudgetUs, events }, readiness }

private def scenarios : List Scenario :=
  [ testCase "submit-before-wait"
      ["pending", "submit", "wait-enter", "wait-exit", "handle-submit"]
      [{ pipeBytes := 1 }],
    testCase "submit-during-wait"
      ["pending", "wait-enter", "submit", "wait-exit", "handle-submit"]
      [{ pipeBytes := 1 }],
    testCase "peer-during-wait"
      ["pending", "wait-enter", "peer", "wait-exit", "handle-peer"]
      [{ peerReadable := true }],
    testCase "no-signal"
      ["pending", "wait-enter", "wait-exit", "native-done"]
      [{}],
    testCase "stale-wake"
      ["pending", "stale-wake", "wait-enter", "wait-exit", "poll-empty",
       "wait-enter", "wait-exit", "native-done"]
      [{ pipeBytes := 1 }, {}],
    testCase "coalesced-wake"
      ["pending", "wait-enter", "submit-a", "submit-b", "wait-exit",
       "handle-submit-a", "handle-submit-b"]
      [{ pipeBytes := 2 }],
    testCase "stop-during-wait"
      ["pending", "wait-enter", "stop", "wait-exit", "handle-stop",
       "close-pending", "thread-stopped"]
      [{ pipeBytes := 1 }] ]

def emit : IO Unit := do
  for scenario in scenarios do
    IO.println (toJson scenario.plan).compress

private def checkArm (scenario : Scenario) (interruptible : Bool) (arm : Arm) : Option Json :=
  let expected : Arm :=
    { waits := scenario.readiness.map (waitOutcome interruptible), events := scenario.plan.events }
  if arm == expected then none
  else some <| Json.mkObj
    [("caseId", toJson scenario.plan.caseId),
     ("arm", toJson (if interruptible then "candidate" else "stock")),
     ("expected", toJson expected), ("observed", toJson arm)]

def check (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (batch : Batch) =>
    if batch.schemaVersion != 1 || batch.kind != "kvcr-active-wake-captures" then
      invalidInput "expected a schemaVersion 1 KVCR active wake capture batch"
    else if batch.rows.map (·.plan) != scenarios.map (·.plan) then
      invalidInput "captures must contain the exact generated active wake plans in order"
    else
      let failures := (scenarios.zip batch.rows).flatMap fun (scenario, capture) =>
        [checkArm scenario false capture.stock, checkArm scenario true capture.candidate].filterMap id
      if failures.isEmpty then
        ⟨.accepted, "kvcr_active_wake_interruption_and_fallback_checked",
          [("caseIds", toJson (batch.rows.map (·.plan.caseId))),
           ("armCount", toJson (2 * batch.rows.length)),
           ("activeTimeoutUs", toJson activeWaitBudgetUs)], none⟩
      else
        ⟨.rejected, "kvcr_active_wake_observation_mismatch", [("failures", toJson failures)], none⟩

end DynamoVerification.KvcrActiveWake
