import DynamoVerification.Artifact

namespace DynamoVerification.GeneratedKvcrGuardWake

open Lean Artifact

/-- Candidate notification contract for a Guard journal poll. The pinned KVCR
implementation has no writer-to-Guard wake primitive: the actor periodically
polls its command queue and journal. This model describes a proposed eventfd
side channel separately from that production polling behavior. -/
structure Plan where
  schemaVersion : Nat := 1
  kind : String := "kvcr-guard-wake-test"
  caseId : String
  scenario : String
  notificationPolicy : String
  expectedReject : Bool
  frameBytes : Nat := 48
  staleWriterConsumedSnapshot : Nat := 0
  actions : List String
  deriving BEq, FromJson, ToJson

private def policies : List String :=
  ["unconditional-notify", "cursor-equality-hint", "dropped-hint-timeout"]

private def scenarios : List String :=
  ["final-drain-gap", "coalesced-stale", "reset"]

private def expectedReject (scenario policy : String) : Bool :=
  scenario == "final-drain-gap" && policy == "cursor-equality-hint"

/-- A candidate either notifies every commit or attempts to notify only when
its observed cursors look empty. The dropped-hint case requests a signal but
the injected failure prevents that signal from reaching eventfd. -/
def shouldWriteNotification (unconditional : Bool)
    (publishedSnapshot consumedSnapshot : Nat) : Bool :=
  unconditional || publishedSnapshot == consumedSnapshot

theorem staleCursorEqualityMissesWake (publishedSnapshot consumedSnapshot : Nat)
    (stale : consumedSnapshot < publishedSnapshot) :
    shouldWriteNotification false publishedSnapshot consumedSnapshot = false := by
  simp [shouldWriteNotification]
  omega

theorem unconditionalNotifyCoversTheDrainWaitGap (publishedSnapshot consumedSnapshot : Nat) :
    shouldWriteNotification true publishedSnapshot consumedSnapshot = true := by
  simp [shouldWriteNotification]

private def actionsFor (scenario policy : String) : List String :=
  if scenario == "final-drain-gap" then
    ["reset-journal", "publish-seed", "notify-seed", "drain-eventfd-before-poll",
     "guard-poll-seed", "guard-final-drain-empty", "set-writer-consumed-snapshot-stale",
     "publish-gap", "policy-notify-gap", "wait-probe"] ++
      (if expectedReject scenario policy then [] else
        ["drain-eventfd-before-poll", "guard-poll-gap"])
  else if scenario == "coalesced-stale" then
    ["reset-journal", "publish-a", "notify-a", "publish-b", "policy-notify-b",
     "inject-stale-notification", "drain-eventfd-before-poll", "guard-poll-batch",
     "drain-eventfd-before-poll", "guard-poll-empty"]
  else
    ["publish-old", "notify-old", "reset-journal", "drain-eventfd-before-poll",
     "guard-poll-empty", "publish-new", "policy-notify-new", "wait-probe",
     "drain-eventfd-before-poll", "guard-poll-new"]

def plans : List Plan :=
  scenarios.flatMap fun scenario => policies.map fun policy =>
    { caseId := s!"kvcr-guard-wake-{scenario}-{policy}",
      scenario,
      notificationPolicy := policy,
      expectedReject := expectedReject scenario policy,
      actions := actionsFor scenario policy }

def emit : IO Unit := do
  for plan in plans do
    IO.println (toJson plan).compress

structure Event where
  actor : String
  event : String
  published : Nat
  consumed : Nat
  eventfdCounter : Nat
  waitResult : String := "none"
  appliedRecords : List String := []
  deriving BEq, FromJson, ToJson

structure Capture where
  plan : Plan
  events : List Event
  notificationWrites : Nat
  notificationDrops : Nat
  eventfdDrains : List Nat
  finalPublished : Nat
  finalConsumed : Nat
  finalEventfdCounter : Nat
  appliedRecords : List String
  duplicateApplications : Nat
  pollCount : Nat
  deriving BEq, FromJson

structure Batch where
  schemaVersion : Nat
  kind : String
  rows : List Capture
  deriving FromJson

private def event (actor name : String) (published consumed counter : Nat)
    (waitResult : String := "none") (applied : List String := []) : Event :=
  { actor, event := name, published, consumed, eventfdCounter := counter,
    waitResult, appliedRecords := applied }

private def expectedGap (plan : Plan) : Capture :=
  let broken := plan.expectedReject
  let writes := if plan.notificationPolicy == "unconditional-notify" then 2 else 1
  let drops := if plan.notificationPolicy == "dropped-hint-timeout" then 1 else 0
  let gapSignal := plan.notificationPolicy == "unconditional-notify"
  let wake := if gapSignal then "eventfd"
    else if plan.notificationPolicy == "cursor-equality-hint" then "would_block"
    else "timeout"
  let finalConsumed := if broken then 48 else 96
  let drains := if broken then [1] else if gapSignal then [1, 1] else [1, 0]
  let finalCounter := if gapSignal && !broken then 0 else 0
  let events :=
    [ event "resetter" "reset-journal" 0 0 0,
      event "writer" "publish-seed" 48 0 0,
      event "writer" "notify-seed" 48 0 1,
      event "guard" "drain-eventfd-before-poll" 48 0 0,
      event "guard" "guard-poll-seed" 48 48 0 "none" ["seed"],
      event "guard" "guard-final-drain-empty" 48 48 0,
      event "writer" "set-writer-consumed-snapshot-stale" 48 48 0,
      event "writer" "publish-gap" 96 48 0,
      event "writer" "policy-notify-gap" 96 48 (if gapSignal then 1 else 0),
      event "guard" "wait-probe" 96 48 (if gapSignal then 1 else 0) wake ] ++
      (if broken then [] else
        [ event "guard" "drain-eventfd-before-poll" 96 48 0,
          event "guard" "guard-poll-gap" 96 96 0 "none" ["gap"] ])
  { plan,
    events,
    notificationWrites := writes,
    notificationDrops := drops,
    eventfdDrains := drains,
    finalPublished := 96,
    finalConsumed,
    finalEventfdCounter := finalCounter,
    appliedRecords := if broken then ["seed"] else ["seed", "gap"],
    duplicateApplications := 0,
    pollCount := if broken then 2 else 3 }

private def expectedCoalesced (plan : Plan) : Capture :=
  let policy := plan.notificationPolicy
  let writes := if policy == "unconditional-notify" then 3 else 2
  let drops := if policy == "dropped-hint-timeout" then 1 else 0
  let count := if policy == "unconditional-notify" then 3 else 2
  let afterA := 1
  let afterB := if policy == "unconditional-notify" then 2 else 1
  let events :=
    [ event "resetter" "reset-journal" 0 0 0,
      event "writer" "publish-a" 48 0 0,
      event "writer" "notify-a" 48 0 afterA,
      event "writer" "publish-b" 96 0 afterA,
      event "writer" "policy-notify-b" 96 0 afterB,
      event "writer" "inject-stale-notification" 96 0 count,
      event "guard" "drain-eventfd-before-poll" 96 0 0,
      event "guard" "guard-poll-batch" 96 96 0 "none" ["a", "b"],
      event "guard" "drain-eventfd-before-poll" 96 96 0,
      event "guard" "guard-poll-empty" 96 96 0 ]
  { plan, events, notificationWrites := writes, notificationDrops := drops,
    eventfdDrains := [count, 0], finalPublished := 96, finalConsumed := 96,
    finalEventfdCounter := 0, appliedRecords := ["a", "b"],
    duplicateApplications := 0, pollCount := 2 }

private def expectedReset (plan : Plan) : Capture :=
  let dropped := plan.notificationPolicy == "dropped-hint-timeout"
  let wait := if dropped then "timeout" else "eventfd"
  let finalCounter := 0
  let writes := if dropped then 1 else 2
  let drops := if dropped then 1 else 0
  let postResetCounter := if dropped then 0 else 1
  let postResetDrain := if dropped then 0 else 1
  let events :=
    [ event "writer" "publish-old" 48 0 0,
      event "writer" "notify-old" 48 0 1,
      event "resetter" "reset-journal" 0 0 1,
      event "guard" "drain-eventfd-before-poll" 0 0 0,
      event "guard" "guard-poll-empty" 0 0 0,
      event "writer" "publish-new" 48 0 0,
      event "writer" "policy-notify-new" 48 0 postResetCounter,
      event "guard" "wait-probe" 48 0 postResetCounter wait,
      event "guard" "drain-eventfd-before-poll" 48 0 0,
      event "guard" "guard-poll-new" 48 48 0 "none" ["new"] ]
  { plan, events, notificationWrites := writes, notificationDrops := drops,
    eventfdDrains := [1, postResetDrain], finalPublished := 48,
    finalConsumed := 48, finalEventfdCounter := finalCounter,
    appliedRecords := ["new"], duplicateApplications := 0, pollCount := 2 }

private def expectedCapture (plan : Plan) : Capture :=
  if plan.scenario == "final-drain-gap" then expectedGap plan
  else if plan.scenario == "coalesced-stale" then expectedCoalesced plan
  else expectedReset plan

private def mismatch (capture : Capture) (reason : String) : Verdict :=
  ⟨.rejected, reason,
    [("caseId", toJson capture.plan.caseId), ("scenario", toJson capture.plan.scenario),
     ("notificationPolicy", toJson capture.plan.notificationPolicy),
     ("expectedReject", toJson capture.plan.expectedReject),
     ("events", toJson capture.events), ("finalPublished", toJson capture.finalPublished),
     ("finalConsumed", toJson capture.finalConsumed),
     ("appliedRecords", toJson capture.appliedRecords)], none⟩

private def checkCapture (capture : Capture) : Verdict :=
  if !(plans.any (· == capture.plan)) then
    invalidInput "capture does not name an exact generated KVCR Guard wake plan"
  else if capture != expectedCapture capture.plan then
    mismatch capture (if capture.plan.expectedReject then
      "expected_lost_wake_trace_mismatch" else "guard_notification_contract_mismatch")
  else if capture.plan.expectedReject then
    mismatch capture "expected_lost_wake_reproduced"
  else
    ⟨.accepted, "kvcr_guard_notification_contract_checked",
      [("caseId", toJson capture.plan.caseId),
       ("scenario", toJson capture.plan.scenario),
       ("notificationPolicy", toJson capture.plan.notificationPolicy),
       ("finalPublished", toJson capture.finalPublished),
       ("finalConsumed", toJson capture.finalConsumed),
       ("notificationWrites", toJson capture.notificationWrites),
       ("notificationDrops", toJson capture.notificationDrops),
       ("eventfdDrains", toJson capture.eventfdDrains),
       ("appliedRecords", toJson capture.appliedRecords)], none⟩

def checkBatch (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (batch : Batch) =>
    if batch.schemaVersion != 1 || batch.kind != "kvcr-guard-wake-captures" ||
        batch.rows.length != plans.length then
      invalidInput "expected nine KVCR Guard wake captures with schemaVersion 1"
    else if batch.rows.map (·.plan) != plans then
      invalidInput "captures must contain the exact generated Guard wake plans in order"
    else
      let checks := batch.rows.map fun capture => (capture.plan.caseId, checkCapture capture)
      let invalid := checks.filter (fun (_, verdict) => verdict.status.label == "invalid_input")
      let expectedRejects := checks.filter (fun (_, verdict) =>
        verdict.reason == "expected_lost_wake_reproduced")
      let unexpectedRejects := checks.filter (fun (_, verdict) =>
        verdict.status.label == "rejected" && verdict.reason != "expected_lost_wake_reproduced")
      let status := if !invalid.isEmpty then Status.invalidInput
        else if !unexpectedRejects.isEmpty then Status.rejected
        else Status.accepted
      let results := checks.map fun (caseId, verdict) =>
        Json.mkObj [("caseId", toJson caseId), ("verdict", verdict.json)]
      let reason := if !unexpectedRejects.isEmpty then "kvcr_guard_wake_trace_mismatch"
        else if !expectedRejects.isEmpty then "kvcr_guard_wake_expected_counterexample_checked"
        else "kvcr_guard_wake_cases_checked"
      ⟨status, reason,
        [("results", toJson results), ("accepted", toJson (checks.length - expectedRejects.length - unexpectedRejects.length - invalid.length)),
         ("expectedRejected", toJson expectedRejects.length),
         ("unexpectedRejected", toJson unexpectedRejects.length),
         ("invalidInput", toJson invalid.length)], none⟩

end DynamoVerification.GeneratedKvcrGuardWake
