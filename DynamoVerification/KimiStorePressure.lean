import DynamoVerification.Artifact

namespace DynamoVerification.KimiStorePressure

open Lean Artifact

structure Block where
  id : Nat
  refs : Nat
  deriving FromJson

structure Save where
  id : Nat
  blocks : List Nat
  pendingRanks : Nat
  deriving FromJson

structure Step where
  stage : String
  blocks : List Block
  saves : List Save
  freeIds : List Nat
  allocation : Nat
  watermark : Nat
  reserved : Nat
  admitted : Bool
  deriving FromJson

private def unique (ids : List Nat) : Bool := ids.eraseDups == ids

private def Step.storeRefs (s : Step) (id : Nat) : Nat :=
  s.saves.countP fun save => save.blocks.contains id

private def Step.storeOnly (s : Step) : Nat :=
  s.blocks.countP fun block => block.refs > 0 && block.refs == s.storeRefs block.id

private def Step.needed (s : Step) : Nat := s.allocation + s.watermark + s.reserved

private def Step.valid (ranks : Nat) (s : Step) : Bool :=
  let ids := s.blocks.map (·.id)
  let zeroRefs := (s.blocks.filter (fun b => b.refs == 0)).map (·.id)
  !ids.isEmpty && !ids.contains 0 && unique ids && unique (s.saves.map (·.id)) &&
    s.saves.all (fun save => save.pendingRanks > 0 && save.pendingRanks ≤ ranks &&
      !save.blocks.isEmpty && unique save.blocks && save.blocks.all ids.contains) &&
    s.blocks.all (fun block => s.storeRefs block.id ≤ block.refs) &&
    s.freeIds.mergeSort == zeroRefs.mergeSort && s.allocation > 0 &&
    s.admitted == decide (s.needed ≤ s.freeIds.length)

theorem releaseCannotCover (needed free exclusive released : Nat)
    (bounded : released ≤ exclusive) (deficit : free + exclusive < needed) :
    free + released < needed := by omega

private def Step.summarize (s : Step) : Json :=
  Json.mkObj [("stage", toJson s.stage), ("free", toJson s.freeIds.length),
    ("needed", toJson s.needed), ("storeOnly", toJson s.storeOnly),
    ("admitted", toJson s.admitted),
    ("retiringStoresCouldCoverDeficit", toJson (!s.admitted && s.needed ≤ s.freeIds.length + s.storeOnly))]

structure Scenario where
  name : String
  steps : List Step
  deriving FromJson

structure Capture where
  kind : String
  schemaVersion : Nat
  ranks : Nat
  scenarios : List Scenario
  deriving FromJson

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error error => invalidInput error
  | .ok (capture : Capture) =>
    if capture.kind != "kimi-mooncake-store-pressure" || capture.schemaVersion != 1 || capture.ranks == 0 then
      invalidInput "Expected a schema v1 Mooncake store pressure capture"
    else if capture.scenarios.isEmpty || capture.scenarios.any (·.steps.isEmpty) then
      invalidInput "Expected nonempty scenarios and observations"
    else if let some bad := capture.scenarios.findSome? (fun scenario =>
        (scenario.steps.find? (fun step => !step.valid capture.ranks)).map fun step => (scenario.name, step.stage)) then
      ⟨.rejected, "Store pin, free pool or native admission observations disagree",
        [("scenario", toJson bad.1), ("stage", toJson bad.2)], none⟩
    else
      ⟨.accepted, "mooncake_store_pressure_admission_checked",
        [("scenarios", Json.mkObj (capture.scenarios.map fun scenario =>
            (scenario.name, toJson (scenario.steps.map Step.summarize))))], none⟩

structure Domain where
  scope : String
  clock : String
  pool : String
  pid : Nat
  deriving FromJson, BEq

structure Denial extends Domain where
  gate : String
  pressureId : Nat
  observedNs : Nat
  requestId : String
  attemptId : String
  engineDpRank : Nat
  free : Nat
  allocation : Nat
  watermark : Nat
  reserved : Nat
  pendingRankLimit : Nat
  coverage : String
  blocks : List Block
  saves : List Save
  deriving FromJson

structure Retirement extends Domain where
  storeJob : Nat
  observedNs : Nat
  blocks : List Nat
  newlyFree : List Nat
  free : Nat
  deriving FromJson

structure Admission extends Domain where
  pressureIds : List Nat
  observedNs : Nat
  requestId : String
  attemptId : String
  engineDpRank : Nat
  deriving FromJson

structure Window where
  denied : Denial
  retired : List Retirement
  scheduled : Option Admission
  deriving FromJson

private def Domain.valid (d : Domain) : Bool :=
  !d.scope.isEmpty && !d.clock.isEmpty && !d.pool.isEmpty && d.pid > 0

private def Denial.needed (d : Denial) : Nat := d.allocation + d.watermark + d.reserved

private def Denial.jobsFor (d : Denial) (id : Nat) : List Nat :=
  (d.saves.filter (fun job => job.blocks.contains id)).map (·.id)

private def Denial.storeOnly (d : Denial) : List Block :=
  d.blocks.filter fun block => block.refs == (d.jobsFor block.id).length

private def Denial.valid (d : Denial) : Bool :=
  d.toDomain.valid && !d.requestId.isEmpty && !d.attemptId.isEmpty && d.observedNs > 0 &&
    ((d.gate == "full" && d.reserved == 0) || d.gate == "step") && d.free < d.needed &&
    if d.coverage == "complete" then
      let ids := d.blocks.map (·.id)
      d.pendingRankLimit > 0 && !ids.contains 0 && unique ids && unique (d.saves.map (·.id)) &&
        d.saves.all (fun job => job.pendingRanks > 0 && job.pendingRanks ≤ d.pendingRankLimit &&
          !job.blocks.isEmpty && unique job.blocks && job.blocks.all ids.contains) &&
        d.blocks.all (fun block =>
          let count := (d.jobsFor block.id).length
          count > 0 && count ≤ block.refs)
    else
      ["connector_or_pool_unresolved", "pin_limit"].contains d.coverage && d.blocks.isEmpty && d.saves.isEmpty

private def Window.valid (w : Window) : Bool :=
  let d := w.denied
  d.valid && unique (w.retired.map (·.storeJob)) &&
    w.retired.all (fun row => row.toDomain == d.toDomain && d.observedNs ≤ row.observedNs &&
      unique row.newlyFree && row.newlyFree.length ≤ row.free && row.newlyFree.all row.blocks.contains &&
      d.saves.any (fun job => job.id == row.storeJob && job.blocks == row.blocks)) &&
    match w.scheduled with
    | none => true
    | some row => row.toDomain == d.toDomain && row.observedNs ≥ d.observedNs &&
        row.pressureIds.contains d.pressureId && row.requestId == d.requestId &&
        row.attemptId == d.attemptId && row.engineDpRank == d.engineDpRank

private def Window.releasesBefore (w : Window) (admitted : Nat) : Nat :=
  let retired := w.retired.filter (fun row => row.observedNs ≤ admitted)
  w.denied.storeOnly.countP fun block =>
    retired.any fun row => row.newlyFree.contains block.id &&
      (w.denied.jobsFor block.id).all fun job =>
        retired.any fun other => other.storeJob == job && other.observedNs ≤ row.observedNs

private def Window.summarize (w : Window) : Json :=
  let d := w.denied
  let covered := d.coverage == "complete"
  let possible := covered && d.needed ≤ d.free + d.storeOnly.length
  let before := if covered then w.scheduled.map (fun row => w.releasesBefore row.observedNs) else none
  Json.mkObj [("requestId", toJson d.requestId), ("attemptId", toJson d.attemptId), ("gate", toJson d.gate),
    ("coverage", toJson d.coverage), ("deficit", toJson (d.needed - d.free)),
    ("storeOnly", toJson (if covered then some d.storeOnly.length else none)),
    ("storePinsCouldCoverAtDenial", toJson (if covered then some possible else none)),
    ("observedStoreOnlyReleasesBeforeSchedule", toJson before),
    ("releasedAtLeastTheOriginalDeficit", toJson (possible && before.any (fun n => d.needed ≤ d.free + n))),
    ("denialToScheduleNs", toJson (w.scheduled.map (fun row => row.observedNs - d.observedNs)))]

structure LiveCapture where
  kind : String
  schemaVersion : Nat
  windows : List Window
  deriving FromJson

def checkLive (json : Json) : Verdict :=
  match fromJson? json with
  | .error error => invalidInput error
  | .ok (capture : LiveCapture) =>
    if capture.kind != "kimi-mooncake-live-pressure" || capture.schemaVersion != 1 then
      invalidInput "Expected a schema v1 live Mooncake store pressure capture"
    else if let some index := capture.windows.findIdx? (fun window => !window.valid) then
      ⟨.rejected, "Native gate, identity, clock or release evidence disagrees", [("windowOrdinal", toJson index)], none⟩
    else if capture.windows.isEmpty then
      ⟨.inconclusive, "No allocation denial was captured", [], none⟩
    else
      ⟨.accepted, "mooncake_live_pressure_windows_checked",
        [("windows", toJson (capture.windows.map Window.summarize))], none⟩

end DynamoVerification.KimiStorePressure
