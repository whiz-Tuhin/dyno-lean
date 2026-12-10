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

end DynamoVerification.KimiStorePressure
