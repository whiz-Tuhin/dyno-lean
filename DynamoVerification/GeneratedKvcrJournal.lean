import DynamoVerification.Artifact

namespace DynamoVerification.GeneratedKvcrJournal

open Lean Artifact

structure Plan where
  schemaVersion : Nat := 1
  kind : String := "kvcr-journal-invalidation-test"
  caseId : String
  writerAttachment : String
  publicationPolicy : String
  corruptRecordType : Nat := 65535
  actions : List String
  deriving BEq, FromJson, ToJson

private def actionsFor (writerAttachment : String) : List String :=
  ["reset-journal", "publish-seed", "corrupt-seed-frame", "reader-consume-corrupt"] ++
    (if writerAttachment == "late" then ["attach-writer-after-invalidation"] else []) ++
    ["publish-after-invalidation"]

private def modes : List (String × String) :=
  [("existing", "stock"), ("late", "stock"),
   ("existing", "shared-invalid-check"), ("late", "shared-invalid-check")]

def plans : List Plan :=
  modes.map fun (writerAttachment, publicationPolicy) =>
    { caseId := s!"kvcr-journal-{publicationPolicy}-{writerAttachment}",
      writerAttachment, publicationPolicy, actions := actionsFor writerAttachment }

def emit : IO Unit := do
  for plan in plans do
    IO.println (toJson plan).compress

private def Plan.valid (plan : Plan) : Bool :=
  plan.schemaVersion == 1 && plan.kind == "kvcr-journal-invalidation-test" &&
    !plan.caseId.isEmpty && (plan.writerAttachment == "existing" || plan.writerAttachment == "late") &&
    (plan.publicationPolicy == "stock" || plan.publicationPolicy == "shared-invalid-check") &&
    plan.corruptRecordType == 65535 && plan.actions == actionsFor plan.writerAttachment

structure Event where
  actor : String
  event : String
  accepted : Bool := false
  invalid : Bool := false
  raised : Bool := false
  published : Nat := 0
  consumed : Nat := 0
  deriving BEq, FromJson, ToJson

structure Capture where
  plan : Plan
  events : List Event
  readerError : String
  deriving FromJson

structure Batch where
  schemaVersion : Nat
  kind : String
  rows : List Capture
  deriving FromJson

private def mismatch (capture : Capture) (reason : String) : Verdict :=
  ⟨.rejected, reason,
    [("caseId", toJson capture.plan.caseId), ("writerAttachment", toJson capture.plan.writerAttachment),
     ("publicationPolicy", toJson capture.plan.publicationPolicy),
     ("readerError", toJson capture.readerError), ("events", toJson capture.events)], none⟩

private def checkCapture (capture : Capture) : Verdict :=
  let seed : Event := ⟨"writer", "seed-published", true, false, false, 16, 0⟩
  match capture.events with
  | [observedSeed, invalidated, attempted] =>
    if !capture.plan.valid then invalidInput "invalid generated KVCR journal plan"
    else if observedSeed != seed then mismatch capture "seed_publication_not_observed"
    else if invalidated.actor != "reader" || invalidated.event != "reader-invalidated" ||
        !invalidated.raised || !invalidated.invalid || invalidated.published != seed.published ||
        invalidated.consumed != seed.consumed || capture.readerError.isEmpty then
      mismatch capture "reader_did_not_complete_shared_invalidation"
    else if attempted.actor != "writer" || attempted.event != "post-invalidation-publish" ||
        !attempted.invalid then
      mismatch capture "writer_attempt_did_not_follow_reader_invalidation"
    else if attempted.accepted || attempted.published != invalidated.published ||
        attempted.consumed != invalidated.consumed then
      mismatch capture "publication_after_invalidation"
    else
      ⟨.accepted, "publication_rejected_and_cursor_conserved",
        [("caseId", toJson capture.plan.caseId), ("publishedCursor", toJson attempted.published),
         ("consumedCursor", toJson attempted.consumed)], none⟩
  | _ => mismatch capture "invalidation_trace_has_wrong_event_count"

def checkBatch (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (batch : Batch) =>
    if batch.schemaVersion != 1 || batch.kind != "kvcr-journal-invalidation-captures" || batch.rows.isEmpty then
      invalidInput "expected a nonempty kvcr-journal-invalidation-captures batch with schemaVersion 1"
    else if batch.rows.map (·.plan) != plans then
      invalidInput "captures must contain the exact Lean-generated plans in order"
    else
      let checks := batch.rows.map fun capture => (capture.plan.caseId, checkCapture capture)
      let rejected := checks.filter (fun (_, verdict) => verdict.status.label == "rejected")
      let invalid := checks.filter (fun (_, verdict) => verdict.status.label == "invalid_input")
      let status := if !invalid.isEmpty then Status.invalidInput
        else if !rejected.isEmpty then Status.rejected
        else Status.accepted
      let results := checks.map fun (caseId, verdict) =>
        Json.mkObj [("caseId", toJson caseId), ("verdict", verdict.json)]
      ⟨status, "kvcr_journal_invalidation_checked",
        [("results", toJson results), ("accepted", toJson (checks.length - rejected.length - invalid.length)),
         ("rejected", toJson rejected.length), ("invalidInput", toJson invalid.length)], none⟩

end DynamoVerification.GeneratedKvcrJournal
