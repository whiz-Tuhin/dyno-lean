import DynamoVerification.Artifact

namespace DynamoVerification.AffinityEngineAncestry

open Lean Artifact

private structure Booking where
  offer : String
  instanceId : Nat
  rank : Nat
  attempt : String
  deriving FromJson

private structure Worker where
  offer : String
  instanceId : Nat
  rank : Nat
  parentAttempt : String
  declinedLive : Bool
  replacementLive : Bool
  deriving BEq, FromJson

private structure Ancestry where
  attempts : List Booking
  atWorker : Worker
  releasedAfterResponse : Bool
  deriving FromJson

private structure Router where
  bookingAncestry : Ancestry
  deriving FromJson

private structure Handoff where
  worker : Worker
  prompt : List Nat
  deriving FromJson

private structure Event where
  stage : String
  offer : String
  parentAttempt : String
  engineRequestId : String
  rank : Nat
  pid : Nat
  atNs : Nat
  scheduledTokens : Nat
  deriving FromJson

private structure Run where
  router : Router
  handoff : Handoff
  engineEvents : List Event
  completedOffer : String
  outputTokens : List Nat
  deriving FromJson

private structure Receipt where
  schemaVersion : Nat
  kind : String
  run : Run
  deriving FromJson

private def reject (reason : String) : Verdict := ⟨.rejected, reason, [], none⟩

private def checkRun (run : Run) : Verdict :=
  let proof := run.router.bookingAncestry
  let worker := run.handoff.worker
  match proof.attempts, run.engineEvents with
  | [declined, replacement], [queued, issued] =>
    if declined.attempt.isEmpty || replacement.attempt.isEmpty || declined.attempt == replacement.attempt ||
        declined.offer != replacement.offer || declined.instanceId == replacement.instanceId ||
        !proof.releasedAfterResponse || worker != proof.atWorker || worker.instanceId != replacement.instanceId ||
        worker.offer.isEmpty || worker.offer != replacement.offer || worker.rank != replacement.rank ||
        worker.declinedLive || !worker.replacementLive then
      reject "affinity_engine_worker_has_no_replacement_booking"
    else if queued.stage != "enqueue" || issued.stage != "issue" ||
        queued.pid == 0 || queued.pid != issued.pid || queued.atNs == 0 || queued.atNs >= issued.atNs ||
        queued.scheduledTokens != 0 || issued.scheduledTokens == 0 || issued.scheduledTokens > run.handoff.prompt.length ||
        queued.offer != worker.offer || issued.offer != worker.offer ||
        queued.rank != worker.rank || issued.rank != worker.rank || queued.engineRequestId.isEmpty ||
        queued.engineRequestId != issued.engineRequestId || run.completedOffer != worker.offer ||
        run.outputTokens.length != 2 then
      reject "affinity_engine_enqueue_issue_or_output_does_not_join"
    else if worker.parentAttempt != replacement.attempt || queued.parentAttempt != replacement.attempt ||
        issued.parentAttempt != replacement.attempt then
      reject "affinity_engine_received_declined_or_wrong_parent"
    else
      ⟨.accepted, "affinity_replacement_booking_reaches_rank_local_enqueue_and_issue",
        [("promptTokens", toJson run.handoff.prompt.length), ("issuedTokens", toJson issued.scheduledTokens)], none⟩
  | _, _ => reject "affinity_engine_expected_two_bookings_and_two_native_events"

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error reason => invalidInput reason
  | .ok (receipt : Receipt) =>
    if receipt.schemaVersion != 1 || receipt.kind != "affinity-engine-ancestry" then
      invalidInput "expected an affinity-engine-ancestry receipt"
    else checkRun receipt.run

end DynamoVerification.AffinityEngineAncestry
