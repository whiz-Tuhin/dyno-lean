import DynamoVerification.Artifact

namespace DynamoVerification.KvcrPosixShortRead

open Lean Artifact

/-- A failed read can give back its destination only after native quiescence and release. -/
def retireClaim (quiescent released : Bool) : Bool := quiescent && released

theorem unreleasedKeepsClaim (quiescent : Bool) : retireClaim quiescent false = false := by
  simp [retireClaim]

theorem uncertainKeepsClaim (released : Bool) : retireClaim false released = false := by
  rfl

private structure Options where
  use_aio : String
  deriving FromJson

private structure Arm where
  variant : String
  operation : String
  mixed : Bool
  nixlVersion : String
  posixOptions : Options
  pageBytes : Nat
  requestedPages : Nat
  filePagesAfterTruncate : Nat
  failedCompletions : Nat
  failedPublicEntry : String
  claimsAfterFailure : Nat
  diskOpsAfterFailure : Nat
  liveNativeHandlesAfterFailure : Nat
  exactShortBytes : Bool
  untouchedShortTail : Bool
  mixedLocalBytesVerified : Bool
  nativeFileEvents : Array (Array Json)
  destinationReused : Bool
  closeOutcome : String
  handleCountAfterClose : Option Nat := none
  restoredDigest : Option String := none
  deriving FromJson

private def checkArm (arm : Arm) (operation : String) (mixed candidate : Bool) : Except String Unit := do
  let variant := if candidate then "candidate" else "stock"
  if arm.variant != variant || arm.operation != operation || arm.mixed != mixed || arm.nixlVersion != "1.5.0" ||
      arm.posixOptions.use_aio != "true" || arm.pageBytes != 4096 || arm.requestedPages != 64 ||
      arm.filePagesAfterTruncate != 12 || arm.failedCompletions != 1 || arm.failedPublicEntry != "FAILED" ||
      !arm.exactShortBytes || !arm.untouchedShortTail || arm.mixedLocalBytesVerified != mixed then
    throw s!"{variant} {operation}: incorrect fault or destination bytes"
  let baseEvents := #[#[toJson "initialized", toJson (1 : Nat), toJson (64 : Nat)],
                      #[toJson "posted", toJson (1 : Nat), toJson "PROC"],
                      #[toJson "native-error", toJson (1 : Nat), toJson "nixlBackendError"]]
  let events := if candidate then baseEvents.push #[toJson "released", toJson (1 : Nat), toJson true] else baseEvents
  let outstanding := if candidate then 0 else 1
  if arm.nativeFileEvents != events || arm.claimsAfterFailure != outstanding || arm.diskOpsAfterFailure != outstanding ||
      arm.liveNativeHandlesAfterFailure != outstanding || arm.destinationReused != candidate then
    throw s!"{variant} {operation}: native handle and claim retirement differ"
  if candidate then
    if arm.closeOutcome != "clean" || arm.handleCountAfterClose != some 0 ||
        arm.restoredDigest != some "6dd358a9777039840da18fb1bc16d51e254eb5df009300732c810cee510b9c7d" then
      throw s!"{operation}: the candidate did not cleanly reuse the destination and close"
  else
    if arm.closeOutcome != "cannot close NIXL with active transfers" || arm.handleCountAfterClose.isSome then
      throw s!"{operation}: the stock shutdown failure did not reproduce"

private def checkCapture (j : Json) : Except String Unit := do
  if (← j.getObjValAs? String "kind") != "kvcr-posix-short-read-cleanup" ||
      (← j.getObjValAs? Nat "schemaVersion") != 1 then
    throw "unexpected POSIX fault receipt"
  let arms ← j.getObjValAs? (Array Arm) "arms"
  let #[(deliverStock), (deliverCandidate), (fetchStock), (fetchCandidate), (mixedStock), (mixedCandidate)] := arms
    | throw "expected stock and candidate arms for deliver, fetch and mixed delivery"
  checkArm deliverStock "deliver" false false
  checkArm deliverCandidate "deliver" false true
  checkArm fetchStock "fetch" false false
  checkArm fetchCandidate "fetch" false true
  checkArm mixedStock "deliver" true false
  checkArm mixedCandidate "deliver" true true

def check (j : Json) : Verdict :=
  match checkCapture j with
  | .ok () => ⟨.accepted, "the checked native POSIX failures retire before destination reuse",
      [("faultPairs", toJson (3 : Nat)), ("candidateCleanShutdowns", toJson (3 : Nat))], none⟩
  | .error reason => ⟨.rejected, reason, [], none⟩

end DynamoVerification.KvcrPosixShortRead
