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

private structure ReleaseHold where
  diskClaims : Nat
  diskOperations : Nat
  nativeHandles : Nat
  publicCompletions : Nat
  deriving BEq, FromJson

private structure Arm where
  variant : String
  operation : String
  mixed : Bool
  nixlVersion : String
  kvcrRevision : String
  posixPluginSha256 : String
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
  beforeSuccessfulRelease : Option ReleaseHold := none
  deriving FromJson

private def checkArm (arm : Arm) (operation : String) (mixed candidate : Bool) (releaseRetry := false) : Except String Unit := do
  let variant := if candidate then "candidate" else "stock"
  let revision := if candidate then "a289687b9291e2b2a225dd7254dc4a4b9e3679e5" else "4efd043359cfa6971125f105cb4a8604c7a28479"
  if arm.variant != variant || arm.operation != operation || arm.mixed != mixed || arm.nixlVersion != "1.5.0" ||
      arm.kvcrRevision != revision || arm.posixPluginSha256 != "04adf8c4a8ab34eeaa894d0c1aa7424e8658a548d88384a2d61a2677a0919518" ||
      arm.posixOptions.use_aio != "true" || arm.pageBytes != 4096 || arm.requestedPages != 64 ||
      arm.filePagesAfterTruncate != 12 || arm.failedCompletions != 1 || arm.failedPublicEntry != "FAILED" ||
      !arm.exactShortBytes || !arm.untouchedShortTail || arm.mixedLocalBytesVerified != mixed then
    throw s!"{variant} {operation}: incorrect fault or destination bytes"
  let baseEvents := #[#[toJson "initialized", toJson (1 : Nat), toJson (64 : Nat)],
                      #[toJson "posted", toJson (1 : Nat), toJson "PROC"],
                      #[toJson "native-error", toJson (1 : Nat), toJson "nixlBackendError"]]
  let baseEvents := if releaseRetry then baseEvents.push #[toJson "release-returned-false", toJson (1 : Nat)] else baseEvents
  let events := if candidate then baseEvents.push #[toJson "released", toJson (1 : Nat), toJson true] else baseEvents
  let outstanding := if candidate then 0 else 1
  if arm.nativeFileEvents != events || arm.claimsAfterFailure != outstanding || arm.diskOpsAfterFailure != outstanding ||
      arm.liveNativeHandlesAfterFailure != outstanding || arm.destinationReused != candidate then
    throw s!"{variant} {operation}: native handle and claim retirement differ"
  let beforeRelease := if releaseRetry then some (⟨1, 1, 1, 0⟩ : ReleaseHold) else none
  if arm.beforeSuccessfulRelease != beforeRelease then
    throw s!"{variant} {operation}: ownership or completion changed before native release"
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
  checkArm (← j.getObjValAs? Arm "releaseRetry") "deliver" false true true

def check (j : Json) : Verdict :=
  match checkCapture j with
  | .ok () => ⟨.accepted, "the checked native POSIX failures retire before destination reuse",
      [("faultPairs", toJson (3 : Nat)), ("candidateCleanShutdowns", toJson (4 : Nat)),
       ("releaseRetryHeldClaim", toJson true)], none⟩
  | .error reason => ⟨.rejected, reason, [], none⟩

end DynamoVerification.KvcrPosixShortRead
