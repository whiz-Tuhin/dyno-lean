import DynamoVerification.Artifact

namespace DynamoVerification.KvcrPeerPartialClaims

open Lean Artifact

/-- Abstracts one request at `local_dram_pools.py::_LocalDramPools.acquire_readers`
at KVCR revision `4efd043359cfa6971125f105cb4a8604c7a28479`.

`absent` is a key missing from `state.index`; `pending` is a present key whose
index value is still `None`. The source treats only the former as an
`allow_missing` skip. `layoutMismatch` covers the two layout checks after a
resident value was found. `hit slot` represents the ordered source refs that
the layout matcher selected for this request. -/
inductive RequestState where
  | absent
  | pending
  | layoutMismatch
  | hit (sourceSlot : Nat)
  deriving DecidableEq, Repr

inductive SkipReason where
  | notResident
  | layoutMismatch
  deriving DecidableEq, Repr

structure Claim where
  requestIndex : Nat
  sourceSlot : Nat
  deriving DecidableEq, Repr

structure Skip where
  requestIndex : Nat
  reason : SkipReason
  deriving DecidableEq, Repr

structure Scan where
  claims : List Claim := []
  skipped : List Skip := []
  deriving DecidableEq, Repr

inductive ScanResult where
  | failed
  | success (scan : Scan)
  deriving DecidableEq, Repr

private def mapScan (f : Scan → Scan) : ScanResult → ScanResult
  | .failed => .failed
  | .success result => .success (f result)

/-- Build the pending claim list and `unserved` indices before changing reader
counts. On fallback, `_try_local_source_write` discards the scratch
`unserved` map. Only a successful scan makes its skips visible to the peer. -/
def scanFrom (allowMissing : Bool) (requestIndex : Nat) :
    List RequestState → ScanResult
  | [] => .success {}
  | request :: rest =>
      match request with
      | .absent =>
          if allowMissing then
            mapScan (fun suffix => { suffix with
              skipped := { requestIndex, reason := .notResident } :: suffix.skipped })
              (scanFrom allowMissing (requestIndex + 1) rest)
          else
            .failed
      | .pending => .failed
      | .layoutMismatch =>
          if allowMissing then
            mapScan (fun suffix => { suffix with
              skipped := { requestIndex, reason := .layoutMismatch } :: suffix.skipped })
              (scanFrom allowMissing (requestIndex + 1) rest)
          else
            .failed
      | .hit sourceSlot =>
          mapScan (fun suffix => { suffix with
            claims := { requestIndex, sourceSlot } :: suffix.claims })
            (scanFrom allowMissing (requestIndex + 1) rest)

def scan (allowMissing : Bool) (requests : List RequestState) : ScanResult :=
  scanFrom allowMissing 0 requests

inductive ReturnKind where
  | retryAfterContention
  | callerFallback
  | returnedClaims
  deriving DecidableEq, Repr

structure Acquisition where
  kind : ReturnKind
  claims : List Claim := []
  skipped : List Skip := []
  sourceReaderAdds : Nat := 0
  operationAdds : Nat := 0
  deriving DecidableEq, Repr

/-- The repository returns `None` on lock contention, `False` when a request
cannot be served under strict lookup, and a tuple after the whole scan passes.
Reader counts are added only after that scan; one operation is counted exactly
when the returned tuple contains at least one claim. -/
def acquireReaders (lockAvailable allowMissing : Bool)
    (requests : List RequestState) : Acquisition :=
  if !lockAvailable then
    { kind := .retryAfterContention }
  else
    match scan allowMissing requests with
    | .failed => { kind := .callerFallback }
    | .success result =>
        { kind := .returnedClaims
          claims := result.claims
          skipped := result.skipped
          sourceReaderAdds := result.claims.length
          operationAdds := if result.claims.isEmpty then 0 else 1 }

/-- The aggregate reader count is exactly the number of accepted indexed claims,
and a batch contributes one operation iff that list is nonempty. -/
theorem accountingMatchesReturnedClaims (lockAvailable allowMissing : Bool)
    (requests : List RequestState) :
    let result := acquireReaders lockAvailable allowMissing requests
    result.sourceReaderAdds = result.claims.length ∧
      result.operationAdds = if result.claims.isEmpty then 0 else 1 := by
  cases lockAvailable with
  | false => simp [acquireReaders]
  | true =>
    cases hScan : scan allowMissing requests with
    | failed => simp [acquireReaders, hScan]
    | success result => simp [acquireReaders, hScan]

/-- A strict miss, pending entry, or incompatible request cannot leave an early
reader claim behind: counters are changed only after the whole scan succeeds. -/
theorem callerFallbackHasNoPartialAccounting (lockAvailable allowMissing : Bool)
    (requests : List RequestState)
    (isFallback : (acquireReaders lockAvailable allowMissing requests).kind =
      .callerFallback) :
    (acquireReaders lockAvailable allowMissing requests).sourceReaderAdds = 0 ∧
      (acquireReaders lockAvailable allowMissing requests).operationAdds = 0 := by
  cases lockAvailable with
  | false => simp [acquireReaders] at isFallback
  | true =>
    cases hScan : scan allowMissing requests with
    | failed => simp [acquireReaders, hScan]
    | success result => simp [acquireReaders, hScan] at isFallback

/-- A pending entry sends the whole fetch back to the caller, even with
partial lookup enabled. -/
example :
    acquireReaders true true [.hit 7, .pending, .hit 9] =
      { kind := .callerFallback } := by
  decide

/-- A true miss recorded before a pending entry is discarded on fallback. -/
example :
    acquireReaders true true [.absent, .pending] = { kind := .callerFallback } := by
  decide

/-- In partial mode, true misses and incompatible layouts retain their original
request indices while resident hits keep their selected source slots. -/
example :
    scan true [.hit 4, .absent, .layoutMismatch, .hit 12] = .success
      { claims := [{ requestIndex := 0, sourceSlot := 4 },
                   { requestIndex := 3, sourceSlot := 12 }],
        skipped := [{ requestIndex := 1, reason := .notResident },
                    { requestIndex := 2, reason := .layoutMismatch }] } := by
  decide

/-- The same mixed batch increments two reader claims but only one operation. -/
example :
    acquireReaders true true [.hit 4, .absent, .layoutMismatch, .hit 12] =
      { kind := .returnedClaims,
        claims := [{ requestIndex := 0, sourceSlot := 4 },
                   { requestIndex := 3, sourceSlot := 12 }],
        skipped := [{ requestIndex := 1, reason := .notResident },
                    { requestIndex := 2, reason := .layoutMismatch }],
        sourceReaderAdds := 2, operationAdds := 1 } := by
  decide

/-- Strict mode stages an earlier hit, but a later miss returns to the caller
before any reader or operation count is changed. -/
example :
    acquireReaders true false [.hit 4, .absent] =
      { kind := .callerFallback } := by
  decide

/-- If every request is skipped, the successful empty tuple creates no source
readers and does not increment the operation count. -/
example :
    acquireReaders true true [.absent, .layoutMismatch] =
      { kind := .returnedClaims,
        skipped := [{ requestIndex := 0, reason := .notResident },
                    { requestIndex := 1, reason := .layoutMismatch }] } := by
  decide

/-- Lock contention exits before lookup and accounting. -/
example :
    acquireReaders false true [.hit 4] = { kind := .retryAfterContention } := by
  decide

private def describeNativeAcquisition (acquisition : Acquisition) : List (String × Json) :=
  let result := match acquisition.kind, acquisition.claims with
    | .callerFallback, _ => "caller_fallback"
    | .retryAfterContention, _ => "retry_after_contention"
    | .returnedClaims, [] => "empty_claim_tuple"
    | .returnedClaims, _ => "partial_claims"
  let skipped := acquisition.skipped.filter (fun skip => skip.reason == .notResident)
  let unserved := if skipped.isEmpty then [] else
    [("not_resident", toJson (skipped.map (·.requestIndex)))]
  [("return", toJson result), ("unserved", Json.mkObj unserved)]

private def nativeCounters (acquisition : Acquisition) : List (String × Json) :=
  [("readerAdds", toJson acquisition.sourceReaderAdds), ("operationAdds", toJson acquisition.operationAdds)]

private def expectedNativeCases : Json :=
  let mixed := acquireReaders true true [.hit 1, .absent]
  let strict := acquireReaders true false [.hit 1, .absent]
  let unchanged (acquisition : Acquisition) := Json.mkObj (describeNativeAcquisition acquisition ++
    [("countersUnchanged", toJson (acquisition.sourceReaderAdds == 0 && acquisition.operationAdds == 0))])
  let claims := mixed.claims.flatMap (fun claim =>
    [("claimRequestIndex", toJson claim.requestIndex), ("selectedSourceSlot", toJson claim.sourceSlot)])
  Json.mkObj [
    ("mixedHitMissingSelectedSourceSlot", Json.mkObj
      (describeNativeAcquisition mixed ++ nativeCounters mixed ++ claims)),
    ("presentPending", unchanged (acquireReaders true true [.pending])),
    ("absent", unchanged (acquireReaders true true [.absent])),
    ("strictLaterMiss", Json.mkObj (describeNativeAcquisition strict ++ nativeCounters strict ++
      [("activeAfterFallback", toJson (!strict.claims.isEmpty))])),
    ("releasedClaim", Json.mkObj [("readerCountAfterRelease", toJson (0 : Nat)),
      ("operationsAfterRelease", toJson (0 : Nat)), ("activeAfterRelease", toJson false)])]

def checkNative (receipt : Json) : Verdict :=
  let observations : Except String (Json × Json) := do
    let schema ← receipt.getObjValAs? Nat "schemaVersion"
    let kind ← receipt.getObjValAs? String "kind"
    if schema != 1 || kind != "kvcr-peer-partial-claims-native-comparison" then
      throw "expected a KVCR peer partial claims comparison"
    let stock ← (← receipt.getObjVal? "stock").getObjVal? "cases"
    let candidate ← (← receipt.getObjVal? "peer").getObjVal? "cases"
    return (stock, candidate)
  match observations with
  | .error reason => invalidInput reason
  | .ok (stock, candidate) =>
    if stock == expectedNativeCases && candidate == expectedNativeCases then
      ⟨.accepted, "kvcr_peer_claims_match_stock_candidate_and_model",
        [("casesPerArm", toJson (5 : Nat))], none⟩
    else ⟨.rejected, "kvcr_peer_claims_differ_from_model", [], none⟩

end DynamoVerification.KvcrPeerPartialClaims
