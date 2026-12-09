import Lean

namespace DynamoVerification.KvcrPeerPartialClaims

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
counts. A failed strict lookup returns an error, so the caller falls back with
no partial claim side effects. -/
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

/-- A resident pending entry is not the same as an absent key: the real code
cannot report it as `NOT_RESIDENT` and must leave the fetch to its caller. -/
example :
    acquireReaders true true [.hit 7, .pending, .hit 9] =
      { kind := .callerFallback } := by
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

end DynamoVerification.KvcrPeerPartialClaims
