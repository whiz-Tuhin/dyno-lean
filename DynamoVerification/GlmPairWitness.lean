import DynamoVerification.Artifact

namespace DynamoVerification.GlmPairWitness

open Lean Artifact

/-- A read still pending after the second submission cannot have completed before it. -/
theorem firstReadSpansLaterSubmission {second submitObservation firstFinish : Nat}
    (submitted : second ≤ submitObservation) (pending : submitObservation < firstFinish) :
    second < firstFinish := Nat.lt_of_le_of_lt submitted pending

private structure Pair where
  peers : Array String
  submittedNs : Array Nat
  firstObservedNs : Nat
  firstStillInProgress : Bool
  bytes : Array Nat
  deriving FromJson

private structure Row where
  hostname : String
  pid : Nat
  rank : Nat
  nativeId : Nat
  bytes : Nat
  readReturnedNs : Nat
  publishedNs : Nat
  pairs : Array Pair
  deriving FromJson

private def validPair (pair : Pair) (returned : Nat) : Bool :=
  match pair.peers, pair.submittedNs, pair.bytes with
  | #[first, second], #[firstAt, secondAt], #[firstBytes, secondBytes] =>
    !first.isEmpty && !second.isEmpty && first != second && firstAt > 0 && firstAt ≤ secondAt &&
    secondAt ≤ pair.firstObservedNs && pair.firstObservedNs ≤ returned && firstBytes > 0 && secondBytes > 0
  | _, _, _ => false

private def checkCapture (j : Json) : Except String (Nat × Nat × Nat) := do
  if (← j.getObjValAs? Nat "schemaVersion") != 1 || (← j.getObjValAs? String "kind") != "glm-pair-witness" then
    throw "unexpected GLM witness envelope"
  let mode ← j.getObjValAs? Nat "overlapMode"
  let rows ← j.getObjValAs? (Array Row) "rows"
  if mode > 1 || rows.isEmpty then throw "missing sampled pool reads"
  let keys := rows.toList.map fun row => (row.hostname, row.pid, row.rank, row.nativeId)
  if keys.eraseDups.length != keys.length then throw "one rank-local pool load appears twice"
  let mut submitted := 0
  let mut pending := 0
  for row in rows do
    if row.hostname.isEmpty || row.pid == 0 || row.bytes == 0 || row.readReturnedNs == 0 ||
        row.publishedNs < row.readReturnedNs || (mode == 0 && !row.pairs.isEmpty) ||
        !row.pairs.all (validPair · row.readReturnedNs) then
      throw "invalid rank-local pool events or a pair in the serial control"
    let pairBytes := row.pairs.foldl (fun total pair => total + pair.bytes.foldl (· + ·) 0) 0
    if pairBytes > row.bytes then throw "paired bytes exceed bytes delivered by the pool"
    submitted := submitted + row.pairs.size
    pending := pending + (row.pairs.filter (·.firstStillInProgress)).size
  return (rows.size, submitted, pending)

def check (j : Json) : Verdict :=
  match checkCapture j with
  | .ok (loads, pairs, pending) => ⟨.accepted, "verified rank-local GLM peer submission and first-poll evidence",
      [("sampledLoads", toJson loads), ("pairedSubmissions", toJson pairs), ("observedPendingPairs", toJson pending)], none⟩
  | .error reason => ⟨.rejected, reason, [], none⟩

end DynamoVerification.GlmPairWitness
