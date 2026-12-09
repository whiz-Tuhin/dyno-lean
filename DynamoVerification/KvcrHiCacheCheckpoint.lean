import DynamoVerification.Artifact

namespace DynamoVerification.KvcrHiCacheCheckpoint

open Lean Artifact

inductive Residency where
  | missing | dram | disk | peer
  deriving DecidableEq, Repr

def storedLocally (includeDisk : Bool) : Residency → Bool
  | .dram => true
  | .disk => includeDisk
  | .missing | .peer => false

theorem aPeerHintIsNotALocalCheckpoint (includeDisk : Bool) :
    storedLocally includeDisk .peer = false := rfl

/-- Every checkpoint in the trailing window must be present. A missing page
can exclude one resume boundary while leaving a later boundary usable. -/
def boundaries (includeDisk : Bool) (window : Nat) (residency : List Residency) : List Nat :=
  ((List.range residency.length).map (· + 1)).filter fun stop =>
    ((residency.take stop).drop (stop - window)).all (storedLocally includeDisk)

private def classify (j : Json) : Except String Residency := do
  let row ← j.getArr?
  if row.size != 2 then throw "bad KVCR status row"
  match (← row[0]!.getStr?), row[1]! with
  | "HIT", .str "LOCAL_G2" => pure .dram
  | "FETCHABLE", .str "G3" => pure .disk
  | "FETCHABLE", .str "REMOTE_G2" => pure .peer
  | "MISS", .null => pure .missing
  | _, _ => throw "unexpected KVCR tier or status"

private def checkCase (cases : Json) (name : String) (window : Nat) (expected : List Residency) :
    Except String Unit := do
  let row ← cases.getObjVal? name
  let levels ← (← (← row.getObjVal? "tiers").getArr?).toList.mapM classify
  if levels != expected then throw s!"{name}: the fixture did not reach its intended cache tiers"
  for (arm, mode) in [("stock", false), ("candidate", true)] do
    if (← row.getObjValAs? (List Nat) arm) != boundaries mode window levels then
      throw s!"{name}: {arm} returned the wrong resume boundaries"

private def checkCapture (j : Json) (source : String) (pieces : Nat) : Except String Unit := do
  if (← j.getObjValAs? String "kind") != "kvcr-hicache-g3-checkpoints" ||
      (← j.getObjValAs? Nat "schemaVersion") != 1 then
    throw "unexpected native HiCache capture"
  let sources ← j.getObjVal? "sources"
  if (← sources.getObjValAs? String "stock") != "56fa67b8f780b4be8c7155dcfcc3a13dfec3461679e2b58472bfa600c192c918" ||
      (← sources.getObjValAs? String "candidate") != "246e3fa3499050a62e586913e1a8488f161b184d46dc4418761e1a0fe88d2083" then
    throw "unexpected HiCache lookup source"
  let cases ← j.getObjVal? "cases"
  checkCase cases "diskThenDram" 2 [.disk, .dram]
  checkCase cases "missingCheckpoint" 1 [.disk, .missing, .dram]
  checkCase cases "peerHintOnly" 1 [.disk, .peer, .dram]
  if (← j.getObjValAs? String "kvcrDiskSource") != source then
    throw "unexpected KVCR disk source for the comparison arm"
  let submissions ← (← j.getObjVal? "nativeSubmissions").getArr?
  if submissions.size != 1 ||
      (← submissions[0]!.getObjValAs? Nat "memoryPieces") != pieces ||
      (← submissions[0]!.getObjValAs? Nat "filePieces") != pieces then
    throw "Joined HiCache read did not reach the expected native KVCR descriptor path"
  let bytes ← j.getObjValAs? Nat "pageBytes"
  if bytes == 0 || (← j.getObjValAs? Nat "readBytes") != 5 * bytes ||
      !(← j.getObjValAs? Bool "exactDestination") || !(← j.getObjValAs? Bool "claimsDrained") then
    throw "The joined disk delivery did not return exact bytes and release all claims"

private def checkCrossover (j : Json) : Except String Unit := do
  let arms ← j.getObjVal? "arms"
  let stock ← arms.getObjVal? "stock"
  let coalesced ← arms.getObjVal? "coalesced"
  checkCapture stock "dcc57859e23f19a84c461e8639348b56ba12fb551ea43423561bc17dfc3d624a" 5
  checkCapture coalesced "9ae73a1802e398229894b3b5d3164a31006bc843c586010a5a02e96be2641855" 2
  if (← stock.getObjValAs? Nat "pageBytes") != (← coalesced.getObjValAs? Nat "pageBytes") ||
      (← stock.getObjVal? "cases").compress != (← coalesced.getObjVal? "cases").compress then
    throw "The native HiCache crossover changed its workload or used one KVCR build"

def check (j : Json) : Verdict :=
  match checkCrossover j with
  | .ok () => ⟨.accepted, "Native HiCache checkpoints and disk delivery match",
      [("casesPerArm", toJson (3 : Nat)), ("diskPiecesDeliveredPerArm", toJson (2 : Nat))], none⟩
  | .error reason => ⟨.rejected, reason, [], none⟩

end DynamoVerification.KvcrHiCacheCheckpoint
