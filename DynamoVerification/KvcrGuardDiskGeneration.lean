import DynamoVerification.Artifact

namespace DynamoVerification.KvcrGuardDiskGeneration

open Lean Artifact

/-- Recovery can use G3 only after verifying the generation of the open file. -/
def admitDisk (recorded opened : Option Nat) : Bool :=
  match recorded, opened with
  | some old, some current => old == current
  | _, _ => false

theorem changedGenerationMisses (old current : Nat) (changed : old ≠ current) :
    admitDisk (some old) (some current) = false := by
  simp [admitDisk, changed]

theorem unknownGenerationMisses (recorded : Option Nat) : admitDisk recorded none = false := by
  cases recorded <;> rfl

private structure Delivery where
  key : String
  success : Bool
  sha256 : String
  bytes : Nat
  query : Option (Array (Option String))
  deriving FromJson

private structure Scenario where
  interveningKVCR : Bool
  inodeBefore : Nat
  inodeAfter : Nat
  sizeBefore : Nat
  sizeAfter : Nat
  deliveries : Array Delivery
  deriving FromJson

private structure Capture where
  schemaVersion : Nat
  kind : String
  revision : String
  inputFixtureSha256 : String
  pageBytes : Nat
  scenarios : Array Scenario
  deriving FromJson

private def exact (row : Delivery) (key digest : String) (size : Nat) : Bool :=
  row.key == key && row.success && row.sha256 == digest && row.bytes == size

private def checkCapture (j : Json) : Except String Unit := do
  let capture : Capture ← fromJson? j
  if capture.schemaVersion != 1 || capture.kind != "kvcr-guard-disk-generation" ||
      capture.revision != "4efd043359cfa6971125f105cb4a8604c7a28479" ||
      capture.inputFixtureSha256 != "4832720082341e4d7c7243a2467a40e82abf6e43e740c709dea735904a9070f3" ||
      capture.pageBytes != 4096 then
    throw "unexpected Guard handback inputs"
  let mut intervening := false
  for row in capture.scenarios do
    if row.interveningKVCR != intervening || row.inodeBefore == 0 || row.inodeBefore != row.inodeAfter ||
        row.sizeBefore != capture.pageBytes || row.sizeAfter != capture.pageBytes then
      throw "expected unchanged file identity and size across the Guard interval"
    let #[disk, host] := row.deliveries | throw "expected one recovered disk key and one live host key"
    let diskDigest := if intervening then "d349a508c76fad12956a99adc3346b607f2309a4e6f546872d04345ba781088c"
                      else "6896d9ea3f73a4434f5832bc65714e7d066f177373f36f34dc8a6f735daa41b1"
    if !exact disk "spilled-b" diskDigest capture.pageBytes ||
        !exact host "resident-b" "725bcd6c66d02acf6ebeab9c92410e010ea22e336876256aaf05a211f4ce1902" capture.pageBytes then
      throw "the paired disk or retained host contents differed from the reproducer"
    intervening := true
  if capture.scenarios.size != 2 then throw "expected one control and one overwrite"

def check (j : Json) : Verdict :=
  match checkCapture j with
  | .ok () => ⟨.accepted, "Guard handback returned the intervening writer's disk bytes under the old key",
      [("unchangedInodes", toJson (2 : Nat)), ("wrongSuccessfulDiskReads", toJson (1 : Nat)),
       ("exactHostReads", toJson (2 : Nat))], none⟩
  | .error reason => ⟨.rejected, reason, [], none⟩

private structure FallbackArm where
  scenario : String
  variant : String
  revision : String
  nixlVersion : String
  pageBytes : Nat
  sameDeviceInodeAndSize : Bool
  overwritingProcessWasIndependent : Bool
  onDiskBytesSha256Before : String
  onDiskBytesSha256After : String
  guardUCXReads : Array String
  persistedDiskAddressFlags : Array Json
  ambiguousHashStillRefused : Bool
  deliveries : Array Delivery
  deriving FromJson

private structure FallbackPair where
  stock : FallbackArm
  candidate : FallbackArm
  deriving FromJson

private def stockRevision := "4efd043359cfa6971125f105cb4a8604c7a28479"
private def fallbackRevision := "8a71a6f4d7bc8eab81e2f7bd2e3524c99fe7b094"
private def hostDigest := "725bcd6c66d02acf6ebeab9c92410e010ea22e336876256aaf05a211f4ce1902"

private def checkFallbackArm (arm : FallbackArm) (mode : String) (changed candidate : Bool)
    (guardReads snapshots : Nat) : Except String Unit := do
  let variant := if candidate then "candidate" else "stock"
  let revision := if candidate then fallbackRevision else stockRevision
  if arm.scenario != mode || arm.variant != variant || arm.revision != revision ||
      arm.nixlVersion != "1.5.0" || arm.pageBytes != 4096 || !arm.sameDeviceInodeAndSize ||
      arm.overwritingProcessWasIndependent != changed ||
      (arm.onDiskBytesSha256Before != arm.onDiskBytesSha256After) != changed ||
      !arm.ambiguousHashStillRefused || arm.guardUCXReads != Array.replicate guardReads hostDigest then
    throw s!"{mode}/{variant}: disk mutation, Guard peer reads or collision behavior differs"
  let expectedFlag : Nat := if candidate then 0 else 1
  if arm.persistedDiskAddressFlags.size != snapshots then
    throw s!"{mode}/{variant}: missing persisted snapshots"
  for snapshot in arm.persistedDiskAddressFlags do
    if (← snapshot.getObjValAs? Nat "disk-b") != expectedFlag ||
        (← snapshot.getObjValAs? Nat "dual-b") != expectedFlag then
      throw s!"{mode}/{variant}: unexpected persisted disk address"
  let #[disk, host] := arm.deliveries | throw s!"{mode}/{variant}: missing key delivery"
  if !exact host "dual-b" hostDigest 4096 || host.query != some #[some "HIT", some "DRAM"] then
    throw s!"{mode}/{variant}: lost the dual-resident block's valid host copy"
  if candidate then
    if disk.key != "disk-b" || disk.success || disk.bytes != 4096 || disk.query != some #[some "MISS", none] ||
        disk.sha256 != "b591329970c973d7f0c085f49a62cb61609170dfc3d966ea2f7b83f6694c771f" then
      throw s!"{mode}: a disk miss did not preserve the destination"
  else
    let diskDigest := if changed then "d349a508c76fad12956a99adc3346b607f2309a4e6f546872d04345ba781088c"
                      else "6896d9ea3f73a4434f5832bc65714e7d066f177373f36f34dc8a6f735daa41b1"
    if !exact disk "disk-b" diskDigest 4096 || disk.query != some #[some "FETCHABLE", some "G3"] then
      throw s!"{mode}: stock disk control did not reproduce"

private def checkFallbackCapture (j : Json) : Except String Unit := do
  if (← j.getObjValAs? Nat "schemaVersion") != 1 || (← j.getObjValAs? String "kind") != "kvcr-guard-disk-fallback" then
    throw "unexpected Guard disk fallback receipt"
  let modes ← j.getObjVal? "modes"
  for (mode, changed, guardReads, snapshots) in #[
      ("handback-clean", false, 1, 2), ("handback-overwrite", true, 1, 2),
      ("graceful-clean", false, 0, 2), ("graceful-overwrite", true, 0, 2),
      ("legacy-overwrite", true, 0, 2), ("repeat", false, 2, 3)] do
    let pair ← modes.getObjValAs? FallbackPair mode
    if pair.stock.onDiskBytesSha256Before != pair.candidate.onDiskBytesSha256Before ||
        pair.stock.onDiskBytesSha256After != pair.candidate.onDiskBytesSha256After then
      throw s!"{mode}: stock and candidate changed the disk differently"
    checkFallbackArm pair.stock mode changed false guardReads snapshots
    checkFallbackArm pair.candidate mode changed true guardReads snapshots

def checkFallback (j : Json) : Verdict :=
  match checkFallbackCapture j with
  | .ok () => ⟨.accepted, "Guard fallback drops unverifiable disk addresses and retains valid host data",
      [("safeDiskMisses", toJson (6 : Nat)), ("stockWrongDiskHits", toJson (3 : Nat)),
       ("displacedValidDiskHits", toJson (3 : Nat)), ("exactCandidateHostReads", toJson (6 : Nat)),
       ("exactCandidateGuardPeerReads", toJson (4 : Nat))], none⟩
  | .error reason => ⟨.rejected, reason, [], none⟩

end DynamoVerification.KvcrGuardDiskGeneration
