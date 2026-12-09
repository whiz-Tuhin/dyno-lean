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

end DynamoVerification.KvcrGuardDiskGeneration
