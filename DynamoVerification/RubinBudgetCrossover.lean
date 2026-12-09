import DynamoVerification.Artifact

namespace DynamoVerification.RubinBudgetCrossover

open Lean Artifact

private structure Arm where
  mode : String
  enginePid : Nat
  configuredBudget : Nat
  nativeCap : Nat
  maxIssued : Nat
  firstTextNs : Nat
  nativeTokenSha256 : String
  deriving FromJson

private structure Receipt where
  schemaVersion : Nat
  kind : String
  archivedTokenSha256 : String
  arms : List Arm
  deriving FromJson

private def validDigest (digest : String) : Bool :=
  digest.length == 64 && digest.toList.all (fun c => c.isDigit || ('a' ≤ c && c ≤ 'f'))

private def validArm (arm : Arm) : Bool :=
  arm.enginePid > 0 && arm.firstTextNs > 0 && arm.nativeCap > 0 && arm.maxIssued > 0 &&
    validDigest arm.nativeTokenSha256

private def capClear (arm : Arm) : Bool := arm.maxIssued ≤ min arm.nativeCap arm.configuredBudget

def check (value : Json) : Verdict :=
  match fromJson? value with
  | .error message => invalidInput message
  | .ok (receipt : Receipt) =>
    if receipt.schemaVersion != 1 || receipt.kind != "rubin-fixed-seed-budget-crossover-audit" ||
        !validDigest receipt.archivedTokenSha256 then
      invalidInput "expected a sealed Rubin budget comparison with an archived token digest"
    else match receipt.arms with
    | [before, candidate, after] =>
      if receipt.arms.map (·.mode) != ["control-before", "candidate", "control-after"] ||
          receipt.arms.map (·.configuredBudget) != [8192, 16384, 8192] ||
          (receipt.arms.map (·.enginePid)).eraseDups.length != 3 || !receipt.arms.all validArm then
        invalidInput "expected three independent cold arms in the sealed 8192/16384/8192 order"
      else
        let archivedParity := receipt.arms.all (fun arm => arm.nativeTokenSha256 == receipt.archivedTokenSha256)
        let controlsRepeat := before.nativeTokenSha256 == after.nativeTokenSha256
        let localParity := controlsRepeat && before.nativeTokenSha256 == candidate.nativeTokenSha256
        let caps := receipt.arms.all capClear
        let engaged : Bool := candidate.maxIssued > before.configuredBudget
        let eligible := archivedParity && caps && engaged
        let fastestControl := min before.firstTextNs after.firstTextNs
        let drift := max before.firstTextNs after.firstTextNs - fastestControl
        let gain : Bool := eligible && fastestControl > candidate.firstTextNs + drift
        ⟨.accepted, "rubin_budget_crossover_gates_recomputed",
          [("archivedParity", toJson archivedParity), ("withinTrayControlsRepeat", toJson controlsRepeat),
           ("withinTrayAllArmsParity", toJson localParity), ("nativeCapsClear", toJson caps),
           ("candidateEngaged", toJson engaged), ("eligible", toJson eligible),
           ("controlDriftNs", toJson drift), ("firstTextGainBeyondControlDrift", toJson gain)], none⟩
    | _ => invalidInput "expected two control arms and one candidate"

end DynamoVerification.RubinBudgetCrossover
