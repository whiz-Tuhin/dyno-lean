import Lean.Data.Json

namespace DynamoVerification.PrefillReuseShadow

open Lean

structure NativeReuse where
  localTokens : Nat
  externalTokens : Nat
  deriving FromJson

def NativeReuse.total (native : NativeReuse) : Nat := native.localTokens + native.externalTokens

structure Row where
  offerId : String
  promptTokens : Nat
  routerSelectedTokens : Option Nat
  routerBestTokens : Option Nat
  workerReportedTokens : Option Nat
  native : Option NativeReuse
  deriving FromJson

def Row.valid (row : Row) : Bool :=
  !row.offerId.isEmpty && row.promptTokens > 0 &&
  row.native.all (fun native => native.total ≤ row.promptTokens) &&
  match row.routerSelectedTokens, row.routerBestTokens with
  | some selected, some best => selected ≤ best && best ≤ row.promptTokens
  | none, none => true
  | _, _ => false

/-- Both zeroes are required for corroboration after execution. This is not a pre-dispatch certificate. -/
def Row.corroboratedZero (row : Row) : Bool :=
  row.routerSelectedTokens == some 0 && row.native.any (fun native => native.total == 0)

theorem routerZeroWithoutNativeIsUnconfirmed (row : Row) (missing : row.native = none) :
    row.corroboratedZero = false := by
  simp [Row.corroboratedZero, missing]

def valid (rows : List Row) : Bool :=
  !rows.isEmpty && decide ((rows.map (·.offerId)).Nodup) && rows.all Row.valid

def summarize (rows : List Row) : List (String × Json) :=
  let routerZeros := rows.filter (fun row => row.routerSelectedTokens == some 0)
  let verified := rows.filter (fun row => row.native.isSome)
  [("checkedOffers", toJson rows.length),
   ("routerEstimateMissing", toJson (rows.countP (·.routerSelectedTokens.isNone))),
   ("nativeStatsPresent", toJson verified.length),
   ("routerZeroOffers", toJson routerZeros.length),
   ("routerZerosWithNativeZero", toJson (routerZeros.countP Row.corroboratedZero)),
   ("routerZerosWithoutNativeStats", toJson (routerZeros.countP (·.native.isNone))),
   ("routeZeroWorkerZeroWithoutNativeStats", toJson (routerZeros.countP fun row =>
     row.native.isNone && row.workerReportedTokens == some 0)),
   ("routerZerosWithNativeReuse", toJson (routerZeros.countP fun row =>
     row.native.any (fun native => native.total > 0))),
   ("routerZerosWithExternalReuse", toJson (routerZeros.countP fun row =>
     row.native.any (fun native => native.externalTokens > 0))),
   ("workerReportsMissing", toJson (rows.countP (·.workerReportedTokens.isNone))),
   ("wireReuseDisagreesWithNative", toJson (verified.countP fun row =>
     row.native.any (fun native => row.workerReportedTokens.any (· != native.total))))]

end DynamoVerification.PrefillReuseShadow
