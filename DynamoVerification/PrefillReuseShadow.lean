import Lean.Data.Json

namespace DynamoVerification.PrefillReuseShadow

open Lean

inductive StoreLookupEvidence where
  | checkedMiss
  | hit (tokens : Nat)
  | unavailable

def StoreLookupEvidence.legacyHitLength : StoreLookupEvidence → Nat
  | .checkedMiss | .unavailable => 0
  | .hit tokens => tokens

def StoreLookupEvidence.confirmsMiss : StoreLookupEvidence → Bool
  | .checkedMiss => true
  | _ => false

/-- A length-only observer cannot distinguish an observed miss from lookup failure. -/
theorem noSoundAndCompleteLegacyMissClassifier :
    ¬ ∃ classify : Nat → Bool, ∀ evidence : StoreLookupEvidence,
      classify evidence.legacyHitLength = evidence.confirmsMiss := by
  rintro ⟨classify, correct⟩
  have miss := correct .checkedMiss
  have unavailable := correct .unavailable
  simp [StoreLookupEvidence.legacyHitLength, StoreLookupEvidence.confirmsMiss] at miss unavailable
  simp [miss] at unavailable

structure StoreLookup where
  outcome : String
  hitTokens : Nat
  deriving FromJson

def StoreLookup.valid (lookup : StoreLookup) (promptTokens : Nat) : Bool :=
  lookup.hitTokens ≤ promptTokens &&
  match lookup.outcome with
  | "checked_miss" | "skipped" | "lease_lost" => lookup.hitTokens == 0
  | "checked_hit" => lookup.hitTokens > 0
  | "unavailable" => true
  | _ => false

def StoreLookup.checkedMiss (lookup : StoreLookup) : Bool :=
  lookup.outcome == "checked_miss" && lookup.hitTokens == 0

structure NativeReuse where
  localTokens : Nat
  externalTokens : Nat
  storeLookup : Option StoreLookup
  deriving FromJson

def NativeReuse.total (native : NativeReuse) : Nat := native.localTokens + native.externalTokens

def NativeReuse.zeroWithCheckedStoreMiss (native : NativeReuse) : Bool :=
  native.total == 0 && native.storeLookup.any StoreLookup.checkedMiss

theorem nativeZeroWithoutLookupIsUnconfirmed (native : NativeReuse) (missing : native.storeLookup = none) :
    native.zeroWithCheckedStoreMiss = false := by
  simp [NativeReuse.zeroWithCheckedStoreMiss, missing]

theorem unavailableStoreCannotConfirmMiss (lookup : StoreLookup) (unavailable : lookup.outcome = "unavailable") :
    lookup.checkedMiss = false := by
  simp [StoreLookup.checkedMiss, unavailable]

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
  row.native.all (fun native =>
    native.total ≤ row.promptTokens && native.storeLookup.all (·.valid row.promptTokens)) &&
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
   ("routerZerosWithNativeZeroAndCheckedStoreMiss", toJson (routerZeros.countP fun row =>
     row.native.any NativeReuse.zeroWithCheckedStoreMiss)),
   ("routerZerosWithNativeZeroWithoutCheckedStoreMiss", toJson (routerZeros.countP fun row =>
     row.native.any (fun native => native.total == 0 && !native.zeroWithCheckedStoreMiss))),
   ("routerZerosWithCheckedStoreHit", toJson (routerZeros.countP fun row =>
     row.native.any (fun native => native.storeLookup.any (fun lookup => lookup.outcome == "checked_hit")))),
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
