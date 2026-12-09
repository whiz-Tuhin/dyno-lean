import DynamoVerification.Artifact

namespace DynamoVerification.KvcrG3QueryAdmission

open Lean Artifact

inductive Local where
  | absent | ready | fillingOther | fillingSame
  deriving BEq, DecidableEq, FromJson, ToJson

inductive Choice where
  | miss | localHit | localFilling | disk | peer
  deriving BEq, DecidableEq, FromJson, ToJson

structure Case where
  localState : Local
  invalidating : Bool
  diskResident : Bool
  peerEligible : Bool
  peerSelected : Bool
  deriving BEq, FromJson, ToJson

/-- A selected peer remains authoritative until its request state is cleared.
Excluding disk only changes the unselected disk branch of the normal lookup. -/
def choose (allowDisk : Bool) (c : Case) : Choice :=
  if c.invalidating then .miss
  else if c.peerSelected && c.localState != .fillingSame then
    if c.peerEligible then .peer
    else if c.localState == .ready then .localHit else .miss
  else
    match c.localState with
    | .ready => .localHit
    | .fillingOther | .fillingSame => .localFilling
    | .absent =>
      if allowDisk && c.diskResident then .disk
      else if c.peerEligible then .peer else .miss

theorem excludingDiskNeverReturnsDisk (c : Case) : choose false c ≠ .disk := by
  rcases c with ⟨localState, invalidating, diskResident, peerEligible, peerSelected⟩
  cases localState <;> cases invalidating <;> cases diskResident <;>
    cases peerEligible <;> cases peerSelected <;> decide

theorem excludingDiskKeepsOtherChoices (c : Case) (h : choose true c ≠ .disk) :
    choose false c = choose true c := by
  rcases c with ⟨localState, invalidating, diskResident, peerEligible, peerSelected⟩
  cases localState <;> cases invalidating <;> cases diskResident <;>
    cases peerEligible <;> cases peerSelected <;> first | decide | contradiction

def plans : List Case :=
  [.absent, .ready, .fillingOther, .fillingSame].flatMap fun localState =>
  [false, true].flatMap fun invalidating =>
  [false, true].flatMap fun diskResident =>
  [false, true].flatMap fun peerEligible =>
  [false, true].map fun peerSelected =>
    { localState, invalidating, diskResident, peerEligible, peerSelected }

structure Row where
  scenario : Case
  stock : Choice
  naiveVeto : Choice
  candidateDefault : Choice
  candidateVeto : Choice
  operationsAdded : Nat
  diskClaimsAdded : Nat
  deriving FromJson

structure Capture where
  schemaVersion : Nat
  kind : String
  rows : List Row
  peerLifetime : List Choice
  expiredDeliveryFailed : Bool
  expiredDestinationUnchanged : Bool
  deriving FromJson

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error error => invalidInput error
  | .ok (capture : Capture) =>
    if capture.schemaVersion != 1 || capture.kind != "kvcr-g3-query-admission" then
      invalidInput "Expected a G3 admission capture"
    else if capture.rows.map (·.scenario) != plans then
      ⟨.rejected, "G3 admission case set changed", [], none⟩
    else if capture.peerLifetime != [.disk, .peer, .peer, .miss, .disk] ||
        !capture.expiredDeliveryFailed || !capture.expiredDestinationUnchanged then
      ⟨.rejected, "Scoped peer expiry or cleanup differed", [], none⟩
    else if let some failure := capture.rows.findIdx? (fun row =>
      let stock := choose true row.scenario
      row.stock != stock || row.candidateDefault != stock ||
        row.naiveVeto != (if stock == .disk then .miss else stock) ||
        row.candidateVeto != choose false row.scenario ||
        row.operationsAdded != 0 || row.diskClaimsAdded != 0) then
      ⟨.rejected, "G3 admission outcome or lookup side effect differed",
        [("caseOrdinal", toJson failure)], none⟩
    else
      ⟨.accepted, "G3 admission matches the lookup model",
        [("cases", toJson capture.rows.length),
         ("peerChoicesRecovered", toJson (capture.rows.countP
           (fun row => row.naiveVeto == .miss && row.candidateVeto == .peer)))], none⟩

end DynamoVerification.KvcrG3QueryAdmission
