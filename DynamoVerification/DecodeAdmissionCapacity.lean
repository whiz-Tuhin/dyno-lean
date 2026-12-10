import Lean.Data.Json
import DynamoVerification.RouteCalibration

namespace DynamoVerification.DecodeAdmissionCapacity

open Lean

structure Turn where
  decodeEngine : String
  clock : String
  schedulerPid : Nat
  seq : Nat
  openedNs : Nat
  sealedNs : Nat
  activeLeft : Nat
  tokensLeft : Nat
  inputsLeft : Nat
  pagesLeft : Option Nat
  hasStockForward : Bool
  unpausedNoPreemption : Bool
  deriving FromJson

structure StockAdmission where
  decodeEngine : String
  clock : String
  schedulerPid : Nat
  seq : Nat
  readyNs : Nat
  admittedNs : Nat
  firstResultNs : Nat
  tokens : Nat
  inputs : Nat
  pages : Nat
  deriving FromJson

structure Offer where
  offerId : String
  frontendTtftNs : Nat
  stock : Option StockAdmission
  deriving FromJson

structure Claim where
  offerId : String
  earlierSeq : Nat
  deriving FromJson

private abbrev TurnKey := String × String × Nat × Nat

private def Turn.key (t : Turn) : TurnKey := (t.decodeEngine, t.clock, t.schedulerPid, t.seq)

private def StockAdmission.keyAt (s : StockAdmission) (seq : Nat) : TurnKey :=
  (s.decodeEngine, s.clock, s.schedulerPid, seq)

private def Turn.valid (t : Turn) : Bool :=
  RouteCalibration.isDigest t.decodeEngine && RouteCalibration.isDigest t.clock &&
    0 < t.schedulerPid && 0 < t.seq && t.openedNs ≤ t.sealedNs

private def Offer.valid (o : Offer) : Bool :=
  !o.offerId.isEmpty && 0 < o.frontendTtftNs && o.stock.all (fun s =>
    RouteCalibration.isDigest s.decodeEngine && RouteCalibration.isDigest s.clock &&
    0 < s.schedulerPid && 0 < s.seq && 0 < s.tokens && s.tokens ≤ s.inputs &&
    s.readyNs ≤ s.admittedNs && s.admittedNs ≤ s.firstResultNs && s.firstResultNs - s.readyNs ≤ o.frontendTtftNs)

private structure Use where
  active : Nat := 0
  tokens : Nat := 0
  inputs : Nat := 0
  pages : Nat := 0
  deriving Inhabited

private def Use.fits (u : Use) (t : Turn) : Bool :=
  u.active ≤ t.activeLeft && u.tokens ≤ t.tokensLeft && u.inputs ≤ t.inputsLeft && t.pagesLeft.all (u.pages ≤ ·)

private def reserve (turns : Std.HashMap TurnKey Turn) (uses : Std.HashMap TurnKey Use)
    (s : StockAdmission) (seq : Nat) : Option (Std.HashMap TurnKey Use × Nat) := do
  if !(0 < seq && seq < s.seq) then none else
    let earlier ← turns[s.keyAt seq]?
    let original ← turns[s.keyAt s.seq]?
    if !(earlier.hasStockForward && s.readyNs ≤ earlier.openedNs && earlier.sealedNs < original.sealedNs &&
        original.hasStockForward && original.openedNs ≤ s.admittedNs && s.admittedNs ≤ original.sealedNs &&
        original.sealedNs ≤ s.firstResultNs) then none else
      let mut uses := uses
      for i in [seq:s.seq] do
        let key := s.keyAt i
        let current ← turns[key]?
        let next ← turns[s.keyAt (i + 1)]?
        if !current.unpausedNoPreemption || !(current.sealedNs ≤ next.openedNs) then return ← none
        let occupied := uses[key]?.getD default
        let start := if i == seq then
          { occupied with tokens := occupied.tokens + s.tokens, inputs := occupied.inputs + s.inputs,
                          pages := occupied.pages + s.pages }
        else occupied
        let extra := { start with active := start.active + 1 }
        if !extra.fits current then return ← none
        uses := uses.insert key extra
      return (uses, original.sealedNs - earlier.sealedNs)

private def p90 (values : List Nat) : Option Nat :=
  values.mergeSort[(90 * values.length + 99) / 100 - 1]?

/-- A checked placement uses only stock slack and holds the extra active slot until stock admission. -/
def check (offers : List Offer) (turns : List Turn) (claims : List Claim) : Option Json := do
  let byOffer := Std.HashMap.ofList (offers.map fun o => (o.offerId, o))
  let byTurn := Std.HashMap.ofList (turns.map fun t => (t.key, t))
  if offers.isEmpty || byOffer.size != offers.length || byTurn.size != turns.length ||
      !offers.all (·.valid) || !turns.all (·.valid) then none else
    let mut used : Std.HashMap TurnKey Use := {}
    let mut advanced : Std.HashMap String Nat := {}
    for claim in claims do
      let offer ← byOffer[claim.offerId]?
      let stock ← offer.stock
      if advanced.contains claim.offerId then return ← none
      let (reserved, advance) ← reserve byTurn used stock claim.earlierSeq
      if offer.frontendTtftNs < advance then return ← none
      used := reserved
      advanced := advanced.insert claim.offerId advance
    let baseline ← p90 (offers.map (·.frontendTtftNs))
    let target := baseline * 9 / 10
    let revised := offers.map fun o => o.frontendTtftNs - (advanced[o.offerId]?.getD 0)
    let atTarget := offers.countP (fun o => o.frontendTtftNs ≤ target)
    return Json.mkObj [
      ("offers", toJson offers.length), ("recordedTurns", toJson turns.length), ("assignedEarlierTurns", toJson advanced.size),
      ("baselineP90Ns", toJson baseline), ("targetNs", toJson target), ("projectedP90Ns", toJson (p90 revised)),
      ("crossingsNeeded", toJson ((90 * offers.length + 99) / 100 - atTarget)),
      ("additionalCrossings", toJson (revised.countP (· ≤ target) - atTarget))]

end DynamoVerification.DecodeAdmissionCapacity
