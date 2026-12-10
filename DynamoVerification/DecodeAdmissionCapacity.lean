import Lean.Data.Json
import DynamoVerification.PrefillReuseShadow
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

structure RankAnchor where
  tpRank : Nat
  beforeOffer : Option String
  afterOffer : Option String
  deriving FromJson

structure PullBounds where
  anchors : List RankAnchor
  earliestNs : Nat
  latestNs : Nat
  deriving FromJson

structure PendingPull where
  firstTurn : Nat
  handoff : PrefillReuseShadow.DecodeHandoff
  bounds : Option PullBounds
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
  firstObservedTurnSeq : Option Nat
  pendingPull : Option PendingPull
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

structure CutTurn where
  decodeEngine : String
  clock : String
  schedulerPid : Nat
  seq : Nat
  deriving FromJson

structure Cut where
  sourceOffers : List String
  sourceTurns : List CutTurn
  matching : List Claim
  holdTurns : Option (List CutTurn)
  deriving FromJson

private abbrev TurnKey := String × String × Nat × Nat

private def Turn.key (t : Turn) : TurnKey := (t.decodeEngine, t.clock, t.schedulerPid, t.seq)

private def StockAdmission.keyAt (s : StockAdmission) (seq : Nat) : TurnKey :=
  (s.decodeEngine, s.clock, s.schedulerPid, seq)

private def CutTurn.key (t : CutTurn) : TurnKey := (t.decodeEngine, t.clock, t.schedulerPid, t.seq)

private def Turn.valid (t : Turn) : Bool :=
  RouteCalibration.isDigest t.decodeEngine && RouteCalibration.isDigest t.clock &&
    0 < t.schedulerPid && 0 < t.seq && t.openedNs ≤ t.sealedNs

private def StockAdmission.validPull (s : StockAdmission) (ttft : Nat) (p : PendingPull) : Bool :=
  let handoff := p.handoff
  0 < p.firstTurn && s.firstObservedTurnSeq.any (fun first => p.firstTurn ≤ first && first ≤ s.seq) &&
    handoff.workers.length == 8 && handoff.valid handoff.prefillAttempt (some ttft) &&
    handoff.decodeEngine == s.decodeEngine && handoff.clock == s.clock && handoff.readyNs == s.readyNs &&
    handoff.admittedNs == s.admittedNs && handoff.firstResultNs == s.firstResultNs

private def PendingPull.earliestReturn (p : PendingPull) : Nat :=
  (p.bounds.map (·.earliestNs)).getD <| p.handoff.workers.foldl (fun latest rank =>
    if rank.clock == p.handoff.clock then max latest rank.returnedNs else latest) p.handoff.pendingNs

private def PendingPull.latestReturn (p : PendingPull) : Nat :=
  (p.bounds.map (·.latestNs)).getD <|
    if p.handoff.workers.all (·.clock == p.handoff.clock) then p.earliestReturn else p.handoff.readyNs

private def clockAnchor (byOffer : Std.HashMap String Offer) (stock : StockAdmission) (pull : PendingPull)
    (rank : PrefillReuseShadow.DecodeNixlReturn) (offerId : String) :
    Option (PrefillReuseShadow.DecodeHandoff × PrefillReuseShadow.DecodeNixlReturn) := do
  let offer ← byOffer[offerId]?
  let s ← offer.stock
  let p ← s.pendingPull
  let observed ← p.handoff.workers.find? (·.tpRank == rank.tpRank)
  if s.decodeEngine != stock.decodeEngine || s.clock != stock.clock || s.schedulerPid != stock.schedulerPid ||
      p.handoff.reportExpectedRanks != some 8 || p.handoff.decodeAttempt == pull.handoff.decodeAttempt ||
      observed.clock != rank.clock || observed.pid != rank.pid then
    none
  else some (p.handoff, observed)

private def checkedBounds (byOffer : Std.HashMap String Offer) (s : StockAdmission) (p : PendingPull)
    (w : PullBounds) : Option (Nat × Nat) := do
  let bounds := Std.HashMap.ofList (w.anchors.map fun a => (a.tpRank, a))
  let d := p.handoff
  if d.reportExpectedRanks != some 8 || w.anchors.isEmpty || w.anchors.length != bounds.size ||
      !w.anchors.all (fun a => d.workers.any (fun rank => rank.tpRank == a.tpRank && rank.clock != d.clock) &&
        (a.beforeOffer.isSome || a.afterOffer.isSome)) then none else
    let mut earliest := d.pendingNs
    let mut latest := d.pendingNs
    for rank in d.workers do
      if rank.clock == d.clock then
        earliest := max earliest rank.returnedNs
        latest := max latest rank.returnedNs
      else
        let a := bounds[rank.tpRank]?
        let mut lo := d.pendingNs
        let mut hi := d.readyNs
        if let some reference := a.bind (·.beforeOffer) then
          let (source, observed) ← clockAnchor byOffer s p rank reference
          if !(observed.returnedNs < rank.returnedNs) then return ← none
          lo := max lo source.pendingNs
        if let some reference := a.bind (·.afterOffer) then
          let (source, observed) ← clockAnchor byOffer s p rank reference
          if !(rank.returnedNs < observed.returnedNs) then return ← none
          hi := min hi source.readyNs
        if hi < lo then return ← none
        earliest := max earliest lo
        latest := max latest hi
    return (earliest, latest)

private def StockAdmission.validBounds (s : StockAdmission) (byOffer : Std.HashMap String Offer) : Bool :=
  s.pendingPull.all (fun p => p.bounds.all (fun witness =>
    checkedBounds byOffer s p witness == some (witness.earliestNs, witness.latestNs)))

private def StockAdmission.firstTurn (s : StockAdmission) : Option Nat :=
  s.pendingPull.map (·.firstTurn) <|> s.firstObservedTurnSeq

private def StockAdmission.coverageStartsNs (s : StockAdmission) : Nat :=
  (s.pendingPull.map (·.handoff.pendingNs)).getD s.readyNs

private def StockAdmission.earlyEnough (s : StockAdmission) (opened : Nat) : Bool :=
  s.pendingPull.all (fun _ => opened < s.readyNs)

private def Offer.valid (o : Offer) : Bool :=
  !o.offerId.isEmpty && 0 < o.frontendTtftNs && o.stock.all (fun s =>
    RouteCalibration.isDigest s.decodeEngine && RouteCalibration.isDigest s.clock &&
    0 < s.schedulerPid && 0 < s.seq && 0 < s.tokens && s.tokens ≤ s.inputs &&
    s.readyNs ≤ s.admittedNs && s.admittedNs ≤ s.firstResultNs && s.firstResultNs - s.readyNs ≤ o.frontendTtftNs &&
    s.pendingPull.all (s.validPull o.frontendTtftNs))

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
  if !(0 < seq && seq < s.seq && s.firstTurn.all (· ≤ seq)) then none else
    let earlier ← turns[s.keyAt seq]?
    let original ← turns[s.keyAt s.seq]?
    let knownReady := (s.pendingPull.map (·.latestReturn)).getD s.readyNs
    if !(earlier.hasStockForward && knownReady < earlier.openedNs && s.earlyEnough earlier.openedNs &&
        earlier.sealedNs < original.sealedNs &&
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

/-- Missing coverage invalidates the attempt's replay, so the upper bound can grant
it one crossing. A closed hold interval must preserve each individual stock turn. -/
private def crossingTurns (byTurn : Std.HashMap TurnKey Turn) (s : StockAdmission) (needed : Nat) :
    Option (List Nat) := do
  let first ← s.firstTurn
  let start ← byTurn[s.keyAt first]?
  let stock ← byTurn[s.keyAt s.seq]?
  if !(0 < first && first ≤ s.seq && s.coverageStartsNs ≤ start.openedNs && stock.hasStockForward &&
      stock.openedNs ≤ s.admittedNs && s.admittedNs ≤ stock.sealedNs && stock.sealedNs ≤ s.firstResultNs) then none else
    let possibleReady := (s.pendingPull.map (·.earliestReturn)).getD s.readyNs
    let mut available := true
    let mut candidates := []
    let mut next := stock
    for offset in [0:s.seq - first] do
      let seq := s.seq - offset - 1
      let turn ← byTurn[s.keyAt seq]?
      if !(turn.sealedNs ≤ next.openedNs) then return ← none
      available := available && turn.unpausedNoPreemption && 0 < turn.activeLeft
      -- A readiness tie can be possible without proving a feasible placement.
      -- Padding and page cost can change when the forward moves to another batch.
      if available && turn.hasStockForward && possibleReady ≤ turn.openedNs && s.earlyEnough turn.openedNs &&
          needed ≤ stock.sealedNs - turn.sealedNs &&
          0 < turn.tokensLeft && 0 < turn.inputsLeft then
        candidates := seq :: candidates
      next := turn
    return candidates

private def Turn.crossingCapacity (t : Turn) : Nat := min t.activeLeft (min t.tokensLeft t.inputsLeft)

/-- Every selected offer either pays its own edge across the cut or consumes
capacity on a source-side turn. The cut can disregard overlapping holds between
different offers, which only expands its coverage. -/
theorem crossingCutUpper (outside inside outsideOffers insideCapacity : Nat)
    (outsideBound : outside ≤ outsideOffers) (insideBound : inside ≤ insideCapacity) :
    outside + inside ≤ outsideOffers + insideCapacity := Nat.add_le_add outsideBound insideBound

/-- If the latest possible start still occupies the active slot at this turn,
every earlier possible start occupies it as well. -/
theorem mandatoryHold (start latest turn stock : Nat) (feasible : start ≤ latest)
    (begun : latest ≤ turn) (held : turn < stock) : start ≤ turn ∧ turn < stock :=
  ⟨Nat.le_trans feasible begun, held⟩

private def checkHoldCut (edges : Std.HashMap String (List TurnKey)) (byOffer : Std.HashMap String Offer)
    (byTurn : Std.HashMap TurnKey Turn) (chosen : List CutTurn) : Option (Nat × Json) := do
  if (Std.HashSet.ofList (chosen.map (·.key))).size != chosen.length then none else
    let mut capacity := 0
    for turn in chosen do
      let stockTurn ← byTurn[turn.key]?
      capacity := capacity + stockTurn.activeLeft
    let mut uncovered := 0
    let mut covered := 0
    for (offerId, available) in edges.toList do
      if let some (_, _, _, latest) := available.getLast? then
        let offer ← byOffer[offerId]?
        let stock ← offer.stock
        if chosen.any (fun turn => stock.keyAt turn.seq == turn.key && latest ≤ turn.seq && turn.seq < stock.seq) then
          covered := covered + 1
        else
          uncovered := uncovered + 1
    let upper := uncovered + capacity
    return (upper, Json.mkObj [("pricedTurns", toJson chosen.length), ("coveredLateOffers", toJson covered),
      ("uncoveredPossibleOffers", toJson uncovered), ("activeSlots", toJson capacity),
      ("possibleCrossings", toJson upper)])

private def checkCut (offers : List Offer) (byOffer : Std.HashMap String Offer)
    (byTurn : Std.HashMap TurnKey Turn) (target : Nat) (cut : Cut) :
    Option Json := do
  let mut incomplete := 0
  let mut edges : Std.HashMap String (List TurnKey) := {}
  for offer in offers do
    if target < offer.frontendTtftNs then
      let candidate := offer.stock.bind fun stock =>
        (crossingTurns byTurn stock (offer.frontendTtftNs - target)).map (·.map stock.keyAt)
      match candidate with
      | some slots => edges := edges.insert offer.offerId slots
      | none => incomplete := incomplete + 1
  let sourceOffers := Std.HashSet.ofList cut.sourceOffers
  let sourceTurns := Std.HashSet.ofList (cut.sourceTurns.map (·.key))
  if sourceOffers.size != cut.sourceOffers.length || sourceTurns.size != cut.sourceTurns.length then none else
    let mut capacity := 0
    for turn in cut.sourceTurns do
      let t ← byTurn[turn.key]?
      capacity := capacity + t.crossingCapacity
    for offer in cut.sourceOffers do
      let available ← edges[offer]?
      if !available.all sourceTurns.contains then return ← none
    let cost := edges.size - sourceOffers.size + capacity
    let mut matched : Std.HashSet String := {}
    let mut used : Std.HashMap TurnKey Nat := {}
    for assignment in cut.matching do
      let available ← edges[assignment.offerId]?
      let key ← available.find? (fun (_, _, _, seq) => seq == assignment.earlierSeq)
      let t ← byTurn[key]?
      let before := used[key]?.getD 0
      if matched.contains assignment.offerId || !(before < t.crossingCapacity) then return ← none
      matched := matched.insert assignment.offerId
      used := used.insert key (before + 1)
    if matched.size != cost then none else
      let hold ← cut.holdTurns.mapM (checkHoldCut edges byOffer byTurn)
      let best := min cost ((hold.map (·.1)).getD cost)
      return Json.mkObj <| [("checkedLateOffers", toJson edges.size), ("unscoredLateOffersGranted", toJson incomplete),
        ("relaxedPlacementCrossings", toJson cost), ("maxAdditionalCrossings", toJson (best + incomplete))] ++
        ((hold.map (fun result => [("mandatorySlotHold", result.2)])).getD [])

/-- A checked placement uses only stock slack and holds the extra active slot until stock admission. -/
def check (offers : List Offer) (turns : List Turn) (claims : List Claim) (cut : Option Cut := none) : Option Json := do
  let byOffer := Std.HashMap.ofList (offers.map fun o => (o.offerId, o))
  let byTurn := Std.HashMap.ofList (turns.map fun t => (t.key, t))
  if offers.isEmpty || byOffer.size != offers.length || byTurn.size != turns.length ||
      !offers.all (·.valid) || !offers.all (fun o => o.stock.all (·.validBounds byOffer)) ||
      !turns.all (·.valid) then none else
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
    let upper ← cut.mapM (checkCut offers byOffer byTurn target)
    let witnessed := offers.filterMap fun o => o.stock.bind (·.pendingPull) |>.filter (·.bounds.isSome)
    let anchors := if witnessed.isEmpty then [] else [("rankClockAnchors", Json.mkObj [
      ("offersWithBounds", toJson witnessed.length),
      ("reportedUpperBoundTightened", toJson (witnessed.countP (fun p => p.latestReturn < p.handoff.readyNs)))])]
    return Json.mkObj <| [
      ("offers", toJson offers.length), ("recordedTurns", toJson turns.length), ("assignedEarlierTurns", toJson advanced.size),
      ("baselineP90Ns", toJson baseline), ("targetNs", toJson target), ("projectedP90Ns", toJson (p90 revised)),
      ("crossingsNeeded", toJson ((90 * offers.length + 99) / 100 - atTarget)),
      ("additionalCrossings", toJson (revised.countP (· ≤ target) - atTarget))] ++
      (upper.map (fun bound => [("crossingUpperBound", bound)])).getD [] ++ anchors

end DynamoVerification.DecodeAdmissionCapacity
