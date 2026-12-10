import DynamoVerification.DecodeWaitAudit

namespace DynamoVerification.ColdPrefillReplay

open Lean

structure Offer where
  arrivalMs : Nat
  recordedRank : Nat
  promptTokens : Nat
  uncachedTokens : Nat
  observedPrefillMs : Nat
  deriving FromJson

structure Window where
  label : String
  startMs : Nat
  endMs : Nat
  deriving FromJson

def start (offer : Offer) (ready : Array Nat) (rank : Nat) : Nat :=
  max offer.arrivalMs (ready[rank]?.getD 0)

def choose (offer : Offer) (ready : Array Nat) (peer marginMs : Nat) : Nat :=
  if offer.uncachedTokens = offer.promptTokens ∧
      start offer ready peer + marginMs < start offer ready offer.recordedRank
    then peer else offer.recordedRank

theorem changeRequiresColdAndEarlierStart (offer : Offer) (ready : Array Nat) (peer marginMs : Nat)
    (moved : choose offer ready peer marginMs ≠ offer.recordedRank) :
    offer.uncachedTokens = offer.promptTokens ∧
      start offer ready peer + marginMs < start offer ready offer.recordedRank := by
  unfold choose at moved
  split at moved
  · assumption
  · exact False.elim (moved rfl)

theorem preservesRecordedCacheHits (offer : Offer) (ready : Array Nat) (peer marginMs : Nat)
    (hit : offer.uncachedTokens < offer.promptTokens) :
    choose offer ready peer marginMs = offer.recordedRank := by
  exact if_neg (fun allowed => (Nat.ne_of_lt hit) allowed.1)

private def earliestRank (ready : Array Nat) : Nat :=
  ready.foldl (fun (index, bestRank, bestTime) time =>
    if time < bestTime then (index + 1, index, time) else (index + 1, bestRank, bestTime))
    (0, 0, ready[0]?.getD 0) |>.2.1

structure Outcome where
  offer : Offer
  rank : Nat
  completionMs : Nat

inductive Routing where
  | recorded
  | coldOnly
  | underPressure (thresholdMs : Nat)

def hasPoolPressure (ready : Array Nat) (arrivalMs thresholdMs : Nat) : Bool :=
  let backedUp := ready.foldl (fun total available => total + if available > arrivalMs + thresholdMs then 1 else 0) 0
  ready.size ≤ 2 * backedUp

def Routing.enabled (policy : Routing) (ready : Array Nat) (arrivalMs : Nat) : Bool :=
  match policy with
  | .recorded => false
  | .coldOnly => true
  | .underPressure threshold => hasPoolPressure ready arrivalMs threshold

def replay (offers : List Offer) (ranks rate floorMs marginMs : Nat) (policy : Routing) : List Outcome :=
  offers.foldl (fun (ready, previous) offer =>
    let rank := if offer.uncachedTokens == offer.promptTokens && policy.enabled ready offer.arrivalMs then
      choose offer ready (earliestRank ready) marginMs else offer.recordedRank
    let duration := (offer.uncachedTokens * 1000 + rate - 1) / rate + floorMs
    let finish := start offer ready rank + duration
    (ready.set! rank finish, { offer := offer, rank := rank, completionMs := finish } :: previous))
    (Array.replicate ranks 0, ([] : List Outcome)) |>.2

/-- Each rank keeps its wait bound if work added to a peer fits the stock queue plus the allowance. -/
theorem readinessBoundAfterOffer (arrival candidate stock duration budget : Nat)
    (candidateAdmitted stockAdmitted : Bool) (bounded : candidate ≤ stock + budget)
    (peerFits : candidateAdmitted = true → stockAdmitted = false → max arrival candidate + duration ≤ stock + budget) :
    (if candidateAdmitted then max arrival candidate + duration else candidate) ≤
      (if stockAdmitted then max arrival stock + duration else stock) + budget := by
  cases candidateAdmitted <;> cases stockAdmitted <;> simp_all <;> omega

private def boundedPeer (offer : Offer) (ready stock : Array Nat) (duration marginMs budgetMs : Nat) : Nat :=
  let ownStart := start offer ready offer.recordedRank
  let best : Option Nat := (List.range ready.size).foldl (fun incumbent peer =>
    let peerStart := start offer ready peer
    if peerStart + marginMs < ownStart && peerStart + duration ≤ stock[peer]! + budgetMs &&
        incumbent.all (fun best => peerStart < start offer ready best) then some peer else incumbent) none
  best.getD offer.recordedRank

private def boundedReplay (offers : List Offer) (ranks rate floorMs marginMs pressureMs budgetMs : Nat) : List Outcome :=
  offers.foldl (fun (ready, stock, previous) offer =>
    let own := offer.recordedRank
    let duration := (offer.uncachedTokens * 1000 + rate - 1) / rate + floorMs
    let rank := if offer.uncachedTokens == offer.promptTokens && hasPoolPressure ready offer.arrivalMs pressureMs then
      boundedPeer offer ready stock duration marginMs budgetMs else own
    let finish := start offer ready rank + duration
    let stockFinish := start offer stock own + duration
    (ready.set! rank finish, stock.set! own stockFinish, {offer := offer, rank := rank, completionMs := finish} :: previous))
    (Array.replicate ranks 0, Array.replicate ranks 0, ([] : List Outcome)) |>.2.2

def Window.contains (window : Window) (offer : Offer) : Bool :=
  window.startMs ≤ offer.arrivalMs && offer.arrivalMs < window.endMs

def valid (offers : List Offer) (windows : List Window) (ranks : Nat) : Bool :=
  ranks > 0 && !offers.isEmpty && !windows.isEmpty &&
  offers.all (fun offer => offer.promptTokens > 0 && offer.uncachedTokens ≤ offer.promptTokens && offer.recordedRank < ranks) &&
  (offers.zip offers.tail).all (fun (prior, next) => prior.arrivalMs ≤ next.arrivalMs) &&
  windows.all (fun window => !window.label.isEmpty && offers.any window.contains) &&
  (windows.zip windows.tail).all (fun (prior, next) => prior.endMs ≤ next.startMs) &&
  decide ((windows.map (·.label)).Nodup)

private def durationDistribution (durationsMs : List Nat) : Json :=
  DecodeWaitAudit.distribution (durationsMs.map (· * 1000000))

private def peakRankTokens (tokens : List (Nat × Nat)) (ranks : Nat) : Nat :=
  let totals := tokens.foldl (fun (totals : Array Nat) (rank, count) =>
    totals.set! rank (totals[rank]! + count)) (Array.replicate ranks 0)
  totals.foldl max 0

private def observedWindow (offers : List Offer) (ranks : Nat) (window : Window) : Json :=
  let cohort := offers.filter window.contains
  let cold := cohort.filter fun row => row.uncachedTokens == row.promptTokens
  Json.mkObj [("window", toJson window.label), ("offers", toJson cohort.length), ("coldOffers", toJson cold.length),
    ("uncachedTokens", toJson (cohort.map (·.uncachedTokens)).sum),
    ("coldUncachedTokens", toJson (cold.map (·.uncachedTokens)).sum),
    ("peakRankUncachedTokens", toJson (peakRankTokens (cohort.map fun row => (row.recordedRank, row.uncachedTokens)) ranks)),
    ("observedPrefill", durationDistribution (cohort.map (·.observedPrefillMs)))]

private def replayWindow (outcome : List Outcome) (ranks : Nat) (window : Window) : Json :=
  let cohort := outcome.filter fun entry => window.contains entry.offer
  let hit := cohort.filter fun entry => entry.offer.uncachedTokens < entry.offer.promptTokens
  let elapsed := fun (entry : Outcome) => entry.completionMs - entry.offer.arrivalMs
  Json.mkObj [("window", toJson window.label),
    ("moved", toJson (cohort.countP fun entry => entry.rank != entry.offer.recordedRank)),
    ("movedCacheHits", toJson (hit.countP fun entry => entry.rank != entry.offer.recordedRank)),
    ("peakRankUncachedTokens", toJson (peakRankTokens (cohort.map fun row => (row.rank, row.offer.uncachedTokens)) ranks)),
    ("modeledPrefill", durationDistribution (cohort.map elapsed)),
    ("modeledCacheHitPrefill", durationDistribution (hit.map elapsed))]

private def model (offers : List Offer) (windows : List Window) (ranks marginMs rate floor : Nat) : Json :=
  let recorded := replay offers ranks rate floor marginMs .recorded
  let hitDelay := fun (candidate : List Outcome) => (recorded.zip candidate).foldl (fun worst (stock, actual) =>
    if actual.offer.uncachedTokens < actual.offer.promptTokens then max worst (actual.completionMs - stock.completionMs)
    else worst) 0
  let arm := fun policy => toJson (windows.map (replayWindow (replay offers ranks rate floor marginMs policy) ranks))
  let gates := [8000, 12000].map fun threshold =>
    Json.mkObj [("thresholdMs", toJson threshold), ("coldOnlyPlacement", arm (.underPressure threshold))]
  let bounded := [250, 1000, 3000].map fun budget =>
    let result := boundedReplay offers ranks rate floor marginMs 12000 budget
    Json.mkObj [("warmWaitBudgetMs", toJson budget), ("maxModeledWarmExtraMs", toJson (hitDelay result)),
      ("placement", toJson (windows.map (replayWindow result ranks)))]
  Json.mkObj [("tokensPerRankSecond", toJson rate), ("perRequestFloorMs", toJson floor),
    ("recordedPlacement", toJson (windows.map (replayWindow recorded ranks))),
    ("coldOnlyPlacement", arm .coldOnly), ("pressureGates", toJson gates),
    ("pressureOnlyMaxModeledWarmExtraMs", toJson (hitDelay (replay offers ranks rate floor marginMs (.underPressure 12000)))),
    ("warmWaitBudgetGates", toJson bounded)]

def summarize (offers : List Offer) (windows : List Window) (ranks : Nat) : List (String × Json) :=
  let marginMs := 50
  let models := [4500, 6000, 7500, 9000].flatMap fun rate => [0, 250].map (model offers windows ranks marginMs rate)
  [("inputRows", toJson offers.length), ("ranks", toJson ranks), ("marginMs", toJson marginMs),
   ("observed", toJson (windows.map (observedWindow offers ranks))),
   ("models", toJson models)]

structure SpillChunk where
  startMs : Nat
  endMs : Nat
  deriving FromJson

structure SpillMove where
  offerIndex : Nat
  peerRank : Nat
  chunks : List SpillChunk
  deriving FromJson

private def serviceMs (offer : Offer) (rate floorMs : Nat) : Nat :=
  (offer.uncachedTokens * 1000 + rate - 1) / rate + floorMs

private def disjoint (intervals : List SpillChunk) : Bool :=
  let sorted := intervals.mergeSort (fun a b => a.startMs ≤ b.startMs)
  (sorted.zip sorted.tail).all (fun (a, b) => a.endMs ≤ b.startMs)

def checkSpill (offers : List Offer) (windows : List Window) (ranks rate floorMs : Nat)
    (moves : List SpillMove) : Option (List (String × Json)) := do
  if rate == 0 || !valid offers windows ranks || !(moves.map (·.offerIndex)).Nodup then none else
  let stock := (replay offers ranks rate floorMs 0 .recorded).reverse.toArray
  let validMove := fun move : SpillMove => match stock[move.offerIndex]? with
    | none => false
    | some row => move.peerRank < ranks && move.peerRank != row.rank &&
      row.offer.promptTokens == row.offer.uncachedTokens && !move.chunks.isEmpty &&
      move.chunks.all (fun chunk => row.offer.arrivalMs ≤ chunk.startMs && chunk.startMs < chunk.endMs &&
        chunk.endMs + 50 < row.completionMs) &&
      (move.chunks.map (fun chunk => chunk.endMs - chunk.startMs)).sum == serviceMs row.offer rate floorMs
  if !moves.all validMove then none else
  let reserved := stock.foldl (fun (busy : Array (List SpillChunk)) row =>
    let duration := serviceMs row.offer rate floorMs
    if duration == 0 then busy else
      busy.modify row.rank (⟨row.completionMs - duration, row.completionMs⟩ :: ·)) (Array.replicate ranks [])
  let intervals := moves.foldl (fun (busy : Array (List SpillChunk)) move =>
    busy.modify move.peerRank (move.chunks ++ ·)) reserved
  if !intervals.all disjoint then none else
  let byOffer := Std.HashMap.ofList (moves.map fun move => (move.offerIndex, move))
  let candidate := stock.toList.zipIdx.map fun (row, index) => match byOffer[index]? with
    | none => row
    | some move => {row with rank := move.peerRank, completionMs := move.chunks.foldl (fun t c => max t c.endMs) 0}
  some [("inputRows", toJson stock.size), ("movedColdOffers", toJson moves.length),
        ("chunks", toJson (moves.map (·.chunks.length)).sum),
        ("recordedPlacement", toJson (windows.map (replayWindow stock.toList ranks))),
        ("spillPlacement", toJson (windows.map (replayWindow candidate ranks)))]

structure StoreRankOffer where
  offerId : Nat
  arrivalMs : Nat
  rank : Nat
  beforeFirstScheduleMs : Nat
  prefillMs : Nat
  storeReuse : Bool
  deriving FromJson

private def storeRankP90 (values : List Nat) : Nat :=
  values.mergeSort[(90 * values.length + 99) / 100 - 1]?.getD 0

private def StoreRankOffer.credit (offer : StoreRankOffer) (cap : Option Nat) : Nat :=
  if offer.storeReuse then min offer.beforeFirstScheduleMs (cap.getD offer.beforeFirstScheduleMs) else 0

private def storeCrossingsByRank (offers : List StoreRankOffer) (cap : Option Nat) (target : Nat) : Array Nat :=
  offers.foldl (fun counts offer =>
    if target < offer.prefillMs && offer.prefillMs - offer.credit cap ≤ target then counts.modify offer.rank (· + 1)
    else counts) (Array.replicate 32 0)

private def storeRankOrdering (counts : Array Nat) : List (Nat × Nat) :=
  counts.toList.zipIdx |>.mergeSort fun (countA, rankA) (countB, rankB) =>
    countA > countB || (countA == countB && rankA ≤ rankB)

private def minimumPrefix (ordered : List (Nat × Nat)) (needed : Nat) : Option (List Nat) :=
  if needed == 0 then some [] else
  match ordered with
  | [] => none
  | (count, rank) :: rest => (minimumPrefix rest (needed - count)).map (rank :: ·)

private def storeRankScreen (discovery heldOut : List StoreRankOffer) (cap : Option Nat) : Json :=
  let discoveryP90 := storeRankP90 (discovery.map (·.prefillMs))
  let heldOutP90 := storeRankP90 (heldOut.map (·.prefillMs))
  let discoveryTarget := discoveryP90 * 90 / 100
  let heldOutTarget := heldOutP90 * 90 / 100
  let needed (offers : List StoreRankOffer) (target : Nat) :=
    (90 * offers.length + 99) / 100 - offers.countP (·.prefillMs ≤ target)
  let discoveryNeeded := needed discovery discoveryTarget
  let heldOutNeeded := needed heldOut heldOutTarget
  let discoveryCounts := storeCrossingsByRank discovery cap discoveryTarget
  let heldOutCounts := storeCrossingsByRank heldOut cap heldOutTarget
  let heldOutOrder := storeRankOrdering heldOutCounts
  let selected := minimumPrefix (storeRankOrdering discoveryCounts) discoveryNeeded
  let selectedCrossings (counts : Array Nat) := selected.map fun ranks =>
    (ranks.map (fun rank => counts[rank]?.getD 0)).sum
  let replay (offers : List StoreRankOffer) := selected.map fun ranks =>
    storeRankP90 (offers.map fun offer => offer.prefillMs - if ranks.contains offer.rank then offer.credit cap else 0)
  Json.mkObj [
    ("capMs", toJson cap), ("discoveryOffers", toJson discovery.length), ("heldOutOffers", toJson heldOut.length),
    ("discoveryBaselineP90Ms", toJson discoveryP90), ("heldOutBaselineP90Ms", toJson heldOutP90),
    ("discoveryTargetMs", toJson discoveryTarget), ("heldOutTargetMs", toJson heldOutTarget),
    ("discoveryCrossingsNeeded", toJson discoveryNeeded), ("heldOutCrossingsNeeded", toJson heldOutNeeded),
    ("discoveryAllRankCrossings", toJson discoveryCounts.toList.sum),
    ("heldOutAllRankCrossings", toJson heldOutCounts.toList.sum), ("selectedRanks", toJson selected),
    ("discoverySelectedCrossings", toJson (selectedCrossings discoveryCounts)),
    ("heldOutSelectedCrossings", toJson (selectedCrossings heldOutCounts)),
    ("heldOutBestSameCountCrossings", toJson (selected.map fun ranks =>
      ((heldOutOrder.take ranks.length).map (·.1)).sum)),
    ("heldOutMinimumRanksWithHindsight", toJson ((minimumPrefix heldOutOrder heldOutNeeded).map List.length)),
    ("discoverySelectedP90Ms", toJson (replay discovery)), ("heldOutSelectedP90Ms", toJson (replay heldOut))]

private def validStoreOffers (offers : List StoreRankOffer) : Bool :=
  offers.any (·.arrivalMs < 20000) && offers.any (·.arrivalMs ≥ 20000) &&
  (Std.HashSet.ofList (offers.map (·.offerId))).size == offers.length &&
  offers.all (fun row => row.rank < 32 && row.arrivalMs < 120000 &&
    0 < row.prefillMs && row.beforeFirstScheduleMs ≤ row.prefillMs)

def storeRankHoldout (offers : List StoreRankOffer) (caps : List (Option Nat)) : Option (List Json) :=
  if !validStoreOffers offers || caps.isEmpty || !caps.Nodup || caps.contains (some 0) then none
  else some (caps.map (storeRankScreen (offers.filter (·.arrivalMs < 20000)) (offers.filter (·.arrivalMs ≥ 20000))))

structure Attempt where
  requestId : String
  attemptId : String
  workerId : String
  rank : Nat
  deriving FromJson, BEq, Hashable

structure StoreLease where
  lookupId : String
  leaseId : String
  cacheVersion : String
  deriving FromJson, BEq

/-- Bounds in one worker monotonic clock, including any timestamp uncertainty. -/
structure ClockRange where
  clock : String
  lowNs : Nat
  highNs : Nat
  deriving FromJson

structure StoreInterval where
  attempt : Attempt
  lease : StoreLease
  submitted : ClockRange
  ready : ClockRange
  acquired : ClockRange
  knownValidThrough : ClockRange
  deriving FromJson

structure KVIgnoredReadiness where
  attempt : Attempt
  eligibility : ClockRange
  workerAvailable : ClockRange
  deriving FromJson

structure DependentIssue where
  attempt : Attempt
  lease : StoreLease
  issue : ClockRange
  deriving FromJson

structure StoreWaitWitness where
  enqueue : ClockRange
  firstSchedule : ClockRange
  store : StoreInterval
  /-- Derived with the KV gate masked and all other gates preserved. -/
  withoutKV : KVIgnoredReadiness
  firstDependentIssue : DependentIssue
  deriving FromJson

structure StoreWaitRow where
  offer : StoreRankOffer
  attempt : Option Attempt
  witness : Option StoreWaitWitness
  deriving FromJson

private def StoreWaitRow.valid (row : StoreWaitRow) : Bool :=
  let validAttempt := row.attempt.all fun a =>
    a.rank == row.offer.rank && !a.requestId.isEmpty && !a.attemptId.isEmpty && !a.workerId.isEmpty
  validAttempt && row.witness.all fun w =>
    let s := w.store
    let r := w.withoutKV
    let gpu := w.firstDependentIssue
    let clock := w.enqueue.clock
    let markers := [w.enqueue, w.firstSchedule, s.submitted, s.ready, s.acquired, s.knownValidThrough,
      r.eligibility, r.workerAvailable, gpu.issue]
    row.offer.storeReuse && row.attempt == some s.attempt && r.attempt == s.attempt &&
    gpu.attempt == s.attempt && gpu.lease == s.lease &&
    !s.lease.lookupId.isEmpty && !s.lease.leaseId.isEmpty && !s.lease.cacheVersion.isEmpty &&
    !clock.isEmpty && markers.all (fun m => m.clock == clock && m.lowNs ≤ m.highNs) &&
    w.enqueue.highNs ≤ w.firstSchedule.lowNs &&
    w.firstSchedule.highNs - w.enqueue.lowNs ≤ (row.offer.beforeFirstScheduleMs + 1) * 1000000 &&
    s.submitted.highNs ≤ s.ready.lowNs &&
    s.acquired.highNs ≤ s.ready.lowNs && s.ready.highNs ≤ w.firstSchedule.lowNs &&
    r.eligibility.highNs ≤ w.firstSchedule.lowNs && r.workerAvailable.highNs ≤ gpu.issue.lowNs &&
    w.firstSchedule.highNs ≤ gpu.issue.lowNs && gpu.issue.highNs ≤ s.knownValidThrough.lowNs

private def exposed (cap ready other : Nat) : Nat := min cap (ready - other)

theorem exposedWithinBounds (cap ready other readyLow readyHigh otherLow otherHigh : Nat)
    (h₁ : readyLow ≤ ready) (h₂ : ready ≤ readyHigh) (h₃ : otherLow ≤ other) (h₄ : other ≤ otherHigh) :
    exposed cap readyLow otherHigh ≤ exposed cap ready other ∧
      exposed cap ready other ≤ exposed cap readyHigh otherLow := by
  unfold exposed
  have monotone (x y : Nat) (h : x ≤ y) : min cap x ≤ min cap y :=
    Nat.le_min.mpr ⟨Nat.min_le_left _ _, Nat.le_trans (Nat.min_le_right _ _) h⟩
  exact ⟨monotone _ _ (by omega), monotone _ _ (by omega)⟩

private def StoreWaitRow.credit (row : StoreWaitRow) : Nat × Nat :=
  let cap := row.offer.beforeFirstScheduleMs
  if !row.offer.storeReuse then (0, 0) else
  match row.witness with
  | none => (0, cap)
  | some w =>
    let t := w.store
    let r := w.withoutKV
    let nsPerMs := 1000000
    let otherHigh := max (max w.enqueue.highNs t.submitted.highNs)
      (max r.eligibility.highNs r.workerAvailable.highNs)
    let otherLow := max (max w.enqueue.lowNs t.submitted.lowNs)
      (max r.eligibility.lowNs r.workerAvailable.lowNs)
    let low := exposed (cap * nsPerMs) t.ready.lowNs otherHigh
    let high := exposed (cap * nsPerMs) t.ready.highNs otherLow
    (low / nsPerMs, (high + nsPerMs - 1) / nsPerMs)

private def storeWaitWindow (pop : List StoreWaitRow) : Json :=
  let initial := pop.map (·.offer.prefillMs)
  let baseline := storeRankP90 initial
  let target := baseline * 90 / 100
  let credits := pop.map StoreWaitRow.credit
  let conservative := pop.zipWith (fun row (lo, _) => row.offer.prefillMs - lo) credits
  let optimistic := pop.zipWith (fun row (_, hi) => row.offer.prefillMs - hi) credits
  let conservativeP90 := storeRankP90 conservative
  let optimisticP90 := storeRankP90 optimistic
  let crossings (adjusted : List Nat) := (initial.zip adjusted).countP (fun (a, b) => target < a && b ≤ target)
  let needed := (90 * pop.length + 99) / 100 - initial.countP (· ≤ target)
  let decision := if optimisticP90 > target then "even_optimistic_ceiling_misses_target"
                  else if conservativeP90 ≤ target then "observed_bound_clears_target"
                  else "unresolved"
  Json.mkObj [("offers", toJson pop.length), ("storeReuseOffers", toJson (pop.countP (·.offer.storeReuse))),
    ("witnessedOffers", toJson (pop.countP (·.witness.isSome))), ("baselineP90Ms", toJson baseline),
    ("targetP90Ms", toJson target), ("conservativeP90Ms", toJson conservativeP90),
    ("optimisticP90Ms", toJson optimisticP90), ("crossingsNeeded", toJson needed),
    ("conservativeCrossings", toJson (crossings conservative)), ("optimisticCrossings", toJson (crossings optimistic)),
    ("decision", toJson decision)]

def storeWaitBounds (rows : List StoreWaitRow) : Option (List (String × Json)) := do
  let attempts := rows.filterMap (·.attempt)
  if !validStoreOffers (rows.map (·.offer)) ||
      (Std.HashSet.ofList attempts).size != attempts.length || !rows.all StoreWaitRow.valid then none
  else
    let discovery := rows.filter (·.offer.arrivalMs < 20000)
    let heldOut := rows.filter (·.offer.arrivalMs ≥ 20000)
    some [("discovery", storeWaitWindow discovery), ("heldOut", storeWaitWindow heldOut)]

end DynamoVerification.ColdPrefillReplay
