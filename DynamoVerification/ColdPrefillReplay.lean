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

end DynamoVerification.ColdPrefillReplay
