import Std

namespace DynamoVerification.SessionRouting

structure Target where
  worker : Nat
  rank : Nat
  generation : Nat
  deriving DecidableEq

/-- The observation adapter supplies conservative first-token cost bounds for one request. -/
structure Observation where
  target : Target
  requestKey : Nat
  sampledNs : Nat
  lowerNs : Nat
  upperNs : Nat
  residencyVerified : Bool

def Observation.usable (sample : Observation) (target : Target)
    (requestKey nowNs maxAgeNs : Nat) : Prop :=
  sample.target = target ∧ sample.requestKey = requestKey ∧ sample.sampledNs ≤ nowNs ∧
    nowNs - sample.sampledNs ≤ maxAgeNs ∧ sample.lowerNs ≤ sample.upperNs ∧
    sample.residencyVerified = true

instance (sample : Observation) (target : Target) (requestKey nowNs maxAgeNs : Nat) :
    Decidable (sample.usable target requestKey nowNs maxAgeNs) := by
  unfold Observation.usable
  infer_instance

structure Decision where
  requestKey : Nat
  nowNs : Nat
  maxAgeNs : Nat
  minSavingsNs : Nat
  explicitlyPinned : Bool := false
  preferred : Target
  alternative : Target

def Decision.permits (route : Decision) (preferred alternative : Observation) : Prop :=
  route.explicitlyPinned = false ∧
    (route.preferred.worker ≠ route.alternative.worker ∨ route.preferred.rank ≠ route.alternative.rank) ∧
    preferred.usable route.preferred route.requestKey route.nowNs route.maxAgeNs ∧
    alternative.usable route.alternative route.requestKey route.nowNs route.maxAgeNs ∧
    alternative.upperNs + route.minSavingsNs < preferred.lowerNs

instance (route : Decision) (preferred alternative : Observation) :
    Decidable (route.permits preferred alternative) := by
  unfold Decision.permits
  infer_instance

def Decision.shouldOverride (route : Decision) (preferred alternative : Option Observation) : Bool :=
  match preferred, alternative with
  | some preferred, some alternative => decide (route.permits preferred alternative)
  | _, _ => false

theorem noOverrideWithoutAlternativeObservation (route : Decision) (preferred : Option Observation) :
    route.shouldOverride preferred none = false := by
  cases preferred <;> rfl

theorem noOverrideToSamePlacement (route : Decision) (preferred alternative : Option Observation)
    (worker : route.preferred.worker = route.alternative.worker)
    (rank : route.preferred.rank = route.alternative.rank) :
    route.shouldOverride preferred alternative = false := by
  cases preferred <;> cases alternative <;> simp [Decision.shouldOverride, Decision.permits, worker, rank]

theorem overrideRequiresCurrentObservations (route : Decision) (preferred alternative : Observation)
    (accepted : route.shouldOverride (some preferred) (some alternative) = true) :
    route.explicitlyPinned = false ∧
      preferred.usable route.preferred route.requestKey route.nowNs route.maxAgeNs ∧
      alternative.usable route.alternative route.requestKey route.nowNs route.maxAgeNs := by
  have permit : route.permits preferred alternative := of_decide_eq_true accepted
  exact ⟨permit.1, permit.2.2.1, permit.2.2.2.1⟩

/-- A move pays for the configured margin even at the worst alternative and best current costs. -/
theorem overrideBeatsMargin (route : Decision) (preferred alternative : Observation)
    (accepted : route.shouldOverride (some preferred) (some alternative) = true)
    (preferredNs alternativeNs : Nat) (preferredBound : preferred.lowerNs ≤ preferredNs)
    (alternativeBound : alternativeNs ≤ alternative.upperNs) :
    alternativeNs + route.minSavingsNs < preferredNs := by
  have permit : route.permits preferred alternative := of_decide_eq_true accepted
  exact Nat.lt_of_lt_of_le (Nat.lt_of_le_of_lt (Nat.add_le_add_right alternativeBound _) permit.2.2.2.2)
    preferredBound

structure LivePolicySample where
  worker : Nat
  active : Nat
  cachedBlocks : Nat
  lowerMs : Nat
  upperMs : Nat

structure LivePolicyTurn where
  label : String
  sent : Nat
  rank : Nat
  bound : Nat
  tokens : List Nat
  nativeBookings : List Nat
  inputs : List LivePolicySample

def LivePolicyTurn.conforms (turn : LivePolicyTurn) (marginMs : Nat) : Bool :=
  turn.rank == 0 && turn.bound == 1 && turn.tokens == [5, 6] &&
    match turn.inputs with
    | [] => turn.sent == 1 && turn.nativeBookings == [1, 0]
    | [home, peer] =>
      let expectedBooking := if turn.label == "candidate_busy" then [1, 0] else [0, 0]
      let homeTarget : Target := ⟨1, 0, 0⟩
      let peerTarget : Target := ⟨2, 0, 0⟩
      -- Generation and age are checked by the native primary-index gate. This
      -- replay uses those already-observed cost inputs to check the decision.
      let route : Decision := ⟨1, 0, 0, marginMs * 1000000, false, homeTarget, peerTarget⟩
      let observation (sample : LivePolicySample) (target : Target) : Observation :=
        ⟨target, 1, 0, sample.lowerMs * 1000000, sample.upperMs * 1000000, sample.cachedBlocks == 2⟩
      let move := route.shouldOverride (some (observation home homeTarget)) (some (observation peer peerTarget))
      [home.worker, peer.worker] == [1, 2] &&
        [home.active, peer.active] == expectedBooking && turn.nativeBookings == expectedBooking &&
        home.cachedBlocks == 2 && peer.cachedBlocks == 2 &&
        home.lowerMs ≤ home.upperMs && peer.lowerMs ≤ peer.upperMs &&
        move == (turn.label == "candidate_busy") && turn.sent == (if move then 2 else 1)
    | _ => false

/-- A normalized route and response recorded by the in-process native router fixture. -/
structure GuardReplayTurn where
  label : String
  decision : Decision
  homeCost : Option Observation
  peerCost : Option Observation
  selectedWorker : Nat
  selectedRank : Nat
  tokens : List Nat
  bindingWorkerAfter : Nat
  bindingRankAfter : Nat

def GuardReplayTurn.moves (turn : GuardReplayTurn) : Bool :=
  turn.decision.shouldOverride turn.homeCost turn.peerCost

def GuardReplayTurn.conforms (turn : GuardReplayTurn) : Bool :=
  let target := if turn.moves then turn.decision.alternative else turn.decision.preferred
  decide (turn.selectedWorker = target.worker ∧ turn.selectedRank = target.rank ∧
    turn.bindingWorkerAfter = turn.decision.preferred.worker ∧ turn.bindingRankAfter = turn.decision.preferred.rank ∧
    turn.tokens = [5, 6])

structure GuardReplay where
  cases : List GuardReplayTurn
  unauthorizedWorker : Nat
  unauthorizedResponseRejected : Bool
  unauthorizedWorkerStopped : Bool
  liveBookings : Nat

def GuardReplay.controlled (replay : GuardReplay) : Bool :=
  decide (replay.cases.map (·.label) = ["stock", "eligible", "margin_equality", "stale", "missing",
    "unverified", "generation", "explicit_pin", "same_placement", "overflow", "ordinary_after_override"]) &&
  decide ((replay.cases.filter (·.moves)).map (·.label) = ["eligible"]) &&
  decide (replay.unauthorizedWorker = 2 ∧ replay.liveBookings = 0) &&
  replay.unauthorizedResponseRejected && replay.unauthorizedWorkerStopped

structure NormalGuardTurn where
  label : String
  requestId : String
  attempt : Nat
  observedAttempt : Nat
  sentAttempt : Nat
  commitAttempt : Nat
  decision : Decision
  homeCost : Observation
  peerCost : Option Observation
  held : Option Target
  authorized : Option Target
  sent : Target
  commitTarget : Target
  committed : Bool
  bindingAfter : Target
  tokens : List Nat
  stopped : Bool
  bookings : Nat

def NormalGuardTurn.wouldMove (turn : NormalGuardTurn) : Bool :=
  turn.attempt == turn.observedAttempt && turn.decision.shouldOverride (some turn.homeCost) turn.peerCost

def NormalGuardTurn.conforms (turn : NormalGuardTurn) : Bool :=
  let home := turn.decision.preferred
  let peer := turn.decision.alternative
  let moves := turn.wouldMove
  let expected := if moves then peer else home
  let sameDispatch := decide (turn.commitTarget = turn.sent ∧
    turn.sentAttempt = turn.attempt ∧ turn.commitAttempt = turn.attempt)
  sameDispatch &&
  decide (turn.requestId = s!"retained-{turn.decision.requestKey}" ∧
    turn.held = (if moves then some home else none) ∧
    turn.authorized = (if moves then some peer else none) ∧
    turn.bindingAfter = home ∧ turn.bookings = 0) &&
  if turn.label == "wrong_rank" then
    decide (turn.sent.worker = expected.worker ∧ turn.sent.generation = expected.generation ∧
      turn.sent.rank ≠ expected.rank ∧ turn.committed = false ∧ turn.stopped = true ∧ turn.tokens = [])
  else
    decide (turn.sent = expected ∧ turn.committed = true ∧ turn.tokens = [5, 6])

theorem normalGuardCommitChecksActualDispatch (turn : NormalGuardTurn) (checked : turn.conforms = true) :
    turn.commitTarget = turn.sent ∧ turn.sentAttempt = turn.attempt ∧ turn.commitAttempt = turn.attempt := by
  unfold NormalGuardTurn.conforms at checked
  exact of_decide_eq_true (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp checked).1).1

def normalGuardReplayControls (cases : List NormalGuardTurn) : Bool :=
  decide (cases.map (·.label) = ["initial", "eligible", "margin_equality", "wrong_attempt", "wrong_rank", "next_turn"] ∧
    cases.map (·.decision.requestKey) = [1, 2, 3, 4, 5, 6] ∧
    cases.map (·.attempt) = [0, 0, 0, 1, 0, 0] ∧
    cases.map (·.decision.explicitlyPinned) = [true, false, false, false, false, false] ∧
    cases.map (fun turn => turn.peerCost.map (·.upperNs)) =
      [none, some 12000000, some 13000000, some 12000000, some 12000000, none] ∧
    (cases.filter (·.wouldMove)).map (·.label) = ["eligible", "wrong_rank"]) &&
  cases.all fun turn =>
    decide (turn.observedAttempt = 0 ∧ turn.decision.preferred = ⟨1, 0, 9⟩ ∧
      turn.decision.alternative = ⟨2, 0, 3⟩ ∧ turn.homeCost.lowerNs = 15000000 ∧
      turn.decision.minSavingsNs = 2000000)

structure TurnPair where
  firstWorkerId : Nat
  returnWorkerId : Nat

def TurnPair.retained (pair : TurnPair) (workers : List Nat) : Prop :=
  pair.firstWorkerId ∈ workers ∧ pair.returnWorkerId = pair.firstWorkerId

instance (pair : TurnPair) (workers : List Nat) : Decidable (pair.retained workers) := by
  unfold TurnPair.retained
  infer_instance

/-- Worker IDs come from discovery and the completed response streams from the serving probe. -/
structure HardAffinityReceipt where
  workerIds : List Nat
  directRoutes : List Nat
  sessionRoutes : List TurnPair
  completed : Nat

private def directRoutesConform (workers routes : List Nat) : Bool :=
  decide (workers.length = 2 ∧ workers.Nodup ∧ 0 ∉ workers ∧ routes = workers)

def HardAffinityReceipt.valid (receipt : HardAffinityReceipt) : Bool :=
  directRoutesConform receipt.workerIds receipt.directRoutes &&
  decide (receipt.sessionRoutes.length = 4 ∧
    receipt.completed = receipt.directRoutes.length + 2 * receipt.sessionRoutes.length) &&
  receipt.sessionRoutes.all (fun pair => decide (pair.retained receipt.workerIds))

theorem checkedTurnsRetained (receipt : HardAffinityReceipt) (accepted : receipt.valid = true)
    (pair : TurnPair) (observed : pair ∈ receipt.sessionRoutes) : pair.retained receipt.workerIds := by
  exact of_decide_eq_true ((List.all_eq_true.mp (Bool.and_eq_true_iff.mp accepted).2) pair observed)

structure CrossoverCase extends TurnPair where
  seededTargetId : Nat
  warmupWorkerId : Nat
  unboundWorkerId : Nat

def CrossoverCase.valid (row : CrossoverCase) (workers : List Nat) : Bool :=
  decide (row.firstWorkerId = row.seededTargetId ∧ row.firstWorkerId ∈ workers ∧
    row.warmupWorkerId ∈ workers ∧ row.warmupWorkerId ≠ row.firstWorkerId ∧ row.unboundWorkerId ∈ workers)

def CrossoverCase.controlEngaged (row : CrossoverCase) : Bool := row.unboundWorkerId == row.warmupWorkerId

structure CrossoverReceipt where
  workerIds : List Nat
  directRoutes : List Nat
  cases : List CrossoverCase
  completed : Nat

def CrossoverReceipt.valid (receipt : CrossoverReceipt) : Bool :=
  directRoutesConform receipt.workerIds receipt.directRoutes &&
  receipt.cases.all (·.valid receipt.workerIds) &&
  receipt.workerIds.all (fun worker => (receipt.cases.filter (·.firstWorkerId == worker)).length == 2) &&
  receipt.completed == receipt.directRoutes.length + 4 * receipt.cases.length

structure FirstTokenObservation where
  firstTokenNs : Nat
  cachedPromptTokens : Nat
  nativeOutputSha256 : String

/-- A cache contrast needs both client timings and equal native output fingerprints. -/
def FirstTokenObservation.comparable (warm cold : FirstTokenObservation) : Prop :=
  0 < warm.firstTokenNs ∧ 0 < cold.firstTokenNs ∧ cold.cachedPromptTokens < warm.cachedPromptTokens ∧
    warm.nativeOutputSha256.length = 64 ∧ warm.nativeOutputSha256 = cold.nativeOutputSha256

instance (warm cold : FirstTokenObservation) : Decidable (warm.comparable cold) := by
  unfold FirstTokenObservation.comparable
  infer_instance

def FirstTokenObservation.coldMinusWarmNs (warm cold : FirstTokenObservation) : Option Int :=
  if warm.comparable cold then some (Int.ofNat cold.firstTokenNs - Int.ofNat warm.firstTokenNs) else none

theorem observedCostRequiresComparableOutputs (warm cold : FirstTokenObservation) (delta : Int)
    (observed : warm.coldMinusWarmNs cold = some delta) : warm.comparable cold := by
  unfold FirstTokenObservation.coldMinusWarmNs at observed
  split at observed
  · assumption
  · contradiction

private def route : Decision := {
  requestKey := 7, nowNs := 1000000, maxAgeNs := 100000, minSavingsNs := 2000000,
  preferred := ⟨1, 0, 9⟩, alternative := ⟨2, 0, 3⟩ }

private def current : Observation := ⟨route.preferred, 7, 950000, 15000000, 18000000, true⟩
private def alternative : Observation := ⟨route.alternative, 7, 960000, 8000000, 12000000, true⟩

example : route.shouldOverride (some current) (some alternative) = true := by decide
example : route.shouldOverride (some current) (some { alternative with upperNs := 13000000 }) = false := by decide
example : route.shouldOverride (some current) (some { alternative with residencyVerified := false }) = false := by decide
example : route.shouldOverride (some current) (some { alternative with sampledNs := 899999 }) = false := by decide
example : route.shouldOverride (some current)
    (some { alternative with target.generation := 2 }) = false := by decide
example : { route with explicitlyPinned := true }.shouldOverride (some current) (some alternative) = false := by decide

end DynamoVerification.SessionRouting
