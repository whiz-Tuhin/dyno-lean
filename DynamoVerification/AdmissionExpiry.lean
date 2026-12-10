import Lean.Data.Json

namespace DynamoVerification.AdmissionExpiry

open Lean

/-- When the only due entry is the shared root, popping it gives the same expired and
retained requests as filtering the whole queue. The heap still orders the retained entries. -/
theorem singletonRootExpiry {α : Type} (due : α → Bool) (root : α) (tail : List α)
    (rootDue : due root = true) (noDueTail : tail.any due = false) :
    ((root :: tail).filter due, (root :: tail).filter (fun entry => !due entry)) =
      ([root], tail) := by
  induction tail with
  | nil => simp [rootDue]
  | cons entry rest ih =>
      simp at noDueTail
      have unchanged : rest.any due = false := by simpa using noDueTail.2
      have restResult := ih unchanged
      simp [rootDue, noDueTail.1] at restResult ⊢
      exact restResult

structure Observation where
  shape : String
  backlog : Nat
  deadlineOffsetNs : Int
  expired : List Nat
  pending : Nat
  queuedRawTokens : Nat
  queuedCachedTokens : Nat
  explicitDeadlineStillIndexed : Bool
  dispatchOrder : List Nat
  deriving FromJson, DecidableEq

def generate (shape : String) (backlog : Nat) (offset : Int) : Observation :=
  let explicit := if shape == "multiple" then [10000, 10001] else [10000]
  let stillDue := offset ≤ 0
  let expired := if stillDue then explicit else []
  let retained := (if shape == "buried" then [10002] else []) ++
    (if stillDue then [] else explicit) ++ List.range backlog
  ⟨shape, backlog, offset, expired, retained.length, retained.length * 17, retained.length * 8,
    !decide stillDue, retained⟩

def cases : List Observation :=
  ["root", "buried", "mixed", "multiple"].flatMap fun shape =>
    [0, 2, 9].flatMap fun backlog =>
      [-1, 0, 1].map (generate shape backlog)

structure ActorObservation where
  wake : String
  lane : String
  backlog : Nat
  deadlineOffsetMs : Int
  deadlineOutcome : String
  dispatch : String
  pending : Nat
  pendingTokens : Nat
  newExpiryRejections : Nat
  deriving FromJson, DecidableEq

def actorCase (wake lane : String) (backlog : Nat) (offset : Int) : ActorObservation :=
  let expired := offset ≤ 0
  let capacity := wake == "capacity"
  let deadlineOutcome := if expired then "expired" else if capacity then "admitted" else "pending"
  let dispatch := if capacity then (if expired then "oldest" else "deadline") else "none"
  let pending := if expired && capacity then backlog - 1
                 else if !decide expired && !capacity then backlog + 1
                 else backlog
  ⟨wake, lane, backlog, offset, deadlineOutcome, dispatch, pending, pending * 64, (if expired then 1 else 0)⟩

def actorCases : List ActorObservation :=
  ["timer", "capacity"].flatMap fun wake =>
    ["shared", "exact"].flatMap fun lane =>
      [2, 9].flatMap fun backlog =>
        [-1, 0, 1].map (actorCase wake lane backlog)

/-- A batch of nonnegative queue debits has the same final total as applying
each saturating subtraction and publishing the intermediate totals. -/
theorem batchedQueueDebits (initial : Nat) (debits : List Nat) :
    debits.foldl Nat.sub initial = initial - debits.sum := by
  induction debits generalizing initial with
  | nil => simp
  | cons debit rest ih => simp [ih, Nat.sub_sub]

structure BudgetObservation where
  wake : String
  lane : String
  wave : Nat
  dispatch : String
  newExpiryRejections : Nat
  pending : Nat
  pendingTokens : Nat
  laterExpiryRejections : Nat
  finalPending : Nat
  finalPendingTokens : Nat
  deriving FromJson, DecidableEq

def budgetCase (wake lane : String) (wave : Nat) : BudgetObservation :=
  let capacity := wake == "capacity"
  let remaining := if capacity then 2 else 3
  ⟨wake, lane, wave, (if capacity then "oldest" else "none"), wave, remaining,
    remaining * 64, remaining, 0, 0⟩

def budgetCases : List BudgetObservation :=
  ["timer", "capacity"].flatMap fun wake =>
    ["shared", "exact"].flatMap fun lane =>
      [1, 4, 16].map (budgetCase wake lane)

structure HttpOffer where
  offerId : Nat
  status : Nat
  done : Bool
  deadlineExceeded : Bool
  deriving FromJson

def HttpOffer.matches (offer : HttpOffer) (id : Nat) (expires : Bool) : Bool :=
  offer.offerId == id && offer.status == (if expires then 429 else 200) &&
  offer.done == !expires && offer.deadlineExceeded == expires

structure HttpArm where
  controlledDelay : Bool
  activePrefillTokens : Nat
  anchor : HttpOffer
  contenders : List HttpOffer
  dueTimePassedCount : Nat
  deriving FromJson

def HttpArm.valid (arm : HttpArm) (expires : Bool) : Bool :=
  arm.controlledDelay == expires && arm.activePrefillTokens > 0 && arm.anchor.matches 0 false &&
  arm.contenders.length == 6 && (arm.contenders.zipIdx 1).all (fun (offer, id) => offer.matches id expires) &&
  arm.dueTimePassedCount == (if expires then 6 else 0)

structure TimedHttpOffer where
  outcome : HttpOffer
  dispatchNs : Nat
  elapsedNs : Nat
  ttftNs : Nat
  tokens : List Nat
  payloadSha256 : String
  deriving FromJson

def TimedHttpOffer.valid (offer : TimedHttpOffer) (ordinal : Nat) (expires : Bool) : Bool :=
  offer.outcome.matches ordinal expires && offer.elapsedNs > 0 &&
  offer.payloadSha256.length == 64 &&
  (if expires then offer.tokens.isEmpty && offer.ttftNs == 0
   else offer.tokens.length == 4 && offer.ttftNs > 0 && offer.ttftNs <= offer.elapsedNs)

def TimedHttpOffer.sameWork (first second : TimedHttpOffer) : Bool :=
  first.payloadSha256 == second.payloadSha256 && first.tokens == second.tokens

def TimedHttpOffer.finish (offer : TimedHttpOffer) : Nat :=
  offer.dispatchNs + offer.elapsedNs

structure TimedHttpWave where
  waveId : Nat
  activePrefillTokens : Nat
  anchor : TimedHttpOffer
  contenders : List TimedHttpOffer
  recovery : TimedHttpOffer
  dueTimePassedCount : Nat
  deriving FromJson

def TimedHttpWave.dispatchSkew (wave : TimedHttpWave) : Nat :=
  let starts := wave.contenders.map (·.dispatchNs)
  starts.foldl max 0 - starts.min?.getD 0

def TimedHttpWave.valid (wave : TimedHttpWave) (index count maxSkew : Nat) : Bool :=
  wave.waveId == index && wave.activePrefillTokens > 0 && wave.anchor.valid 0 false &&
  wave.anchor.tokens == [22, 23, 24, 25] && wave.recovery.tokens == [26, 27, 28, 29] &&
  wave.recovery.valid (count + 1) false && wave.anchor.finish <= wave.recovery.dispatchNs &&
  wave.contenders.length == count && wave.dueTimePassedCount == count &&
  wave.dispatchSkew <= maxSkew &&
  (wave.contenders.zipIdx 1).all fun (offer, ordinal) =>
    offer.valid ordinal true && wave.anchor.dispatchNs <= offer.dispatchNs &&
    offer.finish <= wave.recovery.dispatchNs

def TimedHttpWave.sameWork (first second : TimedHttpWave) : Bool :=
  first.anchor.sameWork second.anchor && first.recovery.sameWork second.recovery &&
  (first.contenders.zip second.contenders).all fun (a, b) => a.sameWork b

structure TimedHttpArm where
  label : String
  policySha256 : String
  waves : List TimedHttpWave
  deriving FromJson

def TimedHttpArm.valid (arm reference : TimedHttpArm) (count waveCount maxSkew : Nat) : Bool :=
  arm.policySha256 == reference.policySha256 && arm.policySha256.length == 64 &&
  arm.waves.length == waveCount &&
  (arm.waves.zipIdx).all (fun (wave, index) => wave.valid index count maxSkew) &&
  (arm.waves.zip reference.waves).all (fun (wave, expected) => wave.sameWork expected)

private def p95 (values : List Nat) : Nat :=
  let sorted := values.mergeSort
  sorted[(95 * sorted.length + 99) / 100 - 1]?.getD 0

def TimedHttpArm.summary (arm : TimedHttpArm) : Json :=
  Json.mkObj [
    ("deadlineP95Ns", toJson <| p95 <| arm.waves.flatMap fun wave => wave.contenders.map (·.elapsedNs)),
    ("recoveryP95Ns", toJson <| p95 <| arm.waves.map (·.recovery.ttftNs)),
    ("dispatchSkewNs", toJson <| (arm.waves.map TimedHttpWave.dispatchSkew).foldl max 0)]

end DynamoVerification.AdmissionExpiry
