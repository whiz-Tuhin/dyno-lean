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

end DynamoVerification.AdmissionExpiry
