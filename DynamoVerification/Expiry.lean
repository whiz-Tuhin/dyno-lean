import DynamoVerification.Trace

namespace DynamoVerification.Expiry

inductive Mutation where
  | applied | noChange
  deriving DecidableEq, Repr

inductive Event where
  | book (attempt : Nat)
  | expireLocal (attempt : Nat)
  | free (attempt : Nat)
  deriving Repr

structure Snapshot where
  booking : Option Nat := none
  outcome : Mutation := .noChange
  publishedFreeCount : Nat := 0
  deriving DecidableEq, Repr

structure State extends Snapshot where
  nextAttempt : Nat := 1
  deriving DecidableEq, Repr

structure Observation where
  event : Event
  snapshot : Snapshot

def release (state : State) (attempt : Nat) (published : Bool) : State :=
  if state.booking = some attempt then
    { state with
      booking := none
      outcome := .applied
      publishedFreeCount := state.publishedFreeCount + published.toNat }
  else
    { state with outcome := .noChange }

def step (state : State) : Event → Option State
  | .book attempt =>
    if state.booking = none ∧ state.nextAttempt = attempt then
      some { state with booking := some attempt, outcome := .applied, nextAttempt := attempt + 1 }
    else none
  | .expireLocal attempt => some (release state attempt false)
  | .free attempt => some (release state attempt true)

def protocol : Trace.Protocol State Event Observation Snapshot where
  step := step
  event := Observation.event
  observed := Observation.snapshot
  observe := State.toSnapshot

theorem localExpiryDoesNotPublish (state : State) (attempt : Nat) :
    (release state attempt false).publishedFreeCount = state.publishedFreeCount := by
  by_cases matching : state.booking = some attempt <;> simp [release, matching]

theorem staleExpiryPreservesBooking (state : State) (attempt : Nat)
    (stale : state.booking ≠ some attempt) :
    release state attempt false = { state with outcome := .noChange } := by
  simp [release, stale]

theorem matchingFreePublishesOnce (state : State) (attempt : Nat)
    (matching : state.booking = some attempt) :
    (release state attempt true).publishedFreeCount = state.publishedFreeCount + 1 := by
  simp [release, matching]

end DynamoVerification.Expiry
