import Lean.Data.Json
import DynamoVerification.Expiry

namespace DynamoVerification.RoutedLifecycle

open Lean

structure Booking where
  worker : Nat
  attempt : Nat
  deriving DecidableEq, Repr

structure Action where
  worker : Nat
  event : Expiry.Event
  deriving Repr

structure State where
  booking : Option Booking := none
  nextAttempt : Nat := 1
  outcome : Expiry.Mutation := .noChange
  freeWorkers : List Nat := []
  deriving DecidableEq, Repr

structure Snapshot where
  bookingAttempt : Option Nat
  bookingWorker : Option Nat
  outcome : Expiry.Mutation
  freeWorkers : List Nat
  activeCounts : List Nat
  deriving DecidableEq, Repr

structure Observation where
  action : Action
  snapshot : Snapshot

def workers := [1, 2]

def release (state : State) (worker attempt : Nat) (publish : Bool) : State :=
  if state.booking = some ⟨worker, attempt⟩ then
    {state with booking := none, outcome := .applied,
                freeWorkers := if publish then state.freeWorkers ++ [worker] else state.freeWorkers}
  else
    {state with outcome := .noChange}

theorem lateCallbackPreservesBooking (state : State) (worker attempt : Nat) (publish : Bool)
    (wrongBooking : state.booking ≠ some ⟨worker, attempt⟩) :
    (release state worker attempt publish).booking = state.booking ∧
      (release state worker attempt publish).freeWorkers = state.freeWorkers := by
  simp [release, wrongBooking]

def step (state : State) (action : Action) : Option State :=
  if !workers.contains action.worker then none else
    match action.event with
    | .book attempt =>
      if state.booking = none ∧ state.nextAttempt = attempt then
        some {state with booking := some ⟨action.worker, attempt⟩, nextAttempt := attempt + 1, outcome := .applied}
      else none
    | .expireLocal attempt => some (release state action.worker attempt false)
    | .free attempt => some (release state action.worker attempt true)

def observe (state : State) : Snapshot :=
  ⟨state.booking.map (·.attempt), state.booking.map (·.worker), state.outcome, state.freeWorkers,
    workers.map fun worker => (state.booking.any fun booking => booking.worker == worker).toNat⟩

def protocol : Trace.Protocol State Action Observation Snapshot where
  step := step
  event := Observation.action
  observed := Observation.snapshot
  observe := observe

def snapshotJson (snapshot : Snapshot) : Json :=
  Json.mkObj [
    ("bookingAfter", toJson snapshot.bookingAttempt), ("bookingWorkerAfter", toJson snapshot.bookingWorker),
    ("outcome", toJson (match snapshot.outcome with | .applied => "applied" | .noChange => "no_change")),
    ("publishedFreeWorkers", toJson snapshot.freeWorkers), ("activeWorkerCounts", toJson snapshot.activeCounts)]

def choices (state : State) : List Action :=
  let issued := (List.range (state.nextAttempt - 1)).map (· + 1)
  let callbacks := issued.flatMap fun attempt => [Expiry.Event.expireLocal attempt, .free attempt]
  let events := if state.booking.isNone then .book state.nextAttempt :: callbacks else callbacks
  workers.flatMap fun worker => events.map (⟨worker, ·⟩)

end DynamoVerification.RoutedLifecycle
