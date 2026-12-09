import Lean.Data.Json
import DynamoVerification.Expiry

namespace DynamoVerification.GeneratedLifecycle

open Lean Expiry

/-- Every previously issued attempt can receive a late or duplicate expiry or free. -/
def choices (state : State) : List Event :=
  let issued := (List.range (state.nextAttempt - 1)).map (· + 1)
  let release := issued.flatMap fun attempt => [.expireLocal attempt, .free attempt]
  if state.booking.isNone then .book state.nextAttempt :: release else release

def plans : Nat → State → List (List Event)
  | 0, _ => [[]]
  | depth + 1, state =>
    (choices state).flatMap fun event =>
      match step state event with
      | none => []
      | some next => (plans depth next).map (event :: ·)

def eventJson : Event → Json
  | .book id => Json.mkObj [("event", toJson "book"), ("attempt", toJson id)]
  | .expireLocal id => Json.mkObj [("event", toJson "expireLocal"), ("attempt", toJson id)]
  | .free id => Json.mkObj [("event", toJson "free"), ("attempt", toJson id)]

def emit (depth : Nat) : IO Unit := do
  for (events, index) in (plans depth {}).zipIdx do
    let plan := Json.mkObj [("schemaVersion", toJson (1 : Nat)), ("kind", toJson "slot-lifecycle-test"),
      ("caseId", toJson s!"lean-slot-{depth}-{index}"),
      ("actions", Json.arr (events.map eventJson).toArray)]
    IO.println plan.compress

end DynamoVerification.GeneratedLifecycle
