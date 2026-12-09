import Lean.Data.Json
import DynamoVerification.Expiry
import DynamoVerification.RoutedLifecycle

namespace DynamoVerification.GeneratedLifecycle

open Lean Expiry

/-- Every previously issued attempt can receive a late or duplicate expiry or free. -/
def choices (state : State) : List Event :=
  let issued := (List.range (state.nextAttempt - 1)).map (· + 1)
  let release := issued.flatMap fun attempt => [.expireLocal attempt, .free attempt]
  if state.booking.isNone then .book state.nextAttempt :: release else release

def enumerate (choose : σ → List α) (advance : σ → α → Option σ) : Nat → σ → List (List α)
  | 0, _ => [[]]
  | depth + 1, state =>
    (choose state).flatMap fun event =>
      match advance state event with
      | none => []
      | some next => (enumerate choose advance depth next).map (event :: ·)

def eventJson : Event → Json
  | .book id => Json.mkObj [("event", toJson "book"), ("attempt", toJson id)]
  | .expireLocal id => Json.mkObj [("event", toJson "expireLocal"), ("attempt", toJson id)]
  | .free id => Json.mkObj [("event", toJson "free"), ("attempt", toJson id)]

private def emitPlans (kind casePrefix : String) (depth : Nat) (plans : List (List Json)) : IO Unit := do
  for (events, index) in plans.zipIdx do
    let plan := Json.mkObj [("schemaVersion", toJson (1 : Nat)), ("kind", toJson kind),
      ("caseId", toJson s!"{casePrefix}-{depth}-{index}"), ("actions", Json.arr events.toArray)]
    IO.println plan.compress

def emit (depth : Nat) : IO Unit :=
  emitPlans "slot-lifecycle-test" "lean-slot" depth ((enumerate choices step depth {}).map (·.map eventJson))

private def routedJson (action : RoutedLifecycle.Action) : Json :=
  (eventJson action.event).setObjVal! "workerId" (toJson action.worker)

def emitRouted (depth : Nat) : IO Unit :=
  emitPlans "slot-routing-test" "lean-slot-routing" depth
    ((enumerate RoutedLifecycle.choices RoutedLifecycle.step depth {}).map (·.map routedJson))

end DynamoVerification.GeneratedLifecycle
