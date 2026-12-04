import Std

namespace DynamoVerification.Trace

/-- An observed event supplies the input to the transition and an independently observed result. -/
structure Protocol (State Event Observation View : Type) where
  step : State → Event → Option State
  event : Observation → Event
  observed : Observation → View
  observe : State → View

inductive Error (View : Type) where
  | rejectedEvent (index : Nat)
  | mismatch (index : Nat) (predicted observed : View)
  deriving Repr

def check [DecidableEq View] (protocol : Protocol State Event Observation View)
    (observations : List Observation) (state : State) (index : Nat := 0) : Except (Error View) State :=
  match observations with
  | [] => .ok state
  | observation :: rest =>
    match protocol.step state (protocol.event observation) with
    | none => .error (.rejectedEvent index)
    | some next =>
      if protocol.observed observation = protocol.observe next then
        check protocol rest next (index + 1)
      else
        .error (.mismatch index (protocol.observe next) (protocol.observed observation))

inductive Conforms (protocol : Protocol State Event Observation View) : State → List Observation → State → Prop where
  | done (state : State) : Conforms protocol state [] state
  | next {state nextState final : State} {observation : Observation} {rest : List Observation}
      (transition : protocol.step state (protocol.event observation) = some nextState)
      (agrees : protocol.observed observation = protocol.observe nextState)
      (suffix : Conforms protocol nextState rest final) :
      Conforms protocol state (observation :: rest) final

theorem acceptsExactlyConforming [DecidableEq View] (protocol : Protocol State Event Observation View)
    (observations : List Observation) (state final : State) (index : Nat) :
    check protocol observations state index = .ok final ↔ Conforms protocol state observations final := by
  constructor
  · intro accepted
    induction observations generalizing state index with
    | nil =>
      simp [check] at accepted
      subst final
      exact .done state
    | cons observation rest ih =>
      cases transition : protocol.step state (protocol.event observation) with
      | none => simp [check, transition] at accepted
      | some next =>
        by_cases agrees : protocol.observed observation = protocol.observe next
        · have suffix := ih next (index + 1) (by
            simpa [check, transition, agrees] using accepted)
          exact .next transition agrees suffix
        · simp [check, transition, agrees] at accepted
  · intro conforms
    induction conforms generalizing index with
    | done => rfl
    | next transition agrees _ ih => simp [check, transition, agrees, ih]

end DynamoVerification.Trace
