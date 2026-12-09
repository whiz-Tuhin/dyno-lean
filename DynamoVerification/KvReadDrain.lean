import Lean

namespace DynamoVerification.KvReadDrain

open Lean

structure Event where
  event : String
  transfer : Option Nat := none
  failed : Option Bool := none
  deriving BEq, FromJson, ToJson

structure State where
  submitted : List Nat := []
  pending : List Nat := []
  transferFailed : Bool := false
  released : Bool := false
  published : Bool := false
  deriving Inhabited

def step (state : State) (event : Event) : Option State :=
  if state.published then none else
  match event.event, event.transfer, event.failed with
  | "submitted", some id, none =>
    if state.released || state.transferFailed || state.submitted.contains id then none
    else some { state with submitted := id :: state.submitted, pending := id :: state.pending }
  | "submissionFailed", none, none =>
    if state.released then none else some { state with transferFailed := true }
  | "terminal", some id, some failed =>
    if !state.pending.contains id then none
    else some { state with pending := state.pending.erase id, transferFailed := state.transferFailed || failed }
  | "leaseReleased", none, none =>
    if state.released || !state.pending.isEmpty then none
    else some { state with released := true }
  | "published", none, some failed =>
    if !state.released || (state.transferFailed && !failed) then none
    else some { state with published := true }
  | _, _, _ => none

theorem release_requires_drained (state next : State)
    (accepted : step state ⟨"leaseReleased", none, none⟩ = some next) :
    state.pending = [] := by
  cases pending : state.pending with
  | nil => rfl
  | cons => simp [step, pending] at accepted

def check (events : List Event) : Option State :=
  match events.foldlM step ({} : State) with
  | some state => if state.published then some state else none
  | none => none

end DynamoVerification.KvReadDrain
