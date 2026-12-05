import Lean

namespace DynamoVerification.AdmissionQueue

open Lean

/-- The capacity-free and expiry-timer callbacks are separate queue events. -/
inductive EventOrder where
  | expiryThenCapacity
  | capacityThenExpiry
  deriving BEq, Repr

structure State where
  queued : Bool := true
  capacityFree : Bool := false
  expired : Bool := false
  dispatched : Bool := false
  deriving Repr

/-- An explicit request deadline is due inclusively at its timestamp. -/
def takeExpired (deadline now : Nat) (state : State) : State :=
  if state.queued && deadline ≤ now then
    { state with queued := false, expired := true }
  else state

def releaseCapacity (state : State) : State :=
  { state with capacityFree := true }

/-- The PolicyQueue dispatch call has no `now` parameter: it drains an eligible head. -/
def dispatch (state : State) : State :=
  if state.queued && state.capacityFree then
    { state with queued := false, dispatched := true }
  else state

def run (deadline releaseAt : Nat) (order : EventOrder) : State :=
  let initial : State := {}
  match order with
  | .expiryThenCapacity =>
      let afterExpiry := takeExpired deadline releaseAt initial
      dispatch (releaseCapacity afterExpiry)
  | .capacityThenExpiry =>
      let afterDispatch := dispatch (releaseCapacity initial)
      takeExpired deadline releaseAt afterDispatch

theorem explicitDeadlineExpiresStrictlyBeforeRelease
    (deadline releaseAt : Nat) (before : deadline < releaseAt) :
    (takeExpired deadline releaseAt {}).expired = true := by
  simp [takeExpired, Nat.le_of_lt before]

theorem explicitDeadlineExpiresAtRelease (releaseAt : Nat) :
    (takeExpired releaseAt releaseAt {}).expired = true := by
  simp [takeExpired]

theorem expiryFirstWinsAtRelease (releaseAt : Nat) :
    run releaseAt releaseAt .expiryThenCapacity =
      { queued := false, capacityFree := true, expired := true, dispatched := false } := by
  simp [run, takeExpired, releaseCapacity, dispatch]

theorem capacityFirstCanDispatchAtRelease (releaseAt : Nat) :
    run releaseAt releaseAt .capacityThenExpiry =
      { queued := false, capacityFree := true, expired := false, dispatched := true } := by
  simp [run, takeExpired, releaseCapacity, dispatch]

def orderName : EventOrder → String
  | .expiryThenCapacity => "expiry_then_capacity"
  | .capacityThenExpiry => "capacity_then_expiry"

def scenario (delta : Int) (deadline : Nat) (order : EventOrder) : Lean.Json :=
  let result := run deadline 10 order
  Lean.Json.mkObj [
    ("deadlineDeltaNs", toJson delta),
    ("eventOrder", toJson (orderName order)),
    ("expiredCount", toJson (if result.expired then 1 else 0)),
    ("dispatched", toJson result.dispatched),
    ("pendingAfter", toJson (result.queued.toNat))
  ]

def oracle : Lean.Json := Lean.Json.mkObj [("scenarios", Lean.Json.arr #[
  scenario (-1) 9 .expiryThenCapacity,
  scenario (-1) 9 .capacityThenExpiry,
  scenario 0 10 .expiryThenCapacity,
  scenario 0 10 .capacityThenExpiry
])]

end DynamoVerification.AdmissionQueue

def main : IO Unit := IO.println DynamoVerification.AdmissionQueue.oracle.compress
