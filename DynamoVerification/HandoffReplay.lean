import Std

namespace DynamoVerification.HandoffReplay

/-- One logical request with monotonically increasing attempt IDs and separate reservations.
    The trace adapter must establish block identity from the engine and transfer telemetry. -/
structure Reservation where
  pending : List Nat := []
  localBlocks : List Nat := []
  verified : List Nat := []
  decoding : Bool := false
  decoded : Bool := false
  deriving DecidableEq, Repr

structure State where
  nextAttempt : Nat := 0
  current : Option Nat := none
  reservations : List (Nat × Reservation) := []
  deriving DecidableEq, Repr

inductive Event where
  | reserve (attempt : Nat)
  | localReady (attempt block : Nat) (matchesExpectedBlock : Bool)
  | issue (attempt block : Nat)
  | complete (attempt block : Nat) (matchesExpectedBlock : Bool)
  | launchDecode (attempt : Nat)
  | finishDecode (attempt : Nat)
  | cancel (attempt : Nat)
  | retire (attempt : Nat)
  | release (attempt : Nat)
  deriving Repr

def ready (blocks : Nat) (reservation : Reservation) : Bool :=
  (List.range blocks).all fun block => reservation.localBlocks.contains block || reservation.verified.contains block

def update (state : State) (attempt : Nat) (reservation : Reservation) : State :=
  { state with reservations := state.reservations.map fun (id, slot) =>
      (id, if id == attempt then reservation else slot) }

def launch (blocks : Nat) (state : State) (attempt : Nat) (reservation : Reservation) : Option State :=
  if state.current = some attempt ∧ ready blocks reservation ∧ reservation.decoding = false then
    some (update state attempt { reservation with decoding := true })
  else none

def release (state : State) (attempt : Nat) (reservation : Reservation) : Option State :=
  if state.current ≠ some attempt ∧ reservation.pending = [] ∧ reservation.decoding = false then
    some { state with reservations := state.reservations.filter (fun entry => entry.1 != attempt) }
  else none

def step (blocks capacity : Nat) (state : State) : Event → Option State
  | .reserve attempt =>
      if 0 < blocks ∧ state.current = none ∧ state.nextAttempt ≤ attempt ∧ state.reservations.length < capacity then
        some { nextAttempt := attempt + 1, current := some attempt,
               reservations := (attempt, {}) :: state.reservations }
      else none
  | .localReady attempt block matchesExpectedBlock => do
      let slot ← state.reservations.lookup attempt
      if state.current = some attempt ∧ block < blocks ∧ block ∉ slot.pending ∧ block ∉ slot.verified ∧
          matchesExpectedBlock then
        if block ∈ slot.localBlocks then some state
        else some (update state attempt { slot with localBlocks := block :: slot.localBlocks })
      else none
  | .issue attempt block => do
      let slot ← state.reservations.lookup attempt
      if state.current = some attempt ∧ block < blocks ∧ block ∉ slot.pending ∧ block ∉ slot.verified ∧
          block ∉ slot.localBlocks then
        some (update state attempt { slot with pending := block :: slot.pending })
      else none
  | .complete attempt block matchesExpectedBlock => do
      let slot ← state.reservations.lookup attempt
      if block ∈ slot.pending then
        let verified := if matchesExpectedBlock then block :: slot.verified else slot.verified
        some (update state attempt { slot with pending := slot.pending.erase block, verified })
      else if block ∈ slot.verified ∧ matchesExpectedBlock then some state else none
  | .launchDecode attempt => do
      let slot ← state.reservations.lookup attempt
      launch blocks state attempt slot
  | .finishDecode attempt => do
      let slot ← state.reservations.lookup attempt
      if slot.decoding then
        some (update state attempt { slot with decoding := false, decoded := true })
      else none
  | .cancel attempt =>
      if state.current = some attempt then some { state with current := none } else none
  | .retire attempt => do
      let slot ← state.reservations.lookup attempt
      if state.current = some attempt ∧ slot.decoded = true ∧ slot.decoding = false then
        some { state with current := none }
      else none
  | .release attempt => do
      let slot ← state.reservations.lookup attempt
      release state attempt slot

def replay (blocks capacity : Nat) (events : List Event) : Option State :=
  events.foldlM (step blocks capacity) {}

structure TimedEvent where
  timeNs : Nat
  event : Event

inductive TraceError where
  | timestampRegressed (index : Nat)
  | invalidTransition (index : Nat)
  | noReservation
  | openReservation
  deriving DecidableEq, Repr

/-- Check capture order, replay every event, and require cleanup even for cancelled attempts. -/
def check (blocks capacity : Nat) (events : List TimedEvent) : Except TraceError State := do
  let mut state : State := {}
  let mut previous := 0
  for (event, index) in events.zipIdx do
    if event.timeNs < previous then throw (.timestampRegressed index)
    let some next := step blocks capacity state event.event
      | throw (.invalidTransition index)
    state := next
    previous := event.timeNs
  if state.nextAttempt == 0 then throw .noReservation
  if state.current.isSome || !state.reservations.isEmpty then throw .openReservation
  return state

theorem launchRequiresCurrentPrefix (blocks : Nat) (state next : State) (attempt : Nat)
    (slot : Reservation) (accepted : launch blocks state attempt slot = some next) :
    state.current = some attempt ∧ ready blocks slot := by
  unfold launch at accepted
  split at accepted
  · rename_i guard
    exact ⟨guard.1, guard.2.1⟩
  · contradiction

theorem releaseRequiresDrain (state next : State) (attempt : Nat) (slot : Reservation)
    (accepted : release state attempt slot = some next) :
    slot.pending = [] ∧ slot.decoding = false := by
  unfold release at accepted
  split at accepted
  · rename_i guard
    exact guard.2
  · contradiction

private def retry : List Event :=
  [.reserve 0, .issue 0 0, .cancel 0, .reserve 1, .issue 1 0, .issue 1 1,
   .complete 1 1 true, .complete 1 1 true, .complete 0 0 true, .release 0]

-- A late completion can drain the old reservation while the retry owns a different one.
example : (replay 2 2 (retry ++ [.complete 1 0 true, .launchDecode 1,
    .finishDecode 1, .retire 1, .release 1])).map State.reservations = some [] := by decide

example : replay 2 2 (retry ++ [.launchDecode 1]) = none := by decide
example : replay 2 2 [.reserve 0, .issue 0 0, .cancel 0, .reserve 1,
    .complete 0 0 true, .launchDecode 0] = none := by decide
example : replay 2 2 (retry ++ [.release 0]) = none := by decide
example : replay 2 2 [.reserve 0, .issue 0 0, .cancel 0, .release 0] = none := by decide
example : replay 2 2 (retry ++ [.complete 1 0 false, .launchDecode 1]) = none := by decide
example : replay 2 2 (retry ++ [.complete 1 0 true, .launchDecode 1, .cancel 1, .release 1]) = none := by decide
example : replay 2 1 [.reserve 0, .issue 0 0, .cancel 0, .reserve 1] = none := by decide
example : replay 1 1 [.reserve 0, .issue 0 0, .complete 0 0 true, .retire 0] = none := by decide
example : replay 2 1 [.reserve 0, .localReady 0 0 true, .issue 0 1, .complete 0 1 true,
    .launchDecode 0, .finishDecode 0, .retire 0, .release 0] =
    some { nextAttempt := 1 } := by decide
example : replay 1 1 [.reserve 0, .issue 0 0, .localReady 0 0 true] = none := by decide
example : replay 1 1 [.reserve 0, .localReady 0 0 true, .complete 0 0 true] = none := by decide
example : check 1 1 [⟨1, .reserve 0⟩] = .error .openReservation := rfl
example : check 1 1 [⟨2, .reserve 0⟩, ⟨1, .cancel 0⟩] = .error (.timestampRegressed 1) := rfl

end DynamoVerification.HandoffReplay
