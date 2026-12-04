import DynamoVerification.Trace

namespace DynamoVerification.Lease

inductive Clock where
  | touched | quiet | claimed
  deriving DecidableEq, Repr

structure State where
  -- One request/worker key. Attempt IDs are renamed in admission order.
  booking : Option Nat := none
  clock : Clock := .claimed
  nextAttempt : Nat := 0
  deriving DecidableEq, Repr

inductive Event where
  | book (attempt : Nat)
  | progress (attempt : Nat)
  | reap (attempt : Nat)
  | claim (attempt : Nat)
  | applyRelease (attempt : Nat)
  | retryReleaseAcknowledged (attempt : Nat)
  deriving Repr

inductive Variant where
  | fixed | retrySkipsClaimed | releaseIgnoresAttempt
  deriving DecidableEq

def touch : Clock → Clock
  | .quiet => .touched
  | other => other

def tick : Clock → Clock
  | .touched => .quiet
  | .quiet => .claimed
  | .claimed => .claimed

def step (variant : Variant) (s : State) : Event → Option State
  | .book attempt =>
      if s.booking = none ∧ s.nextAttempt ≤ attempt then
        some { booking := some attempt, clock := .touched, nextAttempt := attempt + 1 }
      else none
  | .progress attempt =>
      some (if s.booking = some attempt then { s with clock := touch s.clock } else s)
  | .reap attempt =>
      some (if s.booking = some attempt then { s with clock := tick s.clock } else s)
  | .claim attempt =>
      some (if s.booking = some attempt then { s with clock := .claimed } else s)
  | .applyRelease attempt =>
      some (if s.booking = some attempt ∨ variant = .releaseIgnoresAttempt then
        { s with booking := none, clock := .claimed } else s)
  | .retryReleaseAcknowledged attempt =>
      some (if s.booking = some attempt ∧ (s.clock ≠ .claimed ∨ variant ≠ .retrySkipsClaimed) then
        { s with booking := none, clock := .claimed } else s)

def replay (variant : Variant) (events : List Event) (s : State := {}) : Option State :=
  events.foldlM (step variant) s

structure Observation where
  event : Event
  bookingAfter : Option Nat

inductive TraceError where
  | rejectedEvent (index : Nat)
  | bookingMismatch (index : Nat) (predicted observed : Option Nat)
  deriving Repr

def protocol (variant : Variant) : Trace.Protocol State Event Observation (Option Nat) where
  step := step variant
  event := Observation.event
  observed := Observation.bookingAfter
  observe := State.booking

def checkObservations (variant : Variant) (observations : List Observation) (s : State := {})
    (index : Nat := 0) : Except TraceError State := do
  match Trace.check (protocol variant) observations s index with
  | .ok final => .ok final
  | .error (.rejectedEvent position) => .error (.rejectedEvent position)
  | .error (.mismatch position predicted observed) => .error (.bookingMismatch position predicted observed)

abbrev Conforms (variant : Variant) := Trace.Conforms (protocol variant)

theorem acceptsOnlyConforming (variant : Variant) (observations : List Observation)
    (s final : State) (index : Nat)
    (accepted : checkObservations variant observations s index = .ok final) :
    Conforms variant s observations final := by
  apply (Trace.acceptsExactlyConforming (protocol variant) observations s final index).mp
  cases run : Trace.check (protocol variant) observations s index with
  | ok state =>
    simp [checkObservations, run] at accepted
    simp [accepted]
  | error failure =>
    cases failure <;> simp [checkObservations, run] at accepted

theorem bookCannotReplaceActive (s : State) (old attempt : Nat) (active : s.booking = some old) :
    step .fixed s (.book attempt) = none := by
  simp [step, active]

theorem staleReleasePreservesState (s : State) (old : Nat) (stale : s.booking ≠ some old) :
    step .fixed s (.applyRelease old) = some s := by
  simp [step, stale]

theorem acknowledgedRetryReleaseClearsBooking (s : State) (attempt : Nat)
    (matching : s.booking = some attempt) :
    step .fixed s (.retryReleaseAcknowledged attempt) =
      some { s with booking := none, clock := .claimed } := by
  simp [step, matching]

theorem progressCannotReviveClaimed (s : State) (attempt : Nat) (claimed : s.clock = .claimed) :
    step .fixed s (.progress attempt) = some s := by
  cases s
  simp_all [step, touch]

-- A scheduler acknowledgement is distinct from winning the lease claim.
def retryBeforeCleanup : List Observation :=
  [⟨.book 0, some 0⟩, ⟨.claim 0, some 0⟩, ⟨.retryReleaseAcknowledged 0, none⟩,
    ⟨.book 1, some 1⟩, ⟨.applyRelease 0, some 1⟩]

example : checkObservations .fixed retryBeforeCleanup =
    .ok { booking := some 1, clock := .touched, nextAttempt := 2 } := rfl
example : checkObservations .retrySkipsClaimed retryBeforeCleanup =
    .error (.bookingMismatch 2 (some 0) none) := rfl
example : checkObservations .releaseIgnoresAttempt retryBeforeCleanup =
    .error (.bookingMismatch 4 none (some 1)) := rfl
example : replay .retrySkipsClaimed (retryBeforeCleanup.map Observation.event) = none := by decide

example : (replay .fixed [.book 0, .reap 0, .progress 0, .reap 0]).map State.clock =
    some .quiet := by decide
example : (replay .fixed [.book 0, .reap 0, .reap 0, .progress 0]).map State.clock =
    some .claimed := by decide

#eval checkObservations .fixed retryBeforeCleanup
#eval checkObservations .retrySkipsClaimed retryBeforeCleanup
#eval checkObservations .releaseIgnoresAttempt retryBeforeCleanup

end DynamoVerification.Lease
