namespace DynamoVerification.PrimaryResidency

/-- The clock for one rank or its parent worker. A mutation updates the physical index
    between opening and closing its marker. -/
structure Clock where
  version : Nat
  active : Nat
  deriving DecidableEq, Repr

def Clock.beginMutation (clock : Clock) : Clock :=
  { clock with active := clock.active + 1 }

def Clock.finishMutation (clock : Clock) : Clock :=
  if clock.active == 0 then clock else ⟨clock.version + 1, clock.active - 1⟩

def Clock.observe (clock : Clock) : Option Nat :=
  if clock.active == 0 then some clock.version else none

theorem busyClockDeclines {clock : Clock} (busy : 0 < clock.active) :
    clock.observe = none := by
  simp [Clock.observe, Nat.ne_of_gt busy]

theorem beginningMutationDeclines (clock : Clock) :
    clock.beginMutation.observe = none := by
  simp [Clock.beginMutation, Clock.observe]

theorem finishedMutationInvalidates (clock : Clock) (idle : clock.active = 0) :
    clock.beginMutation.finishMutation.observe ≠ clock.observe := by
  simp [Clock.beginMutation, Clock.finishMutation, Clock.observe, idle, Nat.succ_ne_self]

theorem finishingOneOfTwoMutationsDeclines (clock : Clock) (idle : clock.active = 0) :
    clock.beginMutation.beginMutation.finishMutation.observe = none := by
  simp [Clock.beginMutation, Clock.finishMutation, Clock.observe, idle]

/-- Compare native index counters and hashes from the ordered clear, rapid clear,
    remove, rank reset, and worker removal fixture. Worker-wide removal may
    finish multiple index tasks, so its exact increment depends on the backend. -/
def restoresAreFenced (rankVersions workerVersions : List Nat)
    (homeVersions : List (List Nat)) (hashes : List Nat) (rejected : List Bool) : Bool :=
  match workerVersions, hashes with
  | [0, 0, 0, 0, 0, finalWorker], [a, b, c, d, e, f] =>
    rankVersions == [0, 1, 2, 3, 4, 4] && finalWorker > 0 &&
      homeVersions == List.replicate 6 [0, 0] &&
      [b, c, d, e, f].all (· == a) && rejected == List.replicate 5 true
  | _, _ => false

end DynamoVerification.PrimaryResidency
