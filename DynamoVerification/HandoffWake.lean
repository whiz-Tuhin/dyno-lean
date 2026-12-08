import DynamoVerification.HandoffReplay

namespace DynamoVerification.HandoffWake

open HandoffReplay

def attemptReady (blocks : Nat) (state : State) (attempt : Nat) : Bool :=
  (state.current == some attempt) && (state.reservations.lookup attempt).any (ready blocks)

def notifyOnCompletion (blocks : Nat) (before after : State) (attempt : Nat) : Bool :=
  !attemptReady blocks before attempt && attemptReady blocks after attempt

theorem notifyRequiresNewReadiness (blocks : Nat) (before after : State) (attempt : Nat)
    (notification : notifyOnCompletion blocks before after attempt = true) :
    attemptReady blocks before attempt = false ∧ attemptReady blocks after attempt = true := by
  simpa [notifyOnCompletion] using notification

theorem noWakeForInactiveAttempt (blocks : Nat) (before after : State) (attempt : Nat)
    (inactive : after.current ≠ some attempt) :
    notifyOnCompletion blocks before after attempt = false := by
  simp [notifyOnCompletion, attemptReady, inactive]

theorem noWakeAfterReadiness (blocks : Nat) (before after : State) (attempt : Nat)
    (alreadyReady : attemptReady blocks before attempt = true) :
    notifyOnCompletion blocks before after attempt = false := by
  simp [notifyOnCompletion, alreadyReady]

/-- Check the whole trace, then identify verified receives that make the current prefix ready. -/
def notifications (blocks capacity : Nat) (events : List TimedEvent) : Option (List (Nat × Nat)) := do
  let _ ← (check blocks capacity events).toOption
  let (_, emitted) ← events.foldlM (fun (before, emitted) entry => do
    let after ← step blocks capacity before entry.event
    match entry.event with
    | .complete attempt _ true =>
        if notifyOnCompletion blocks before after attempt then
          return (after, (attempt, entry.timeNs) :: emitted)
        else return (after, emitted)
    | _ => return (after, emitted)) ({}, [])
  return emitted.reverse

/-- A notification can advance scheduling only when both the prefix and execution capacity are ready. -/
def earliestLaunch (prefixReady capacityReady schedulerNotified : Nat) : Nat :=
  max prefixReady (max capacityReady schedulerNotified)

theorem launchAtOrAfterPrefix (prefixReady capacityReady schedulerNotified : Nat) :
    prefixReady ≤ earliestLaunch prefixReady capacityReady schedulerNotified :=
  Nat.le_max_left _ _

/-- If a completion-status transition lies between two poll observations, the corresponding elapsed time
    to scheduling lies between the reversed differences. A completed poll alone establishes the lower bound. -/
theorem completionToScheduleBounds (lastPendingPoll actualDone firstDonePoll scheduled : Nat)
    (pending : lastPendingPoll ≤ actualDone) (done : actualDone ≤ firstDonePoll) :
    scheduled - firstDonePoll ≤ scheduled - actualDone ∧
    scheduled - actualDone ≤ scheduled - lastPendingPoll := by
  omega

private def retry : List TimedEvent :=
  [⟨1, .reserve 0⟩, ⟨2, .issue 0 0⟩, ⟨3, .cancel 0⟩, ⟨4, .reserve 1⟩,
   ⟨5, .issue 1 0⟩, ⟨5, .issue 1 1⟩, ⟨6, .complete 1 1 true⟩,
   ⟨7, .complete 1 1 true⟩, ⟨8, .complete 0 0 true⟩, ⟨9, .release 0⟩]

private def completeRetry (launchTime : Nat) : List TimedEvent :=
  retry ++ [⟨10, .complete 1 0 true⟩, ⟨11, .complete 1 0 true⟩,
            ⟨launchTime, .launchDecode 1⟩, ⟨launchTime + 4, .finishDecode 1⟩,
            ⟨launchTime + 4, .retire 1⟩, ⟨launchTime + 4, .release 1⟩]

-- The duplicate, the late old receive and the first retry block all produce zero wakes.
example : notifications 2 2 (completeRetry 20) = some [(1, 10)] := by decide
example : notifications 2 2 (completeRetry (earliestLaunch 10 12 10)) = some [(1, 10)] := by decide
example : notifications 2 2 (retry ++ [⟨9, .launchDecode 1⟩]) = none := by decide
example : notifications 2 2 (completeRetry 20 ++ [⟨25, .release 1⟩]) = none := by decide

-- Same data readiness, capacity and compute duration under both notification policies.
example : earliestLaunch 10 12 20 + 4 = 24 ∧ earliestLaunch 10 12 10 + 4 = 16 := by decide
example : earliestLaunch 10 20 20 = earliestLaunch 10 20 10 := by decide

end DynamoVerification.HandoffWake
