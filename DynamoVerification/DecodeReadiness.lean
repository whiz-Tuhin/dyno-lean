import Std

namespace DynamoVerification.DecodeReadiness

structure Observation where
  offerId : String
  engineAttemptId : String
  readyNs : Nat
  firstScheduledNs : Nat

def Observation.valid (row : Observation) : Bool :=
  !row.offerId.isEmpty && !row.engineAttemptId.isEmpty &&
    decide (0 < row.readyNs ∧ row.readyNs ≤ row.firstScheduledNs)

def Observation.waitNs (row : Observation) : Nat :=
  row.firstScheduledNs - row.readyNs

theorem Observation.wait_preserves_boundary (row : Observation) (checked : row.valid = true) :
    row.readyNs + row.waitNs = row.firstScheduledNs := by
  simp [valid] at checked
  unfold waitNs
  omega

/-- Holding the rest of first-token time fixed, a delay larger than the entire observed wait remains a miss. -/
theorem Observation.misses_after_wait_removal (row : Observation) (ttftNs deadlineNs : Nat)
    (excess : deadlineNs + row.waitNs < ttftNs) : deadlineNs < ttftNs - row.waitNs := by
  omega

/-- The qualification requires one distinct successful engine attempt per sealed offer. -/
def check (offers : List String) (rows : List Observation) : Option (List Nat) :=
  if !offers.isEmpty && decide (offers.Nodup ∧ (rows.map Observation.engineAttemptId).Nodup) &&
      rows.map Observation.offerId == offers && rows.all Observation.valid then
    some (rows.map Observation.waitNs)
  else none

example : check ["a"] [⟨"a", "engine-a", 1000, 1042⟩] = some [42] := by decide
example : check ["a"] [⟨"a", "engine-a", 1042, 1000⟩] = none := by decide
example : check ["a", "b"] [⟨"a", "engine-a", 1000, 1042⟩, ⟨"b", "engine-a", 1000, 1042⟩] = none := by decide

end DynamoVerification.DecodeReadiness
