import Std

namespace DynamoVerification.ResourceFloor

/-- A lower bound in whole nanoseconds. The supplied rate is a ceiling for the resource. -/
def floorNs (bytes peakBytesPerSecond : Nat) : Nat :=
  (bytes * 1_000_000_000) / peakBytesPerSecond

/-- The work cannot fit into the elapsed time unless the resource can move all its bytes. -/
abbrev fits (bytes peakBytesPerSecond elapsedNs : Nat) : Prop :=
  bytes * 1_000_000_000 ≤ peakBytesPerSecond * elapsedNs

theorem elapsed_ge_floor (bytes peakBytesPerSecond elapsedNs : Nat)
    (budget : fits bytes peakBytesPerSecond elapsedNs) :
    floorNs bytes peakBytesPerSecond ≤ elapsedNs :=
  Nat.div_le_of_le_mul budget

/-- Per-step issued work cannot exceed the aggregate capacity of those steps. -/
theorem issued_le_total_capacity (capacity : Nat) (steps : List Nat)
    (within : ∀ issued ∈ steps, issued ≤ capacity) :
    steps.sum ≤ steps.length * capacity := by
  induction steps with
  | nil => simp
  | cons issued rest tailBound =>
    have head := within issued (by simp)
    have tail := tailBound (fun count member => within count (List.mem_cons_of_mem issued member))
    simpa [Nat.add_mul, Nat.add_comm] using Nat.add_le_add head tail

/-- A total above the capacity of `fewerSteps` requires more steps. -/
theorem more_steps_required (capacity fewerSteps : Nat) (steps : List Nat)
    (within : ∀ issued ∈ steps, issued ≤ capacity)
    (exceeds : fewerSteps * capacity < steps.sum) : fewerSteps < steps.length := by
  apply Nat.lt_of_not_ge
  intro atMost
  exact (Nat.not_lt_of_ge (Nat.le_trans (issued_le_total_capacity capacity steps within)
    (Nat.mul_le_mul_right capacity atMost))) exceeds

/-- Lower bound on the number of positive returns for the observed issued work. -/
def minimumSteps (capacity work : Nat) : Nat :=
  if work = 0 then 0 else (work - 1) / capacity + 1

theorem minimum_steps_le (capacity : Nat) (steps : List Nat)
    (within : ∀ issued ∈ steps, issued ≤ capacity) :
    minimumSteps capacity steps.sum ≤ steps.length := by
  unfold minimumSteps
  split
  · exact Nat.zero_le _
  · rename_i workPositive
    have floorFits := Nat.div_mul_le_self (steps.sum - 1) capacity
    have fewerTooSmall : ((steps.sum - 1) / capacity) * capacity < steps.sum := by omega
    exact more_steps_required capacity _ steps within fewerTooSmall

end DynamoVerification.ResourceFloor
