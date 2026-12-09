import DynamoVerification.Artifact

namespace DynamoVerification.KvcrPromotionBudget

open Lean Artifact

private def reserve (used : Nat) (available : Bool) : Nat × Bool :=
  if used < 2 && available then (used + 1, true) else (used, false)

/-- Starting within the budget, one step preserves it, even when allocation succeeds. -/
theorem reserve_bound (used : Nat) (available : Bool) (within : used ≤ 2) :
    (reserve used available).1 ≤ 2 := by
  unfold reserve
  split
  · simp_all <;> omega
  · exact within

private structure Attempt where
  offer : Nat
  key : String
  capacityAvailable : Bool
  calledAllocator : Bool
  reserved : Bool
  deriving FromJson

private structure Witness where
  schemaVersion : Nat
  attempts : Array Attempt
  deriving FromJson

private def validate (witness : Witness) : Except String Nat := do
  if witness.schemaVersion != 1 || witness.attempts.isEmpty then
    throw "kvcr_budget_plan"
  let mut reservations : Std.HashMap (Nat × String) Nat := ∅
  let mut limited := 0
  for attempt in witness.attempts do
    if attempt.key.isEmpty then
      throw "kvcr_budget_missing_key"
    let pair := (attempt.offer, attempt.key)
    let used := reservations[pair]?.getD 0
    let (next, reserved) := reserve used attempt.capacityAvailable
    if attempt.calledAllocator != (used < 2) || attempt.reserved != reserved then
      throw "kvcr_budget_reservation_mismatch"
    reservations := reservations.insert pair next
    if used == 2 then
      limited := limited + 1
  return limited

/-- Replay the bounded arm's allocator calls and results by offer and key. -/
def check (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok witness =>
    match validate witness with
    | .error reason => ⟨.rejected, reason, [], some 0⟩
    | .ok limited => ⟨.accepted, "kvcr_budget_reservations_match", [("limited", toJson limited)], some 1⟩

end DynamoVerification.KvcrPromotionBudget
