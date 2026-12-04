import Std

namespace DynamoVerification.HashLayout

def extraToken (eagle : Bool) : Nat := if eagle then 1 else 0

def completeWindows (tokens stride : Nat) (eagle : Bool) : Nat :=
  (tokens - extraToken eagle) / stride

theorem completeWindows_zeroStride (tokens : Nat) (eagle : Bool) :
    completeWindows tokens 0 eagle = 0 := by simp [completeWindows]

/-- In EAGLE the window is one token wider than the stride. -/
theorem inCompleteWindows (tokens stride index : Nat) (eagle : Bool) (positive : 0 < stride) :
    index < completeWindows tokens stride eagle ↔
      index * stride + (stride + extraToken eagle) ≤ tokens := by
  unfold completeWindows
  constructor
  · intro valid
    have fit := (Nat.le_div_iff_mul_le positive).mp (Nat.succ_le_of_lt valid)
    rw [Nat.succ_mul] at fit
    omega
  · intro fit
    have bound : (index + 1) * stride ≤ tokens - extraToken eagle := by
      rw [Nat.succ_mul]
      omega
    exact (Nat.le_div_iff_mul_le positive).mpr bound

end DynamoVerification.HashLayout
