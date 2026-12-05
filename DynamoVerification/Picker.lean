import Std

namespace DynamoVerification.Picker

private def scan (term : α → Float) (sample : Float) (total : Float) (row : Nat) :
    List α → Option Nat
  | [] => none
  | first :: rest =>
    let next := total + term first
    if sample ≤ next then some row else scan term sample next (row + 1) rest

private theorem scan_map (term : α → Float) (sample : Float) (total : Float) (row : Nat)
    (weights : List α) :
    scan id sample total row (weights.map term) = scan term sample total row weights := by
  induction weights generalizing total row with
  | nil => rfl
  | cons head tail ih => simp [scan, ih]

private def sumWeights (weights : List Float) : Float :=
  weights.foldl (· + ·) (-0.0)

def normalizedPick (weights : List Float) (sample : Float) : Nat :=
  let sum := sumWeights weights
  let normalized := weights.map (· / sum)
  (scan id sample 0.0 0 normalized).getD (weights.length - 1)

def streamingPick (weights : List Float) (sample : Float) : Nat :=
  let sum := sumWeights weights
  (scan (· / sum) sample 0.0 0 weights).getD (weights.length - 1)

/-- Moving division into the scan keeps every evaluated comparison in the same row order. -/
theorem streaming_eq_normalized (weights : List Float) (sample : Float) :
    streamingPick weights sample = normalizedPick weights sample := by
  simp only [streamingPick, normalizedPick, scan_map]

end DynamoVerification.Picker
