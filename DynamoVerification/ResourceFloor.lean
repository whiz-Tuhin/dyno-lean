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

end DynamoVerification.ResourceFloor
