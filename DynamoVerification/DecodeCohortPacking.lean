import Std

namespace DynamoVerification.DecodeCohortPacking

structure ReadyCohort where
  executable : Nat
  oldestFirstReadyUs : Option Nat
  skippedTurns : Nat
  deriving Repr, DecidableEq

def maxSkippedTurns : Nat := 2

/-- `some true` selects short. The report supplies readiness before any allocation changes. -/
def choose (short long : ReadyCohort) (preferShort packing : Bool) : Option Bool :=
  if short.executable = 0 then
    if long.executable = 0 then none else some false
  else if long.executable = 0 then some true
  else if maxSkippedTurns ≤ short.skippedTurns then
    if maxSkippedTurns ≤ long.skippedTurns then some preferShort else some true
  else if maxSkippedTurns ≤ long.skippedTurns then some false
  else match short.oldestFirstReadyUs, long.oldestFirstReadyUs with
    | some s, some l => if s = l then some preferShort else some (decide (s < l))
    | some _, none => some true
    | none, some _ => some false
    | none, none =>
      if packing && decide (short.executable ≠ long.executable) then
        some (decide (long.executable < short.executable))
      else some preferShort

theorem workConserving (short long : ReadyCohort) (preferShort packing : Bool) :
    choose short long preferShort packing = none ↔ short.executable = 0 ∧ long.executable = 0 := by
  by_cases hs : short.executable = 0 <;> by_cases hl : long.executable = 0
  · simp [choose, hs, hl]
  · simp [choose, hs, hl]
  · simp [choose, hs, hl]
  · simp only [choose, hs, hl, if_false, false_and, iff_false]
    split <;> rename_i h
    · split <;> simp
    · split
      · simp
      · cases short.oldestFirstReadyUs <;> cases long.oldestFirstReadyUs <;> try simp
        all_goals split <;> simp

theorem selectedWasExecutable (short long : ReadyCohort) (preferShort packing side : Bool)
    (h : choose short long preferShort packing = some side) :
    0 < (if side then short.executable else long.executable) := by
  by_cases hs : short.executable = 0 <;> by_cases hl : long.executable = 0
  · simp [choose, hs, hl] at h
  · simp [choose, hs, hl] at h
    subst side
    exact Nat.pos_of_ne_zero hl
  · simp [choose, hs, hl] at h
    subst side
    exact Nat.pos_of_ne_zero hs
  · cases side <;> simp [Nat.pos_of_ne_zero hs, Nat.pos_of_ne_zero hl]

theorem boundedShortChoice (short long : ReadyCohort) (preferShort packing : Bool)
    (hs : short.executable ≠ 0) (hl : long.executable ≠ 0)
    (owed : maxSkippedTurns ≤ short.skippedTurns) (other : long.skippedTurns < maxSkippedTurns) :
    choose short long preferShort packing = some true := by
  simp [choose, hs, hl, owed, Nat.not_le.mpr other]

theorem boundedLongChoice (short long : ReadyCohort) (preferShort packing : Bool)
    (hs : short.executable ≠ 0) (hl : long.executable ≠ 0)
    (owed : maxSkippedTurns ≤ long.skippedTurns) (other : short.skippedTurns < maxSkippedTurns) :
    choose short long preferShort packing = some false := by
  simp [choose, hs, hl, owed, Nat.not_le.mpr other]

theorem earlierFirstWins (short long : ReadyCohort) (preferShort packing : Bool) (s l : Nat)
    (hs : short.executable ≠ 0) (hl : long.executable ≠ 0)
    (hss : short.skippedTurns < maxSkippedTurns) (hls : long.skippedTurns < maxSkippedTurns)
    (hfirst : short.oldestFirstReadyUs = some s) (lfirst : long.oldestFirstReadyUs = some l) (earlier : s < l) :
    choose short long preferShort packing = some true := by
  simp [choose, hs, hl, Nat.not_le.mpr hss, Nat.not_le.mpr hls, hfirst, lfirst, Nat.ne_of_lt earlier, earlier]

theorem packsLargerWithSlack (short long : ReadyCohort) (preferShort : Bool)
    (hs : short.executable ≠ 0) (hl : long.executable ≠ 0)
    (hss : short.skippedTurns < maxSkippedTurns) (hls : long.skippedTurns < maxSkippedTurns)
    (hfirst : short.oldestFirstReadyUs = none) (lfirst : long.oldestFirstReadyUs = none)
    (unequal : short.executable ≠ long.executable) :
    choose short long preferShort true = some (decide (long.executable < short.executable)) := by
  simp [choose, hs, hl, Nat.not_le.mpr hss, Nat.not_le.mpr hls, hfirst, lfirst, unequal]

theorem tiesAlternate (short long : ReadyCohort) (preferShort : Bool)
    (hl : long.executable ≠ 0)
    (hss : short.skippedTurns < maxSkippedTurns) (hls : long.skippedTurns < maxSkippedTurns)
    (hfirst : short.oldestFirstReadyUs = none) (lfirst : long.oldestFirstReadyUs = none)
    (equal : short.executable = long.executable) :
    choose short long preferShort true = some preferShort := by
  simp [choose, hl, Nat.not_le.mpr hss, Nat.not_le.mpr hls, hfirst, lfirst, equal]

end DynamoVerification.DecodeCohortPacking
