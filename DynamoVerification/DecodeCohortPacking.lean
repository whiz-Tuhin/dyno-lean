import Lean.Data.Json

namespace DynamoVerification.DecodeCohortPacking

open Lean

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

structure WaitLimits where
  ttftUs : Nat
  responseUs : Nat
  meanItlUs : Nat
  deriving FromJson

structure WaitOffer where
  inputTokens : Nat
  outputTokens : Nat
  firstTokenUs : Nat
  responseUs : Nat
  tokenSpanUs : Nat
  opposingWaitUs : Nat
  shortBehindEager : Bool
  deriving FromJson

def WaitOffer.short (row : WaitOffer) : Bool := row.inputTokens + row.outputTokens ≤ 272

def WaitOffer.valid (row : WaitOffer) : Bool :=
  row.inputTokens > 0 && row.outputTokens ≥ 2 && row.opposingWaitUs ≤ row.firstTokenUs &&
    row.firstTokenUs + row.tokenSpanUs ≤ row.responseUs &&
    (!row.shortBehindEager || (row.short && row.opposingWaitUs > 0))

def WaitOffer.qualifies (row : WaitOffer) (limits : WaitLimits) (advanceUs : Nat) : Bool :=
  row.firstTokenUs - advanceUs ≤ limits.ttftUs && row.responseUs - advanceUs ≤ limits.responseUs &&
    row.tokenSpanUs ≤ limits.meanItlUs * (row.outputTokens - 1)

theorem largerAdvanceIsOptimistic (row : WaitOffer) (limits : WaitLimits) (advance cap : Nat)
    (within : advance ≤ cap) (qualified : row.qualifies limits advance = true) :
    row.qualifies limits cap = true := by
  simp [WaitOffer.qualifies] at qualified ⊢
  exact ⟨⟨by omega, by omega⟩, qualified.2⟩

private def firstTokenP95 (rows : List WaitOffer) (advance : WaitOffer → Nat) : Option Nat :=
  let sorted := (rows.map fun row => row.firstTokenUs - advance row).mergeSort
  sorted[(95 * sorted.length + 99) / 100 - 1]?

private def waitScenario (rows : List WaitOffer) (limits : WaitLimits) (advance : WaitOffer → Nat) : Json :=
  let failed := rows.filter fun row => !row.qualifies limits (advance row)
  let inputs := (failed.map (·.inputTokens)).eraseDups.mergeSort
  Json.mkObj [
    ("goodput", toJson (rows.length - failed.length)),
    ("p95TtftUs", toJson (firstTokenP95 rows advance)),
    ("p95ShortTtftUs", toJson (firstTokenP95 (rows.filter WaitOffer.short) advance)),
    ("p95LongTtftUs", toJson (firstTokenP95 (rows.filter (fun row => !row.short)) advance)),
    ("remainingMissesByInputTokens", toJson (inputs.map fun n => Json.mkObj [
      ("inputTokens", toJson n), ("misses", toJson (failed.countP (·.inputTokens == n)))]))]

def waitScreen (rows : List WaitOffer) (limits : WaitLimits) : Json :=
  Json.mkObj [
    ("offers", toJson rows.length),
    ("shortBehindEagerOffers", toJson (rows.countP (·.shortBehindEager))),
    ("observed", waitScenario rows limits (fun _ => 0)),
    ("shortBehindEager", waitScenario rows limits (fun row => if row.shortBehindEager then row.opposingWaitUs else 0)),
    ("everyOpposingWait", waitScenario rows limits WaitOffer.opposingWaitUs)]

end DynamoVerification.DecodeCohortPacking
