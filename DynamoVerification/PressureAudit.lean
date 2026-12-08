import DynamoVerification.SessionRouting

namespace DynamoVerification.PressureAudit

structure RankPressure where
  workerId : Nat
  rank : Nat
  prefillTokens : Nat

structure Snapshot where
  startedNs : Nat
  seenNs : Nat
  workers : List RankPressure

structure Probe where
  offeredNs : Nat
  workerId : Nat
  observation : Option SessionRouting.FirstTokenObservation

structure Contrast where
  loadedWorkerId : Nat
  backgroundWorkers : List Nat
  promptSha256 : String
  before : Snapshot
  during : Snapshot
  after : Snapshot
  loadedProbe : Probe
  idleProbe : Probe

structure Receipt where
  workers : List Nat
  sampleBudgetNs : Nat
  cases : List Contrast

structure CacheControl where
  targetWorkerId : Nat
  cold : Probe
  warm : Probe

def CacheControl.coldMinusWarmNs (sample : CacheControl) (workers : List Nat) : Option Int := do
  if !(sample.cold.workerId == sample.targetWorkerId && sample.warm.workerId == sample.targetWorkerId &&
      workers.contains sample.targetWorkerId && decide (sample.cold.offeredNs < sample.warm.offeredNs)) then
    none
  else
    let cold ← sample.cold.observation
    let warm ← sample.warm.observation
    warm.coldMinusWarmNs cold

def Snapshot.complete (sample : Snapshot) (workers : List Nat) : Bool :=
  decide (sample.startedNs ≤ sample.seenNs ∧ sample.workers.map (·.workerId) = workers) &&
  sample.workers.all (·.rank == 0)

def Snapshot.isolated (sample : Snapshot) (loaded : Option Nat) : Bool :=
  sample.workers.all fun row => decide (0 < row.prefillTokens) == (loaded == some row.workerId)

def Contrast.controlled (sample : Contrast) (workers : List Nat) : Bool :=
  decide (sample.backgroundWorkers = List.replicate 4 sample.loadedWorkerId ∧
    sample.loadedProbe.workerId = sample.loadedWorkerId ∧ sample.loadedWorkerId ∈ workers ∧
    sample.idleProbe.workerId ∈ workers ∧ sample.idleProbe.workerId ≠ sample.loadedWorkerId ∧
    sample.promptSha256.length = 64)

def Contrast.observed (sample : Contrast) (workers : List Nat) (maxAgeNs : Nat) : Bool :=
  sample.before.complete workers && sample.during.complete workers && sample.after.complete workers &&
  decide (sample.before.seenNs < sample.during.startedNs ∧
    sample.during.seenNs ≤ min sample.loadedProbe.offeredNs sample.idleProbe.offeredNs ∧
    max sample.loadedProbe.offeredNs sample.idleProbe.offeredNs - sample.during.startedNs ≤ maxAgeNs ∧
    max sample.loadedProbe.offeredNs sample.idleProbe.offeredNs < sample.after.startedNs) &&
  sample.before.isolated none && sample.during.isolated (some sample.loadedWorkerId) && sample.after.isolated none

def Contrast.loadedMinusIdleNs (sample : Contrast) : Option Int := do
  let loaded ← sample.loadedProbe.observation
  let idle ← sample.idleProbe.observation
  if 0 < loaded.firstTokenNs ∧ 0 < idle.firstTokenNs ∧ loaded.cachedPromptTokens = idle.cachedPromptTokens ∧
      loaded.nativeOutputSha256.length = 64 ∧ loaded.nativeOutputSha256 = idle.nativeOutputSha256 then
    some (Int.ofNat loaded.firstTokenNs - Int.ofNat idle.firstTokenNs)
  else none

theorem reportedTimingRequiresEqualReuseAndOutputs (sample : Contrast) (delta : Int)
    (reported : sample.loadedMinusIdleNs = some delta) :
    ∃ loaded idle, sample.loadedProbe.observation = some loaded ∧ sample.idleProbe.observation = some idle ∧
      loaded.cachedPromptTokens = idle.cachedPromptTokens ∧ loaded.nativeOutputSha256 = idle.nativeOutputSha256 := by
  cases a : sample.loadedProbe.observation with
  | none => simp [Contrast.loadedMinusIdleNs, a] at reported
  | some loaded =>
    cases b : sample.idleProbe.observation with
    | none => simp [Contrast.loadedMinusIdleNs, a, b] at reported
    | some idle =>
      by_cases comparable : 0 < loaded.firstTokenNs ∧ 0 < idle.firstTokenNs ∧
          loaded.cachedPromptTokens = idle.cachedPromptTokens ∧ loaded.nativeOutputSha256.length = 64 ∧
          loaded.nativeOutputSha256 = idle.nativeOutputSha256
      · exact ⟨loaded, idle, rfl, rfl, comparable.2.2.1, comparable.2.2.2.2⟩
      · simp [Contrast.loadedMinusIdleNs, a, b, comparable] at reported

def Receipt.controlled (receipt : Receipt) : Bool :=
  decide (receipt.workers.length = 2 ∧ receipt.workers.Nodup ∧ 0 ∉ receipt.workers ∧ receipt.cases.length = 4 ∧
    0 < receipt.sampleBudgetNs ∧ receipt.sampleBudgetNs ≤ 100000000 ∧ (receipt.cases.map (·.promptSha256)).Nodup) &&
  receipt.cases.all (·.controlled receipt.workers) &&
  receipt.workers.all (fun worker => (receipt.cases.filter (·.loadedWorkerId == worker)).length == 2)

structure RouterObservation where
  target : Nat
  activeBefore : List (List (List Nat))
  activeDuring : List (List (List Nat))
  activeAfterCacheRead : List (List (List Nat))
  activeAfter : List (List (List Nat))
  cacheBefore : List (List (List Nat))
  cacheDuring : List (List (List Nat))
  outputTokenCounts : List Nat

def RouterObservation.servingOnlyBookings (sample : RouterObservation) (workers : List Nat) : Bool :=
  let idle := workers.map fun worker => [worker, 0, 0]
  let active := workers.map fun worker => [worker, 0, if worker == sample.target then 4 else 0]
  let cached := workers.map fun worker => [worker, 0, if worker == sample.target then 3 else 0]
  sample.activeBefore == [idle, idle] && sample.activeDuring == [active, idle] &&
  sample.activeAfterCacheRead == [active, idle] &&
  sample.activeAfter == [idle, idle] && sample.cacheBefore == [cached, cached] &&
  sample.cacheDuring == [cached, cached] && sample.outputTokenCounts == List.replicate 5 8

end DynamoVerification.PressureAudit
