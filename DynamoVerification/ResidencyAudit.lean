import Std

namespace DynamoVerification.ResidencyAudit

structure RankPrefix where
  workerId : Nat
  rank : Nat
  deviceBlocks : Nat

structure Snapshot where
  blockSize : Nat
  numBlocks : Nat
  seenNs : Nat
  workers : List RankPrefix

structure Replay where
  targetWorkerId : Nat
  workerId : Nat
  cachedPromptTokens : Option Nat

structure Case where
  seedTargetWorkerId : Nat
  seedWorkerId : Nat
  before : Snapshot
  after : Snapshot
  replays : List Replay

structure Receipt where
  useKvEvents : Bool
  workerIds : List Nat
  blockSize : Nat
  expectedWarmBlocks : Nat
  cases : List Case

def Snapshot.complete (sample : Snapshot) (workers : List Nat) (blockSize expectedBlocks : Nat) : Bool :=
  decide (sample.blockSize = blockSize ∧ sample.numBlocks = expectedBlocks ∧
    sample.workers.length = workers.length ∧ (sample.workers.map (·.workerId)).Nodup) &&
  sample.workers.all (fun row => decide (row.rank = 0 ∧ row.workerId ∈ workers))

def Case.sameWorkers (sample : Case) (workers : List Nat) : Bool :=
  decide (sample.seedWorkerId = sample.seedTargetWorkerId ∧ sample.seedWorkerId ∈ workers ∧
    (sample.replays.map (·.targetWorkerId)) = workers) &&
  sample.replays.all (fun replay => replay.workerId == replay.targetWorkerId)

def Case.indicesReady (sample : Case) (workers : List Nat) (blockSize expectedBlocks : Nat) : Bool :=
  sample.before.complete workers blockSize expectedBlocks && sample.after.complete workers blockSize expectedBlocks &&
  decide (sample.before.seenNs < sample.after.seenNs)

def Case.hasIsolatedPrefix (sample : Case) (expectedBlocks : Nat) : Bool :=
  sample.before.workers.all (·.deviceBlocks == 0) &&
  sample.after.workers.all (fun row => row.deviceBlocks == (if row.workerId == sample.seedWorkerId then expectedBlocks else 0))

def Snapshot.predictedTokens (sample : Snapshot) (workerId : Nat) : Option Nat :=
  (sample.workers.find? (·.workerId == workerId)).map (·.deviceBlocks * sample.blockSize)

def Case.indexMissedReuse (sample : Case) (expectedBlocks : Nat) : Bool :=
  sample.before.workers.all (·.deviceBlocks == 0) && sample.after.workers.all (·.deviceBlocks == 0) &&
  sample.replays.all fun replay => replay.cachedPromptTokens == some (
    if replay.workerId == sample.seedWorkerId then expectedBlocks * sample.after.blockSize else 0)

def Case.engineAgrees (sample : Case) : Bool :=
  sample.replays.all fun replay => replay.cachedPromptTokens == sample.after.predictedTokens replay.workerId

theorem reportedTokensMatchIndexedWorker (sample : Case) (agreement : sample.engineAgrees = true)
    (replay : Replay) (seen : replay ∈ sample.replays) :
    replay.cachedPromptTokens = sample.after.predictedTokens replay.workerId := by
  exact beq_iff_eq.mp ((List.all_eq_true.mp agreement) replay seen)

def Receipt.controlled (receipt : Receipt) : Bool :=
  decide (receipt.workerIds.length = 2 ∧ receipt.workerIds.Nodup ∧ 0 ∉ receipt.workerIds ∧
    0 < receipt.blockSize ∧ receipt.expectedWarmBlocks = 3 ∧ receipt.cases.length = 4) &&
  receipt.cases.all (·.sameWorkers receipt.workerIds) &&
  receipt.workerIds.all (fun worker => (receipt.cases.filter (·.seedWorkerId == worker)).length == 2)

end DynamoVerification.ResidencyAudit
