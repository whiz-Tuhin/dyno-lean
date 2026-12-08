import Std

namespace DynamoVerification.QualityControls

structure Sample where
  cache : String
  salt : String
  worker : Nat
  reused : Option Nat
  tokens : Option (List Nat)

structure Case where
  worker : Nat
  promptTokens : Nat
  seed : Option Nat
  samples : List Sample

structure Receipt where
  workers : List Nat
  cases : List Case

structure Comparison where
  coldRepeatable : Bool
  warmRepeatable : Bool
  coldWarmEqual : Bool
  coldWarmFirstTokenDifferences : Nat
  sameSaltFirstTokenDifferences : Nat

def Case.controlled (trial : Case) : Bool :=
  match trial.samples with
  | [coldA, warmA, coldB, warmB, coldC] =>
    decide (coldA.salt = warmA.salt ∧ coldA.salt = warmB.salt ∧
      [coldA.salt, coldB.salt, coldC.salt].Nodup ∧
      trial.samples.map (·.cache) = ["cold", "warm", "cold", "warm", "cold"]) &&
    trial.samples.all (·.worker == trial.worker)
  | _ => false

def Case.comparison (trial : Case) : Option Comparison := do
  let [coldA, warmA, coldB, warmB, coldC] := trial.samples | none
  let cold1 ← coldA.tokens
  let cold2 ← coldB.tokens
  let cold3 ← coldC.tokens
  let warm1 ← warmA.tokens
  let warm2 ← warmB.tokens
  let warmReuse ← warmA.reused
  if 0 < warmReuse ∧ warmReuse ≤ trial.promptTokens ∧ warmB.reused = some warmReuse ∧
      coldA.reused = some 0 ∧ coldB.reused = some 0 ∧ coldC.reused = some 0 ∧
      [cold1, cold2, cold3, warm1, warm2].all (fun output => decide (0 < output.length ∧ output.length ≤ 8)) then
    let warm := [warm1, warm2]
    let divergent := fun cold => (warm.filter (fun output => output.head? != cold.head?)).length
    let sameSalt := divergent cold1
    some ⟨cold1 == cold2 && cold1 == cold3, warm1 == warm2, cold1 == warm1,
      sameSalt + divergent cold2 + divergent cold3, sameSalt⟩
  else none

def Receipt.controlled (receipt : Receipt) : Bool :=
  let required : List (Nat × Nat × Option Nat) := receipt.workers.flatMap fun worker =>
    [513, 8193].flatMap fun length => [none, some 7].map fun seed => (worker, length, seed)
  let seen : List (Nat × Nat × Option Nat) := receipt.cases.map fun trial => (trial.worker, trial.promptTokens, trial.seed)
  let coldSalts : List String := receipt.cases.flatMap fun trial => (trial.samples.filter (·.cache == "cold")).map (·.salt)
  decide (receipt.workers.length = 2 ∧ receipt.workers.Nodup ∧ 0 ∉ receipt.workers) &&
  decide seen.Nodup && (seen.length == required.length) && decide coldSalts.Nodup && !coldSalts.contains "" &&
  required.all seen.contains && receipt.cases.all Case.controlled

structure DraftWorker where
  workerId : Nat
  slot : Nat
  gpuHashes : List String
  effectiveDraft : String

structure DraftPhase where
  offSlot : Nat
  workers : List DraftWorker
  quality : Receipt

def DraftPhase.controlled (phase : DraftPhase) : Bool :=
  let devices := phase.workers.flatMap (·.gpuHashes)
  phase.quality.controlled &&
  decide (phase.offSlot < 2 ∧ phase.workers.map (·.slot) = [0, 1] ∧
    phase.workers.map (·.workerId) = phase.quality.workers ∧ devices.Nodup) &&
  phase.workers.all fun worker =>
    decide (worker.gpuHashes.length = 2 ∧
      worker.effectiveDraft = (if worker.slot == phase.offSlot then "off" else "dspark6")) &&
    worker.gpuHashes.all (·.length == 64)

structure DraftPair where
  dspark : Case
  off : Case

def DraftPair.comparison (pair : DraftPair) : Option (Comparison × Comparison) := do
  let matchingInputs := decide (pair.dspark.promptTokens = pair.off.promptTokens ∧
    pair.dspark.seed = pair.off.seed ∧
    pair.dspark.samples.map (fun sample => (sample.cache, sample.salt, sample.reused)) =
      pair.off.samples.map (fun sample => (sample.cache, sample.salt, sample.reused)))
  if matchingInputs then
    return (← pair.dspark.comparison, ← pair.off.comparison)
  else none

def draftPairs (phases : List DraftPhase) : Option (List DraftPair) := do
  let [ab, ba] := phases | none
  let [abLeft, abRight] := ab.workers | none
  let [baLeft, baRight] := ba.workers | none
  if ab.controlled && ba.controlled &&
      decide (ab.offSlot = 1 ∧ ba.offSlot = 0 ∧ abLeft.gpuHashes = baLeft.gpuHashes ∧
        abRight.gpuHashes = baRight.gpuHashes ∧ (ab.quality.workers ++ ba.quality.workers).Nodup) then
    let cases := fun (phase : DraftPhase) (worker : DraftWorker) =>
      phase.quality.cases.filter (·.worker == worker.workerId)
    return List.zipWith DraftPair.mk (cases ab abLeft) (cases ba baLeft) ++
      List.zipWith DraftPair.mk (cases ba baRight) (cases ab abRight)
  else none

def Comparison.fullyRepeatable (result : Comparison) : Bool :=
  result.coldRepeatable && result.warmRepeatable && result.coldWarmEqual

end DynamoVerification.QualityControls
