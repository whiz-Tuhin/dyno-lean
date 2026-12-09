import DynamoVerification.Artifact

namespace DynamoVerification.KvcrOutputIsolation

open Lean Artifact

private structure Cohort where
  offers : Array Nat
  prefixTokens : Nat
  outputIds : Array (Array Nat)
  scheduled : Array (Array (Option Nat × Nat))
  computedPromptTokens : Nat
  externalPromptTokens : Nat
  gpuCachedPromptTokens : Nat
  localRestoredBlocks : Nat
  tierReadBytes : Nat
  deriving FromJson

private structure Round where
  arm : String
  cohorts : Array Cohort
  deriving FromJson

private structure Capture where
  schemaVersion : Nat
  kind : String
  rounds : Array Round
  deriving FromJson

private def armOrder := #["cold-solo", "warm-solo", "cold-pair", "warm-pair",
  "warm-pair", "cold-pair", "warm-solo", "cold-solo"]

private def targetOffers := #[(#[33, 2], 1024), (#[97, 5], 768)]

private def expectedSteps (offers : Array Nat) (prefill : Nat) (pair : Bool) : Array (Array (Option Nat × Nat)) :=
  if pair then #[offers.map (fun index => (some index, prefill)), offers.map (fun index => (some index, 1))]
  else offers.foldl (fun batches index => batches.push #[(some index, prefill)] |>.push #[(some index, 1)]) #[]

private def realize (arm : String) (cohort : Cohort) : Bool × Bool :=
  let warm := arm.startsWith "warm-"
  let expectedTokens := if warm then cohort.prefixTokens * 2 else 0
  let expectedBlocks := expectedTokens / 64
  let cache := cohort.externalPromptTokens == expectedTokens && cohort.gpuCachedPromptTokens == 0 &&
    cohort.localRestoredBlocks == expectedBlocks && cohort.tierReadBytes == expectedBlocks * 7340032
  let computed := if warm then 32 else cohort.prefixTokens + 32
  let batch := cohort.scheduled == expectedSteps cohort.offers computed (arm.endsWith "-pair")
  (cache, batch)

private def validate (capture : Capture) : Except String (Array Json) := do
  if capture.schemaVersion != 1 || capture.kind != "kvcr-output-isolation" ||
      capture.rounds.map (·.arm) != armOrder then
    throw "kvcr_output_isolation_plan"
  let mut realized := #[]
  for round in capture.rounds do
    if round.cohorts.size != targetOffers.size then
      throw "kvcr_output_isolation_cohort_count"
    for (cohort, (offers, width)) in round.cohorts.zip targetOffers do
      if cohort.offers != offers || cohort.prefixTokens != width || cohort.outputIds.size != 2 ||
          cohort.outputIds.any (fun tokens => tokens.size != 2) then
        throw "kvcr_output_isolation_offer_identity"
      if cohort.computedPromptTokens + cohort.externalPromptTokens + cohort.gpuCachedPromptTokens != 2 * (width + 32) then
        throw "kvcr_output_isolation_token_accounting"
      let (cache, batch) := realize round.arm cohort
      realized := realized.push (Json.mkObj [
        ("offer", toJson offers[0]!), ("arm", toJson round.arm), ("cacheMatched", toJson cache),
        ("batchMatched", toJson batch), ("outputIds", toJson cohort.outputIds[0]!)])
  return realized

/-- Confirm the requested cache source and batch shape against actual observations.
Report unrealized cells separately so that HTTP concurrency alone cannot establish a paired GPU step. -/
def check (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok capture =>
    match validate capture with
    | .error reason => ⟨.rejected, reason, [], some 0⟩
    | .ok realized => ⟨.accepted, "kvcr_output_isolation_observations_match", [("cells", toJson realized)], some 1⟩

end DynamoVerification.KvcrOutputIsolation
