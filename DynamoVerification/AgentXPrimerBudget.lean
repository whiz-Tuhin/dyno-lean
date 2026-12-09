import Lean

namespace DynamoVerification.AgentXPrimerBudget

open Lean

structure Offer where
  id : String
  phase : String
  promptTokens : Nat
  cacheReadTokens : Nat
  completionTokens : Nat
  firstTokenNs : Nat
  startOffsetNs : Nat
  creditOffsetNs : Nat
  deriving FromJson

structure Quality where
  passed : Bool
  gsm8kCorrect : Nat
  gsm8kTotal : Nat
  naturalCorrect : Nat
  naturalTotal : Nat
  deriving FromJson

structure Profiling where
  passed : Bool
  requests : Nat
  errors : Nat
  contextOverflows : Nat
  deriving FromJson

structure Arm where
  name : String
  budget : Nat
  exitCode : Nat
  inputManifestSha256 : String
  workerBudget : Option Nat
  gpuUuids : Option (List String)
  nativeVerified : Option Bool
  submissionValid : Option Bool
  quality : Option Quality
  profiling : Option Profiling
  offers : Option (List Offer)
  deriving FromJson

private def isDigest (hash : String) : Bool :=
  hash.length == 64 && hash.toList.all (fun c => c.isDigit || ('a' ≤ c && c ≤ 'f'))

private def Offer.valid (row : Offer) : Bool :=
  isDigest row.id && (row.phase == "warmup" || row.phase == "profiling") &&
  row.promptTokens > 0 && row.cacheReadTokens ≤ row.promptTokens &&
  row.completionTokens > 0 && row.firstTokenNs > 0

private def Arm.qualified (arm : Arm) : Bool :=
  arm.exitCode == 0 && arm.nativeVerified == some true && arm.submissionValid == some false &&
  arm.workerBudget == some arm.budget && isDigest arm.inputManifestSha256 &&
  arm.quality.any (fun q => q.passed && q.gsm8kTotal == 16 && q.gsm8kCorrect >= 15 &&
    q.gsm8kCorrect <= q.gsm8kTotal && q.naturalCorrect == 3 && q.naturalTotal == 3) &&
  arm.profiling.any (fun p => p.passed && p.requests == 4 && p.errors == 0 && p.contextOverflows == 0) &&
  arm.offers.any fun rows =>
    rows.length == 8 && (rows.map (·.id)).eraseDups.length == 8 && rows.all Offer.valid &&
    (rows.filter (·.phase == "warmup")).length == 4

private def primers (arm : Arm) : List Offer :=
  (arm.offers.getD []).filter fun row =>
    row.phase == "warmup" && row.cacheReadTokens == 0 && row.promptTokens > 8192

private def primerSignature (row : Offer) : String × Nat × Nat × Nat :=
  (row.id, row.promptTokens, row.cacheReadTokens, row.completionTokens)

private def stablePrimers (rows : List Offer) : Bool :=
  rows.length == 2 &&
  rows.all (fun row => row.completionTokens == 1 && row.creditOffsetNs ≤ 1_000_000 &&
    row.startOffsetNs ≤ 250_000_000)

def fasterThanDrift (before candidate after : Nat) : Bool :=
  candidate + (max before after - min before after) < min before after

theorem fasterThanDrift_beats_each_control {before candidate after : Nat}
    (h : fasterThanDrift before candidate after = true) :
    candidate < before ∧ candidate < after := by
  have proof : candidate + (max before after - min before after) < min before after := by
    simpa [fasterThanDrift] using h
  exact ⟨by omega, by omega⟩

structure Contrast where
  offerId : String
  promptTokens : Nat
  limit8192BeforeNs : Nat
  limit16384Ns : Nat
  limit8192AfterNs : Nat
  controlDriftNs : Nat
  fasterBeyondDrift : Bool
  slowerBeyondDrift : Bool
  deriving ToJson

def compare (arms : List Arm) : Except String (List Contrast) := do
  let [first, candidate, last] := arms
    | throw "expected baseline, candidate and baseline on the same Rubin tray"
  unless (arms.map fun arm => (arm.name, arm.budget)) ==
      [("control-before", 8192), ("candidate", 16384), ("control-after", 8192)] do
    throw "unexpected arm order or budget"
  unless arms.all Arm.qualified do
    throw "an arm failed its worker, native replay, quality, or offer-count qualification"
  let gpus := first.gpuUuids.getD []
  unless gpus.length == 4 && gpus.eraseDups.length == 4 &&
      arms.all (fun arm => arm.gpuUuids == some gpus) do
    throw "the three starts did not use the same four ordered GPU identities"
  let before := primers first
  let trial := primers candidate
  let after := primers last
  let signatures := before.map primerSignature
  unless [before, trial, after].all stablePrimers && trial.map primerSignature == signatures &&
      after.map primerSignature == signatures do
    throw "the two cold primers differ in identity, tokens, cache residency, or arrival window"
  return (List.zip (List.zip before trial) after).map fun ((a, b), c) =>
    { offerId := a.id, promptTokens := a.promptTokens, limit8192BeforeNs := a.firstTokenNs,
      limit16384Ns := b.firstTokenNs, limit8192AfterNs := c.firstTokenNs,
      controlDriftNs := max a.firstTokenNs c.firstTokenNs - min a.firstTokenNs c.firstTokenNs,
      fasterBeyondDrift := fasterThanDrift a.firstTokenNs b.firstTokenNs c.firstTokenNs,
      slowerBeyondDrift := max a.firstTokenNs c.firstTokenNs +
        (max a.firstTokenNs c.firstTokenNs - min a.firstTokenNs c.firstTokenNs) < b.firstTokenNs }

end DynamoVerification.AgentXPrimerBudget
