import Lean.Data.Json

namespace DynamoVerification.RouteCalibration

open Lean

structure Cell where
  promptTokens : Nat
  deviceBlocks : Nat
  activeRequests : Nat
  activePrefillTokens : Nat
  activeDecodeBlocks : Nat
  deriving DecidableEq, Repr

structure Probe where
  slot : Nat
  targetedWorker : Nat
  responseWorker : Nat
  rank : Nat
  cell : Cell
  snapshotStartedNs : Nat
  snapshotSeenNs : Nat
  offeredNs : Nat
  cacheTokens : Nat
  firstTokenNs : Nat
  nativeOutputSha256 : String

structure Pair where
  promptSha256 : String
  loaded : Probe
  idle : Probe

structure SlotWitness where
  targetedWorker : Nat
  responseWorker : Nat
  port : Nat
  before : List (Nat × Nat)
  after : List (Nat × Nat)

def SlotWitness.valid (witness : SlotWitness) : Bool :=
  witness.targetedWorker == witness.responseWorker &&
    match witness.before, witness.after with
    | [(8081, a), (8082, b)], [(8081, c), (8082, d)] =>
      (witness.port == 8081 && c > a && d == b) ||
        (witness.port == 8082 && d > b && c == a)
    | _, _ => false

structure Plan where
  stackId : String
  servedModel : String
  blockSize : Nat
  maxAgeNs : Nat
  minSavingsNs : Nat
  paddingNs : Nat
  training : List Pair
  holdout : List Pair
  witnesses : List SlotWitness

def isDigest (value : String) : Bool :=
  value.length == 64 && value.toList.all (fun c =>
    ('0' ≤ c && c ≤ '9') || ('a' ≤ c && c ≤ 'f'))

def Probe.controlled (probe : Probe) (blockSize maxAgeNs : Nat) : Bool :=
  probe.slot < 2 && probe.targetedWorker > 0 && probe.targetedWorker == probe.responseWorker &&
    probe.rank == 0 && probe.cell.promptTokens > 0 &&
    probe.cell.deviceBlocks * blockSize == probe.cacheTokens && probe.cacheTokens ≤ probe.cell.promptTokens &&
    probe.snapshotStartedNs ≤ probe.snapshotSeenNs && probe.snapshotSeenNs ≤ probe.offeredNs &&
    probe.offeredNs - probe.snapshotStartedNs ≤ maxAgeNs && probe.firstTokenNs > 0 &&
    isDigest probe.nativeOutputSha256

def Pair.controlled (pair : Pair) (blockSize maxAgeNs : Nat) : Bool :=
  let loaded := pair.loaded
  let idle := pair.idle
  isDigest pair.promptSha256 &&
    loaded.controlled blockSize maxAgeNs && idle.controlled blockSize maxAgeNs &&
    loaded.slot != idle.slot && loaded.targetedWorker != idle.targetedWorker &&
    loaded.cell.promptTokens == idle.cell.promptTokens && loaded.cacheTokens == idle.cacheTokens &&
    loaded.cell.activeRequests > 0 && loaded.cell.activePrefillTokens > 0 &&
    idle.cell.activeRequests == 0 && idle.cell.activePrefillTokens == 0 && idle.cell.activeDecodeBlocks == 0 &&
    loaded.nativeOutputSha256 == idle.nativeOutputSha256

def balanced (pairs : List Pair) : Bool :=
  pairs.length == 4 && (pairs.filter (·.loaded.slot == 0)).length == 2 &&
    (pairs.filter (·.loaded.slot == 1)).length == 2

structure Interval where
  lowerNs : Nat
  upperNs : Nat

def Interval.contains (range : Interval) (value : Nat) : Bool :=
  range.lowerNs ≤ value && value ≤ range.upperNs

def fit (samples : List Nat) (padding : Nat) : Option Interval := do
  let smallest ← samples.min?
  let largest ← samples.max?
  return ⟨smallest - padding, largest + padding⟩

structure Profile where
  busyCell : Cell
  busy : Interval
  idleCell : Cell
  idle : Interval

def Profile.contains (profile : Profile) (pair : Pair) : Bool :=
  decide (pair.loaded.cell = profile.busyCell ∧ pair.idle.cell = profile.idleCell) &&
    profile.busy.contains pair.loaded.firstTokenNs && profile.idle.contains pair.idle.firstTokenNs

def Plan.build (plan : Plan) : Except String Profile := do
  let all := plan.training ++ plan.holdout
  unless isDigest plan.stackId && plan.servedModel.length > 0 && plan.blockSize > 0 &&
      plan.maxAgeNs > 0 && plan.minSavingsNs > 0 && decide (all.map (·.promptSha256)).Nodup &&
      balanced plan.training && balanced plan.holdout do
    throw "calibration_plan_or_split_mismatched"
  unless all.all (·.controlled plan.blockSize plan.maxAgeNs) do
    throw "calibration_pair_not_output_cache_load_or_identity_matched"
  let some first := plan.training.head?
    | throw "calibration_requires_training_pairs"
  let workerAt (slot : Nat) := if slot == first.loaded.slot
    then first.loaded.targetedWorker else first.idle.targetedWorker
  let slots := [0, 1]
  unless plan.witnesses.length == 4 && plan.witnesses.all SlotWitness.valid &&
      slots.all (fun slot =>
        (plan.witnesses.filter (fun witness =>
          witness.port == 8081 + slot && witness.targetedWorker == workerAt slot)).length == 2) do
    throw "missing_native_slot_identity"
  unless all.all (fun pair =>
      pair.loaded.targetedWorker == workerAt pair.loaded.slot &&
        pair.idle.targetedWorker == workerAt pair.idle.slot) do
    throw "worker_to_slot_mapping_changed"
  unless plan.training.all (fun pair =>
      decide (pair.loaded.cell = first.loaded.cell ∧ pair.idle.cell = first.idle.cell)) do
    throw "training_spans_multiple_load_cells"
  let some busy := fit (plan.training.map (·.loaded.firstTokenNs)) plan.paddingNs
    | throw "missing_busy_bounds"
  let some idle := fit (plan.training.map (·.idle.firstTokenNs)) plan.paddingNs
    | throw "missing_idle_bounds"
  let profile := Profile.mk first.loaded.cell busy first.idle.cell idle
  unless plan.holdout.all profile.contains do
    throw "held_out_timing_or_load_outside_training_bounds"
  unless idle.upperNs + plan.minSavingsNs < busy.lowerNs do
    throw "empirical_intervals_do_not_clear_margin"
  unless busy.upperNs < 2^64 && idle.upperNs < 2^64 && plan.maxAgeNs < 2^64 do
    throw "profile_exceeds_nanosecond_field_range"
  return profile

theorem containedIntervalPaysMargin (home peer : Interval) (margin homeTime peerTime : Nat)
    (homeContained : home.contains homeTime = true) (peerContained : peer.contains peerTime = true)
    (separated : peer.upperNs + margin < home.lowerNs) : peerTime + margin < homeTime := by
  simp [Interval.contains] at homeContained peerContained
  exact Nat.lt_of_lt_of_le (Nat.lt_of_le_of_lt (Nat.add_le_add_right peerContained.2 _) separated) homeContained.1

def profileRow (cell : Cell) (range : Interval) : Json :=
  Json.mkObj [("promptTokens", toJson cell.promptTokens), ("deviceBlocks", toJson cell.deviceBlocks),
    ("activeRequests", toJson cell.activeRequests), ("activePrefillTokens", toJson cell.activePrefillTokens),
    ("activeDecodeBlocks", toJson cell.activeDecodeBlocks), ("lowerFirstTokenNs", toJson range.lowerNs),
    ("upperFirstTokenNs", toJson range.upperNs)]

def Profile.json (profile : Profile) (plan : Plan) : Json :=
  Json.mkObj [("schemaVersion", toJson (1 : Nat)), ("kind", "dyno-lean-affinity-profile"),
    ("stackId", toJson plan.stackId), ("servedModel", toJson plan.servedModel), ("blockSize", toJson plan.blockSize),
    ("maxAgeNs", toJson plan.maxAgeNs), ("minSavingsNs", toJson plan.minSavingsNs),
    ("regions", Json.arr #[profileRow profile.busyCell profile.busy, profileRow profile.idleCell profile.idle])]

end DynamoVerification.RouteCalibration
