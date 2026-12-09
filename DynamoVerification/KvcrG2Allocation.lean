import DynamoVerification.Artifact

namespace DynamoVerification.KvcrG2Allocation

open Lean Artifact

structure Queues where
  full : List Nat
  swa : List Nat
  deriving DecidableEq, FromJson, ToJson

structure Shape where
  layout : List String
  before : Queues
  capacityPending : Bool
  deriving DecidableEq, FromJson, ToJson

structure Location where
  label : String
  slot : Nat
  deriving DecidableEq, FromJson, ToJson

structure Outcome where
  locations : Option (List Location)
  after : Queues
  evictions : Nat
  waiting : Bool
  deriving DecidableEq, FromJson, ToJson

private def useFullPool (label : String) : Bool := (label.splitOn ":").head? == some "full"

private def pop (label : String) (queues : Queues) : Option (Location × Queues) :=
  if useFullPool label then
    match queues.full with
    | [] => none
    | slot :: remaining => some (⟨label, slot⟩, { queues with full := remaining })
  else
    match queues.swa with
    | [] => none
    | slot :: remaining => some (⟨label, slot⟩, { queues with swa := remaining })

/-- Models the observable free-slot result. The stock allocator checks capacity
before any pop. In this immutable model a shortage discards every tentative pop.
Fixtures deliberately contain no evictable blocks. -/
private def reserve : List String → Queues → Option (List Location × Queues)
  | [], queues => some ([], queues)
  | label :: rest, queues => do
    let (loc, afterHead) ← pop label queues
    let (locs, afterTail) ← reserve rest afterHead
    return (loc :: locs, afterTail)

private def reserveSingle (label : String) (queues : Queues) : Option (List Location × Queues) :=
  (pop label queues).map fun (loc, after) => ([loc], after)

/-- The candidate's successful direct pop preserves the complete result for a
singleton, including the original part label and both remaining FIFO queues.
On a shortage the Python candidate invokes the original allocator. -/
theorem reserve_single_eq (label : String) (queues : Queues) :
    reserveSingle label queues = reserve [label] queues := by
  unfold reserveSingle
  rw [reserve]
  cases pop label queues <;> rfl

private def expected (shape : Shape) : Outcome :=
  match reserve shape.layout shape.before with
  | some (locations, after) => ⟨some locations, after, 0, false⟩
  | none => ⟨none, shape.before, 0, shape.capacityPending⟩

private def shapes : List Shape :=
  let layouts := [[], ["full"], ["full:l0"], ["swa:l1"],
    ["full:l0", "full:l1"], ["swa:l1", "full:l0"], ["swa", "swa"]]
  layouts.flatMap fun layout =>
    [[], [4], [5, 2]].flatMap fun full =>
      [[], [7], [9, 3]].flatMap fun swa =>
        [false, true].map fun pending => ⟨layout, ⟨full, swa⟩, pending⟩

def plans : Json := toJson shapes

structure Replay where
  cases : List Shape
  stock : List Outcome
  candidate : List Outcome
  deriving FromJson

def check (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (replay : Replay) =>
    if replay.cases != shapes then
      ⟨.rejected, "kvcr_g2_allocation_plan_changed", [], some 0⟩
    else if replay.stock != shapes.map expected then
      ⟨.rejected, "kvcr_g2_stock_allocation_differs", [], some 0⟩
    else if replay.candidate != shapes.map expected then
      ⟨.rejected, "kvcr_g2_candidate_allocation_differs", [], some 0⟩
    else
      ⟨.accepted, "kvcr_g2_allocation_matches", [("casesPerArm", toJson shapes.length)], some 1⟩

structure PressureAllocation where
  freeBefore : Nat
  locations : List Location
  evictions : List Nat
  waiting : Bool
  deriving DecidableEq, FromJson

structure PressureReplay where
  headroom : List PressureAllocation
  steadyEviction : List PressureAllocation
  deriving FromJson

private def expectedPressure (capacity : Nat) (index : Nat) : PressureAllocation :=
  ⟨capacity - index, [⟨"", index % capacity⟩],
    if index < capacity then [] else [index - capacity + 1], false⟩

/-- Checked fixtures issue 192 new keys in order. The free-slot run starts
with 192 slots. The other starts with 32 FIFO slots and continues until it
has evicted the oldest key 160 times. The vLLM adapter uses an empty label. -/
def checkPressure (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (record : PressureReplay) =>
    let indexes := List.range 192
    if record.headroom != indexes.map (expectedPressure 192) then
      ⟨.rejected, "kvcr_vllm_headroom_differs", [], some 0⟩
    else if record.steadyEviction != indexes.map (expectedPressure 32) then
      ⟨.rejected, "kvcr_vllm_eviction_differs", [], some 0⟩
    else
      ⟨.accepted, "kvcr_vllm_pressure_matches",
        [("checkedAllocations", toJson (384 : Nat)), ("checkedEvictions", toJson (160 : Nat))], some 1⟩

/-- After callback-driven changes have been reconciled, taking a specific
victim can clear an existing shortage in its pools. It cannot add one. -/
theorem shortageAfterTaking (required available gained : Nat) :
    available + gained < required ↔ available < required ∧ available + gained < required := by
  omega

private def poolName (label : String) : String := (label.splitOn ":").headD ""

private def countDemand (pool : String) (layout : List String) : Nat :=
  (layout.filter fun label => poolName label == pool).length

/-- A one-piece request demands exactly one slot in its parent pool,
including when that pool is already full. All other demands are zero. -/
theorem singleton_demand_eq (label pool : String) :
    countDemand pool [label] = if poolName label == pool then 1 else 0 := by
  by_cases equal : poolName label = pool <;> simp [countDemand, equal]

/-- A full refresh with an explicit insertion pass finds the same shortages
as filtering all requested pools. Free counts come from after the callback.
Victim credit is sparse and an entry absent from the map is worth zero. -/
theorem shortage_refresh_eq (pools : List String) (required free : String → Nat)
    (credit : String → Option Nat) :
    pools.foldr (fun pool shortages =>
      if free pool + (credit pool).getD 0 < required pool then pool :: shortages else shortages) [] =
    pools.filter (fun pool => decide (free pool + (credit pool).getD 0 < required pool)) := by
  induction pools with
  | nil => rfl
  | cons pool rest ih => simp only [List.foldr_cons, List.filter_cons, ih, decide_eq_true_eq]

structure GroupAllocation where
  freeFull : Nat
  freeSwa : Nat
  locations : List Location
  evictions : List Nat
  waiting : Bool
  deriving DecidableEq, FromJson

structure GroupPressureReplay where
  bare : List GroupAllocation
  named : List GroupAllocation
  mixed : List GroupAllocation
  deriving FromJson

private def expectedGroupPressure (layout : List String) (index : Nat) : GroupAllocation :=
  let capacity := 256
  let free (pool : String) := if (layout.map poolName).contains pool then capacity - index else capacity
  ⟨free "full", free "swa", layout.map fun label => ⟨label, index % capacity⟩,
    if index < capacity then [] else [index - capacity + 1], false⟩

/-- A two-pool deposit replaces the same old key in both pools. A one-pool
deposit leaves the other pool full of free slots through the whole run. -/
def checkGroupPressure (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (record : GroupPressureReplay) =>
    let indices := List.range 1024
    let profiles := [("bare", ["full"], record.bare), ("named", ["swa:l1"], record.named),
      ("mixed", ["swa:l1", "full"], record.mixed)]
    let mismatches := profiles.filterMap fun (name, layout, observed) =>
      if observed == indices.map (expectedGroupPressure layout) then none else some name
    if mismatches.isEmpty then
      ⟨.accepted, "kvcr_g2_group_pressure_matches",
        [("checkedAllocations", toJson (3072 : Nat)), ("checkedEvictions", toJson (2304 : Nat))], some 1⟩
    else
      ⟨.rejected, "kvcr_g2_group_pressure_differs", [("profiles", toJson mismatches)], some 0⟩

structure ServingHistoryEvent where
  sequence : Nat
  tier : String
  event : String
  reason : String
  keys : List String
  deriving FromJson

structure ServingPressureReplay where
  slots : Nat
  warmupThrough : Nat
  measuredThrough : Nat
  measuredStartAllocated : Nat
  measuredEndAllocated : Nat
  expectEviction : Bool
  events : List ServingHistoryEvent
  deriving FromJson

structure ServingReplayState where
  ready : Std.HashSet String := ∅
  measuredAdmissions : Nat := 0
  measuredEvictions : Nat := 0

private def servingPressure (replay : ServingPressureReplay) : Except String ServingReplayState := do
  if replay.slots == 0 || replay.warmupThrough == 0 || replay.warmupThrough >= replay.measuredThrough ||
      replay.events.length != replay.measuredThrough then
    throw "kvcr_g2_calibration_boundary"
  let mut state : ServingReplayState := {}
  let mut expected := 1
  for row in replay.events do
    if row.sequence != expected || row.keys.isEmpty then
      throw "kvcr_g2_calibration_sequence"
    expected := expected + 1
    if row.tier == "DRAM" then
      let measured := row.sequence > replay.warmupThrough
      if row.event == "ready" then
        for key in row.keys do
          if state.ready.contains key then throw "kvcr_g2_calibration_duplicate_ready"
          state := { state with ready := state.ready.insert key }
        if measured then
          state := { state with measuredAdmissions := state.measuredAdmissions + row.keys.length }
      else if row.event == "remove" then
        if row.reason != "capacity_eviction" then throw "kvcr_g2_calibration_other_removal"
        for key in row.keys do
          if !state.ready.contains key then throw "kvcr_g2_calibration_unknown_victim"
          state := { state with ready := state.ready.erase key }
        if measured then
          state := { state with measuredEvictions := state.measuredEvictions + row.keys.length }
      else if ["fill_failed", "recovered_ready"].contains row.event then
        throw "kvcr_g2_calibration_changed_workload"
    if state.ready.size > replay.slots then throw "kvcr_g2_calibration_capacity"
    if row.sequence == replay.warmupThrough && state.ready.size != replay.measuredStartAllocated then
      throw "kvcr_g2_calibration_warmup_gauge"
  if state.ready.size != replay.measuredEndAllocated || state.measuredAdmissions == 0 then
    throw "kvcr_g2_calibration_final_gauge"
  if replay.expectEviction then
    if replay.measuredStartAllocated != replay.slots || replay.measuredEndAllocated != replay.slots ||
        state.measuredEvictions < replay.slots then
      throw "kvcr_g2_calibration_insufficient_pressure"
  else if replay.measuredStartAllocated >= replay.slots || state.measuredEvictions != 0 then
    throw "kvcr_g2_calibration_headroom_missing"
  return state

/-- Reconstruct a fresh single-piece vLLM G2 pool from one worker's native
history. Pressure requires at least one pool's worth of measured capacity
evictions. The start and end inventory counts come from drained snapshots. -/
def checkServingPressure (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (replay : ServingPressureReplay) =>
    match servingPressure replay with
    | .error reason => ⟨.rejected, reason, [], some 0⟩
    | .ok state => ⟨.accepted, "kvcr_g2_serving_pressure_matches",
      [("measuredAdmissions", toJson state.measuredAdmissions), ("measuredEvictions", toJson state.measuredEvictions),
       ("events", toJson replay.events.length), ("slots", toJson replay.slots)], some 1⟩

structure ClaimOutcome where
  victimsConsidered : List Nat
  removalCallbacks : List Nat
  fetchSucceeded : Bool
  claimedSlot : Option Nat
  observedPayload : Option Nat
  incomingAdmitted : Bool
  hits : List Bool
  released : Option Bool
  retryAdmitted : Option Bool
  deriving DecidableEq, FromJson

structure ClaimReplay where
  selectedOnlyVictim : ClaimOutcome
  selectedWithAlternate : ClaimOutcome
  earlierVictimClaimedDuringLaterDecision : ClaimOutcome
  laterVictimFetchedDuringRemovalHook : ClaimOutcome
  deriving FromJson

/-- The raw claimed slot belongs to key 1. Only released claims allow its
storage to be reused. A different victim can still make the first deposit
succeed, and a rejected operation can retry after the claim is released. -/
def checkEvictionClaim (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (replay : ClaimReplay) =>
    let cases : List (String × ClaimOutcome × ClaimOutcome) := [
      ("selectedOnlyVictim", replay.selectedOnlyVictim,
        ⟨[1], [], true, some 0, some 1, false, [true, false], some true, some true⟩),
      ("selectedWithAlternate", replay.selectedWithAlternate,
        ⟨[1, 2], [2], true, some 0, some 1, true, [true, false, true], some true, none⟩),
      ("earlierVictimClaimedDuringLaterDecision", replay.earlierVictimClaimedDuringLaterDecision,
        ⟨[1, 2], [], true, some 0, some 1, false, [true, true, false], some true, some true⟩),
      ("laterVictimFetchedDuringRemovalHook", replay.laterVictimFetchedDuringRemovalHook,
        ⟨[1, 2], [1, 2], false, none, none, true, [false, false, true], none, none⟩)]
    let bytesViolations := cases.filterMap fun (name, observed, expected) =>
      if observed.claimedSlot.isSome && observed.observedPayload != expected.observedPayload then some name else none
    let releaseViolations := cases.filterMap fun (name, observed, _) =>
      if observed.fetchSucceeded && observed.released != some true then some name else none
    let mismatches := cases.filterMap fun (name, observed, expected) =>
      if observed == expected then none else some name
    if mismatches.isEmpty then
      ⟨.accepted, "kvcr_eviction_claim_lifetime_preserved", [("cases", toJson cases.length)], some 1⟩
    else
      ⟨.rejected, "kvcr_eviction_claim_lifetime_differs", [("mismatches", toJson mismatches),
        ("claimedBytesChanged", toJson bytesViolations), ("releaseFailed", toJson releaseViolations)], some 0⟩

end DynamoVerification.KvcrG2Allocation

namespace DynamoVerification.KvcrTierMetadata

open Lean Artifact

private def tiers (framework dram disk : Bool) : List String :=
  (if dram then ["DRAM"] else []) ++
  (if framework then ["FW_DRAM"] else []) ++
  (if disk then ["G3"] else [])

private def commonTiers (framework dram disk : Bool) : List String :=
  if !framework && !disk then
    if dram then ["DRAM"] else []
  else tiers framework dram disk

/-- Reusing either immutable common set preserves the original tier labels
for every combination, including a framework pin or retained disk copy. -/
theorem common_tiers_eq (framework dram disk : Bool) :
    commonTiers framework dram disk = tiers framework dram disk := by
  cases framework <;> cases dram <;> cases disk <;> rfl

structure Row where
  residentTiers : List String
  keyHex : String
  sizeBytes : Nat
  accessCount : Nat
  lastAccess : Nat
  position : Int
  deriving DecidableEq, FromJson

private def scenarios : List (Bool × Bool × Bool) :=
  [false, true].flatMap fun framework =>
    [false, true].flatMap fun dram =>
      [false, true].map fun disk => (framework, dram, disk)

private def expectedRows : List Row := scenarios.zipIdx.map fun ((framework, dram, disk), index) =>
  ⟨tiers framework dram disk, "ab", 4096 * (index + 1), index * 2, index, (index : Int) - 4⟩

def check (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok (rows : List Row) =>
    if rows == expectedRows then
      ⟨.accepted, "kvcr_policy_metadata_matches", [("states", toJson rows.length)], some 1⟩
    else
      ⟨.rejected, "kvcr_policy_metadata_differs", [], some 0⟩

end DynamoVerification.KvcrTierMetadata
