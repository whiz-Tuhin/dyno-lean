import DynamoVerification.Artifact
import DynamoVerification.NativePeerOverlap

namespace DynamoVerification.NativeConsumer

open Lean Artifact

structure Sample where
  transfer : NativePeerOverlap.Trial
  hostOriginBracketNs : Nat
  hostReadStartNs : Nat
  hostReadReturnNs : Nat
  hostIssueDoneNs : Nat
  predecessorNs : Nat
  consumerBeforeNs : Nat
  consumerDoneNs : Nat
  consumerSums : List Nat
  deriving FromJson

private def guardNs : Nat := 100_000

def Sample.valid (expectedSums : List Nat) (s : Sample) : Bool :=
  s.transfer.valid && s.transfer.cpuNs.getD 0 > 0 && s.consumerSums == expectedSums &&
    s.hostOriginBracketNs ≤ s.hostReadStartNs &&
    s.hostReadStartNs + s.transfer.elapsedNs ≤ s.hostReadReturnNs &&
    s.hostReadReturnNs ≤ s.hostIssueDoneNs &&
    s.predecessorNs ≤ s.consumerBeforeNs && s.consumerBeforeNs < s.consumerDoneNs &&
    s.hostReadReturnNs ≤ s.hostOriginBracketNs + s.consumerBeforeNs + guardNs

def Sample.gateObserved (gated : Bool) (s : Sample) : Bool :=
  if gated then s.hostIssueDoneNs + guardNs ≤ s.predecessorNs
  else s.hostOriginBracketNs + s.predecessorNs + guardNs ≤ s.hostReadReturnNs

def Sample.consumerAfterPredecessorNs (s : Sample) : Nat := s.consumerDoneNs - s.predecessorNs

theorem deviceDifferenceSplits (a b : Sample)
    (ha : a.predecessorNs ≤ a.consumerDoneNs) (hb : b.predecessorNs ≤ b.consumerDoneNs) :
    (a.consumerDoneNs : Int) - b.consumerDoneNs =
      ((a.predecessorNs : Int) - b.predecessorNs) +
        ((a.consumerAfterPredecessorNs : Int) - b.consumerAfterPredecessorNs) := by
  simp [Sample.consumerAfterPredecessorNs]
  omega

structure Round where
  control : List Sample
  pairs : List (List Sample)
  deriving FromJson

structure Block where
  peerOrder : List Nat
  rounds : List Round
  deriving FromJson

structure Cell where
  bytesPerPeer : Nat
  gated : Bool
  blocks : List Block
  deriving FromJson

private def follows (sums : List Nat) (modes : List String) (samples : List Sample) : Bool :=
  samples.map (·.transfer.mode) == modes && samples.all (Sample.valid sums)

private def Block.valid (reverse : Bool) (block : Block) : Bool :=
  let order := if reverse then [2, 1] else [1, 2]
  let sums := order.map fun peer => 64 * (if peer == 1 then 41 else 73)
  let modes := if reverse then ["overlap", "serial"] else ["serial", "overlap"]
  block.peerOrder == order && block.rounds.length == 3 && block.rounds.all fun round =>
    follows sums ["serial", "serial"] round.control &&
      match round.pairs with
      | [first, second] => follows sums modes first && follows sums modes.reverse second
      | _ => false

def Cell.valid (cell : Cell) : Bool :=
  match cell.blocks with
  | [forward, reverse] => forward.valid false && reverse.valid true
  | _ => false

private def signedDelta (metric : Sample → Nat) (pair : List Sample) : Int :=
  match pair with
  | [first, second] =>
    let value := (metric first : Int) - metric second
    if first.transfer.mode == "overlap" then -value else value
  | _ => 0

private def medianDelta (metric : Sample → Nat) (pairs : List (List Sample)) : Int :=
  (pairs.map (signedDelta metric)).mergeSort[pairs.length / 2]?.getD 0

private def maxDrift (metric : Sample → Nat) (controls : List (List Sample)) : Nat :=
  controls.foldl (fun drift pair => max drift (signedDelta metric pair).natAbs) 0

structure Contrast where
  peerOrder : List Nat
  firstMode : Option String
  readGainNs : Int
  readReturnGainNs : Int
  consumerBeforeGainNs : Int
  consumerGainNs : Int
  predecessorGainNs : Int
  consumerAfterPredecessorGainNs : Int
  deriving ToJson

def summarize (cell : Cell) : Json :=
  let controls := cell.blocks.flatMap fun block => block.rounds.map (·.control)
  let readTime := fun (s : Sample) => s.transfer.elapsedNs
  let readDrift := maxDrift readTime controls
  let doneDrift := maxDrift (·.consumerDoneNs) controls
  let tailDrift := maxDrift Sample.consumerAfterPredecessorNs controls
  let groups : List Contrast := cell.blocks.flatMap fun block => [0, 1].map fun position =>
    let pairs := block.rounds.filterMap fun row => row.pairs[position]?
    { peerOrder := block.peerOrder,
      firstMode := (pairs.head?.bind List.head?).map (·.transfer.mode),
      readGainNs := medianDelta readTime pairs,
      readReturnGainNs := medianDelta (·.hostReadReturnNs) pairs,
      consumerBeforeGainNs := medianDelta (·.consumerBeforeNs) pairs,
      consumerGainNs := medianDelta (·.consumerDoneNs) pairs,
      predecessorGainNs := medianDelta (·.predecessorNs) pairs,
      consumerAfterPredecessorGainNs := medianDelta Sample.consumerAfterPredecessorNs pairs }
  let samples := controls.flatten ++ cell.blocks.flatMap fun block =>
    block.rounds.flatMap fun round => round.pairs.flatten
  let observed := samples.countP (Sample.gateObserved cell.gated)
  let gatesVerified := observed == samples.length
  let readImproved := groups.all fun group => group.readGainNs > Int.ofNat (max guardNs readDrift)
  let consumerImproved := groups.all fun group => group.consumerGainNs > Int.ofNat (max guardNs doneDrift)
  let unchangedTail := groups.all fun group =>
    group.consumerAfterPredecessorGainNs.natAbs ≤ max guardNs tailDrift &&
      group.consumerGainNs.natAbs ≤ max doneDrift (group.predecessorGainNs.natAbs + guardNs)
  Json.mkObj [("bytesPerPeer", toJson cell.bytesPerPeer), ("gated", toJson cell.gated),
    ("trials", toJson samples.length), ("gateProvenTrials", toJson observed),
    ("maxSerialReadDriftNs", toJson readDrift), ("maxSerialConsumerDriftNs", toJson doneDrift),
    ("maxSerialTailDriftNs", toJson tailDrift), ("contrasts", toJson groups),
    ("readGainBeyondDrift", toJson readImproved),
    ("openStreamCarryThrough", toJson (!cell.gated && gatesVerified && readImproved && consumerImproved)),
    ("gainMaskedByPredecessor", toJson (cell.gated && gatesVerified && readImproved && unchangedTail))]

structure Capture where
  kind : String
  schemaVersion : Nat
  regionsPerPeer : Nat
  pollUs : Nat
  predecessorCycles : Nat
  cells : List Cell
  deriving FromJson

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error error => invalidInput error
  | .ok (capture : Capture) =>
    if capture.kind != "glm-nixl-native-consumer" || capture.schemaVersion != 1 then
      invalidInput "Expected the native GPU consumer capture"
    else if capture.regionsPerPeer != 64 || capture.pollUs != 200 || capture.predecessorCycles != 800000000 ||
        capture.cells.map (fun c => (c.bytesPerPeer, c.gated)) !=
          [(2^28, false), (2^28, true), (2^30, true), (2^30, false)] then
      ⟨.rejected, "The consumer experiment controls or offered cells changed", [], none⟩
    else if let some cell := capture.cells.findIdx? (fun c => !c.valid) then
      ⟨.rejected, "Native GPU consumer read order, byte sums or event timing differed",
        [("cellOrdinal", toJson cell)], none⟩
    else
      ⟨.accepted, "native_gpu_consumer_pairs_checked",
        [("timingGuardNs", toJson guardNs), ("cells", toJson (capture.cells.map summarize))], none⟩

end DynamoVerification.NativeConsumer
