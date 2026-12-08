import DynamoVerification.HandoffReplay

namespace DynamoVerification.TierQueueRouting

inductive Tier where
  | device | host | ssd
  deriving DecidableEq, Repr

structure Request where
  modelKey : Nat
  layoutKey : Nat
  scope : Nat
  expectedBlockKeys : List Nat
  recomputeNsPerBlock : Nat

/-- Read-path availability and block keys come from the verified residency adapter. -/
structure PrefixRead where
  tier : Tier
  modelKey : Nat
  layoutKey : Nat
  scope : Nat
  workerId : Nat
  rank : Nat
  generation : Nat
  blockKeys : List Nat
  readable : Bool

structure StorageTiming where
  prefixReadNs : Nat := 0
  prefixWaitNs : Nat := 0
  decodeReadNs : Nat := 0
  decodeWaitNs : Nat := 0
  decodeLookaheadNs : Nat := 0

structure Candidate where
  workerId : Nat
  rank : Nat := 0
  generation : Nat := 0
  queueWaitNs : Nat := 0
  prefixRead : Option PrefixRead := none
  io : StorageTiming := {}

def readCompatible (request : Request) (worker : Candidate) (read : PrefixRead) : Bool :=
  read.readable && read.modelKey == request.modelKey && read.layoutKey == request.layoutKey &&
    read.scope == request.scope && read.workerId == worker.workerId && read.rank == worker.rank &&
    read.generation == worker.generation && read.blockKeys == request.expectedBlockKeys.take read.blockKeys.length

def usablePrefix (request : Request) (worker : Candidate) : Option PrefixRead :=
  worker.prefixRead.filter (readCompatible request worker)

def prefixBlocks (request : Request) (worker : Candidate) : Nat :=
  ((usablePrefix request worker).map (·.blockKeys.length)).getD 0

/-- Prefix read and its queue stay on the critical path. The decode wave has its own lead time. -/
def prefixImportNs (covered : Nat) (io : StorageTiming) : Nat :=
  if covered = 0 then 0 else io.prefixWaitNs + io.prefixReadNs

def exposedWaveNs (io : StorageTiming) : Nat :=
  io.decodeWaitNs + io.decodeReadNs - io.decodeLookaheadNs

def scoreNs (request : Request) (worker : Candidate) : Nat :=
  let covered := prefixBlocks request worker
  worker.queueWaitNs + (request.expectedBlockKeys.length - covered) * request.recomputeNsPerBlock +
    prefixImportNs covered worker.io + exposedWaveNs worker.io

theorem stalePrefixHasNoCredit (request : Request) (worker : Candidate) (read : PrefixRead)
    (present : worker.prefixRead = some read) (stale : read.generation ≠ worker.generation) :
    prefixBlocks request worker = 0 := by
  simp [prefixBlocks, usablePrefix, present, Option.filter, readCompatible, stale]

theorem storageReadAndWaitCannotLowerScore (request : Request) (worker : Candidate) (slower : StorageTiming)
    (prefixWait : worker.io.prefixWaitNs ≤ slower.prefixWaitNs)
    (prefixRead : worker.io.prefixReadNs ≤ slower.prefixReadNs)
    (decodeWait : worker.io.decodeWaitNs ≤ slower.decodeWaitNs)
    (decodeRead : worker.io.decodeReadNs ≤ slower.decodeReadNs)
    (sameLookahead : worker.io.decodeLookaheadNs = slower.decodeLookaheadNs) :
    scoreNs request worker ≤ scoreNs request { worker with io := slower } := by
  have samePrefix : prefixBlocks request { worker with io := slower } = prefixBlocks request worker := by
    rfl
  have prefixMono : prefixImportNs (prefixBlocks request worker) worker.io ≤
      prefixImportNs (prefixBlocks request worker) slower := by
    simp only [prefixImportNs]
    split
    · exact Nat.le_refl _
    · exact Nat.add_le_add prefixWait prefixRead
  have decodeMono : exposedWaveNs worker.io ≤ exposedWaveNs slower := by
    simp only [exposedWaveNs, sameLookahead]
    exact Nat.sub_le_sub_right (Nat.add_le_add decodeWait decodeRead) _
  simp only [scoreNs, samePrefix]
  exact Nat.add_le_add (Nat.add_le_add_left prefixMono _) decodeMono

/-- Selection only ranks candidates. Decode uses the existing current-attempt launch gate. -/
theorem acceptedLaunchStillRequiresVerifiedPrefix (request : Request) (state next : HandoffReplay.State)
    (attempt : Nat) (slot : HandoffReplay.Reservation)
    (accepted : HandoffReplay.launch request.expectedBlockKeys.length state attempt slot = some next) :
    state.current = some attempt ∧ HandoffReplay.ready request.expectedBlockKeys.length slot :=
  HandoffReplay.launchRequiresCurrentPrefix request.expectedBlockKeys.length state next attempt slot accepted

private def chooseBy (cost : Candidate → Nat) (a b : Candidate) : Nat :=
  if cost b < cost a then b.workerId else a.workerId

private def deviceBlocks (request : Request) (worker : Candidate) : Nat :=
  match usablePrefix request worker with
  | some read => if read.tier = .device then read.blockKeys.length else 0
  | none => 0

/-- The two-tier fixture holds active counts equal, so the load gate never fires. -/
private def twoTierEqualLoad (request : Request) (a b : Candidate) : Nat :=
  let blocks := request.expectedBlockKeys.length
  let overlap := max (deviceBlocks request a) (deviceBlocks request b)
  if overlap * 10000000 > blocks * 3999999 then
    chooseBy (fun worker => blocks - deviceBlocks request worker) a b
  else a.workerId

/-- With all other inputs equal, fixed additive credit uses weights 1, 0.75 and 0.25. -/
private def fixedTierCost (request : Request) (worker : Candidate) : Nat :=
  let credit := match usablePrefix request worker with
    | none => 0
    | some read => read.blockKeys.length * (match read.tier with | .device => 4 | .host => 3 | .ssd => 1)
  4 * request.expectedBlockKeys.length - credit

private def request : Request := ⟨1, 2, 3, List.range 100, 40000⟩

private def candidate (id blocks : Nat) (tier : Tier) (io : StorageTiming := {}) : Candidate :=
  { workerId := id, prefixRead := some ⟨tier, request.modelKey, request.layoutKey, request.scope, id, 0, 0,
                                     request.expectedBlockKeys.take blocks, true⟩, io }

private def hostA := candidate 1 40 .device
private def hostB := candidate 2 100 .host { prefixReadNs := 1050000 }
private def ssdA := candidate 1 20 .device
private def ssdB := candidate 2 100 .ssd { prefixReadNs := 1500000, decodeReadNs := 800000, decodeLookaheadNs := 1200000 }

private def fixture : List (String × Candidate × Candidate) :=
  [("host-clear", hostA, hostB),
   ("host-queued", hostA, { hostB with io.prefixWaitNs := 3000000 }),
   ("ssd-read-hidden", ssdA, ssdB),
   ("ssd-read-exposed", ssdA, { ssdB with io.decodeWaitNs := 2400000 })]

/-- Each result gives both synthetic nanosecond costs and the three selected worker IDs. -/
def fixtureResults : List (String × Nat × Nat × Nat × Nat × Nat) :=
  fixture.map fun (label, a, b) =>
    (label, scoreNs request a, scoreNs request b, twoTierEqualLoad request a b,
     chooseBy (fixedTierCost request) a b, chooseBy (scoreNs request) a b)

example : fixtureResults =
    [("host-clear", 2400000, 1050000, 1, 2, 2),
     ("host-queued", 2400000, 4050000, 1, 2, 1),
     ("ssd-read-hidden", 3200000, 1500000, 1, 2, 2),
     ("ssd-read-exposed", 3200000, 3500000, 1, 2, 1)] := by decide

example : scoreNs request { hostB with generation := 1 } = 4000000 := by decide

#eval fixtureResults

end DynamoVerification.TierQueueRouting
