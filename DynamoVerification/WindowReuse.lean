import Lean.Data.Json

namespace DynamoVerification.WindowReuse

open Lean

structure Page where
  device : Bool
  host : Bool
  deriving FromJson

private structure PrefixScan where
  endTokens : Nat := 0
  contiguousTokens : Nat := 0
  bestTokens : Nat := 0

/-- At each page boundary, require a complete trailing window or the entire shorter prefix. -/
def reusableTokens (pages : List Page) (pageTokens windowTokens : Nat) (allowHost : Bool) : Nat :=
  let scan := pages.foldl (init := ({} : PrefixScan)) fun prior page =>
    let endpoint := prior.endTokens + pageTokens
    let contiguous := if page.device || (allowHost && page.host) then prior.contiguousTokens + pageTokens else 0
    let best := if min endpoint windowTokens ≤ contiguous then endpoint else prior.bestTokens
    ⟨endpoint, contiguous, best⟩
  scan.bestTokens

structure Boundaries where
  deviceTokens : Nat
  includingHostTokens : Nat
  deriving BEq, FromJson, ToJson

def boundaries (pages : List Page) (pageTokens windowTokens : Nat) : Boundaries :=
  ⟨reusableTokens pages pageTokens windowTokens false, reusableTokens pages pageTokens windowTokens true⟩

structure WorkerRank where
  workerId : Nat
  rank : Nat
  deriving BEq, FromJson

structure Observation where
  worker : WorkerRank
  offerId : String
  prefixDigest : String
  cacheGeneration : String
  probeStartedNs : Nat
  replyReceivedNs : Nat
  pages : List Page
  reported : Boundaries
  deriving FromJson

structure Probe where
  worker : WorkerRank
  cacheGeneration : String
  indexedFullTokens : Nat
  observation : Option Observation
  deriving FromJson

structure Opportunity where
  offerId : String
  prefixDigest : String
  promptTokens : Nat
  decisionNs : Nat
  home : Probe
  peer : Probe
  shadowWorker : WorkerRank
  deriving FromJson

structure Setup where
  pageTokens : Nat
  windowTokens : Nat
  maxAgeNs : Nat

def Probe.agrees (probe : Probe) (setup : Setup) (promptTokens : Nat) : Bool :=
  !probe.cacheGeneration.isEmpty && probe.indexedFullTokens ≤ promptTokens &&
    probe.observation.all (fun observed =>
      observed.pages.length * setup.pageTokens == probe.indexedFullTokens &&
        boundaries observed.pages setup.pageTokens setup.windowTokens == observed.reported)

def Probe.current (probe : Probe) (offer : Opportunity) (maxAgeNs : Nat) : Option Boundaries := do
  let observed ← probe.observation
  if observed.worker == probe.worker && observed.offerId == offer.offerId &&
      observed.prefixDigest == offer.prefixDigest && observed.cacheGeneration == probe.cacheGeneration &&
      observed.probeStartedNs ≤ observed.replyReceivedNs && observed.replyReceivedNs ≤ offer.decisionNs &&
      offer.decisionNs - observed.probeStartedNs ≤ maxAgeNs then
    some observed.reported
  else none

/-- A shadow comparison isolates device reuse. Host loads require a separate cost measurement. -/
def Opportunity.preferPeer (offer : Opportunity) (maxAgeNs : Nat) : Bool :=
  offer.home.indexedFullTokens == offer.peer.indexedFullTokens &&
  match offer.home.current offer maxAgeNs, offer.peer.current offer maxAgeNs with
  | some home, some peer => home.deviceTokens == home.includingHostTokens &&
      peer.deviceTokens == peer.includingHostTokens && home.deviceTokens < peer.deviceTokens
  | _, _ => false

def Opportunity.valid (offer : Opportunity) (setup : Setup) : Bool :=
  !offer.offerId.isEmpty && !offer.prefixDigest.isEmpty && offer.promptTokens > 0 &&
    offer.home.worker != offer.peer.worker && offer.home.agrees setup offer.promptTokens &&
    offer.peer.agrees setup offer.promptTokens &&
    offer.shadowWorker == (if offer.preferPeer setup.maxAgeNs then offer.peer.worker else offer.home.worker)

theorem missingPeerObservationKeepsHome (offer : Opportunity) (maxAgeNs : Nat)
    (missing : offer.peer.observation = none) : offer.preferPeer maxAgeNs = false := by
  have absent : offer.peer.current offer maxAgeNs = none := by simp [Probe.current, missing]
  cases home : offer.home.current offer maxAgeNs <;> simp [Opportunity.preferPeer, absent, home]

theorem olderPeerGenerationKeepsHome (offer : Opportunity) (observed : Observation) (maxAgeNs : Nat)
    (peer : offer.peer.observation = some observed)
    (changed : observed.cacheGeneration ≠ offer.peer.cacheGeneration) :
    offer.preferPeer maxAgeNs = false := by
  have stale : offer.peer.current offer maxAgeNs = none := by
    simp [Probe.current, peer, changed]
  cases home : offer.home.current offer maxAgeNs <;> simp [Opportunity.preferPeer, stale, home]

end DynamoVerification.WindowReuse
