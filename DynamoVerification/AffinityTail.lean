import Lean.Data.Json
import DynamoVerification.SessionRouting

namespace DynamoVerification.AffinityTail

open Lean SessionRouting

structure Offered where
  offerId : String
  scheduledNs : Nat
  deriving BEq, FromJson

structure Outcome extends Offered where
  firstTokenNs : Option Nat
  deriving FromJson

def Outcome.ttft (row : Outcome) : Option Nat :=
  row.firstTokenNs.map (· - row.scheduledNs)

def Outcome.valid (row : Outcome) : Bool :=
  row.firstTokenNs.all (row.scheduledNs ≤ ·)

structure Load where
  activeRequests : Nat
  prefillTokens : Nat
  decodeBlocks : Nat
  deriving BEq, FromJson

structure Fence where
  checkedNs : Nat
  sameRouter : Bool
  bookingRequestKey : Nat
  bookingWorker : Nat
  bookingRank : Nat
  bookingPresent : Bool
  homeLoad : Load
  peerActiveRequests : Nat
  homeCacheVersion : Nat
  peerCacheVersion : Nat
  deriving FromJson

structure StockBooking where
  offerId : String
  serverRequestId : String
  requestKey : Nat
  worker : Nat
  rank : Nat
  parentAttempt : String
  deriving FromJson

structure EngineIdentity where
  offer : String
  worker : Nat
  rank : Nat
  parentAttempt : String
  engineRequestId : String
  pid : Nat
  clockDomain : String
  deriving BEq, FromJson

structure EngineQueueEvent extends EngineIdentity where
  stage : String
  atNs : Nat
  scheduledTokens : Nat
  deriving FromJson

structure EngineReuse extends EngineIdentity where
  atNs : Nat
  cachedTokens : Nat
  deriving FromJson

structure NativeQueue where
  booking : StockBooking
  enqueue : EngineQueueEvent
  firstIssue : EngineQueueEvent
  reuse : EngineReuse
  deriving FromJson

structure Replay where
  offerId : String
  returning : Bool
  promptTokens : Nat
  homeCachedTokens : Option Nat
  peerCachedTokens : Option Nat
  route : Decision
  homeCost : Option Observation
  peerCost : Option Observation
  lookupStartedNs : Nat
  homeLoad : Load
  peerLoad : Load
  homeCacheVersion : Nat
  peerCacheVersion : Nat
  fence : Option Fence
  exposedQueueNs : Option Nat
  nativeQueue : Option NativeQueue

/-- The stock engine interval uses its own clock. Client TTFT independently
bounds the duration, so no absolute times are subtracted across these clocks. -/
def Replay.nativeQueueDuration (row : Replay) (capture : NativeQueue) : Option Nat :=
  let booking := capture.booking
  let queued := capture.enqueue
  let issued := capture.firstIssue
  let reuse := capture.reuse
  let identity := queued.toEngineIdentity
  if booking.offerId == row.offerId && booking.requestKey == row.route.requestKey &&
      booking.worker == row.route.preferred.worker && booking.rank == row.route.preferred.rank &&
      !booking.serverRequestId.isEmpty && !booking.parentAttempt.isEmpty &&
      identity.offer == booking.serverRequestId && identity.parentAttempt == booking.parentAttempt &&
      identity.worker == booking.worker && identity.rank == booking.rank && identity.pid != 0 &&
      !identity.engineRequestId.isEmpty && !identity.clockDomain.isEmpty &&
      identity == issued.toEngineIdentity && identity == reuse.toEngineIdentity &&
      queued.stage == "enqueue" && issued.stage == "issue" && queued.scheduledTokens == 0 &&
      0 < issued.scheduledTokens && issued.scheduledTokens ≤ row.promptTokens &&
      0 < queued.atNs && queued.atNs ≤ reuse.atNs && reuse.atNs ≤ issued.atNs && queued.atNs < issued.atNs &&
      0 < reuse.cachedTokens && some reuse.cachedTokens == row.homeCachedTokens then
    some (issued.atNs - queued.atNs)
  else none

def Replay.fencePasses (row : Replay) (fence : Fence) : Bool :=
  fence.sameRouter && fence.bookingPresent && fence.bookingRequestKey == row.route.requestKey &&
    fence.bookingWorker == row.route.alternative.worker && fence.bookingRank == row.route.alternative.rank &&
    row.lookupStartedNs ≤ row.route.nowNs && row.route.nowNs ≤ fence.checkedNs &&
    fence.checkedNs - row.lookupStartedNs ≤ row.route.maxAgeNs &&
    fence.homeLoad == row.homeLoad && fence.peerActiveRequests == 1 &&
    fence.homeCacheVersion == row.homeCacheVersion && fence.peerCacheVersion == row.peerCacheVersion

def Replay.reason (row : Replay) (waitBound : Option Nat) (queueDecline : Option String := none) : String :=
  if !row.returning then "first_turn"
  else if row.route.explicitlyPinned then "pinned"
  else if !row.homeCachedTokens.any (fun cached => 0 < cached && cached ≤ row.promptTokens &&
      row.peerCachedTokens == some cached) then "unequal_or_unverified_warm_cache"
  else if row.peerLoad.activeRequests != 0 then "peer_busy"
  else if row.homeLoad.activeRequests == 0 then "home_idle"
  else if !row.route.shouldOverride row.homeCost row.peerCost then "cost_guard_declined"
  else if row.fence.isNone then "missing_send_observation"
  else if !row.fence.any row.fencePasses then "send_fence_declined"
  else if let some refusal := queueDecline then refusal
  else if !(waitBound.any (0 < ·)) then "unmeasured_or_zero_queue"
  else "eligible"

private def slower (a b : Outcome) : Bool :=
  match a.ttft, b.ttft with
  | none, some _ => true
  | some _, none => false
  | some aNs, some bNs => aNs > bNs || (aNs == bNs && a.offerId ≤ b.offerId)
  | none, none => a.offerId ≤ b.offerId

/-- Missing first tokens rank after every observed one. Resolve ties before examining replay rows. -/
def frozenTail (stock : List Outcome) : List String :=
  ((stock.mergeSort slower).take ((stock.length + 9) / 10)).map (·.offerId)

def p90 (ttft : List (Option Nat)) : Option Nat := do
  let sorted := ttft.mergeSort fun a b =>
    match a, b with
    | some a, some b => a ≤ b
    | some _, none | none, none => true
    | none, some _ => false
  let row ← sorted[(90 * sorted.length + 99) / 100 - 1]?
  row

structure Cohort where
  offers : List Offered
  stock : List Outcome
  repeatStock : List Outcome
  observations : List Replay

def Cohort.valid (cohort : Cohort) : Bool :=
  cohort.offers.length ≥ 10 && cohort.offers.all (fun row => !row.offerId.isEmpty) &&
    decide ((cohort.offers.map (·.offerId)).Nodup) &&
    cohort.stock.map (·.toOffered) == cohort.offers && cohort.repeatStock.map (·.toOffered) == cohort.offers &&
    cohort.stock.all Outcome.valid && cohort.repeatStock.all Outcome.valid &&
    decide ((cohort.observations.map (·.offerId)).Nodup) &&
    decide ((cohort.observations.map (·.route.requestKey)).Nodup) &&
    cohort.observations.all (fun row => cohort.offers.any (fun offer => offer.offerId == row.offerId))

def Cohort.nativeQueueDistinct (cohort : Cohort) : Bool :=
  let queues := cohort.observations.filterMap (·.nativeQueue)
  decide ((queues.map (·.booking.serverRequestId)).Nodup) &&
    decide ((queues.map (fun queue => (queue.enqueue.clockDomain, queue.enqueue.engineRequestId))).Nodup)

def Cohort.assess (cohort : Cohort) (requireNativeQueue : Bool := false) : List (String × Json) :=
  let tail := frozenTail cohort.stock
  let checks := cohort.stock.map fun outcome =>
    if !requireNativeQueue && !tail.contains outcome.offerId then (outcome.ttft, "outside_frozen_tail", 0)
    else match cohort.observations.find? (·.offerId == outcome.offerId) with
      | none => (outcome.ttft, "missing_route_observation", 0)
      | some row =>
        let nativeDuration := row.nativeQueue.bind row.nativeQueueDuration
        let source := if requireNativeQueue then nativeDuration else row.exposedQueueNs
        let decline :=
          if !requireNativeQueue then none
          else if row.nativeQueue.isNone then some "missing_native_queue_evidence"
          else if nativeDuration.isNone then some "native_queue_evidence_does_not_join"
          else none
        let wait := source.filter fun ns => outcome.ttft.any (ns ≤ ·)
        let reason := row.reason wait decline
        let removed := if reason == "eligible" then wait.getD 0 else 0
        -- Native queue time bounds exposed work. A predicted move can only
        -- take credit up to its conservatively estimated route savings.
        let credit := if requireNativeQueue then
          match row.homeCost, row.peerCost with
          | some home, some peer => min removed (home.lowerNs - peer.upperNs)
          | _, _ => 0
        else removed
        (outcome.ttft.map (· - credit), reason, credit)
  let baseline := p90 (cohort.stock.map (·.ttft))
  let repeatStock := p90 (cohort.repeatStock.map (·.ttft))
  let adjusted := p90 (checks.map (·.1))
  let drift := baseline.bind fun a => repeatStock.map fun b => (Int.ofNat a - Int.ofNat b).natAbs
  let headroom := baseline.bind fun a => adjusted.map (a - ·)
  let worthwhile := headroom.any fun gain => drift.any (· < gain)
  let reasons := ((checks.map (·.2.1)).eraseDups).map fun reason =>
    (reason, toJson (checks.countP fun row => row.2.1 == reason))
  [("offered", toJson cohort.offers.length), ("frozenTailOfferIds", toJson tail),
   ("missingStockFirstTokens", toJson (cohort.stock.countP (·.firstTokenNs.isNone))),
   ("missingRepeatFirstTokens", toJson (cohort.repeatStock.countP (·.firstTokenNs.isNone))),
   ("reasonCounts", Json.mkObj reasons), ("stockP90Ns", toJson baseline), ("repeatStockP90Ns", toJson repeatStock),
   ("optimisticP90Ns", toJson adjusted), ("stockAaMovementNs", toJson drift),
   ("optimisticHeadroomNs", toJson headroom), ("optimisticHeadroomExceedsAa", toJson worthwhile)]

structure WorkerRank where
  worker_id : Nat
  dp_rank : Nat
  deriving BEq, FromJson

structure StockLoad where
  activeRequests : Nat
  activePrefillTokens : Nat
  activeDecodeBlocks : Nat
  deriving FromJson

structure CacheState where
  load : StockLoad
  deviceBlocks : Nat
  rankCacheVersion : Nat
  workerCacheVersion : Nat
  deriving FromJson

structure StockObservation where
  requestId : String
  routeAttempt : Nat
  promptTokens : Nat
  status : String
  home : Option WorkerRank
  peer : Option WorkerRank
  homeLoad : Option StockLoad
  peerLoad : Option StockLoad
  homeCache : Option CacheState
  peerCache : Option CacheState
  equalWarmPrefix : Option Bool
  blockSize : Option Nat
  observationNs : Option Nat
  deriving FromJson

private def observedPair (a : Option α) (b : Option β) : Option (α × β) := do
  return (← a, ← b)

def StockObservation.hasRanks (row : StockObservation) : Bool :=
  (observedPair row.home row.peer).any fun (a, b) => a.worker_id != b.worker_id && a.dp_rank == b.dp_rank

def StockObservation.hasCachePair (row : StockObservation) : Bool :=
  row.equalWarmPrefix.isSome && row.observationNs.isSome &&
  (observedPair row.homeCache row.peerCache).any (fun (home, peer) =>
    row.blockSize.any (fun size => 0 < size &&
      home.deviceBlocks * size ≤ row.promptTokens && peer.deviceBlocks * size ≤ row.promptTokens) &&
    (row.equalWarmPrefix != some true || (0 < home.deviceBlocks && home.deviceBlocks == peer.deviceBlocks)))

/-- This is an admission opportunity. It says nothing about cost or the send-time booking. -/
def StockObservation.warmIdlePeer (row : StockObservation) : Bool :=
  row.status == "cache_pair_sampled" && row.equalWarmPrefix == some true &&
  (observedPair row.homeCache row.peerCache).any (fun (home, peer) =>
    home.load.activeRequests > 0 && peer.load.activeRequests == 0)

def StockObservation.valid (row : StockObservation) : Bool :=
  let noCache := row.homeCache.isNone && row.peerCache.isNone && row.equalWarmPrefix.isNone &&
    row.blockSize.isNone && row.observationNs.isNone
  let noLoad := row.homeLoad.isNone && row.peerLoad.isNone
  let initial := observedPair row.homeLoad row.peerLoad
  !row.requestId.isEmpty && row.promptTokens > 0 &&
  match row.status with
  | "no_retained_binding" | "unknown_home_rank" | "unsupported_request" | "worker_set_changed" | "rank_unavailable" =>
    row.home.isNone && row.peer.isNone && noLoad && noCache
  | "load_unavailable" => row.routeAttempt == 0 && row.hasRanks && noLoad && noCache
  | "peer_busy" => row.routeAttempt == 0 && row.hasRanks && noCache && initial.any (fun (_, peer) =>
      peer.activeRequests > 0)
  | "home_idle" => row.routeAttempt == 0 && row.hasRanks && noCache && initial.any (fun (home, peer) =>
      home.activeRequests == 0 && peer.activeRequests == 0)
  | "cache_pair_sampled" | "cache_observation_unavailable" =>
    row.routeAttempt == 0 && row.hasRanks && initial.any (fun (home, peer) =>
      home.activeRequests > 0 && peer.activeRequests == 0) &&
    (if row.status == "cache_pair_sampled" then row.hasCachePair else noCache)
  | _ => false

def stockObservationsValid (observations : List StockObservation) : Bool :=
  !observations.isEmpty && decide ((observations.map (·.requestId)).Nodup) && observations.all StockObservation.valid

end DynamoVerification.AffinityTail
