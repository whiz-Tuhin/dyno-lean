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

def Replay.fencePasses (row : Replay) (fence : Fence) : Bool :=
  fence.sameRouter && fence.bookingPresent && fence.bookingRequestKey == row.route.requestKey &&
    fence.bookingWorker == row.route.alternative.worker && fence.bookingRank == row.route.alternative.rank &&
    row.lookupStartedNs ≤ row.route.nowNs && row.route.nowNs ≤ fence.checkedNs &&
    fence.checkedNs - row.lookupStartedNs ≤ row.route.maxAgeNs &&
    fence.homeLoad == row.homeLoad && fence.peerActiveRequests == 1 &&
    fence.homeCacheVersion == row.homeCacheVersion && fence.peerCacheVersion == row.peerCacheVersion

def Replay.reason (row : Replay) (waitBound : Option Nat) : String :=
  if !row.returning then "first_turn"
  else if row.route.explicitlyPinned then "pinned"
  else if !row.homeCachedTokens.any (fun cached => 0 < cached && cached ≤ row.promptTokens &&
      row.peerCachedTokens == some cached) then "unequal_or_unverified_warm_cache"
  else if row.peerLoad.activeRequests != 0 then "peer_busy"
  else if row.homeLoad.activeRequests == 0 then "home_idle"
  else if !row.route.shouldOverride row.homeCost row.peerCost then "cost_guard_declined"
  else if row.fence.isNone then "missing_send_observation"
  else if !row.fence.any row.fencePasses then "send_fence_declined"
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

def Cohort.assess (cohort : Cohort) : List (String × Json) :=
  let tail := frozenTail cohort.stock
  let checks := cohort.stock.map fun outcome =>
    if !tail.contains outcome.offerId then (outcome.ttft, "outside_frozen_tail", 0)
    else match cohort.observations.find? (·.offerId == outcome.offerId) with
      | none => (outcome.ttft, "missing_route_observation", 0)
      | some row =>
        let wait := row.exposedQueueNs.filter fun ns => outcome.ttft.any (ns ≤ ·)
        let reason := row.reason wait
        let removed := if reason == "eligible" then wait.getD 0 else 0
        (outcome.ttft.map (· - removed), reason, removed)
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

end DynamoVerification.AffinityTail
