import DynamoVerification.Artifact

namespace DynamoVerification.AffinityEngineAncestry

open Lean Artifact

private structure Booking where
  offer : String
  instanceId : Nat
  rank : Nat
  attempt : String
  deriving FromJson

private structure Worker where
  offer : String
  instanceId : Nat
  rank : Nat
  parentAttempt : String
  declinedLive : Bool
  replacementLive : Bool
  deriving BEq, FromJson

private structure Ancestry where
  attempts : List Booking
  atWorker : Worker
  releasedAfterResponse : Bool
  deriving FromJson

private structure Router where
  bookingAncestry : Ancestry
  deriving FromJson

private structure Handoff where
  worker : Worker
  prompt : List Nat
  deriving FromJson

private structure Event where
  stage : String
  offer : String
  parentAttempt : String
  engineRequestId : String
  rank : Nat
  pid : Nat
  atNs : Nat
  scheduledTokens : Nat
  deriving FromJson

private structure Run where
  router : Router
  handoff : Handoff
  engineEvents : List Event
  completedOffer : String
  outputTokens : List Nat
  deriving FromJson

private structure Receipt where
  schemaVersion : Nat
  kind : String
  run : Run
  deriving FromJson

private def reject (reason : String) : Verdict := ⟨.rejected, reason, [], none⟩

private def checkJoin (run : Run) (active : Booking) (reason : String) (extra : List (String × Json)) : Verdict :=
  let proof := run.router.bookingAncestry
  let worker := run.handoff.worker
  match run.engineEvents with
  | [queued, issued] =>
    if active.attempt.isEmpty || !proof.releasedAfterResponse || worker != proof.atWorker ||
        worker.instanceId != active.instanceId || worker.offer.isEmpty || worker.offer != active.offer ||
        worker.rank != active.rank ||
        worker.declinedLive || !worker.replacementLive then
      reject "affinity_engine_worker_has_no_replacement_booking"
    else if queued.stage != "enqueue" || issued.stage != "issue" ||
        queued.pid == 0 || queued.pid != issued.pid || queued.atNs == 0 || queued.atNs >= issued.atNs ||
        queued.scheduledTokens != 0 || issued.scheduledTokens == 0 || issued.scheduledTokens > run.handoff.prompt.length ||
        queued.offer != worker.offer || issued.offer != worker.offer ||
        queued.rank != worker.rank || issued.rank != worker.rank || queued.engineRequestId.isEmpty ||
        queued.engineRequestId != issued.engineRequestId || run.completedOffer != worker.offer ||
        run.outputTokens.length != 2 then
      reject "affinity_engine_enqueue_issue_or_output_does_not_join"
    else if worker.parentAttempt != active.attempt || queued.parentAttempt != active.attempt ||
        issued.parentAttempt != active.attempt then
      reject "affinity_engine_received_declined_or_wrong_parent"
    else
      ⟨.accepted, reason, extra ++
        [("promptTokens", toJson run.handoff.prompt.length), ("issuedTokens", toJson issued.scheduledTokens)], none⟩
  | _ => reject "affinity_engine_expected_two_native_events"

private def replaces (declined replacement : Booking) : Bool :=
  !declined.attempt.isEmpty && declined.attempt != replacement.attempt &&
    declined.offer == replacement.offer && declined.instanceId != replacement.instanceId

private def checkRun (run : Run) : Verdict :=
  match run.router.bookingAncestry.attempts with
  | [declined, replacement] =>
    if replaces declined replacement then
      checkJoin run replacement "affinity_replacement_booking_reaches_rank_local_enqueue_and_issue" []
    else reject "affinity_engine_worker_has_no_replacement_booking"
  | _ => reject "affinity_engine_expected_two_bookings_and_two_native_events"

private structure BoundaryCase where
  offer : String
  boundaryLoads : Option (List Nat × List Nat)
  initiallySelected : Nat
  sendTarget : List Nat
  sendCount : Nat
  wireOffer : String
  originalBookingStillHeldAtResponse : Bool
  primaryResidencyUnchanged : Bool
  remainingBookings : List Nat
  boundHome : Bool
  trackerMatches : Bool
  deriving FromJson

private structure Binding where
  instanceId : Nat
  address : String
  deriving FromJson

private structure WireSend where
  offer : String
  address : String
  rank : Nat
  deriving FromJson

private structure WireReceipt where
  offer : String
  instanceId : Nat
  rank : Nat
  deriving FromJson

private structure QueueBooking where
  depth : Nat
  offer : String
  instanceId : Nat
  rank : Nat
  activeAttempt : String
  declinedLive : Bool
  replacementLive : Bool
  deriving FromJson

private structure Delivery where
  bindings : List Binding
  sends : List WireSend
  received : List WireReceipt
  deriving FromJson

private structure Pressure where
  cases : List BoundaryCase
  nativeDelivery : Delivery
  bookingAncestry : Json
  deriving FromJson

private def caughtAt (delivery : Delivery) (label : String) (binding : Binding) : Bool :=
  match delivery.sends.filter (·.offer == label), delivery.received.filter (·.offer == label) with
  | [sent], [seen] => sent.address == binding.address && seen.instanceId == binding.instanceId &&
      sent.rank == 0 && seen.rank == 0
  | _, _ => false

private def correctCase (entry : BoundaryCase) (chosen : Nat) : Bool :=
  entry.sendCount == 1 && entry.sendTarget == [chosen, 0] && entry.wireOffer == entry.offer &&
    entry.primaryResidencyUnchanged && entry.remainingBookings == [0, 0] && entry.boundHome && entry.trackerMatches

private def checkPressure (run : Run) (pressure : Pressure) (queued : QueueBooking) : Verdict :=
  let proof := run.router.bookingAncestry
  let label := run.handoff.worker.offer
  let stable := label == "busy-control"
  if !stable && label != "late-peer-busy" then reject "invalid_affinity_pressure_case"
  else match pressure.nativeDelivery.bindings, pressure.cases.filter (·.offer == label),
      pressure.cases.filter (·.offer == "next-turn"), proof.attempts.getLast? with
  | [home, peer], [entry], [next], some active =>
    let chosen := if stable then peer else home
    let bookingMatches := match proof.attempts with
      | [original] => stable && original.instanceId == peer.instanceId
      | [declined, replacement] => !stable && declined.instanceId == peer.instanceId &&
          replacement.instanceId == home.instanceId && replaces declined replacement
      | _ => false
    if home.instanceId == peer.instanceId || home.address == peer.address ||
        home.address.isEmpty || peer.address.isEmpty || !bookingMatches || active.rank != 0 ||
        queued.depth != 1 || queued.offer != label || queued.instanceId != chosen.instanceId ||
        queued.rank != 0 || queued.activeAttempt != active.attempt || queued.declinedLive || !queued.replacementLive then
      reject "affinity_pressure_booking_does_not_match_queue"
    else if entry.boundaryLoads != some ([1, 1], if stable then [1, 1] else [1, 2]) ||
        entry.initiallySelected != 2 || entry.originalBookingStillHeldAtResponse != stable ||
        !correctCase entry (if stable then 2 else 1) || !correctCase next 1 ||
        !caughtAt pressure.nativeDelivery label chosen || !caughtAt pressure.nativeDelivery "next-turn" home then
      reject "affinity_pressure_dispatch_or_home_binding_mismatch"
    else
      checkJoin run active "affinity_pressure_route_reaches_rank_local_enqueue_and_issue"
        [("selectedRole", toJson (if stable then "peer" else "home")),
         ("attemptCount", toJson proof.attempts.length)]
  | _, _, _, _ => reject "affinity_pressure_missing_worker_or_offer"

private structure EngineIdentity where
  role : String
  pid : Nat
  rank : Nat
  blockSize : Nat
  sourceSha256 : Json
  deriving BEq, FromJson

private structure EnginePair where
  home : EngineIdentity
  peer : EngineIdentity
  deriving FromJson

private structure PrefixLookup where
  engineRequestId : String
  offer : String
  pid : Nat
  cachedTokens : Nat
  blocks : List (List Nat)
  deriving FromJson

private structure Probe where
  prompt : List Nat
  engineEvents : List Event
  completedOffer : String
  outputTokens : List Nat
  prefixLookups : List PrefixLookup
  cachedOutputTokens : Nat
  deriving FromJson

private structure Probes where
  home : Probe
  peer : Probe
  deriving FromJson

private structure CacheHandoff where
  role : String
  routerBlockSize : Nat
  deriving FromJson

private structure CacheReset where
  pid : Nat
  atNs : Nat
  cleared : Bool
  events : List String
  deriving FromJson

private structure CacheRun where
  «case» : String
  handoff : CacheHandoff
  workerEngines : EnginePair
  selectedEngine : EngineIdentity
  probes : Probes
  peerReset : Option CacheReset
  prefixLookups : List PrefixLookup
  cachedOutputTokens : Nat
  deriving FromJson

private def lookupMatches (lookups : List PrefixLookup) (issued : Event)
    (cachedTokens blockSize : Nat) : Bool :=
  match lookups with
  | [lookup] =>
    match lookup.blocks with
    | [ids] => lookup.pid == issued.pid && lookup.offer == issued.offer &&
        lookup.engineRequestId == issued.engineRequestId && lookup.cachedTokens == cachedTokens &&
        ids.length * blockSize == cachedTokens && ids.eraseDups.length == ids.length
    | _ => false
  | _ => false

private def checkProbe (engine : EngineIdentity) (probe : Probe) (reference : List Nat) (reuse : Nat) : Bool :=
  match probe.engineEvents with
  | [queued, issued] =>
    probe.prompt.take reuse == reference.take reuse && probe.prompt.length == reference.length &&
      probe.prompt != reference && probe.cachedOutputTokens == reuse && probe.outputTokens.length == 2 &&
      queued.stage == "enqueue" && issued.stage == "issue" && queued.atNs < issued.atNs &&
      queued.pid == engine.pid && issued.pid == engine.pid && queued.rank == engine.rank && issued.rank == engine.rank &&
      issued.offer == probe.completedOffer && issued.offer == queued.offer &&
      issued.engineRequestId == queued.engineRequestId && issued.parentAttempt == "prefix-probe" &&
      issued.scheduledTokens + reuse == reference.length && lookupMatches probe.prefixLookups issued reuse engine.blockSize
  | _ => false

/-- Cache observations come from vLLM's scheduler and its output. Router
ancestry is checked first, so the observed reuse must belong to the live
booking and to the engine assigned to the TCP handler's registered role. -/
private def checkCache (run : Run) (cache : CacheRun) : Verdict :=
  let home := cache.workerEngines.home
  let peer := cache.workerEngines.peer
  let stale := cache.«case» == "stale-peer-cache"
  let fallback := cache.«case» == "late-peer-busy"
  let target := if fallback then home else peer
  let reuse := 2 * cache.handoff.routerBlockSize
  let prompt := run.handoff.prompt
  if (!stale && !fallback && cache.«case» != "stable-peer") ||
      run.handoff.worker.offer != (if fallback then "late-peer-busy" else "busy-control") ||
      cache.handoff.role != target.role || cache.selectedEngine != target ||
      home.role != "home" || peer.role != "peer" || home.pid == 0 || peer.pid == 0 || home.pid == peer.pid ||
      home.rank != 0 || peer.rank != 0 || cache.handoff.routerBlockSize != 16 ||
      home.blockSize != reuse || peer.blockSize != home.blockSize ||
      home.sourceSha256 != peer.sourceSha256 || prompt.length != reuse + 1 then
    reject "affinity_engine_cache_worker_does_not_match_dispatch"
  else if !checkProbe home cache.probes.home prompt reuse || !checkProbe peer cache.probes.peer prompt reuse then
    reject "affinity_engine_prefix_warm_probe_does_not_match"
  else match run.engineEvents, cache.probes.peer.engineEvents with
    | [queued, issued], [_, peerProbe] =>
      let reported := cache.cachedOutputTokens
      if issued.pid != target.pid || issued.scheduledTokens + reported != prompt.length ||
          !lookupMatches cache.prefixLookups issued reported target.blockSize then
        reject "affinity_engine_cache_lookup_does_not_match_issue_or_output"
      else match stale, cache.peerReset with
      | true, some reset =>
        if reset.cleared && reset.events == ["AllBlocksCleared"] && reset.pid == peer.pid &&
            peerProbe.atNs < reset.atNs && reset.atNs < queued.atNs && reported == 0 then
          ⟨.rejected, "affinity_engine_peer_cache_cleared_while_router_still_matched",
            [("cachedTokens", toJson reported), ("firstIssueTokens", toJson issued.scheduledTokens)], none⟩
        else reject "affinity_engine_expected_cold_peer_after_reset"
      | false, none =>
        if reported == reuse then
          ⟨.accepted, "affinity_engine_equivalent_prefix_reaches_selected_worker",
            [("cachedTokens", toJson reported), ("firstIssueTokens", toJson issued.scheduledTokens),
             ("selectedRole", toJson target.role)], none⟩
        else reject "affinity_engine_selected_worker_does_not_have_equivalent_prefix"
      | _, _ => reject "affinity_engine_unexpected_peer_reset"
    | _, _ => reject "affinity_engine_cache_capture_missing_native_events"

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error reason => invalidInput reason
  | .ok (receipt : Receipt) =>
    if receipt.schemaVersion != 1 then
      invalidInput "expected an affinity-engine-ancestry receipt"
    else if receipt.kind == "affinity-engine-ancestry" then checkRun receipt.run
    else if receipt.kind == "affinity-engine-peer-pressure" || receipt.kind == "affinity-engine-prefix-equivalence" then
      let raw : Except String (Pressure × QueueBooking) := do
        let run ← json.getObjVal? "run"
        let pressure ← run.getObjValAs? Pressure "router"
        let queued ← pressure.bookingAncestry.getObjValAs? QueueBooking "inQueue"
        return (pressure, queued)
      match raw with
      | .error reason => invalidInput reason
      | .ok (pressure, queued) =>
        let dispatch := checkPressure receipt.run pressure queued
        if receipt.kind == "affinity-engine-peer-pressure" then dispatch
        else
          match dispatch.status with
          | .accepted =>
            match json.getObjValAs? CacheRun "run" with
            | .error reason => invalidInput reason
            | .ok cache => checkCache receipt.run cache
          | _ => dispatch
    else invalidInput "expected an affinity engine ancestry or peer pressure receipt"

end DynamoVerification.AffinityEngineAncestry
