import DynamoVerification.DecodeWaitAudit
import DynamoVerification.PrefillPoolTiming

namespace DynamoVerification.ServingTraceTail

open Lean

structure Stages where
  serverTtftNs : Nat
  prefillGenerateNs : Nat
  decodeGenerateNs : Nat
  decodeAdmissionNs : Nat
  prefillAdmissionNs : Option Nat := none
  deriving FromJson

structure ReportedPrompt where
  tokens : Nat
  cacheReadTokens : Nat
  deriving FromJson

private def ReportedPrompt.eligibleForPeerOverlap (prompt : ReportedPrompt) : Bool :=
  prompt.tokens ≥ 65536 && 2 * prompt.cacheReadTokens ≥ prompt.tokens

structure Row where
  clientTtftNs : Nat
  stages : Option Stages
  reportedPrompt : Option ReportedPrompt := none
  prefillNative : Option (List PrefillPoolTiming.Row) := none
  deriving FromJson

def Row.valid (row : Row) : Bool :=
  row.clientTtftNs > 0 &&
    row.reportedPrompt.all (fun usage => 0 < usage.tokens && usage.cacheReadTokens ≤ usage.tokens) &&
    row.prefillNative.all (fun ranks =>
      ranks.map (·.rank) == [some 0, some 1, some 2, some 3] && row.stages.any fun s =>
        ranks.all fun rank => rank.valid && rank.peerReads.isSome &&
          rank.forwardNs - rank.queuedNs ≤ s.prefillGenerateNs) &&
    row.stages.all fun s =>
    let total := s.prefillGenerateNs + s.decodeGenerateNs + s.decodeAdmissionNs +
      s.prefillAdmissionNs.getD 0
    0 < s.prefillGenerateNs && 0 < s.decodeGenerateNs &&
      total ≤ s.serverTtftNs && total ≤ row.clientTtftNs

private def percentile (p : Nat) (sorted : List Nat) : Option Nat :=
  sorted[(p * sorted.length + 99) / 100 - 1]?

private def p90 (values : List Nat) : Option Nat :=
  percentile 90 values.mergeSort

structure WireFrame where
  response : Json
  tokenIds : Option (List Nat) := none
  deriving FromJson

def checkedWireTokens (stock diagnostic : List WireFrame) (expected : List Nat) : Bool :=
  !expected.isEmpty && !stock.isEmpty && stock.all (·.tokenIds.isNone) &&
    stock.map (·.response) == diagnostic.map (·.response) &&
    diagnostic.flatMap (fun frame => frame.tokenIds.getD []) == expected

structure BeforeReceivePost where
  activatedNs : Nat
  admittedNs : Nat
  releasedNs : Nat
  peerOpenNs : Nat
  earlyFenceNs : Option Nat := none
  deriving FromJson

def BeforeReceivePost.valid (row : BeforeReceivePost) (received posted : Nat) : Bool :=
  received ≤ row.activatedNs && row.activatedNs ≤ row.admittedNs &&
    row.admittedNs ≤ row.releasedNs && row.releasedNs ≤ row.peerOpenNs && row.peerOpenNs ≤ posted &&
    row.earlyFenceNs.all (fun ready => row.admittedNs ≤ ready && ready ≤ row.releasedNs)

structure ReceivePollBracket where
  fetchReturnedNs : Nat
  firstPollBeforeNs : Nat
  lastPendingBeforeNs : Option Nat
  completedPollBeforeNs : Nat
  completedPollAfterNs : Nat
  polls : Nat
  deriving FromJson

def ReceivePollBracket.valid (row : ReceivePollBracket) (posted ready : Nat) : Bool :=
  posted ≤ row.fetchReturnedNs && row.fetchReturnedNs ≤ row.firstPollBeforeNs &&
    row.firstPollBeforeNs ≤ row.completedPollBeforeNs &&
    row.completedPollBeforeNs ≤ row.completedPollAfterNs && row.completedPollAfterNs ≤ ready &&
    match row.lastPendingBeforeNs with
    | none => row.polls == 1 && row.firstPollBeforeNs == row.completedPollBeforeNs
    | some pending => 1 < row.polls && row.firstPollBeforeNs ≤ pending && pending ≤ row.completedPollBeforeNs

def ReceivePollBracket.readyLower (row : ReceivePollBracket) (posted : Nat) : Nat :=
  (row.lastPendingBeforeNs.getD posted) - posted

theorem receivePollBracketOrdered (row : ReceivePollBracket) (posted ready : Nat)
    (valid : row.valid posted ready) : row.readyLower posted ≤ row.completedPollAfterNs - posted := by
  cases pending : row.lastPendingBeforeNs with
  | none => simp [ReceivePollBracket.readyLower, pending]
  | some _ =>
    simp [ReceivePollBracket.valid, pending] at valid
    unfold ReceivePollBracket.readyLower
    simp only [pending, Option.getD_some]
    omega

structure ReceiveStages where
  postedNs : Nat
  localCompleteNs : Nat
  publishedNs : Nat
  pickedNs : Nat
  localReadyNs : Option Nat := none
  beforePost : Option BeforeReceivePost := none
  pollBracket : Option ReceivePollBracket := none
  deriving FromJson

def ReceiveStages.valid (row : ReceiveStages) (received imported : Nat) : Bool :=
  received ≤ row.postedNs && row.postedNs ≤ row.localCompleteNs &&
    row.localCompleteNs ≤ row.publishedNs && row.publishedNs ≤ row.pickedNs && row.pickedNs ≤ imported &&
    row.localReadyNs.all (fun ready => row.postedNs ≤ ready && ready ≤ row.localCompleteNs) &&
    row.beforePost.all (·.valid received row.postedNs) &&
    row.pollBracket.all (fun bracket => row.localReadyNs.any (bracket.valid row.postedNs))

structure FirstTokenFormatter where
  inputNs : Nat
  doneNs : Nat
  laterEngineUpdates : Nat
  deriving FromJson

def FirstTokenFormatter.valid (row : FirstTokenFormatter) (first produced : Nat) : Bool :=
  (if row.laterEngineUpdates == 0 then row.inputNs == first else first ≤ row.inputNs) &&
    row.inputNs ≤ row.doneNs && row.doneNs ≤ produced

structure FirstTokenTransferQueue where
  queuedNs : Nat
  mergedNs : Option Nat := none
  selectiveEligible : Option Bool := none
  deriving FromJson

structure FirstTokenGatherOwner where
  world : Nat
  rootOrdinal : Nat
  rootIteration : Nat
  contributors : List Nat
  deriving FromJson

structure FirstTokenRankStamp where
  clock : String
  mergedNs : Nat
  startNs : Nat
  deriving FromJson

structure FirstTokenResponseGather where
  preparedNs : Nat
  startNs : Nat
  doneNs : Nat
  rank : Nat
  iteration : Nat
  mode : String
  transferQueue : Option FirstTokenTransferQueue := none
  producerOrdinal : Option Nat := none
  uniqueOwner : Option FirstTokenGatherOwner := none
  rankWaitNs : Option (List Nat) := none
  observedRankWaitNs : Option (List (Option Nat)) := none
  rankGatherStamps : Option (List FirstTokenRankStamp) := none
  deriving FromJson

def FirstTokenResponseGather.valid (row : FirstTokenResponseGather) (imported result : Nat) : Bool :=
  ["local", "tp-gather", "all-gather"].contains row.mode && imported ≤ row.preparedNs &&
    row.preparedNs ≤ row.startNs && row.startNs ≤ row.doneNs && row.doneNs ≤ result &&
    row.producerOrdinal.all (fun ordinal => 0 < ordinal && row.mode == "tp-gather") &&
    row.uniqueOwner.all (fun owner => owner.world == 32 && row.rank < owner.world &&
      row.producerOrdinal == some owner.rootOrdinal && row.iteration == owner.rootIteration && owner.contributors == [row.rank]) &&
    row.rankWaitNs.all (fun waits => row.uniqueOwner.isSome && waits.length == 32 &&
      (row.transferQueue.bind (·.mergedNs)).any (fun merged => waits[row.rank]? == some (row.startNs - merged))) &&
    row.observedRankWaitNs.all (fun waits => row.rankWaitNs.isNone && row.uniqueOwner.isSome &&
      waits.length == 32 && waits.any (·.isSome) && waits.any (·.isNone) &&
      (row.transferQueue.bind (·.mergedNs)).any (fun merged =>
        (waits[row.rank]?.join).all (· == row.startNs - merged))) &&
    row.rankGatherStamps.all (fun stamps => stamps.length == 32 && row.rankWaitNs.any (fun waits =>
      (stamps.zip waits).all (fun (stamp, wait) => !stamp.clock.isEmpty && 0 < stamp.mergedNs &&
        stamp.mergedNs ≤ stamp.startNs && stamp.startNs - stamp.mergedNs == wait)) &&
      (stamps[row.rank]?).any (fun stamp => stamp.startNs == row.startNs &&
        (row.transferQueue.bind (·.mergedNs)) == some stamp.mergedNs)) &&
    row.transferQueue.all (fun q => row.preparedNs ≤ q.queuedNs && q.queuedNs ≤ row.startNs &&
      q.mergedNs.all (fun merged => row.mode == "tp-gather" && q.queuedNs ≤ merged && merged ≤ row.startNs) &&
      (q.selectiveEligible.isNone || q.mergedNs.isSome))

/-- The prefill and decode durations are measured on separate, internally bound clocks. -/
structure FirstTokenChain where
  offerId : String
  traceId : String
  internalRequestId : String
  prefillSpanId : String
  decodeSpanId : String
  contextId : String
  tokenIds : List Nat
  prefillClock : String
  decodeClock : String
  prefillResultNs : Nat
  prefillHandoffNs : Nat
  decodeReceiveNs : Nat
  decodeImportNs : Nat
  engineResultNs : Nat
  rpcYieldNs : Nat
  receiveStages : Option ReceiveStages := none
  formatter : Option FirstTokenFormatter := none
  responseGather : Option FirstTokenResponseGather := none
  deriving FromJson

def FirstTokenChain.valid (row : FirstTokenChain) : Bool :=
  [row.offerId, row.traceId, row.internalRequestId, row.prefillSpanId, row.decodeSpanId,
   row.contextId, row.prefillClock, row.decodeClock].all (fun name => !name.isEmpty) &&
    row.prefillSpanId != row.decodeSpanId && row.tokenIds.length == 7 &&
    row.tokenIds.head?.any (fun token => row.tokenIds.all (· == token)) &&
    0 < row.prefillResultNs && row.prefillResultNs ≤ row.prefillHandoffNs &&
    0 < row.decodeReceiveNs && row.decodeReceiveNs ≤ row.decodeImportNs &&
    row.decodeImportNs ≤ row.engineResultNs && row.engineResultNs ≤ row.rpcYieldNs &&
    row.receiveStages.all (·.valid row.decodeReceiveNs row.decodeImportNs) &&
    row.formatter.all (·.valid row.engineResultNs row.rpcYieldNs) &&
    row.responseGather.all (fun gather => gather.valid row.decodeImportNs row.engineResultNs &&
      gather.rankGatherStamps.all (fun stamps => stamps[gather.rank]?.any (·.clock == row.decodeClock)))

theorem splitReceiveStages {received posted localReady published picked imported : Nat}
    (a : received ≤ posted) (b : posted ≤ localReady) (c : localReady ≤ published)
    (d : published ≤ picked) (e : picked ≤ imported) :
    (posted - received) + (localReady - posted) + (published - localReady) +
      (picked - published) + (imported - picked) = imported - received := by omega

theorem splitBeforeReceivePost {received activated admitted released peerOpen posted : Nat}
    (a : received ≤ activated) (b : activated ≤ admitted) (c : admitted ≤ released)
    (d : released ≤ peerOpen) (e : peerOpen ≤ posted) :
    (activated - received) + (admitted - activated) + (released - admitted) +
      (peerOpen - released) + (posted - peerOpen) = posted - received := by omega

/-- Splitting the decoder-local delay does not double-count its elapsed time. -/
theorem splitImportToRpc {imported result yielded : Nat}
    (importBeforeResult : imported ≤ result) (resultBeforeYield : result ≤ yielded) :
    (result - imported) + (yielded - result) = yielded - imported := by omega

theorem splitFirstResultToRpc {first input done yielded : Nat}
    (available : first ≤ input) (formatted : input ≤ done) (emitted : done ≤ yielded) :
    (input - first) + (done - input) + (yielded - done) = yielded - first := by omega

theorem postFormatterAdvanceLeImportToYield {imported done yielded : Nat}
    (ordered : imported ≤ done) : yielded - done ≤ yielded - imported := by omega

def firstTokenQueueWord (batchSize : Nat) (mayPrepare : Bool) : Nat :=
  2 * batchSize + if mayPrepare then 1 else 0

theorem firstTokenQueueWord_roundTrip (batchSize : Nat) (mayPrepare : Bool) :
    (firstTokenQueueWord batchSize mayPrepare / 2, firstTokenQueueWord batchSize mayPrepare % 2 == 1) =
      (batchSize, mayPrepare) := by
  cases mayPrepare <;> simp [firstTokenQueueWord] <;> omega

structure FirstTokenQueueVoteCase where
  name : String
  batchSizes : List Nat
  mayPrepare : List Bool
  responsePrepared : List Bool
  controlWords : List Nat
  nativeReady : List (Bool × Bool)
  candidateReady : List (Bool × Bool)
  earlyGatherByRank : List Bool
  earlyResponses : List Bool
  lateResponses : List Bool
  deriving FromJson

def FirstTokenQueueVoteCase.valid (row : FirstTokenQueueVoteCase) (world maxBatch : Nat) : Bool :=
  let queue := row.batchSizes.all (· > 0)
  let gather := queue && row.mayPrepare.any id
  !row.name.isEmpty && row.batchSizes.length == world && row.mayPrepare.length == world &&
    row.responsePrepared.length == world && row.batchSizes.all (· ≤ maxBatch) &&
    row.responsePrepared.all (fun ready => !ready || queue) &&
    row.controlWords == List.zipWith firstTokenQueueWord row.batchSizes row.mayPrepare &&
    row.nativeReady == row.batchSizes.map (fun size => (queue, decide (size > 0))) &&
    row.candidateReady == row.nativeReady && row.earlyGatherByRank == List.replicate world gather &&
    row.earlyResponses == row.responsePrepared.map (fun ready => ready && gather) &&
    row.lateResponses == row.responsePrepared.map (fun ready => ready && !gather)

structure FirstTokenFlushResponse where
  request : Nat
  sequence : Nat
  firstToken : Bool := false
  terminal : Bool := false
  deriving FromJson, BEq

structure FirstTokenFlushRank where
  pending : List FirstTokenFlushResponse
  normal : List FirstTokenFlushResponse
  terminations : List Nat
  stockCalls : List (List FirstTokenFlushResponse)
  candidateCalls : List (List FirstTokenFlushResponse)
  stockEarlyCleanup : List Nat
  stockLateCleanup : List Nat
  candidateEarlyCleanup : List Nat
  candidateLateCleanup : List Nat
  deriving FromJson

def FirstTokenFlushRank.movable (row : FirstTokenFlushRank) (response : FirstTokenFlushResponse) : Bool :=
  response.firstToken && !response.terminal && !row.terminations.contains response.request &&
    row.pending.countP (fun item => item.request == response.request) == 1

def FirstTokenFlushRank.valid (row : FirstTokenFlushRank) (authorized : Bool) : Bool :=
  let expectedStock := row.pending ++ row.normal
  let expectedCandidate := if authorized then
    [row.pending.filter row.movable, row.pending.filter (fun item => !row.movable item) ++ row.normal]
    else [expectedStock]
  row.stockCalls == [expectedStock] && row.candidateCalls == expectedCandidate &&
    row.stockEarlyCleanup.isEmpty && row.stockLateCleanup == row.terminations &&
    row.candidateEarlyCleanup.isEmpty && row.candidateLateCleanup == row.terminations

structure FirstTokenFlushCase where
  name : String
  authorized : Bool
  ranks : List FirstTokenFlushRank
  stockDelivered : List (List FirstTokenFlushResponse)
  candidateDelivered : List (List FirstTokenFlushResponse)
  deriving FromJson

def FirstTokenFlushCase.valid (row : FirstTokenFlushCase) (world : Nat) : Bool :=
  let requests := row.ranks.flatMap fun rank =>
    ((rank.pending ++ rank.normal).map (·.request) ++ rank.terminations).eraseDups
  let stock := row.ranks.flatMap (fun rank => rank.stockCalls.flatten)
  let gather := fun index => row.ranks.flatMap (fun rank => rank.candidateCalls[index]?.getD [])
  let candidate := if row.authorized then [gather 0, gather 1] else [gather 0]
  !row.name.isEmpty && row.ranks.length == world && requests.Nodup &&
    row.ranks.all (fun rank => rank.valid row.authorized) &&
    row.stockDelivered == [stock] && row.candidateDelivered == candidate &&
    requests.all (fun id => stock.filter (fun item => item.request == id) ==
      candidate.flatten.filter (fun item => item.request == id))

theorem splitImportToEngineResult {imported prepared start done result : Nat}
    (prep : imported ≤ prepared) (queued : prepared ≤ start) (gathered : start ≤ done) (ready : done ≤ result) :
    (prepared - imported) + (start - prepared) + (done - start) + (result - done) = result - imported := by omega

def firstTokenChainSummary (rows : List FirstTokenChain) : List (String × Json) :=
  let formatter := rows.filterMap fun row => row.formatter.map fun stages => (row, stages)
  let gather := rows.filterMap fun row => row.responseGather.map fun stages => (row, stages)
  let observed := rows.filterMap fun row => row.receiveStages.map fun stage => (row, stage)
  let observedLocalReady := observed.filterMap fun (_, stage) => stage.localReadyNs.map fun ready => (stage, ready)
  let observedBeforePost := observed.filterMap fun (row, stage) =>
    stage.beforePost.map fun phases => (row, stage, phases)
  let observedPolls := observed.filterMap fun (row, stage) =>
    stage.pollBracket.map fun bracket => (row, stage, bracket)
  let earlyFences := observedBeforePost.filterMap fun (row, _, phases) => phases.earlyFenceNs.map fun _ => row.offerId
  [("joinedOffers", toJson rows.length),
   ("prefillResultToHandoffP90Ns", toJson (p90 (rows.map fun r => r.prefillHandoffNs - r.prefillResultNs))),
   ("decodeReceiveToImportP90Ns", toJson (p90 (rows.map fun r => r.decodeImportNs - r.decodeReceiveNs))),
   ("decodeImportToResultP90Ns", toJson (p90 (rows.map fun r => r.engineResultNs - r.decodeImportNs))),
   ("engineResultToRpcYieldP90Ns", toJson (p90 (rows.map fun r => r.rpcYieldNs - r.engineResultNs)))] ++
    (if formatter.isEmpty then [] else
      [("offersWithFormatterBoundary", toJson formatter.length),
       ("formatterWaitForEngineUpdateP90Ns", toJson (p90 (formatter.map fun (r, f) => f.inputNs - r.engineResultNs))),
       ("formatterCallP90Ns", toJson (p90 (formatter.map fun (_, f) => f.doneNs - f.inputNs))),
       ("formatterDoneToRpcYieldP90Ns", toJson (p90 (formatter.map fun (r, f) => r.rpcYieldNs - f.doneNs)))]) ++
    (if gather.isEmpty then [] else
      [("offersWithJoinedResponseGather", toJson gather.length),
       ("importToResponsePreparationP90Ns", toJson (p90 (gather.map fun (r, g) => g.preparedNs - r.decodeImportNs))),
       ("responsePreparationToGatherP90Ns", toJson (p90 (gather.map fun (_, g) => g.startNs - g.preparedNs))),
       ("responseGatherP90Ns", toJson (p90 (gather.map fun (_, g) => g.doneNs - g.startNs))),
       ("responseGatherToEngineResultP90Ns", toJson (p90 (gather.map fun (r, g) => r.engineResultNs - g.doneNs)))]) ++
    if observed.isEmpty then [] else
    [("receiveStageOffers", toJson observed.length),
     ("receiveToPostP90Ns", toJson (p90 (observed.map fun (r, s) => s.postedNs - r.decodeReceiveNs))),
     ("postToLocalCompletionP90Ns", toJson (p90 (observed.map fun (_, s) => s.localCompleteNs - s.postedNs))),
     ("localCompletionToPublicationP90Ns", toJson (p90 (observed.map fun (_, s) => s.publishedNs - s.localCompleteNs))),
     ("publicationToSchedulerPickupP90Ns", toJson (p90 (observed.map fun (_, s) => s.pickedNs - s.publishedNs))),
     ("schedulerPickupToImportP90Ns", toJson (p90 (observed.map fun (r, s) => r.decodeImportNs - s.pickedNs))),
     ("receiveStageIntervalsNs", toJson (observed.map fun (r, s) => Json.mkObj [
       ("offerId", toJson r.offerId), ("receiveToPost", toJson (s.postedNs - r.decodeReceiveNs)),
       ("postToLocalReady", toJson (s.localReadyNs.map (· - s.postedNs))),
       ("localReadyToSuccessfulWait", toJson (s.localReadyNs.map (s.localCompleteNs - ·))),
       ("successfulWaitToPublication", toJson (s.publishedNs - s.localCompleteNs)),
       ("publicationToPickup", toJson (s.pickedNs - s.publishedNs)),
       ("pickupToImport", toJson (r.decodeImportNs - s.pickedNs))]))] ++
    (if observedLocalReady.isEmpty then [] else
      [("localReadyStageOffers", toJson observedLocalReady.length),
       ("postToLocalReadyP90Ns", toJson (p90 (observedLocalReady.map fun (s, ready) => ready - s.postedNs))),
       ("localReadyToSuccessfulWaitP90Ns", toJson (p90 (observedLocalReady.map fun (s, ready) => s.localCompleteNs - ready)))]) ++
    (if observedBeforePost.isEmpty then [] else
      [("beforePostOffers", toJson observedBeforePost.length),
       ("beforePostIntervalsNs", toJson (observedBeforePost.map fun (row, stage, phases) => Json.mkObj [
         ("offerId", toJson row.offerId),
         ("receiveToActivation", toJson (phases.activatedNs - row.decodeReceiveNs)),
         ("activationToAdmission", toJson (phases.admittedNs - phases.activatedNs)),
         ("admissionToRelease", toJson (phases.releasedNs - phases.admittedNs)),
         ("releaseToPeerOpen", toJson (phases.peerOpenNs - phases.releasedNs)),
         ("peerOpenToPost", toJson (stage.postedNs - phases.peerOpenNs))]))]) ++
    (if observedPolls.isEmpty then [] else
      [("receivePollBracketOffers", toJson observedPolls.length),
       ("receivePollBracketsNs", toJson (observedPolls.map fun (row, stage, bracket) => Json.mkObj [
         ("offerId", toJson row.offerId), ("polls", toJson bracket.polls),
         ("fetchCallNs", toJson (bracket.fetchReturnedNs - stage.postedNs)),
         ("fetchReturnToFirstPollNs", toJson (bracket.firstPollBeforeNs - bracket.fetchReturnedNs)),
         ("readinessLowerNs", toJson (bracket.readyLower stage.postedNs)),
         ("readinessUpperNs", toJson (bracket.completedPollAfterNs - stage.postedNs)),
         ("positivePollToLocalReadyNs", toJson (stage.localReadyNs.map (· - bracket.completedPollAfterNs)))]))]) ++
    if earlyFences.isEmpty then [] else [("earlyFenceOfferIds", toJson earlyFences)]

structure IdleBatchArm where
  firstTokenP90Ns : Nat
  responseP90Ns : Nat
  maxIdleFetch : Nat
  deriving FromJson

def IdleBatchArm.valid (row : IdleBatchArm) : Bool :=
  row.firstTokenP90Ns > 0 && row.firstTokenP90Ns ≤ row.responseP90Ns &&
    1 ≤ row.maxIdleFetch && row.maxIdleFetch ≤ 4

structure IdleBatchPair where
  load : String
  order : List String
  stock : IdleBatchArm
  idle4 : IdleBatchArm
  deriving FromJson

def IdleBatchPair.passes (pair : IdleBatchPair) : Bool :=
  pair.idle4.responseP90Ns ≤ pair.stock.responseP90Ns + 15000000 &&
    if pair.load == "burst" then pair.stock.maxIdleFetch < pair.idle4.maxIdleFetch &&
      pair.idle4.firstTokenP90Ns + 25000000 ≤ pair.stock.firstTokenP90Ns
    else pair.idle4.firstTokenP90Ns ≤ pair.stock.firstTokenP90Ns + 10000000

def idleBatchPlanValid (pairs : List IdleBatchPair) : Bool :=
  pairs.map (·.load) == ["serial", "burst", "burst", "serial", "burst", "serial", "serial", "burst"] &&
    (pairs.zipIdx).all fun (pair, position) =>
      pair.stock.valid && pair.idle4.valid && pair.order ==
        if position % 2 == 0 then ["stock", "idle4"] else ["idle4", "stock"]

structure EarlyReceiveTrialArm where
  firstTokenP90Ns : Nat
  responseP90Ns : Nat
  admissionToReleaseP90Ns : Nat
  checkedEarlyFences : Nat
  pendingBeforeForward : Nat
  deriving FromJson

def EarlyReceiveTrialArm.valid (row : EarlyReceiveTrialArm) : Bool :=
  row.firstTokenP90Ns > 0 && row.firstTokenP90Ns ≤ row.responseP90Ns &&
    row.checkedEarlyFences ≤ row.pendingBeforeForward && row.pendingBeforeForward ≤ 4

structure EarlyReceiveTrialPair where
  load : String
  order : List String
  stock : EarlyReceiveTrialArm
  early : EarlyReceiveTrialArm
  deriving FromJson

def EarlyReceiveTrialPair.passes (pair : EarlyReceiveTrialPair) : Bool :=
  pair.early.responseP90Ns ≤ pair.stock.responseP90Ns + 15000000 &&
    if pair.load == "burst" then
      pair.early.checkedEarlyFences > 0 &&
      pair.early.admissionToReleaseP90Ns + 25000000 ≤ pair.stock.admissionToReleaseP90Ns &&
      pair.early.firstTokenP90Ns + 25000000 ≤ pair.stock.firstTokenP90Ns
    else pair.early.firstTokenP90Ns ≤ pair.stock.firstTokenP90Ns + 10000000

def earlyReceiveTrialPlanValid (pairs : List EarlyReceiveTrialPair) : Bool :=
  pairs.map (·.load) == ["serial", "burst", "burst", "serial", "burst", "serial", "serial", "burst"] &&
    (pairs.zipIdx).all fun (pair, position) =>
      pair.stock.valid && pair.early.valid && pair.stock.checkedEarlyFences == 0 && pair.order ==
        if position % 2 == 0 then ["stock", "early"] else ["early", "stock"]

structure AdpForwardRank where
  rank : Nat
  clock : String
  startedNs : Nat
  passEndedNs : Nat
  rows : Nat
  realRows : Nat
  deriving FromJson

structure AdpForwardPass where
  iteration : Nat
  ranks : List AdpForwardRank
  deriving FromJson

def AdpForwardPass.valid (pass : AdpForwardPass) (world : Nat) (clock : String) : Bool :=
  pass.ranks.map (·.rank) == List.range world &&
    pass.ranks.all (fun row => row.clock == clock && row.startedNs < row.passEndedNs &&
      0 < row.rows && row.realRows ≤ row.rows)

def AdpForwardPass.paddingOnly (pass : AdpForwardPass) : Bool :=
  pass.ranks.all (·.realRows == 0)

theorem paddingOnlyPreservesRealWork (pass : AdpForwardPass)
    (rank : AdpForwardRank) (member : rank ∈ pass.ranks) (realWork : rank.realRows > 0) :
    pass.paddingOnly = false := by
  cases flag : pass.paddingOnly with
  | false => rfl
  | true =>
    have allZero := List.all_eq_true.mp (show pass.ranks.all (·.realRows == 0) = true from flag)
    have zero := beq_iff_eq.mp (allZero rank member)
    omega

structure AdpElisionRank where
  rows : Nat
  realRows : Nat
  encoderRows : Nat
  hasPendingDummy : Bool
  scheduledPendingDummy : Bool
  pendingGeneration : Bool
  preparedDummy : Bool
  previousBatch : Bool
  deriving FromJson

def AdpElisionRank.valid (rank : AdpElisionRank) : Bool :=
  rank.realRows ≤ rank.rows && (!rank.scheduledPendingDummy || rank.hasPendingDummy) &&
    (!rank.preparedDummy || rank.hasPendingDummy) && (!rank.scheduledPendingDummy || rank.realRows < rank.rows) &&
    (!rank.pendingGeneration || rank.scheduledPendingDummy)

def AdpElisionRank.canElide (rank : AdpElisionRank) : Bool :=
  rank.rows == 1 && rank.realRows == 0 && rank.encoderRows == 0 && rank.pendingGeneration &&
    !rank.preparedDummy && !rank.previousBatch

def adpCanElide (enabled : Bool) (ranks : List AdpElisionRank) : Bool :=
  enabled && !ranks.isEmpty && ranks.all (·.canElide)

theorem adpElisionLeavesRealOrCarriedWork (enabled : Bool) (ranks : List AdpElisionRank) (rank : AdpElisionRank)
    (member : rank ∈ ranks) (work : 0 < rank.realRows ∨ 0 < rank.encoderRows ∨ rank.previousBatch = true) :
    adpCanElide enabled ranks = false := by
  cases result : adpCanElide enabled ranks with
  | false => rfl
  | true =>
    have allRanks : ranks.all (·.canElide) = true := by
      simp only [adpCanElide, Bool.and_eq_true] at result
      exact result.2
    have safe := List.all_eq_true.mp allRanks rank member
    simp [AdpElisionRank.canElide] at safe
    rcases work with real | encoder | prior
    · omega
    · omega
    · simp_all

structure AdpElisionObservation where
  canQueue : Bool
  localHasBatch : Bool
  pendingCleared : Bool
  removedDummy : Bool
  freedPrimary : Nat
  freedDraft : Nat
  freedSpeculative : Nat
  fullTeardown : Nat
  deriving FromJson

structure AdpElisionCase where
  name : String
  enabled : Bool
  ranks : List AdpElisionRank
  observed : List AdpElisionObservation
  world : Option Nat := none
  collectiveInput : Option (List (List Int)) := none
  deriving FromJson

def AdpElisionCase.valid (row : AdpElisionCase) : Bool :=
  let skip := adpCanElide row.enabled row.ranks
  let queue := !skip && row.ranks.all (0 < ·.rows)
  let world := row.world.getD 2
  let input := row.ranks.zipIdx.map fun (rank, index) =>
    [if rank.canElide then (if index == 0 && row.enabled then (-2 : Int) else -1) else Int.ofNat rank.rows]
  let shapeMatches := if world == 16 then row.collectiveInput == some input else row.collectiveInput.isNone
  !row.name.isEmpty && (world == 2 || world == 16) && row.ranks.length == world &&
    row.ranks.length == row.observed.length && shapeMatches &&
    row.ranks.all (·.valid) && (row.ranks.zip row.observed).all fun (rank, observation) =>
      let removeDummy := !queue && rank.hasPendingDummy
      let freeIndividualPools := removeDummy && !rank.preparedDummy
      observation.canQueue == queue && observation.localHasBatch == (!skip && 0 < rank.rows) &&
        observation.pendingCleared && observation.removedDummy == removeDummy &&
        observation.freedPrimary == freeIndividualPools.toNat && observation.freedDraft == freeIndividualPools.toNat &&
        observation.freedSpeculative == freeIndividualPools.toNat &&
        observation.fullTeardown == (removeDummy && rank.preparedDummy).toNat

def AdpForwardPass.startNs (pass : AdpForwardPass) : Nat :=
  pass.ranks.foldl (fun latest row => max latest row.startedNs) 0

def AdpForwardPass.endNs (pass : AdpForwardPass) : Nat :=
  (pass.ranks.map (·.passEndedNs)).min?.getD 0

structure AdpIntakeOffer where
  offerId : String
  clock : String
  load : String
  receivedNs : Nat
  activatedNs : Nat
  deriving FromJson

def AdpIntakeOffer.valid (offer : AdpIntakeOffer) (clock : String) : Bool :=
  !offer.offerId.isEmpty && offer.clock == clock && (offer.load == "serial" || offer.load == "burst") &&
    offer.receivedNs ≤ offer.activatedNs

def adpPaddingTraceValid (clock : String) (world : Nat) (passes : List AdpForwardPass)
    (offers : List AdpIntakeOffer) : Bool :=
  !clock.isEmpty && world > 1 && !passes.isEmpty && !offers.isEmpty &&
    passes.all (fun pass => pass.valid world clock) && offers.all (·.valid clock) &&
    (offers.map (·.offerId)).eraseDups.length == offers.length &&
    (passes.zip passes.tail).all (fun (a, b) => a.iteration < b.iteration &&
      (a.ranks.zip b.ranks).all (fun (previous, next) => previous.passEndedNs ≤ next.startedNs))

def adpPaddingTraceSummary (passes : List AdpForwardPass) (offers : List AdpIntakeOffer) : List (String × Json) :=
  let padding := passes.filter (·.paddingOnly)
  let overlap := fun (offer : AdpIntakeOffer) (pass : AdpForwardPass) =>
    min offer.activatedNs pass.endNs - max offer.receivedNs pass.startNs
  [("matchedForwardPasses", toJson passes.length), ("paddingOnlyPasses", toJson padding.length),
   ("offers", toJson (offers.map fun offer => Json.mkObj [
     ("offerId", toJson offer.offerId), ("load", toJson offer.load),
     ("receiveToActivationNs", toJson (offer.activatedNs - offer.receivedNs)),
     ("paddingOnlyOverlapNs", toJson ((padding.map (overlap offer)).sum)),
     ("anyForwardOverlapNs", toJson ((passes.map (overlap offer)).sum))]))]

structure AdpElisionTrialRank where
  rank : Nat
  clock : String
  timeNs : Nat
  state : AdpElisionRank
  skipped : Bool
  forward : Option AdpForwardRank
  deriving FromJson

structure AdpElisionTrialVote where
  iteration : Nat
  ranks : List AdpElisionTrialRank
  deriving FromJson

def AdpElisionTrialVote.valid (vote : AdpElisionTrialVote) (clock : String) (skip : Bool) : Bool :=
  vote.ranks.map (·.rank) == [0, 1] && vote.ranks.all fun rank =>
    rank.clock == clock && rank.state.valid && rank.state.canElide && rank.skipped == skip &&
      if skip then rank.forward.isNone else rank.forward.any fun forward =>
        forward.rank == rank.rank && forward.clock == clock && forward.rows == 1 && forward.realRows == 0 &&
          rank.timeNs ≤ forward.startedNs && forward.startedNs < forward.passEndedNs

def AdpElisionTrialVote.overlaps (vote : AdpElisionTrialVote) (offer : AdpIntakeOffer) : Bool :=
  let votedAt := vote.ranks.foldl (fun time rank => max time rank.timeNs) 0
  let forwards := vote.ranks.filterMap (·.forward)
  if forwards.isEmpty then
    offer.receivedNs ≤ votedAt && votedAt < offer.activatedNs
  else
    let pass : AdpForwardPass := ⟨vote.iteration, forwards⟩
    max offer.receivedNs pass.startNs < min offer.activatedNs pass.endNs

structure AdpElisionTrialArm where
  firstTokenP90Ns : Nat
  responseP90Ns : Nat
  clock : String
  intake : List AdpIntakeOffer
  votes : List AdpElisionTrialVote
  deriving FromJson

def AdpElisionTrialArm.valid (arm : AdpElisionTrialArm) (load : String) (skip : Bool) : Bool :=
  arm.firstTokenP90Ns > 0 && arm.firstTokenP90Ns ≤ arm.responseP90Ns && !arm.clock.isEmpty &&
    arm.intake.length == 4 && (arm.intake.map (·.offerId)).eraseDups.length == 4 &&
    arm.intake.all (fun offer => offer.load == load && offer.valid arm.clock) &&
    (arm.votes.map (·.iteration)).eraseDups.length == arm.votes.length &&
    arm.votes.all (·.valid arm.clock skip)

def AdpElisionTrialArm.intakeP90 (arm : AdpElisionTrialArm) : Nat :=
  (p90 (arm.intake.map fun offer => offer.activatedNs - offer.receivedNs)).getD 0

def AdpElisionTrialArm.engaged (arm : AdpElisionTrialArm) : Nat :=
  arm.votes.countP fun vote => arm.intake.any vote.overlaps

structure AdpElisionTrialPair where
  load : String
  order : List String
  stock : AdpElisionTrialArm
  skip : AdpElisionTrialArm
  deriving FromJson

def AdpElisionTrialPair.engaged (pair : AdpElisionTrialPair) : Bool :=
  pair.load != "burst" || (pair.stock.engaged > 0 && pair.skip.engaged > 0)

def AdpElisionTrialPair.passes (pair : AdpElisionTrialPair) : Bool :=
  pair.engaged && pair.skip.responseP90Ns ≤ pair.stock.responseP90Ns + 15000000 &&
    if pair.load == "burst" then
      pair.skip.intakeP90 + 25000000 ≤ pair.stock.intakeP90 &&
        pair.skip.firstTokenP90Ns + 25000000 ≤ pair.stock.firstTokenP90Ns
    else pair.skip.firstTokenP90Ns ≤ pair.stock.firstTokenP90Ns + 10000000

def adpElisionTrialPlanValid (pairs : List AdpElisionTrialPair) : Bool :=
  pairs.map (·.load) == ["serial", "burst", "burst", "serial", "burst", "serial", "serial", "burst"] &&
    pairs.zipIdx.all fun (pair, position) =>
      pair.stock.clock == pair.skip.clock && pair.stock.valid pair.load false && pair.skip.valid pair.load true &&
        pair.order == if position % 2 == 0 then ["stock", "skip"] else ["skip", "stock"]

structure Dep16PaddingVote where
  index : Nat
  votes : List Int
  hostForwardNs : Option Nat := none
  voteNs : Option Nat := none
  iterationEndNs : Option Nat := none
  deriving FromJson

structure Dep16VoteBlock where
  sequence : Nat
  votes : Nat
  startUnixNs : Nat
  endUnixNs : Nat
  elapsedNs : Nat
  candidates : List Dep16PaddingVote
  startMonoNs : Option Nat := none
  endMonoNs : Option Nat := none
  deriving FromJson

def Dep16VoteBlock.clockValid (block : Dep16VoteBlock) : Bool :=
  match block.startMonoNs, block.endMonoNs with
  | none, none => block.candidates.all (fun vote => vote.voteNs.isNone && vote.iterationEndNs.isNone)
  | some start, some finish => start < finish && finish - start == block.elapsedNs &&
      block.candidates.all fun vote =>
        match vote.voteNs, vote.iterationEndNs with
        | some atVote, some atEnd => start ≤ atVote && atVote < atEnd && atEnd ≤ finish &&
            vote.hostForwardNs.all (· ≤ atEnd - atVote)
        | _, _ => false
  | _, _ => false

def Dep16VoteBlock.valid (block : Dep16VoteBlock) : Bool :=
  let wall := block.endUnixNs - block.startUnixNs
  block.votes == 256 && 0 < block.startUnixNs && 0 < wall && 0 < block.elapsedNs && block.clockValid &&
    wall ≤ block.elapsedNs + 10000000 && block.elapsedNs ≤ wall + 10000000 &&
    (block.candidates.map (·.index)).eraseDups.length == block.candidates.length &&
    block.candidates.all fun vote =>
      vote.index < block.votes && vote.votes == List.replicate 16 (-1) &&
        vote.hostForwardNs.all (fun elapsed => 0 < elapsed && elapsed ≤ block.elapsedNs)

def dep16VoteBlocksValid (start finish : Nat) (blocks : List Dep16VoteBlock) : Bool :=
  0 < start && start < finish && !blocks.isEmpty && blocks.all (·.valid) &&
    blocks.zipIdx.all (fun (block, index) => block.sequence == index) &&
    (blocks.zip blocks.tail).all (fun (a, b) => a.endUnixNs ≤ b.startUnixNs &&
      match a.endMonoNs, b.startMonoNs with
      | none, none => true
      | some endA, some startB => endA ≤ startB
      | _, _ => false)

structure Dep16ReceiveForward where
  startNs : Nat
  endNs : Nat
  realRows : Nat
  deriving FromJson

structure Dep16FenceSample where
  offerId : String
  admittedNs : Nat
  receiveStartNs : Nat
  firstReadyBeforeNs : Nat
  firstReadyAfterNs : Nat
  lastPendingBeforeNs : Option Nat := none
  forwards : List Dep16ReceiveForward
  deriving FromJson

def Dep16FenceSample.valid (sample : Dep16FenceSample) : Bool :=
  !sample.offerId.isEmpty && 0 < sample.admittedNs && sample.admittedNs ≤ sample.firstReadyBeforeNs &&
    sample.firstReadyBeforeNs ≤ sample.firstReadyAfterNs && sample.firstReadyAfterNs ≤ sample.receiveStartNs &&
    sample.lastPendingBeforeNs.all (fun t => sample.admittedNs ≤ t && t < sample.firstReadyBeforeNs) &&
    sample.forwards.all (fun run => sample.admittedNs ≤ run.startNs && run.startNs < run.endNs &&
      run.endNs ≤ sample.firstReadyBeforeNs && 0 < run.realRows) &&
    (sample.forwards.zip sample.forwards.tail).all (fun (a, b) => a.endNs ≤ b.startNs)

def Dep16FenceSample.knownWithoutPadding (sample : Dep16FenceSample) (blocks : List Dep16VoteBlock) : Bool :=
  blocks.any fun block =>
    (block.startMonoNs.any (· ≤ sample.admittedNs)) && (block.endMonoNs.any (sample.receiveStartNs ≤ ·)) &&
      block.candidates.all (fun pad => (pad.iterationEndNs.any (· ≤ sample.admittedNs)) ||
                                      (pad.voteNs.any (sample.receiveStartNs ≤ ·)))

def dep16FenceSummary (samples : List Dep16FenceSample) (blocks : List Dep16VoteBlock) : List (String × Json) :=
  let pending := samples.filter (·.lastPendingBeforeNs.isSome)
  let realWork := pending.filter fun row => !row.forwards.isEmpty
  let isolated := realWork.filter (·.knownWithoutPadding blocks)
  [("checkedSamples", toJson samples.length), ("initiallyPending", toJson pending.length),
   ("pendingWithRealWork", toJson realWork.length), ("realWorkWithoutObservedPad", toJson isolated.length),
   ("admissionToReceiveP90Ns", toJson (p90 (samples.map (fun s => s.receiveStartNs - s.admittedNs)))),
   ("isolatedAdmissionToReceiveP90Ns", toJson (p90 (isolated.map (fun s => s.receiveStartNs - s.admittedNs)))),
   ("isolatedKnownPendingLowerP90Ns", toJson (p90 (isolated.filterMap fun s =>
      s.lastPendingBeforeNs.map (· - s.admittedNs)))),
   ("isolatedReadyToReceiveLowerP90Ns", toJson (p90 (isolated.map (fun s =>
      s.receiveStartNs - s.firstReadyAfterNs))))]

def dep16VoteBlockSummary (start finish : Nat) (blocks : List Dep16VoteBlock) : List (String × Json) :=
  let measured := blocks.filter (fun block => start ≤ block.startUnixNs && block.endUnixNs ≤ finish)
  let candidates := measured.flatMap (·.candidates)
  let hostForwards := candidates.filterMap (·.hostForwardNs)
  [("checkedBlocks", toJson measured.length), ("checkedVotes", toJson ((measured.map (·.votes)).sum)),
   ("eligibleVotes", toJson candidates.length), ("observedForwards", toJson hostForwards.length),
   ("hostForwardP90Ns", toJson (p90 hostForwards)), ("hostForwardSumNs", toJson hostForwards.sum),
   ("checkedWallNs", toJson ((measured.map (fun block => block.endUnixNs - block.startUnixNs)).sum)),
   ("windowNs", toJson (finish - start))]

/-- Clock bounds use a common origin at the client offer and include calibration error. -/
structure TokenObservation where
  offerId : String
  attemptId : String
  tokenId : Nat
  position : Nat
  earliestNs : Nat
  latestNs : Nat
  deriving FromJson

structure FirstTokenPath where
  committed : TokenObservation
  handedOff : TokenObservation
  imported : TokenObservation
  emitted : TokenObservation
  received : TokenObservation
  fixedReleaseReadyLatestNs : Nat
  fixedReleaseReadyEarliestNs : Option Nat := none
  deriving FromJson

structure FirstTokenOffer where
  offerId : String
  clientTtftNs : Nat
  clientTtfoNs : Option Nat := none
  decodeIntervalNs : Option Nat := none
  transfer : Option FirstTokenPath := none
  localChain : Option FirstTokenChain := none
  deriving FromJson

private def FirstTokenPath.valid (path : FirstTokenPath) (offerId : String) (ttft : Nat) : Bool :=
  let events := [path.committed, path.handedOff, path.imported, path.emitted, path.received]
  !path.committed.attemptId.isEmpty &&
    events.all (fun event => event.offerId == offerId && event.attemptId == path.committed.attemptId &&
      event.tokenId == path.committed.tokenId && event.position == 0 && event.earliestNs ≤ event.latestNs) &&
    (events.zip events.tail).all (fun (earlier, later) => earlier.latestNs ≤ later.earliestNs) &&
    path.fixedReleaseReadyEarliestNs.all (fun ready => ready ≤ path.fixedReleaseReadyLatestNs && ready ≤ path.emitted.latestNs) &&
    path.received.earliestNs ≤ ttft && ttft ≤ path.received.latestNs

def FirstTokenOffer.valid (offer : FirstTokenOffer) : Bool :=
  !offer.offerId.isEmpty && offer.clientTtftNs > 0 &&
    offer.clientTtfoNs.all (offer.clientTtftNs ≤ ·) &&
    offer.decodeIntervalNs.all (fun interval => 0 < interval && interval ≤ offer.clientTtftNs) &&
    offer.transfer.all (fun path => offer.decodeIntervalNs.isSome && path.valid offer.offerId offer.clientTtftNs) &&
    offer.localChain.all (fun chain => offer.transfer.isNone && offer.decodeIntervalNs.isSome &&
      chain.offerId == offer.offerId && chain.valid)

private def FirstTokenOffer.modeledAdvance (offer : FirstTokenOffer) : Nat :=
  (offer.transfer.map fun path =>
    min (offer.decodeIntervalNs.getD 0)
      (path.emitted.earliestNs - max path.imported.latestNs path.fixedReleaseReadyLatestNs)).getD 0

private def FirstTokenOffer.optimisticAdvance (offer : FirstTokenOffer) : Option Nat :=
  let budget := offer.decodeIntervalNs.getD 0
  match offer.localChain with
  | some chain => some (min budget (chain.rpcYieldNs - chain.decodeImportNs))
  | none => offer.transfer.map fun path => min budget
      (path.emitted.latestNs - max path.imported.earliestNs (path.fixedReleaseReadyEarliestNs.getD 0))

private def FirstTokenOffer.mergedFlushAdvance (offer : FirstTokenOffer) : Option Nat := do
  let chain ← offer.localChain
  let gather ← chain.responseGather
  let queue ← gather.transferQueue
  let merged ← queue.mergedNs
  let formatter ← chain.formatter
  let interval ← offer.decodeIntervalNs
  if formatter.laterEngineUpdates == 0 then
    some (min interval (gather.startNs - merged))
  else none

private def mergedFlushCeiling (offers : List FirstTokenOffer) (cutoff : Nat) : List (String × Json) :=
  let advances := offers.map (·.mergedFlushAdvance)
  let matched := advances.countP (·.isSome)
  if matched == 0 then [] else
    let summarize := fun (baseline : List Nat) (budgets : List (Option Nat)) =>
      let revised := (baseline.zip budgets).map (fun (elapsed, budget) => elapsed - budget.getD 0)
      Json.mkObj [("offers", toJson baseline.length), ("baselineP90Ns", toJson (p90 baseline)),
        ("optimisticP90Ns", toJson (p90 revised)),
        ("additionalCrossings", toJson ((baseline.zip revised).countP (fun (a, b) => cutoff < a && b ≤ cutoff)))]
    let firstContent := summarize (offers.map (·.clientTtftNs)) advances
    let firstOutput := if offers.all (·.clientTtfoNs.isSome) then
      let sameUpdate := (offers.zip advances).map (fun (offer, advance) =>
        if offer.clientTtfoNs == some offer.clientTtftNs then advance else none)
      [("firstOutput", summarize (offers.filterMap (·.clientTtfoNs)) sameUpdate)]
      else []
    [("mergedFlushCeiling", Json.mkObj ([("sameFormatterUpdateOffers", toJson matched),
      ("firstContent", firstContent)] ++ firstOutput))]

/-- On a newly qualifying offer, the remaining timing margin is the largest extra local cost it can absorb. -/
theorem selectiveFlushCostWithinMargin {revised cutoff cost : Nat} (reaches : revised ≤ cutoff) :
    revised + cost ≤ cutoff ↔ cost ≤ cutoff - revised := by omega

/-- A uniform lower bound on rank-local slack also bounds the advance of the last arrival. -/
theorem rankArrivalShift {earlyA earlyB stockA stockB slack : Nat}
    (a : earlyA + slack ≤ stockA) (b : earlyB + slack ≤ stockB) :
    max earlyA earlyB + slack ≤ max stockA stockB := by omega

/-- Readiness of the last rank advances by at most the largest local group advance. -/
theorem rankArrivalShiftUpper {earlyA earlyB stockA stockB cap : Nat}
    (a : stockA ≤ earlyA + cap) (b : stockB ≤ earlyB + cap) :
    max stockA stockB ≤ max earlyA earlyB + cap := by omega

/-- The same local waits can put either rank on the collective's critical path. -/
theorem rankLocalWaitsDoNotFixCollectiveAdvance :
    0 - 0 = 35 - 35 ∧ 35 - 0 = 35 - 0 ∧
    (max 0 35 - max 0 0 ≠ max 35 35 - max 35 0) := by decide

private def FirstTokenOffer.selectiveFlushEligibility (offer : FirstTokenOffer) : Option Bool := do
  let chain ← offer.localChain
  let gather ← chain.responseGather
  let queue ← gather.transferQueue
  queue.selectiveEligible

private def FirstTokenOffer.hasGatherOwner (offer : FirstTokenOffer) : Bool :=
  offer.localChain.any fun chain => chain.responseGather.any (·.uniqueOwner.isSome)

private def FirstTokenResponseGather.clockGroupWaits (gather : FirstTokenResponseGather) : Option (List Nat) := do
  let stamps ← gather.rankGatherStamps
  let groups := stamps.foldl (init := ({} : Std.HashMap String (Nat × Nat))) fun groups stamp =>
    let (early, stock) := (groups[stamp.clock]?).getD (0, 0)
    groups.insert stamp.clock (max early stamp.mergedNs, max stock stamp.startNs)
  return groups.toList.map fun (_, early, stock) => stock - early

private def FirstTokenOffer.rankLocalFlushAdvance (offer : FirstTokenOffer) : Option Nat := do
  let chain ← offer.localChain
  let gather ← chain.responseGather
  let waits ← gather.rankWaitNs
  let producer ← offer.mergedFlushAdvance
  return (gather.clockGroupWaits.getD waits).foldl min producer

private def FirstTokenOffer.selectiveFlushCeiling (offer : FirstTokenOffer) (eligible : Option Bool) : Nat :=
  if eligible == some false || offer.localChain.any (fun chain =>
      chain.formatter.any (fun formatter => 0 < formatter.laterEngineUpdates)) then 0
  else match offer.mergedFlushAdvance with
    | none => offer.optimisticAdvance.getD (offer.decodeIntervalNs.getD offer.clientTtftNs)
    | some producer =>
      let groups := offer.localChain.bind (·.responseGather) |>.bind (·.clockGroupWaits)
      groups.elim producer (fun waits => min producer (waits.foldl max 0))

private def selectiveFlushCost (elapsed advances ceilings : List Nat) (target : Nat) : Json :=
  let revised := List.zipWith Nat.sub elapsed advances
  let required := (90 * elapsed.length + 99) / 100 - elapsed.countP (· ≤ target)
  let margins := ((elapsed.zip revised).filterMap fun (before, after) =>
    if target < before && after ≤ target then some (target - after) else none).mergeSort (· ≥ ·)
  let newP90 := p90 revised
  let localMaximum := if required == 0 then none else margins[required - 1]?
  let uniformMaximum := if required == 0 then none else newP90.bind fun value =>
    if value ≤ target then some (target - value) else none
  let classification := if required == 0 then "baseline_meets_target"
    else if localMaximum.isSome then "free_release_can_reach_target" else "free_release_misses_target"
  let optimistic := List.zipWith Nat.sub elapsed ceilings
  let optimisticCrossings := optimistic.countP (· ≤ target) - elapsed.countP (· ≤ target)
  let coverageDecision := if required == 0 then "baseline_meets_target"
    else if localMaximum.isSome then "covered_free_release_reaches_target"
    else if optimisticCrossings < required then "optimistic_selective_release_misses_target"
    else "incomplete_observations_can_change_target_decision"
  Json.mkObj [("offers", toJson elapsed.length), ("baselineP90Ns", toJson (p90 elapsed)),
    ("freeReleaseP90Ns", toJson newP90), ("additionalCrossingsRequired", toJson required),
    ("additionalCrossingsWithFreeRelease", toJson margins.length), ("classification", toJson classification),
    ("maxExtraCostOnNewCrossingsNs", toJson localMaximum),
    ("maxUniformExtraLatencyAcrossAllOffersNs", toJson uniformMaximum),
    ("coverageDecision", toJson coverageDecision), ("optimisticReleaseP90Ns", toJson (p90 optimistic)),
    ("optimisticAdditionalCrossings", toJson optimisticCrossings)]

private def selectiveFlushCostEnvelope (offers : List FirstTokenOffer) (target : Nat) : List (String × Json) :=
  let eligibility := offers.map (·.selectiveFlushEligibility)
  if eligibility.all (·.isNone) then [] else
    let advances := List.zipWith (fun offer eligible =>
      if eligible == some true && offer.hasGatherOwner then offer.rankLocalFlushAdvance.getD 0 else 0) offers eligibility
    let ceilings := List.zipWith FirstTokenOffer.selectiveFlushCeiling offers eligibility
    let firstContent := selectiveFlushCost (offers.map (·.clientTtftNs)) advances ceilings target
    let firstOutput := if offers.all (·.clientTtfoNs.isSome) then
      let sameOutput := fun bounds => List.zipWith (fun offer bound =>
        if offer.clientTtfoNs == some offer.clientTtftNs then bound else 0) offers bounds
      [("firstOutput", selectiveFlushCost (offers.filterMap (·.clientTtfoNs)) (sameOutput advances)
         (sameOutput ceilings) target)]
      else []
    [("selectiveFlushCostEnvelope", Json.mkObj ([
      ("targetNs", toJson target), ("offersWithObservedEligibility", toJson (eligibility.countP (·.isSome))),
      ("eligibleOffers", toJson (eligibility.countP (· == some true))),
      ("eligibleOffersWithOwner", toJson ((offers.zip eligibility).countP (fun (offer, flag) =>
        flag == some true && offer.hasGatherOwner))),
      ("eligibleOffersWithAllRankWaits", toJson ((offers.zip eligibility).countP (fun (offer, flag) =>
        flag == some true && offer.localChain.any (fun chain => chain.responseGather.any (·.rankWaitNs.isSome))))),
      ("eligibleOffersWithPartialRankWaits", toJson (offers.countP (fun offer =>
        offer.localChain.any (fun chain => chain.responseGather.any (·.observedRankWaitNs.isSome))))),
      ("eligibleOffersWithClockGroupBounds", toJson (offers.countP (fun offer =>
        offer.localChain.any (fun chain => chain.responseGather.any (·.rankGatherStamps.isSome))))),
      ("firstContent", firstContent)] ++ firstOutput))]

/-- Widening the clock and release bounds cannot lower the optimistic savings. -/
theorem firstTokenClockAdvanceBounds {emitLo emitHi importLo importHi readyLo readyHi budget : Nat}
    (emitted : emitLo ≤ emitHi) (imported : importLo ≤ importHi) (ready : readyLo ≤ readyHi) :
    min budget (emitLo - max importHi readyHi) ≤ min budget (emitHi - max importLo readyLo) := by omega

/-- Emission can only be moved within the observed interval after import. -/
theorem importedTokenAdvanceBound (emitted imported ready interval : Nat) :
    min interval (emitted - max imported ready) ≤ emitted - imported := by omega

/-- Even with other release conditions cleared, emission after decode import cannot save time before import. -/
theorem localImportToYieldCeiling {imported release yielded budget : Nat} (afterImport : imported ≤ release) :
    min budget (yielded - release) ≤ min budget (yielded - imported) := by omega

/-- Adding the delay from first content to first output preserves the measured first-content time. -/
theorem firstOutputReconstructed {firstContent firstOutput : Nat} (ordered : firstContent ≤ firstOutput) :
    firstContent + (firstOutput - firstContent) = firstOutput := by omega

/-- Required reductions are exactly the gaps to the target among initially late offers. -/
theorem cappedAdvanceCrossesTarget {ttft target cap interval : Nat} (late : target < ttft) :
    ttft - min cap interval ≤ target ↔ ttft - target ≤ cap ∧ ttft - target ≤ interval := by omega

private def cappedAdvanceBudget (rows : List (Nat × Nat)) (target required : Nat) (caps : List Nat) : Json :=
  let gaps := (rows.filterMap fun (ttft, budget) =>
    let needed := ttft - target
    if 0 < needed && needed ≤ budget then some needed else none).mergeSort
  let minimumCap := if required == 0 then some 0 else gaps[required - 1]?
  let sweep := caps.map fun cap =>
    let projected := rows.map fun (ttft, budget) => ttft - min cap budget
    Json.mkObj [("capNs", toJson cap), ("additionalCrossings", toJson (gaps.countP (· ≤ cap))),
      ("optimisticP90Ns", toJson (p90 projected))]
  Json.mkObj [("maximumAdditionalCrossings", toJson gaps.length), ("minimumCapForTargetNs", toJson minimumCap),
    ("caps", toJson sweep)]

def firstTokenReplay (offers : List FirstTokenOffer) (cutoff : Nat) (caps : List Nat := []) : List (String × Json) :=
  let baseline := offers.map (·.clientTtftNs)
  let joinedInterval := offers.map fun offer => offer.clientTtftNs - offer.decodeIntervalNs.getD 0
  let afterImport := offers.map fun offer => offer.clientTtftNs - offer.modeledAdvance
  let outputTimes := offers.filterMap (·.clientTtfoNs)
  let outputDelays := offers.filterMap fun offer => offer.clientTtfoNs.map (· - offer.clientTtftNs)
  let reaches (times : List Nat) := times.countP (· ≤ cutoff)
  let threshold := (90 * offers.length + 99) / 100
  let coveredOptimistic := offers.map fun offer => offer.clientTtftNs - (offer.optimisticAdvance.getD 0)
  let joinedOptimistic := offers.map fun offer => offer.clientTtftNs -
    (offer.optimisticAdvance.getD (offer.decodeIntervalNs.getD 0))
  let classification :=
    if threshold ≤ reaches baseline then "baseline_meets_target"
    else if threshold ≤ reaches afterImport then "covered_conservative_model_reaches_target"
    else if reaches joinedOptimistic < threshold then "optimistic_joined_decode_misses_target"
    else if threshold ≤ reaches coveredOptimistic then "clock_or_release_bounds_straddle_target"
    else "unobserved_paths_can_change_target_decision"
  [("offers", toJson offers.length),
   ("joinedDecodeIntervals", toJson (offers.countP (·.decodeIntervalNs.isSome))),
   ("joinedTokenPaths", toJson (offers.countP (·.transfer.isSome))),
   ("offersWithClockLocalCeiling", toJson (offers.countP (·.localChain.isSome))),
   ("offersWithModeledAdvance", toJson (offers.countP (fun offer => offer.modeledAdvance > 0))),
   ("clientP90Ns", toJson (p90 baseline)),
   ("p90RemovingJoinedDecodeIntervalsNs", toJson (p90 joinedInterval)),
   ("p90ModelingEarlierEmissionAfterImportNs", toJson (p90 afterImport)),
   ("targetNs", toJson cutoff),
   ("directReleaseDecision", Json.mkObj [("classification", toJson classification),
     ("offersRequiredAtOrBelowTarget", toJson threshold),
     ("coveredConservativeCrossings", toJson (reaches afterImport - reaches baseline)),
     ("coveredOptimisticCrossings", toJson (reaches coveredOptimistic - reaches baseline)),
     ("unobservedJoinedCrossingsAllowed", toJson (reaches joinedOptimistic - reaches coveredOptimistic)),
     ("coveredOptimisticP90Ns", toJson (p90 coveredOptimistic)),
     ("optimisticP90WithUnobservedJoinedIntervalsNs", toJson (p90 joinedOptimistic))]),
   ("afterImportCrossings", toJson (offers.countP (fun offer =>
     offer.clientTtftNs > cutoff && offer.clientTtftNs - offer.modeledAdvance ≤ cutoff)))] ++
  mergedFlushCeiling offers cutoff ++ selectiveFlushCostEnvelope offers cutoff ++
  (if outputTimes.isEmpty then [] else
    [("offersWithFirstOutput", toJson outputTimes.length),
     ("offersWithLaterFirstOutput", toJson (outputDelays.countP (· > 0))),
     ("recordedFirstOutputP90Ns", toJson (p90 outputTimes)),
     ("firstOutputDelayP90Ns", toJson (p90 outputDelays))]) ++
  (if caps.isEmpty then [] else
    let baselineAtTarget := baseline.countP (· ≤ cutoff)
    let needed := (90 * baseline.length + 99) / 100 - baselineAtTarget
    let budgets := offers.map fun offer => (offer.clientTtftNs, offer.decodeIntervalNs.getD 0)
    [("decodeAdvanceBudget", Json.mkObj [("baselineAtOrBelowTarget", toJson baselineAtTarget),
      ("additionalCrossingsRequired", toJson needed), ("joinedDecode", cappedAdvanceBudget budgets cutoff needed caps)])])

/-- Removing an observed interval can save at most that interval, with all other times held fixed. -/
theorem removable (ttft stage : Nat) : ttft - (ttft - stage) ≤ stage := by omega

/-- Progress on another dependency cannot advance readiness while the unmodified latest one remains. -/
theorem unchanged_last_poll (last others advanced : Nat) (previous : others ≤ last)
    (faster : advanced ≤ others) : max last others - max last advanced = 0 := by omega

/-- With earlier work held fixed, the observed stream floor can only reduce modeled savings. -/
theorem stream_floor_caps_advance (before after floor : Nat) :
    max before floor - max after floor ≤ before - after := by omega

theorem stream_floor_hides_advance (before after floor : Nat) (fixed : before ≤ floor) :
    max before floor - max after floor = 0 := by omega

/-- If the fixed dependency finishes later, advancing KV readiness can save less time. -/
theorem later_dependency_caps_advance (before after earlier later : Nat) (ordered : earlier ≤ later) :
    max before later - max after later ≤ max before earlier - max after earlier := by omega

private def summarizeLongPromptHeadroom (rows : List Row) : List (String × Json) := Id.run do
  if !(rows.any (·.reportedPrompt.isSome)) then return []
  let byCohort (isLongPrompt : ReportedPrompt → Bool) :=
    let cohort := rows.filter fun row => row.reportedPrompt.any isLongPrompt
    let adjusted (divisor : Nat) :=
      (rows.map fun row =>
        let measuredPrefill := (row.stages.map (·.prefillGenerateNs)).getD 0
        row.clientTtftNs - if row.reportedPrompt.any isLongPrompt then measuredPrefill / divisor else 0).mergeSort
    let excluded := adjusted 1
    let halved := adjusted 2
    Json.mkObj [("offers", toJson cohort.length),
      ("joinedOffers", toJson (cohort.countP (·.stages.isSome))),
      ("p90WithoutPrefillNs", toJson (percentile 90 excluded)),
      ("p99WithoutPrefillNs", toJson (percentile 99 excluded)),
      ("p90WithHalfPrefillNs", toJson (percentile 90 halved))]
  return [("reportedPromptOffers", toJson (rows.countP (·.reportedPrompt.isSome))),
    ("wholeRunP99Ns", toJson (percentile 99 (rows.map (·.clientTtftNs)).mergeSort)),
    ("longPromptPrefillHeadroom", Json.mkObj [
      ("halfOrMoreCacheRead", byCohort ReportedPrompt.eligibleForPeerOverlap),
      ("lessThanHalfCacheRead", byCohort (fun r => r.tokens ≥ 65536 && 2 * r.cacheReadTokens < r.tokens))])]

private def maxNat (values : List Nat) : Nat := values.foldl max 0

private structure TransferReplay where
  before : Nat
  after : Nat
  schedule : Nat
  stream : Option (Nat × Nat)
  attestedReaders : Bool
  readerDependency : Option (Nat × Nat)

private def sharedRankClock (ranks : List PrefillPoolTiming.Row) : Bool :=
  ranks.head?.any fun first => first.monotonicClock.any fun clock =>
    !clock.isEmpty && ranks.all (·.monotonicClock == some clock)

private def transferReplay (ranks : List PrefillPoolTiming.Row)
    (rankAdvance : PrefillPoolTiming.Row → Option Nat := PrefillPoolTiming.Row.observedRemoteOverlap) :
    Option TransferReplay := do
  if !sharedRankClock ranks ||
      !(ranks.any fun rank => rank.peerReads.any (fun reads => reads.groups.any (·.observedTransfers.isSome))) then
    none
  else
    let earlierPolls ← ranks.mapM fun rank => do
      let advance ← rankAdvance rank
      return rank.polledNs - advance
    let commonBounds (dependency : PrefillPoolTiming.Row → Option (Nat × Nat)) :=
      (ranks.mapM dependency).map fun bounds => (maxNat (bounds.map Prod.fst), maxNat (bounds.map Prod.snd))
    let readers := ranks.all fun rank => rank.gpuIssue.any (·.profiler.kvReader.isSome)
    return ⟨maxNat (ranks.map (·.polledNs)), maxNat earlierPolls, maxNat (ranks.map (·.scheduledNs)),
      commonBounds PrefillPoolTiming.Row.sameStreamCompletion, readers,
      commonBounds PrefillPoolTiming.Row.kvReaderDependencyCompletion⟩

private def TransferReplay.advance (replay : TransferReplay) (floor : Nat) : Nat :=
  max replay.before floor - max replay.after floor

private structure P90Credit where
  modeledConservative : Nat := 0
  modeledOptimistic : Nat := 0
  allowanceWithoutCoverage : Nat := 0
  covered : Bool := false
  possible : Bool := false
  leaseAndEligibilityObserved : Bool := false

/-- For an uncovered offer, full measured prefill is the optimistic allowance. If
the prefill span is absent, the whole client interval is the only available cap. -/
private def Row.p90Credit (row : Row) : P90Credit :=
  if row.reportedPrompt.any (fun prompt => !prompt.eligibleForPeerOverlap) then {}
  else
    let prefillBudget := (row.stages.map (·.prefillGenerateNs)).getD row.clientTtftNs
    let observed := do
      let ranks ← row.prefillNative
      let replay ← transferReplay ranks PrefillPoolTiming.Row.observedCandidateOverlap
      let (lowerFloor, upperFloor) ← replay.readerDependency
      let qualified := transferReplay ranks PrefillPoolTiming.Row.leaseQualifiedCandidateOverlap
      let conservative := qualified.map fun (ready : TransferReplay) =>
        min prefillBudget (ready.advance (max ready.schedule upperFloor))
      return (conservative, min prefillBudget (replay.advance (max replay.schedule lowerFloor)))
    match observed, row.reportedPrompt with
    | some (conservative, optimistic), some _ =>
      {modeledConservative := conservative.getD 0, modeledOptimistic := optimistic,
       covered := true, possible := true, leaseAndEligibilityObserved := conservative.isSome}
    | _, _ => {allowanceWithoutCoverage := prefillBudget, possible := true}

theorem uncertaintyWidensReplay (ttft budget conservative optimistic : Nat)
    (ordered : conservative ≤ optimistic) :
    ttft - min budget optimistic ≤ ttft - min budget conservative := by omega

/-- If every offer gets an optimistic individual bound, the count at the target
is itself an upper bound. A missing offer cannot be dropped from this argument. -/
theorem crossings_le_optimistic_count (offers : List α) (target : Nat) (actual optimistic : α → Nat)
    (bound : ∀ offer ∈ offers, optimistic offer ≤ actual offer) :
    offers.countP (fun offer => decide (actual offer ≤ target)) ≤
      offers.countP (fun offer => decide (optimistic offer ≤ target)) := by
  apply List.countP_mono_left
  intro offer present crossed
  exact decide_eq_true (Nat.le_trans (bound offer present) (of_decide_eq_true crossed))

/-- Advancing parallel ranks by at most `cap` cannot move their last readiness by more than `cap`. -/
theorem parallel_advance_le (beforeA beforeB afterA afterB cap : Nat)
    (advanceA : beforeA ≤ afterA + cap) (advanceB : beforeB ≤ afterB + cap) :
    max beforeA beforeB - max afterA afterB ≤ cap := by omega

private def Row.hostPeerBudget (row : Row) : Option Nat :=
  if row.reportedPrompt.any (fun prompt => !prompt.eligibleForPeerOverlap) then some 0
  else row.prefillNative.bind fun ranks =>
    (ranks.mapM PrefillPoolTiming.Row.observedCandidateOverlap).map fun savings =>
      min ((row.stages.map (·.prefillGenerateNs)).getD row.clientTtftNs) (maxNat savings)

/-- A one-sided screen for the staged peer pairs. Give observed ranks their best
pairing at fixed service times, and let every downstream dependency move freely.
Without complete rank evidence the whole observed prefill remains available. -/
def hostPeerOverlapCeiling (rows : List Row) (target : Nat) : Json :=
  let budgets := rows.map fun row =>
    if row.reportedPrompt.any (fun prompt => !prompt.eligibleForPeerOverlap) then
      (row.clientTtftNs, 0, false, false)
    else
      let prefill := (row.stages.map (·.prefillGenerateNs)).getD row.clientTtftNs
      let complete := row.hostPeerBudget
      (row.clientTtftNs, complete.getD prefill, complete.isSome, complete.isNone)
  let baseline := budgets.countP fun (ttft, _, _, _) => ttft ≤ target
  let needed := (90 * rows.length + 99) / 100
  let adjusted := budgets.map fun (ttft, budget, _, _) => ttft - budget
  let possible := adjusted.countP (· ≤ target)
  let observedCrossings := budgets.countP fun (ttft, budget, complete, _) =>
    complete && target < ttft && ttft - budget ≤ target
  let classification := if needed ≤ baseline then "baseline_meets_target"
    else if possible < needed then "host_pair_ceiling_misses_target"
    else "target_remains_possible_under_host_ceiling"
  Json.mkObj [("targetNs", toJson target), ("offers", toJson rows.length),
    ("model", toJson "direct_adjacent_peer_overlap_at_fixed_service_times_on_parallel_ranks"),
    ("classification", toJson classification), ("additionalCrossingsRequired", toJson (needed - baseline)),
    ("additionalCrossingsPossible", toJson (possible - baseline)),
    ("additionalCrossingsWithObservedHostPairs", toJson observedCrossings),
    ("offersWithCompleteHostPairEvidence", toJson (budgets.countP fun (_, _, complete, _) => complete)),
    ("offersWithUnobservedHostAllowance", toJson (budgets.countP fun (_, _, _, unobserved) => unobserved)),
    ("optimisticP90Ns", toJson (p90 adjusted))]

structure JointHostOffer where
  offerId : String
  timing : Row
  firstToken : Option FirstTokenChain := none
  deriving FromJson

def JointHostOffer.valid (offer : JointHostOffer) : Bool :=
  !offer.offerId.isEmpty && offer.timing.valid && offer.firstToken.all fun chain =>
    chain.valid && chain.offerId == offer.offerId && offer.timing.stages.isSome

/-- Upper bounds for two direct interventions on one measured offer ledger. Missing
    observations can contribute only to the scenario with unobserved allowance. -/
def jointHostCeiling (offers : List JointHostOffer) (target : Nat) : List (String × Json) :=
  let amounts := offers.map fun offer =>
    let timing := offer.timing
    let prefill := timing.hostPeerBudget
    let decode := (offer.firstToken.bind fun chain => timing.stages.map fun stages =>
      min stages.decodeGenerateNs (chain.rpcYieldNs - chain.decodeImportNs))
    (timing.clientTtftNs, prefill, decode,
      (timing.stages.map (·.prefillGenerateNs)).getD timing.clientTtftNs,
      (timing.stages.map (·.decodeGenerateNs)).getD timing.clientTtftNs)
  let baseline := amounts.map (·.1)
  let crossings (times : List Nat) := times.countP (· ≤ target)
  let already := crossings baseline
  let needed := (90 * baseline.length + 99) / 100
  let report (times : List Nat) := Json.mkObj
    [("optimisticP90Ns", toJson (p90 times)), ("additionalCrossings", toJson (crossings times - already))]
  let afterFormatter := offers.map fun offer =>
    let decode := offer.firstToken.bind fun chain => chain.formatter.bind fun edge => offer.timing.stages.map fun stages =>
      min stages.decodeGenerateNs (chain.rpcYieldNs - edge.doneNs)
    (offer.timing.clientTtftNs, offer.timing.hostPeerBudget, decode)
  let jointKnown := amounts.map fun (ttft, prefill, decode, _, _) => ttft - prefill.getD 0 - decode.getD 0
  let jointPossible := amounts.map fun (ttft, prefill, decode, prefillLimit, decodeLimit) =>
    ttft - prefill.getD prefillLimit - decode.getD decodeLimit
  let classification := if needed ≤ already then "baseline_meets_target"
    else if crossings jointPossible < needed then "even_joint_ceiling_misses_target"
    else if crossings jointKnown < needed then "unobserved_paths_can_change_target_decision"
    else "target_possible_with_observed_headroom"
  [("targetNs", toJson target), ("offers", toJson baseline.length), ("baselineP90Ns", toJson (p90 baseline)),
   ("classification", toJson classification), ("additionalCrossingsRequired", toJson (needed - already)),
   ("offersWithBothObservedPaths", toJson (offers.countP fun offer =>
      offer.timing.prefillNative.isSome && offer.timing.hostPeerBudget.isSome && offer.firstToken.isSome)),
   ("observedPrefillOnly", report (amounts.map fun (ttft, prefill, _, _, _) => ttft - prefill.getD 0)),
   ("observedDecodeOnly", report (amounts.map fun (ttft, _, decode, _, _) => ttft - decode.getD 0)),
   ("offersWithFormatterBoundary", toJson (afterFormatter.countP fun (_, _, decode) => decode.isSome)),
   ("observedPostFormatterOnly", report (afterFormatter.map fun (ttft, _, decode) => ttft - decode.getD 0)),
   ("jointPrefillAndPostFormatter", report (afterFormatter.map fun (ttft, prefill, decode) =>
      ttft - prefill.getD 0 - decode.getD 0)),
   ("jointWithObservedPaths", report jointKnown), ("jointWithUnobservedAllowance", report jointPossible)]

/-- Keep all client offers in the order statistic. The last scenario gives the
uncovered offers every possible saving in the targeted prefill stage. -/
def peerOverlapP90Decision (rows : List Row) (target : Nat) : Json :=
  let values := rows.map fun row => (row.clientTtftNs, row.p90Credit)
  let needed := (90 * rows.length + 99) / 100
  let withoutSavings := values.countP (fun (ttft, _) => ttft ≤ target)
  let apply (saved : P90Credit → Nat) := values.map fun (ttft, credit) => ttft - saved credit
  let conservative := apply (·.modeledConservative)
  let optimistic := apply (·.modeledOptimistic)
  let fullAllowance := apply (fun credit => credit.modeledOptimistic + credit.allowanceWithoutCoverage)
  let reaches (samples : List Nat) := samples.countP (· ≤ target)
  let projected := reaches conservative
  let modeledBest := reaches optimistic
  let possibleBest := reaches fullAllowance
  let classification :=
    if needed ≤ withoutSavings then "baseline_meets_target"
    else if needed ≤ projected then "covered_model_reaches_target"
    else if possibleBest < needed then "optimistic_ceiling_misses_target"
    else "unresolved_by_capture"
  let covered := values.countP (fun (_, credit) => credit.covered)
  Json.mkObj [("targetNs", toJson target), ("offers", toJson rows.length),
    ("pairingModel", toJson "disjoint_adjacent_single_descriptor_remote_groups_at_fixed_service_time"),
    ("classification", toJson classification), ("offersRequiredAtOrBelowTarget", toJson needed),
    ("baselineAtOrBelowTarget", toJson withoutSavings),
    ("additionalCrossingsRequired", toJson (needed - withoutSavings)),
    ("coveredEligibleOffers", toJson covered),
    ("coveredOffersWithLeaseAndEligibility", toJson (values.countP (fun (_, credit) => credit.leaseAndEligibilityObserved))),
    ("uncoveredPossiblyEligibleOffers", toJson (values.countP (fun (_, credit) => credit.possible) - covered)),
    ("coveredCrossingsAtConservativeEstimate", toJson (projected - withoutSavings)),
    ("coveredCrossingsAtOptimisticEstimate", toJson (modeledBest - withoutSavings)),
    ("additionalCrossingsAllowedForUncoveredOffers", toJson (possibleBest - modeledBest)),
    ("coveredConservativeP90Ns", toJson (p90 conservative)),
    ("coveredOptimisticP90Ns", toJson (p90 optimistic)),
    ("optimisticP90WithUncoveredAllowanceNs", toJson (p90 fullAllowance))]

structure AdvanceOffer where
  clientTtftNs : Nat
  joinedCohortBudgetNs : Nat
  captureWindowBudgetNs : Nat
  deriving FromJson

def AdvanceOffer.valid (offer : AdvanceOffer) : Bool :=
  offer.clientTtftNs > 0 && offer.captureWindowBudgetNs ≤ offer.joinedCohortBudgetNs &&
    offer.joinedCohortBudgetNs ≤ offer.clientTtftNs

/-- When all other work is held fixed, granting the maximum allowed direct advance
to an offer leaves its TTFT no larger than any admissible allocation of savings. -/
theorem cappedAdvanceIsOptimistic (ttft budget cap actual : Nat)
    (withinBudget : actual ≤ budget) (withinCap : actual ≤ cap) :
    ttft - min budget cap ≤ ttft - actual := by omega

def directAdvanceScreen (offers : List AdvanceOffer) (target : Nat) (caps : List Nat) : Json :=
  let required := (90 * offers.length + 99) / 100
  let baselineAtTarget := offers.countP (fun offer => offer.clientTtftNs ≤ target)
  let missing := required - baselineAtTarget
  let screen (budget : AdvanceOffer → Nat) :=
    cappedAdvanceBudget (offers.map fun offer => (offer.clientTtftNs, budget offer)) target missing caps
  Json.mkObj [("targetNs", toJson target), ("offers", toJson offers.length),
    ("baselineP90Ns", toJson (p90 (offers.map (·.clientTtftNs)))),
    ("baselineAtOrBelowTarget", toJson baselineAtTarget), ("additionalCrossingsRequired", toJson missing),
    ("allOffers", screen (·.clientTtftNs)), ("joinedLongCacheRichCohort", screen (·.joinedCohortBudgetNs)),
    ("selectedCommonCaptureWindow", screen (·.captureWindowBudgetNs))]

structure StageAdvanceOffer where
  offerId : String
  clientTtftNs : Nat
  prefillBudgetNs : Nat
  decodeBudgetNs : Nat
  deriving FromJson

structure PrefillArrivalOffsets where
  warmup : List Nat
  profiling : List Nat
  deriving FromJson

structure PrefillObserverArm where
  phase : String
  jobId : String
  turnBodyMultisetSha256 : String
  stackSha256 : String
  begunNs : Nat
  finishedNs : Nat
  offers : Nat
  ttftP90Ns : Nat
  itlP90Ns : Nat
  turnOutputsSha256 : Option String := none
  workloadSourceSha256 : Option String := none
  arrivalOffsets : Option PrefillArrivalOffsets := none
  deriving FromJson

def PrefillObserverArm.valid (arm : PrefillObserverArm) : Bool :=
  !arm.jobId.isEmpty && arm.turnBodyMultisetSha256.length == 64 && arm.stackSha256.length == 64 &&
    arm.turnOutputsSha256.all (·.length == 64) && arm.workloadSourceSha256.all (·.length == 64) &&
    arm.arrivalOffsets.all (fun times => !times.warmup.isEmpty && times.profiling.length == arm.offers) &&
    0 < arm.begunNs && arm.begunNs < arm.finishedNs && 0 < arm.offers && 0 < arm.ttftP90Ns && 0 < arm.itlP90Ns

private structure ArrivalDrift where
  p90Ns : Nat
  p99Ns : Nat
  maxNs : Nat
  deriving ToJson

private def arrivalDrift (before after : List Nat) : ArrivalDrift :=
  let distances := ((before.zip after).map fun (a, b) => max a b - min a b).mergeSort
  ⟨(percentile 90 distances).getD 0, (percentile 99 distances).getD 0, distances.getLast?.getD 0⟩

private def ArrivalDrift.within (observed stock : ArrivalDrift) : Bool :=
  observed.p90Ns ≤ stock.p90Ns && observed.p99Ns ≤ stock.p99Ns

private def prefillArrivalEnvelope (before after : PrefillObserverArm) (diagnostics : List PrefillObserverArm) :
    Option (Bool × Json) := do
  let first ← before.arrivalOffsets
  let last ← after.arrivalOffsets
  let shifts ← diagnostics.mapM fun arm => arm.arrivalOffsets.map (arm.phase, ·)
  let phases := [("warmup", PrefillArrivalOffsets.warmup), ("profiling", PrefillArrivalOffsets.profiling)]
  let phaseReports ← phases.mapM fun (name, select) => do
    let beginning := select first
    let ending := select last
    if beginning.length != ending.length ||
        shifts.any (fun (_, timing) => (select timing).length != beginning.length) then none
    else
      let stock := arrivalDrift beginning ending
      let compared := shifts.map fun (phase, timing) =>
        let arrivals := select timing
        let fromFirst := arrivalDrift beginning arrivals
        let fromLast := arrivalDrift ending arrivals
        let within := fromFirst.within stock && fromLast.within stock
        (within, Json.mkObj [("phase", toJson phase), ("stockBeforeDifference", toJson fromFirst),
                            ("stockAfterDifference", toJson fromLast), ("withinStock", toJson within)])
      let within := compared.all Prod.fst
      return (name, within, Json.mkObj [("offers", toJson beginning.length), ("stockRepeatDifference", toJson stock),
                                      ("comparisons", toJson (compared.map Prod.snd))])
  return (phaseReports.all (fun (_, within, _) => within), Json.mkObj (phaseReports.map fun (name, _, report) => (name, report)))

def prefillObserverEnvelope (before observed after : PrefillObserverArm) (gpu : Option PrefillObserverArm := none)
    (requireExactOutputs : Bool := false) (requireOfferTiming : Bool := false) :
    String × List (String × Json) :=
  let exact := gpu.isSome || requireExactOutputs
  let arms := [observed, after] ++ gpu.toList
  let matched := arms.all fun arm =>
    arm.turnBodyMultisetSha256 == before.turnBodyMultisetSha256 && arm.offers == before.offers
  let outputsMatch := before.turnOutputsSha256.isSome &&
    arms.all (·.turnOutputsSha256 == before.turnOutputsSha256)
  let workloadSourceMatches := before.workloadSourceSha256.isSome &&
    arms.all (·.workloadSourceSha256 == before.workloadSourceSha256)
  let compare (diagnostic : PrefillObserverArm) (field : String) :=
    let metrics := [("TTFT", before.ttftP90Ns, diagnostic.ttftP90Ns, after.ttftP90Ns),
      ("ITL", before.itlP90Ns, diagnostic.itlP90Ns, after.itlP90Ns)]
    let outside := metrics.filterMap fun (name, first, traced, last) =>
      if traced < min first last || max first last < traced then some name else none
    let comparisons := metrics.map fun (name, first, traced, last) =>
      (name, Json.mkObj [("stockBeforeP90Ns", toJson first), (field, toJson traced),
        ("stockAfterP90Ns", toJson last)])
    (outside, Json.mkObj comparisons)
  let (outsideHost, hostMetrics) := compare observed "hostTraceP90Ns"
  let (outsideGpu, gpuMetrics) := (gpu.map (compare · "gpuProfileP90Ns")).getD ([], Json.null)
  let arrival := if matched && requireOfferTiming then prefillArrivalEnvelope before after ([observed] ++ gpu.toList) else none
  let classification :=
    if exact && !workloadSourceMatches then "workload_source_changed_or_missing"
    else if !matched then "workload_changed"
    else if exact && !outputsMatch then "outputs_changed_or_missing"
    else if requireOfferTiming && arrival.isNone then "offer_timing_missing_or_unmatched"
    else if arrival.any (fun (within, _) => !within) then "offer_timing_outside_stock_repeat"
    else if outsideHost.isEmpty && outsideGpu.isEmpty then "within_stock_repeat_range"
    else "outside_stock_repeat_range"
  (classification,
   [("workloadBodiesMatched", toJson matched), ("metrics", hostMetrics),
    ("metricsOutsideStockRange", toJson (if matched then outsideHost else [])),
    ("classification", toJson classification)] ++
   (if exact then [("workloadSourceMatched", toJson workloadSourceMatches),
     ("exactOutputsMatched", toJson outputsMatch)] else []) ++
   (if requireOfferTiming then [("offerTiming", (arrival.map Prod.snd).getD Json.null)] else []) ++
   (if gpu.isSome then [("gpuProfileMetrics", gpuMetrics),
     ("gpuProfileMetricsOutsideStockRange", toJson (if matched then outsideGpu else []))] else []))

def StageAdvanceOffer.valid (offer : StageAdvanceOffer) : Bool :=
  !offer.offerId.isEmpty && offer.clientTtftNs > 0 &&
    offer.prefillBudgetNs + offer.decodeBudgetNs ≤ offer.clientTtftNs

/-- Granting both caps gives an optimistic ceiling on direct savings, even when
overlap or another dependency prevents the two advances from adding in practice. -/
theorem jointStageAdvanceIsOptimistic {ttft preBudget decBudget preCap decCap preActual decActual : Nat}
    (preWithinBudget : preActual ≤ preBudget) (decWithinBudget : decActual ≤ decBudget)
    (preWithinCap : preActual ≤ preCap) (decWithinCap : decActual ≤ decCap) :
    ttft - (min preBudget preCap + min decBudget decCap) ≤ ttft - (preActual + decActual) := by omega

def jointStageAdvanceScreen (offers : List StageAdvanceOffer) (target : Nat)
    (prefillCaps decodeCaps : List Nat) : Json :=
  let baseline := offers.map (·.clientTtftNs)
  let threshold := (90 * offers.length + 99) / 100
  let baselineAtTarget := baseline.countP (· ≤ target)
  let calls := decodeCaps.map fun cap =>
    let afterDecode := offers.map fun offer =>
      (offer.clientTtftNs - min cap offer.decodeBudgetNs, offer.prefillBudgetNs)
    let decodeTimes := afterDecode.map Prod.fst
    let atTarget := decodeTimes.countP (· ≤ target)
    Json.mkObj [("decodeCapNs", toJson cap), ("decodeOnlyP90Ns", toJson (p90 decodeTimes)),
      ("additionalDecodeOnlyCrossings", toJson (atTarget - baselineAtTarget)),
      ("remainingCrossingsRequired", toJson (threshold - atTarget)),
      ("prefillAfterDecode", cappedAdvanceBudget afterDecode target (threshold - atTarget) prefillCaps)]
  Json.mkObj [("targetNs", toJson target), ("offers", toJson offers.length), ("baselineP90Ns", toJson (p90 baseline)),
    ("prefillEligibleOffers", toJson (offers.countP (fun offer => offer.prefillBudgetNs > 0))),
    ("decodeEligibleOffers", toJson (offers.countP (fun offer => offer.decodeBudgetNs > 0))),
    ("additionalCrossingsRequired", toJson (threshold - baselineAtTarget)), ("decodeCases", toJson calls)]

structure WorkerPrefillInterval where
  startNs : Nat
  endNs : Nat
  deriving FromJson

private def WorkerPrefillInterval.duration (span : WorkerPrefillInterval) : Nat :=
  span.endNs - span.startNs

structure WorkerPrefillOffer where
  offerId : String
  arrivalUs : Nat
  frontendTtftNs : Nat
  clientReportedReuse : Bool
  handler : WorkerPrefillInterval
  admission : WorkerPrefillInterval
  operation : WorkerPrefillInterval
  dispatch : WorkerPrefillInterval
  response : WorkerPrefillInterval
  deriving FromJson

def WorkerPrefillOffer.valid (row : WorkerPrefillOffer) : Bool :=
  !row.offerId.isEmpty && row.arrivalUs < 3600000000 && 0 < row.frontendTtftNs &&
    row.handler.startNs ≤ row.admission.startNs && row.admission.startNs ≤ row.admission.endNs &&
    row.admission.endNs ≤ row.operation.startNs && row.operation.startNs ≤ row.dispatch.startNs &&
    row.dispatch.startNs ≤ row.dispatch.endNs && row.dispatch.endNs ≤ row.response.startNs &&
    row.response.startNs ≤ row.response.endNs && row.response.endNs ≤ row.operation.endNs &&
    row.operation.endNs ≤ row.handler.endNs &&
    row.response.endNs - row.handler.startNs ≤ row.frontendTtftNs

theorem workerPrefillAdmissionAndDispatchFit {handlerStart admissionStart admissionEnd dispatchStart dispatchEnd
    responseEnd ttft : Nat} (arrived : handlerStart ≤ admissionStart) (admission : admissionStart ≤ admissionEnd)
    (admitted : admissionEnd ≤ dispatchStart) (dispatch : dispatchStart ≤ dispatchEnd)
    (issued : dispatchEnd ≤ responseEnd) (enclosed : responseEnd - handlerStart ≤ ttft) :
    (admissionEnd - admissionStart) + (dispatchEnd - dispatchStart) ≤ ttft := by omega

private def workerPrefillScreen (rows : List WorkerPrefillOffer) : Json :=
  if rows.isEmpty then Json.null else
    let baseline := rows.map (·.frontendTtftNs)
    let rank := (90 * rows.length + 99) / 100 - 1
    let target := baseline.mergeSort[rank]?.getD 0 * 90 / 100
    let atTarget := baseline.countP (· ≤ target)
    let scenario := fun (eligible : WorkerPrefillOffer → Bool) (budget : WorkerPrefillOffer → Nat) =>
      let elapsed := rows.map fun row => row.frontendTtftNs - if eligible row then budget row else 0
      Json.mkObj [("optimisticP90Ns", toJson (p90 elapsed)),
        ("additionalCrossings", toJson (elapsed.countP (· ≤ target) - atTarget))]
    let host := fun (row : WorkerPrefillOffer) => row.admission.duration + row.dispatch.duration
    Json.mkObj [("offers", toJson rows.length), ("frontendTtftP90Ns", toJson (p90 baseline)),
      ("target10PctNs", toJson target), ("crossingsNeeded", toJson (rank + 1 - atTarget)),
      ("admissionP90Ns", toJson (p90 (rows.map (·.admission.duration)))),
      ("dispatchP90Ns", toJson (p90 (rows.map (·.dispatch.duration)))),
      ("responseP90Ns", toJson (p90 (rows.map (·.response.duration)))),
      ("removeAdmissionAndDispatch", scenario (fun _ => true) host),
      ("removeResponseOnReportedReuse", scenario (·.clientReportedReuse) (·.response.duration)),
      ("removeResponseOnNoReportedReuse", scenario (!·.clientReportedReuse) (·.response.duration))]

def workerPrefillWindows (rows : List WorkerPrefillOffer) : List (String × Json) :=
  [("fullRun", workerPrefillScreen rows),
   ("opening", workerPrefillScreen (rows.filter (·.arrivalUs < 20000000))),
   ("following", workerPrefillScreen (rows.filter fun row => 20000000 ≤ row.arrivalUs && row.arrivalUs < 120000000))]

private def summarizeTransferReplay (rows : List Row) (tailCut : Nat) : List (String × Json) := Id.run do
  let estimates := rows.map fun row => (row.clientTtftNs, row.prefillNative.bind transferReplay)
  let covered := estimates.filterMap Prod.snd
  if covered.isEmpty then return []
  let withStreams := covered.filterMap fun replay => replay.stream.map fun (lo, hi) =>
    (replay.advance (max replay.schedule hi), replay.advance (max replay.schedule lo))
  let replayP90 (saved : TransferReplay → Nat) :=
    p90 (estimates.map fun (measured, estimate) => measured - (estimate.map saved).getD 0)
  let withFixedSchedule := replayP90 fun estimate => estimate.advance estimate.schedule
  let withFixedDependency (field : TransferReplay → Option (Nat × Nat)) (choose : Nat × Nat → Nat) :=
    replayP90 fun estimate => ((field estimate).map fun span => estimate.advance (max estimate.schedule (choose span))).getD 0
  let readers := covered.countP (·.attestedReaders)
  let readerFloors := covered.filterMap fun estimate => estimate.readerDependency.map fun (lo, hi) =>
    (estimate.advance (max estimate.schedule hi), estimate.advance (max estimate.schedule lo))
  return [("nativeTransferDependencyReplay", Json.mkObj ([
    ("offersWithCompleteFourRankTransferCoverage", toJson covered.length),
    ("tailOffersWithCompleteFourRankTransferCoverage",
      toJson (estimates.countP fun (ttft, estimate) => ttft ≥ tailCut && estimate.isSome)),
    ("advanceOfLatestPollNs", DecodeWaitAudit.distribution (covered.map fun estimate => estimate.before - estimate.after)),
    ("p90IfScheduleMovesWithReadinessNs", toJson (replayP90 fun estimate => estimate.before - estimate.after)),
    ("advanceWithObservedScheduleFixedNs", DecodeWaitAudit.distribution (covered.map fun estimate => estimate.advance estimate.schedule)),
    ("offersWithPollSavingsHiddenByFixedSchedule", toJson (covered.countP fun estimate =>
      estimate.before > estimate.after && estimate.advance estimate.schedule == 0)),
    ("p90WithObservedScheduleFixedNs", toJson withFixedSchedule),
    ("offersWithAllFourStreamPredecessors", toJson withStreams.length),
    ("tailOffersWithAllFourStreamPredecessors", toJson (estimates.countP fun (ttft, estimate) =>
      ttft ≥ tailCut && estimate.any (·.stream.isSome)))] ++
    (if withStreams.isEmpty then [] else [
      ("advanceLowerWithFixedScheduleAndStreamNs", DecodeWaitAudit.distribution (withStreams.map Prod.fst)),
      ("advanceUpperWithFixedScheduleAndStreamNs", DecodeWaitAudit.distribution (withStreams.map Prod.snd)),
      ("p90LowerWithFixedScheduleAndStreamNs", toJson (withFixedDependency (·.stream) Prod.fst)),
      ("p90UpperWithFixedScheduleAndStreamNs", toJson (withFixedDependency (·.stream) Prod.snd))]) ++
    (if readers == 0 then [] else [
      ("offersWithAllFourAttestedKvReaders", toJson readers),
      ("offersWithAllFourObservedReaderDependencies", toJson readerFloors.length),
      ("tailOffersWithAllFourObservedReaderDependencies", toJson (estimates.countP fun (ttft, estimate) =>
        ttft ≥ tailCut && estimate.any (·.readerDependency.isSome)))] ++
      if readerFloors.isEmpty then [] else [
        ("advanceLowerWithFixedReaderDependenciesNs", DecodeWaitAudit.distribution (readerFloors.map Prod.fst)),
        ("advanceUpperWithFixedReaderDependenciesNs", DecodeWaitAudit.distribution (readerFloors.map Prod.snd)),
        ("p90LowerWithFixedReaderDependenciesNs", toJson (withFixedDependency (·.readerDependency) Prod.fst)),
        ("p90UpperWithFixedReaderDependenciesNs", toJson (withFixedDependency (·.readerDependency) Prod.snd))])))]

private def summarizeNative (rows : List Row) : List (String × Json) := Id.run do
  let observed := rows.filterMap (·.prefillNative)
  if observed.isEmpty then return []
  let sharedClockRows := observed.filter sharedRankClock
  let maxRank (ranks : List PrefillPoolTiming.Row) (interval : PrefillPoolTiming.Row → Nat) :=
    (ranks.map interval).foldl max 0
  let dist (interval : PrefillPoolTiming.Row → Nat) :=
    DecodeWaitAudit.distribution (observed.map (maxRank · interval))
  let replay (advance : List PrefillPoolTiming.Row → Nat) :=
    p90 (rows.map fun row => row.clientTtftNs - (row.prefillNative.map advance).getD 0)
  let readyWait (rank : PrefillPoolTiming.Row) := rank.forwardNs - rank.polledNs
  let earlierPoll (rank : PrefillPoolTiming.Row) := rank.polledNs - rank.peerOverlapBound
  let latestPollAdvance (ranks : List PrefillPoolTiming.Row) :=
    maxRank ranks (·.polledNs) - maxRank ranks earlierPoll
  let checkedStreamWork (ranks : List PrefillPoolTiming.Row) :=
    sharedRankClock ranks && ranks.all (·.gpuIssue.isSome) && ranks.any (·.sameStreamFloor.isSome)
  let afterStreamFloor (ranks : List PrefillPoolTiming.Row) :=
    let floor := maxRank ranks (fun rank => rank.sameStreamFloor.getD 0)
    max (maxRank ranks (·.polledNs)) floor - max (maxRank ranks earlierPoll) floor
  let streamRows := observed.filter checkedStreamWork
  let streamDetails := if streamRows.isEmpty then [] else
    [("offersWithObservedSameStreamWork", toJson streamRows.length),
     ("offersWithAllModeledPollSavingsHiddenBySameStreamWork", toJson (streamRows.countP fun ranks =>
       latestPollAdvance ranks > 0 && afterStreamFloor ranks == 0)),
     ("advanceAfterObservedSameStreamWorkNs", DecodeWaitAudit.distribution (streamRows.map afterStreamFloor)),
     ("p90ApplyingIdealOverlapAfterSameStreamWorkNs", toJson (replay fun ranks =>
       if checkedStreamWork ranks then afterStreamFloor ranks else 0))]
  let tailCut := (p90 (rows.map (·.clientTtftNs))).getD 0
  let tail := rows.filter fun row => row.clientTtftNs ≥ tailCut
  let device := observed.flatMap (fun ranks => ranks.filterMap PrefillPoolTiming.Row.pollToKernelBounds)
  let deviceDetails := if device.isEmpty then [] else [
    ("rankLoadsWithDeviceIssue", toJson device.length),
    ("offersWithAllFourDeviceIssues", toJson (observed.countP fun ranks =>
      ranks.all fun rank => rank.gpuIssue.isSome)),
    ("pollToFirstKernelLowerNs", DecodeWaitAudit.distribution (device.map Prod.fst)),
    ("pollToFirstKernelUpperNs", DecodeWaitAudit.distribution (device.map Prod.snd)),
    ("markerHostBracketWidthNs", DecodeWaitAudit.distribution (device.map fun (lower, upper) => upper - lower))]
  return [("nativePrefill", Json.mkObj ([
    ("offersWithAllFourRanks", toJson observed.length),
    ("offersWithoutAllFourRanks", toJson (rows.length - observed.length)),
    ("offersWithOneSharedRankClock", toJson sharedClockRows.length),
    ("offersWithUnboundRankClocks", toJson (observed.length - sharedClockRows.length)),
    ("offersAtOrAboveClientP90", toJson tail.length),
    ("tailOffersWithAllFourRanks", toJson (tail.countP (·.prefillNative.isSome))),
    ("tailOffersWithObservedSameStreamWork", toJson (tail.countP fun row => row.prefillNative.any checkedStreamWork)),
    ("maxRankReadNs", dist (fun rank => rank.readFinishedNs - rank.slotReadyNs)),
    ("maxRankSlotFenceNs", dist (fun rank => rank.slotReadyNs - rank.dequeuedNs)),
    ("maxRankHostReadyToForwardNs", dist readyWait),
    ("maxRankIdealPeerOverlapNs", dist PrefillPoolTiming.Row.peerOverlapBound),
    ("latestPollAdvanceWithIdealPeerOverlapNs", DecodeWaitAudit.distribution (sharedClockRows.map latestPollAdvance)),
    ("p90ApplyingIdealPeerOverlapToLatestPollNs", toJson (replay fun ranks =>
      if sharedRankClock ranks then latestPollAdvance ranks else 0)),
    ("p90RemovingObservedHostReadyToForwardNs", toJson (replay (maxRank · readyWait)))] ++ deviceDetails ++ streamDetails ++
      PrefillPoolTiming.summarizeTransferWindows observed.flatten ++ summarizeTransferReplay rows tailCut))]

def summarize (rows : List Row) : List (String × Json) :=
  let matched := rows.filterMap (·.stages)
  let total := p90 (rows.map (·.clientTtftNs))
  let withoutStage (interval : Stages → Nat) :=
    p90 (rows.map fun row => row.clientTtftNs - (row.stages.map interval).getD 0)
  let observedPrefillAdmission := matched.filterMap (·.prefillAdmissionNs)
  [("profiledRequests", toJson rows.length), ("joinedRequests", toJson matched.length),
   ("clientP90Ns", toJson total),
   ("prefillGenerateNs", DecodeWaitAudit.distribution (matched.map (·.prefillGenerateNs))),
   ("decodeGenerateNs", DecodeWaitAudit.distribution (matched.map (·.decodeGenerateNs))),
   ("decodeAdmissionNs", DecodeWaitAudit.distribution (matched.map (·.decodeAdmissionNs))),
   ("p90WithoutPrefillGenerateNs", toJson (withoutStage (·.prefillGenerateNs))),
   ("p90WithoutDecodeGenerateNs", toJson (withoutStage (·.decodeGenerateNs))),
   ("p90WithoutDecodeAdmissionNs", toJson (withoutStage (·.decodeAdmissionNs)))] ++
  summarizeLongPromptHeadroom rows ++
  summarizeNative rows ++
  (if observedPrefillAdmission.isEmpty then [] else
    [("prefillAdmissionRequests", toJson observedPrefillAdmission.length),
     ("prefillAdmissionNs", DecodeWaitAudit.distribution observedPrefillAdmission),
     ("p90WithoutPrefillAdmissionNs", toJson (withoutStage fun s => s.prefillAdmissionNs.getD 0))])

end DynamoVerification.ServingTraceTail
