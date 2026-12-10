import DynamoVerification.DecodeWaitAudit

namespace DynamoVerification.PrefillPoolTiming

open Lean

/-- Host observations bracket the transfer. A terminal poll records when software saw success. -/
structure TransferPollWindow where
  bytes : Nat
  submitBeforeNs : Nat
  submitAfterNs : Nat
  lastPendingBeforeNs : Option Nat := none
  terminalObservedNs : Nat
  deriving FromJson

structure PeerGroup where
  peer : Nat
  tier : String
  startNs : Nat
  endNs : Nat
  bytes : Nat
  observedTransfers : Option (List TransferPollWindow) := none
  nextPairEligible : Option Bool := none
  deriving FromJson

structure PeerReads where
  localPeer : Nat
  bytes : Nat
  groups : List PeerGroup
  deriving FromJson

structure TraceInterval where
  startNs : Nat
  endNs : Nat
  deriving FromJson

structure OrderingWaitMarker where
  startNs : Nat
  endNs : Nat
  forwardMarkerId : String
  threadId : Nat
  deriving FromJson

structure ExternalEventWait where
  enqueueStartNs : Option Nat := none
  enqueueEndNs : Nat
  readyNs : Nat
  sourceStream : Nat
  launchStream : Nat
  eventId : Nat
  eventSyncId : Nat
  orderingWaitMarker : Option OrderingWaitMarker := none
  deriving FromJson

structure GraphLaunchStreamMarker where
  startNs : Nat
  endNs : Nat
  contextId : Nat
  nodeContextId : Nat
  streamId : Nat
  deriving FromJson

structure KvReader where
  symbol : String
  graphId : Option Nat := none
  graphNodeId : Option Nat := none
  externalEvent : Option ExternalEventWait := none
  launchStreamMarker : Option GraphLaunchStreamMarker := none
  deriving FromJson

/-- All six profiler timestamps use one capture. A kernel can start before the API returns. -/
structure GpuRow where
  markerStartNs : Nat
  markerEndNs : Nat
  apiStartNs : Nat
  apiEndNs : Nat
  kernelStartNs : Nat
  kernelEndNs : Nat
  graphLaunch : Bool
  sameStreamPredecessor : Option TraceInterval := none
  kvReader : Option KvReader := none
  forwardMarkerId : Option String := none
  profilerThreadId : Option Nat := none
  deriving FromJson

def GpuRow.valid (r : GpuRow) : Bool :=
  r.markerStartNs ≤ r.apiStartNs && r.apiStartNs < r.apiEndNs && r.apiEndNs ≤ r.markerEndNs &&
  r.apiStartNs ≤ r.kernelStartNs && r.kernelStartNs < r.kernelEndNs &&
  r.sameStreamPredecessor.all (fun prior =>
    !r.graphLaunch && prior.startNs < prior.endNs && prior.endNs ≤ r.kernelStartNs) &&
  r.kvReader.all fun reader =>
    !reader.symbol.isEmpty &&
      (if r.graphLaunch then reader.graphId.any (· > 0) && reader.graphNodeId.any (· > 0)
       else reader.graphId.isNone && reader.graphNodeId.isNone) &&
      reader.launchStreamMarker.all (fun marker =>
        r.graphLaunch && marker.contextId == marker.nodeContextId && 0 < marker.streamId &&
        r.markerStartNs ≤ marker.startNs && marker.startNs ≤ r.apiStartNs &&
        r.apiEndNs ≤ marker.endNs && marker.endNs ≤ r.markerEndNs &&
        reader.externalEvent.all (fun event =>
          event.launchStream == marker.streamId && event.enqueueStartNs.any (fun start =>
            start < event.enqueueEndNs && (match event.orderingWaitMarker with
            | none => r.markerStartNs ≤ start
            | some ordering => ordering.startNs ≤ start && event.enqueueEndNs ≤ ordering.endNs &&
                ordering.endNs ≤ r.markerStartNs && !ordering.forwardMarkerId.isEmpty &&
                r.forwardMarkerId == some ordering.forwardMarkerId && 0 < ordering.threadId &&
                r.profilerThreadId == some ordering.threadId)))) &&
      reader.externalEvent.all (fun event =>
        event.eventSyncId > 0 && event.sourceStream != event.launchStream &&
        (event.orderingWaitMarker.isNone || reader.launchStreamMarker.isSome) &&
        event.enqueueEndNs ≤ r.apiStartNs && 0 < event.readyNs && event.readyNs ≤ r.kernelStartNs)

structure AnchoredGpuIssue where
  markerPushedNs : Nat
  profiler : GpuRow
  deriving FromJson

structure Row where
  rank : Option Nat := none
  monotonicClock : Option String := none
  queuedNs : Nat
  dequeuedNs : Nat
  slotReadyNs : Nat
  readFinishedNs : Nat
  publishedNs : Nat
  polledNs : Nat
  scheduledNs : Nat
  forwardNs : Nat
  peerReads : Option PeerReads := none
  gpuIssue : Option AnchoredGpuIssue := none
  leaseDeadlineNs : Option Nat := none
  deriving FromJson

private def sequential : List PeerGroup → Bool
  | [] | [_] => true
  | first :: next :: rest => first.endNs ≤ next.startNs && sequential (next :: rest)

private def observationsOrdered : List TransferPollWindow → Bool
  | [] | [_] => true
  | first :: next :: rest => first.submitAfterNs ≤ next.submitBeforeNs &&
      first.terminalObservedNs ≤ next.terminalObservedNs && observationsOrdered (next :: rest)

private def PeerGroup.transfersValid (group : PeerGroup) (localPeer : Nat) : Bool :=
  group.observedTransfers.all fun transfers =>
    group.peer != localPeer && !transfers.isEmpty && (transfers.map (·.bytes)).sum == group.bytes &&
    observationsOrdered transfers && transfers.all fun row =>
      row.bytes > 0 && group.startNs ≤ row.submitBeforeNs && row.submitBeforeNs ≤ row.submitAfterNs &&
      row.submitAfterNs ≤ row.terminalObservedNs && row.terminalObservedNs ≤ group.endNs &&
      row.lastPendingBeforeNs.all (fun pending => row.submitAfterNs ≤ pending && pending ≤ row.terminalObservedNs)

private def PeerGroup.singleTransfer (group : PeerGroup) : Option TransferPollWindow :=
  match group.observedTransfers with
  | some [window] => some window
  | _ => none

private def markedPairsValid (localPeer : Nat) : List PeerGroup → Bool
  | [] => true
  | [last] => last.nextPairEligible != some true
  | first :: second :: rest =>
    (first.nextPairEligible != some true ||
      (first.peer != localPeer && second.peer != localPeer && first.peer != second.peer &&
       first.singleTransfer.isSome && second.singleTransfer.isSome)) &&
    markedPairsValid localPeer (second :: rest)

private def PeerReads.valid (reads : PeerReads) (start stop : Nat) : Bool :=
  let ids := reads.groups.map fun g => (g.peer, g.tier)
  reads.bytes > 0 && (reads.groups.map (·.bytes)).sum == reads.bytes &&
    ids.eraseDups == ids && sequential reads.groups && markedPairsValid reads.localPeer reads.groups &&
    reads.groups.all fun g =>
      (g.tier == "gpu" || g.tier == "host") && g.bytes > 0 &&
        start ≤ g.startNs && g.startNs ≤ g.endNs && g.endNs ≤ stop && g.transfersValid reads.localPeer

def Row.valid (r : Row) : Bool :=
  r.queuedNs ≤ r.dequeuedNs && r.dequeuedNs ≤ r.slotReadyNs && r.slotReadyNs ≤ r.readFinishedNs &&
  r.readFinishedNs ≤ r.publishedNs && r.publishedNs ≤ r.polledNs &&
  r.polledNs ≤ r.forwardNs && r.scheduledNs ≤ r.forwardNs &&
  r.leaseDeadlineNs.all (r.readFinishedNs < ·) &&
  r.peerReads.all (·.valid r.slotReadyNs r.readFinishedNs) &&
  r.gpuIssue.all (fun timing => r.forwardNs ≤ timing.markerPushedNs && timing.profiler.valid)

def Row.pollToKernelBounds (row : Row) : Option (Nat × Nat) :=
  row.gpuIssue.map fun issue =>
    let markerToKernel := issue.profiler.kernelStartNs - issue.profiler.markerStartNs
    (row.forwardNs - row.polledNs + markerToKernel, issue.markerPushedNs - row.polledNs + markerToKernel)

private def Row.profilerCompletionBounds (row : Row) (issue : AnchoredGpuIssue) (completionNs : Nat) : Nat × Nat :=
  let inHostClock (anchor : Nat) :=
    (Int.ofNat anchor + Int.ofNat completionNs - Int.ofNat issue.profiler.markerStartNs).toNat
  (inHostClock row.forwardNs, inHostClock issue.markerPushedNs)

/-- Host-clock bracket for the end of the preceding recorded work on the same stream. -/
def Row.sameStreamCompletion (row : Row) : Option (Nat × Nat) := do
  let issue ← row.gpuIssue
  let prior ← issue.profiler.sameStreamPredecessor
  return row.profilerCompletionBounds issue prior.endNs

/-- A CUDA event on a different stream constrains the selected launch only when the trace links the wait. -/
def Row.kvReaderDependencyCompletion (row : Row) : Option (Nat × Nat) := do
  let issue ← row.gpuIssue
  let reader ← issue.profiler.kvReader
  let sameStreamEnd := (issue.profiler.sameStreamPredecessor.map (·.endNs)).getD 0
  let eventReady := (reader.externalEvent.map (·.readyNs)).getD 0
  let dependency := max sameStreamEnd eventReady
  if dependency == 0 then none else some (row.profilerCompletionBounds issue dependency)

def Row.sameStreamFloor (row : Row) : Option Nat := row.sameStreamCompletion.map Prod.fst

/-- Translate the profiler duration from a marker whose host timestamp is known only within a bracket. -/
theorem pollToKernel_bounds (poll before marker after delta : Nat) (hp : poll ≤ before)
    (hbefore : before ≤ marker) (hafter : marker ≤ after) :
    before - poll + delta ≤ marker - poll + delta ∧ marker - poll + delta ≤ after - poll + delta := by
  omega

/-- A scheduler may choose the request before the pool is ready. That ordering adds no post-poll scheduling wait. -/
theorem partitionAfterPoll (polled scheduled forward : Nat) (hp : polled ≤ forward)
    (hs : scheduled ≤ forward) :
    (scheduled - polled) + (forward - max polled scheduled) = forward - polled := by omega

private def PeerReads.remotePeerDurations (reads : PeerReads) : List Nat :=
  let remote := reads.groups.filter (·.peer != reads.localPeer)
  let peers := (remote.map (·.peer)).eraseDups
  peers.map fun peer =>
    ((remote.filter (·.peer == peer)).map fun g => g.endNs - g.startNs).sum

def Row.peerOverlapBound (row : Row) : Nat :=
  let durations := (row.peerReads.map PeerReads.remotePeerDurations).getD []
  durations.sum - durations.foldl max 0

/-- At fixed per-peer service times, overlap can remove at most the work outside one longest peer. -/
theorem max_peer_overlap_saving (serialized longest actual : Nat) (lower : longest ≤ actual) :
    serialized - actual ≤ serialized - longest := by omega

private def summarizePeerReads (samples : List PeerReads) : List (String × Json) :=
  if samples.isEmpty then [] else
    let groups := samples.map PeerReads.remotePeerDurations
    let multi := groups.filter (·.length > 1)
    [("loadsWithPeerGroups", toJson samples.length),
     ("loadsWithMultipleRemotePeers", toJson multi.length),
     ("multiPeerSerialReadTime", DecodeWaitAudit.distribution (multi.map (·.sum))),
     ("multiPeerIdealOverlapSavings", DecodeWaitAudit.distribution (multi.map fun ds => ds.sum - ds.foldl max 0))]

private def observedOutstanding (transfers : List TransferPollWindow) : Nat :=
  (transfers.foldl (fun (covered, priorEnd) row =>
    (covered + (row.terminalObservedNs - max priorEnd row.submitBeforeNs), max priorEnd row.terminalObservedNs)) (0, 0)).1

/-- Optimistic overlap at fixed observed time outstanding per peer. Tiers of the same peer stay serial. -/
def Row.observedRemoteOverlap (row : Row) : Option Nat := do
  let reads ← row.peerReads
  let remote := reads.groups.filter (·.peer != reads.localPeer)
  let durations ← remote.mapM fun group => do
    let transfers ← group.observedTransfers
    return (group.peer, observedOutstanding transfers)
  let byPeer := (durations.map Prod.fst).eraseDups.map fun peer =>
    ((durations.filter (fun (id, _) => id == peer)).map Prod.snd).sum
  return byPeer.sum - byPeer.foldl max 0

/-- The first result is the maximum saving on this list. The second is the
maximum after dropping its first group. Taking a pair consumes both groups. -/
private def adjacentPairBounds (saving : α → α → Nat) : List α → Nat × Nat
  | [] => (0, 0)
  | first :: rest =>
    let (skip, skipTwo) := adjacentPairBounds saving rest
    let paired := (rest.head?.map fun next => saving first next + skipTwo).getD 0
    (max skip paired, skip)

private inductive PairPlan (saving : α → α → Nat) : List α → Nat → Prop where
  | done : PairPlan saving [] 0
  | skip : PairPlan saving rest total → PairPlan saving (first :: rest) total
  | pair : actual ≤ saving first second → PairPlan saving rest total →
      PairPlan saving (first :: second :: rest) (actual + total)

private theorem pairPlanBound (plan : PairPlan saving groups actual) :
    actual ≤ (adjacentPairBounds saving groups).1 := by
  induction plan with
  | done => simp [adjacentPairBounds]
  | skip _ ih =>
    simpa only [adjacentPairBounds, Prod.fst] using
      Nat.le_trans ih (Nat.le_max_left _ _)
  | pair allowed _ ih =>
    have add := Nat.add_le_add allowed ih
    simpa only [adjacentPairBounds, List.head?_cons, Option.map_some, Option.getD_some] using
      Nat.le_trans add (Nat.le_max_right _ _)

private structure CandidateGroup where
  peer : Nat
  outstandingNs : Nat
  nextPairEligible : Option Bool

private def Row.candidateGroups (row : Row) : Option (List CandidateGroup) := do
  let reads ← row.peerReads
  reads.groups.mapM fun group => do
    if group.peer != reads.localPeer && group.observedTransfers.isNone then none
    else
      let duration := (group.singleTransfer.map fun read =>
        read.terminalObservedNs - read.submitBeforeNs).getD 0
      return ⟨group.peer, duration, group.nextPairEligible⟩

private def pairSaving (left right : CandidateGroup) : Nat :=
  if left.peer == right.peer || left.nextPairEligible == some false then 0
  else min left.outstandingNs right.outstandingNs

/-- A local or split-descriptor read stays in the order without a pair credit.
Unknown eligibility still contributes to this fixed-service ceiling. -/
def Row.observedCandidateOverlap (row : Row) : Option Nat :=
  row.candidateGroups.map fun groups => (adjacentPairBounds pairSaving groups).1

private def greedyOverlap : List CandidateGroup → Nat
  | [] | [_] => 0
  | first :: second :: rest =>
    if first.nextPairEligible == some true then
      pairSaving first second + greedyOverlap rest
    else greedyOverlap (second :: rest)

private theorem greedyIsPairPlan (groups : List CandidateGroup) :
    PairPlan pairSaving groups (greedyOverlap groups) := by
  match groups with
  | [] => exact .done
  | [group] => exact .skip (.done)
  | first :: second :: rest =>
    simp only [greedyOverlap]
    split
    · exact .pair (Nat.le_refl _) (greedyIsPairPlan rest)
    · exact .skip (greedyIsPairPlan (second :: rest))

private theorem greedyOverlap_le_bound (groups : List CandidateGroup) :
    greedyOverlap groups ≤ (adjacentPairBounds pairSaving groups).1 :=
  pairPlanBound (greedyIsPairPlan groups)

/-- Replay the staged candidate's greedy order when the stock capture observed
each descriptor eligibility decision and the destination read lease. -/
def Row.leaseQualifiedCandidateOverlap (row : Row) : Option Nat := do
  let deadline ← row.leaseDeadlineNs
  let groups ← row.candidateGroups
  if row.readFinishedNs < deadline && groups.all (·.nextPairEligible.isSome) then
    some (greedyOverlap groups)
  else none

def summarizeTransferWindows (rows : List Row) : List (String × Json) :=
  let peerGroups := (rows.filterMap (·.peerReads)).flatMap (·.groups)
  let windows := peerGroups.filterMap (·.observedTransfers)
  if windows.isEmpty then [] else
    [("remoteGroupsWithNativeTransferWindows", toJson windows.length),
     ("observedNativeTransfers", toJson (windows.map (·.length)).sum),
     ("observedOutstandingUnionPerPeerGroupNs", DecodeWaitAudit.distribution (windows.map observedOutstanding))]

def summarize (rows : List Row) : List (String × Json) :=
  let distribution := DecodeWaitAudit.distribution
  [("checkedRankLoads", toJson rows.length),
   ("scheduledBeforePoll", toJson (rows.countP fun r => r.scheduledNs < r.polledNs)),
   ("moverQueue", distribution (rows.map fun r => r.dequeuedNs - r.queuedNs)),
   ("slotFence", distribution (rows.map fun r => r.slotReadyNs - r.dequeuedNs)),
   ("read", distribution (rows.map fun r => r.readFinishedNs - r.slotReadyNs)),
   ("readToPublish", distribution (rows.map fun r => r.publishedNs - r.readFinishedNs)),
   ("publishToPoll", distribution (rows.map fun r => r.polledNs - r.publishedNs)),
   ("pollToSchedule", distribution (rows.map fun r => r.scheduledNs - r.polledNs)),
   ("readyAndScheduledToHostForward", distribution (rows.map fun r => r.forwardNs - max r.polledNs r.scheduledNs))] ++
  summarizePeerReads (rows.filterMap (·.peerReads)) ++ summarizeTransferWindows rows

def summarizeGpu (rows : List GpuRow) : List (String × Json) :=
  let distribution := DecodeWaitAudit.distribution
  let readers := rows.filterMap (·.kvReader)
  [("checkedForwardMarkers", toJson rows.length),
   ("graphLaunches", toJson (rows.countP (·.graphLaunch))),
   ("kernelBeganBeforeApiReturn", toJson (rows.countP fun r => r.kernelStartNs < r.apiEndNs)),
   ("markerToLaunchEntry", distribution (rows.map fun r => r.apiStartNs - r.markerStartNs)),
   ("launchCall", distribution (rows.map fun r => r.apiEndNs - r.apiStartNs)),
   ("launchEntryToKernel", distribution (rows.map fun r => r.kernelStartNs - r.apiStartNs)),
   ("firstKernelSpan", distribution (rows.map fun r => r.kernelEndNs - r.kernelStartNs))] ++
  if readers.isEmpty then [] else [
    ("attestedKvReaders", toJson readers.length),
    ("attestedReaderGraphNodes", toJson (readers.countP (·.graphNodeId.isSome))),
    ("attestedReadersWithObservedExternalEventWait", toJson (readers.countP (·.externalEvent.isSome)))]

end DynamoVerification.PrefillPoolTiming
