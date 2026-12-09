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
  deriving FromJson

structure PeerReads where
  localPeer : Nat
  bytes : Nat
  groups : List PeerGroup
  deriving FromJson

structure KernelInterval where
  startNs : Nat
  endNs : Nat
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
  sameStreamPredecessor : Option KernelInterval := none
  deriving FromJson

def GpuRow.valid (r : GpuRow) : Bool :=
  r.markerStartNs ≤ r.apiStartNs && r.apiStartNs < r.apiEndNs && r.apiEndNs ≤ r.markerEndNs &&
  r.apiStartNs ≤ r.kernelStartNs && r.kernelStartNs < r.kernelEndNs &&
  r.sameStreamPredecessor.all (fun prior =>
    !r.graphLaunch && prior.startNs < prior.endNs && prior.endNs ≤ r.kernelStartNs)

structure AnchoredGpuIssue where
  markerPushedNs : Nat
  profiler : GpuRow
  deriving FromJson

structure Row where
  rank : Option Nat := none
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

private def PeerReads.valid (reads : PeerReads) (start stop : Nat) : Bool :=
  let ids := reads.groups.map fun g => (g.peer, g.tier)
  reads.bytes > 0 && (reads.groups.map (·.bytes)).sum == reads.bytes &&
    ids.eraseDups == ids && sequential reads.groups &&
    reads.groups.all fun g =>
      (g.tier == "gpu" || g.tier == "host") && g.bytes > 0 &&
        start ≤ g.startNs && g.startNs ≤ g.endNs && g.endNs ≤ stop && g.transfersValid reads.localPeer

def Row.valid (r : Row) : Bool :=
  r.queuedNs ≤ r.dequeuedNs && r.dequeuedNs ≤ r.slotReadyNs && r.slotReadyNs ≤ r.readFinishedNs &&
  r.readFinishedNs ≤ r.publishedNs && r.publishedNs ≤ r.polledNs &&
  r.polledNs ≤ r.forwardNs && r.scheduledNs ≤ r.forwardNs &&
  r.peerReads.all (·.valid r.slotReadyNs r.readFinishedNs) &&
  r.gpuIssue.all (fun timing => r.forwardNs ≤ timing.markerPushedNs && timing.profiler.valid)

def Row.pollToKernelBounds (row : Row) : Option (Nat × Nat) :=
  row.gpuIssue.map fun issue =>
    let markerToKernel := issue.profiler.kernelStartNs - issue.profiler.markerStartNs
    (row.forwardNs - row.polledNs + markerToKernel, issue.markerPushedNs - row.polledNs + markerToKernel)

/-- Host-clock bracket for the end of the preceding recorded work on the same stream. -/
def Row.sameStreamCompletion (row : Row) : Option (Nat × Nat) := do
  let issue ← row.gpuIssue
  let prior ← issue.profiler.sameStreamPredecessor
  let inHostClock (anchor : Nat) :=
    (Int.ofNat anchor + Int.ofNat prior.endNs - Int.ofNat issue.profiler.markerStartNs).toNat
  return (inHostClock row.forwardNs, inHostClock issue.markerPushedNs)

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
  [("checkedForwardMarkers", toJson rows.length),
   ("graphLaunches", toJson (rows.countP (·.graphLaunch))),
   ("kernelBeganBeforeApiReturn", toJson (rows.countP fun r => r.kernelStartNs < r.apiEndNs)),
   ("markerToLaunchEntry", distribution (rows.map fun r => r.apiStartNs - r.markerStartNs)),
   ("launchCall", distribution (rows.map fun r => r.apiEndNs - r.apiStartNs)),
   ("launchEntryToKernel", distribution (rows.map fun r => r.kernelStartNs - r.apiStartNs)),
   ("firstKernelSpan", distribution (rows.map fun r => r.kernelEndNs - r.kernelStartNs))]

end DynamoVerification.PrefillPoolTiming
