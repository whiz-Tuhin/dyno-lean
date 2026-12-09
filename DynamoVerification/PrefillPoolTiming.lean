import DynamoVerification.DecodeWaitAudit

namespace DynamoVerification.PrefillPoolTiming

open Lean

structure Row where
  queuedNs : Nat
  dequeuedNs : Nat
  slotReadyNs : Nat
  readFinishedNs : Nat
  publishedNs : Nat
  polledNs : Nat
  scheduledNs : Nat
  forwardNs : Nat
  deriving FromJson

def Row.valid (r : Row) : Bool :=
  r.queuedNs ≤ r.dequeuedNs && r.dequeuedNs ≤ r.slotReadyNs && r.slotReadyNs ≤ r.readFinishedNs &&
  r.readFinishedNs ≤ r.publishedNs && r.publishedNs ≤ r.polledNs &&
  r.polledNs ≤ r.forwardNs && r.scheduledNs ≤ r.forwardNs

/-- A scheduler may choose the request before the pool is ready. That ordering adds no post-poll scheduling wait. -/
theorem partitionAfterPoll (polled scheduled forward : Nat) (hp : polled ≤ forward)
    (hs : scheduled ≤ forward) :
    (scheduled - polled) + (forward - max polled scheduled) = forward - polled := by omega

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
   ("readyAndScheduledToHostForward", distribution (rows.map fun r => r.forwardNs - max r.polledNs r.scheduledNs))]

/-- All six boundary timestamps are from one profiler capture. A kernel can start before the API returns. -/
structure GpuRow where
  markerStartNs : Nat
  markerEndNs : Nat
  apiStartNs : Nat
  apiEndNs : Nat
  kernelStartNs : Nat
  kernelEndNs : Nat
  graphLaunch : Bool
  deriving FromJson

def GpuRow.valid (r : GpuRow) : Bool :=
  r.markerStartNs ≤ r.apiStartNs && r.apiStartNs < r.apiEndNs && r.apiEndNs ≤ r.markerEndNs &&
  r.apiStartNs ≤ r.kernelStartNs && r.kernelStartNs < r.kernelEndNs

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
