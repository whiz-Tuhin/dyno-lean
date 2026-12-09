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

end DynamoVerification.PrefillPoolTiming
