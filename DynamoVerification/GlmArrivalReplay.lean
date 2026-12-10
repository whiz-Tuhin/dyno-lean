import Lean.Data.Json

namespace DynamoVerification.GlmArrivalReplay

open Lean

structure Turn where
  profiled : Bool
  startNs : Nat
  durationNs : Nat
  clientDispatchNs : Nat
  deriving FromJson

def validChain (turns : List Turn) : Bool :=
  turns.head?.any (·.clientDispatchNs == 0) &&
    turns.all (fun turn => turn.durationNs > 0) &&
    (turns.zip turns.tail).all (fun (previous, next) =>
      (!previous.profiled || next.profiled) &&
      previous.startNs + previous.durationNs + next.clientDispatchNs ≤ next.startNs)

theorem earliestCausalSend {planned predecessorReady sent : Nat}
    (onOrAfterPlan : planned ≤ sent) (afterPredecessor : predecessorReady ≤ sent) :
    max planned predecessorReady ≤ sent := by omega

private structure Counts where
  offers : Nat := 0
  lateOffers : Nat := 0
  maxDelayNs : Nat := 0
  deriving ToJson

private def Counts.record (counts : Counts) (delay tolerance : Nat) : Counts :=
  ⟨counts.offers + 1, counts.lateOffers + (if delay > tolerance then 1 else 0), max counts.maxDelayNs delay⟩

private def Counts.combine (a b : Counts) : Counts :=
  ⟨a.offers + b.offers, a.lateOffers + b.lateOffers, max a.maxDelayNs b.maxDelayNs⟩

private structure Phases where
  warmup : Counts := {}
  profiling : Counts := {}
  deriving ToJson

private def Phases.record (counts : Phases) (turn : Turn) (delay tolerance : Nat) : Phases :=
  if turn.profiled then { counts with profiling := counts.profiling.record delay tolerance }
  else { counts with warmup := counts.warmup.record delay tolerance }

private def Phases.combine (a b : Phases) : Phases :=
  ⟨a.warmup.combine b.warmup, a.profiling.combine b.profiling⟩

private def simulate (turns : List Turn) (addedService tolerance : Nat) (retainClientDispatch : Bool) : Phases :=
  let (_, counts) := turns.foldl (fun (previousEnd, counts) turn =>
    let dispatch := if retainClientDispatch then turn.clientDispatchNs else 0
    let sent := max turn.startNs (previousEnd + dispatch)
    (sent + turn.durationNs + addedService, counts.record turn (sent - turn.startNs) tolerance))
    (0, {})
  counts

def screen (chains : List (List Turn)) (tolerance : Nat) (caps : List Nat) : Json :=
  toJson (caps.map fun cap => Json.mkObj [
    ("addedServiceNs", toJson cap),
    ("zeroClientDispatch", toJson (chains.foldl (fun counts chain =>
      counts.combine (simulate chain cap tolerance false)) ({} : Phases))),
    ("retainClientDispatch", toJson (chains.foldl (fun counts chain =>
      counts.combine (simulate chain cap tolerance true)) ({} : Phases)))])

end DynamoVerification.GlmArrivalReplay
