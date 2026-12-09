import Lean

namespace DynamoVerification.PrefillWorkspace

open Lean

structure Context where
  nativeId : Nat
  attended : Nat
  estimatedCompute : Nat
  deriving FromJson

structure Sample where
  workspaceCap : Option Nat
  tokenBudget : Nat
  generationEstimate : Nat
  candidates : List Context
  admitted : List Nat
  issued : Option (List Nat)
  deriving FromJson

private def fit (remaining : Nat) : List Context → List Context
  | [] => []
  | next :: rest =>
    if next.attended ≤ remaining then next :: fit (remaining - next.attended) rest else []

/-- The pinned executor retains the first context for progress, then admits a prefix that fits. -/
def expected (candidates : List Context) (cap : Option Nat) : List Context :=
  match candidates, cap with
  | first :: rest, some limit =>
    first :: if first.attended ≤ limit then fit (limit - first.attended) rest else []
  | _, _ => candidates

theorem retains_first (first : Context) (rest : List Context) (cap : Option Nat) :
    (expected (first :: rest) cap).head? = some first := by cases cap <;> rfl

def valid (sample : Sample) : Bool :=
  let ids := sample.candidates.map (·.nativeId)
  !ids.isEmpty && ids.eraseDups == ids && sample.tokenBudget > 0 &&
    sample.admitted == (expected sample.candidates sample.workspaceCap).map (·.nativeId) &&
    sample.issued.all fun ids => ids.eraseDups == ids

def estimate (sample : Sample) : Nat :=
  (sample.candidates.take sample.admitted.length |>.map (·.estimatedCompute)).sum + sample.generationEstimate

def forwardMatches (sample : Sample) : Bool :=
  sample.issued.any fun issued => issued.mergeSort == sample.admitted.mergeSort

private def tokenDistribution (values : List Nat) : Json :=
  let sorted := values.mergeSort
  let atPercentile (p : Nat) := sorted[(p * sorted.length + 99) / 100 - 1]?
  Json.mkObj [("p50Tokens", toJson (atPercentile 50)), ("p90Tokens", toJson (atPercentile 90)),
              ("maxTokens", toJson sorted.getLast?)]

def summarize (samples : List Sample) : List (String × Json) :=
  let matched := samples.filter forwardMatches
  let capped := samples.filter (·.workspaceCap.isSome)
  let bounded := matched.filter fun sample => 10 * estimate sample ≥ 9 * sample.tokenBudget
  [("rankSamples", toJson samples.length), ("samplesWithWorkspaceCap", toJson capped.length),
   ("samplesWithWorkspaceDeferrals", toJson (capped.countP fun s => s.admitted.length < s.candidates.length)),
   ("deferredContexts", toJson (capped.map fun s => s.candidates.length - s.admitted.length).sum),
   ("workspaceCaps", toJson (capped.filterMap (·.workspaceCap)).eraseDups.mergeSort),
   ("samplesWithMatchingForward", toJson matched.length),
   ("matchedForwardsAtOrAbove90PercentEstimatedComputeBudget", toJson bounded.length),
   ("matchedForwardComputeEstimateTokens", tokenDistribution (matched.map estimate)),
   ("matchedForwardAttendedKvTokens", tokenDistribution (matched.map fun s =>
     (s.candidates.take s.admitted.length |>.map (·.attended)).sum))]

end DynamoVerification.PrefillWorkspace
