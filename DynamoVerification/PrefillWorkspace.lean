import Lean

namespace DynamoVerification.PrefillWorkspace

open Lean

structure Context where
  nativeId : Nat
  attended : Nat
  estimatedCompute : Nat
  deriving FromJson

structure MeasuredCandidate where
  nativeId : Nat
  offerId : String
  deriving FromJson

structure Sample where
  workspaceCap : Option Nat
  tokenBudget : Nat
  generationEstimate : Nat
  candidates : List Context
  admitted : List Nat
  issued : Option (List Nat)
  measuredCandidates : Option (List MeasuredCandidate) := none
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

theorem uncapped_keeps_all (candidates : List Context) : expected candidates none = candidates := by
  cases candidates <;> rfl

def valid (sample : Sample) : Bool :=
  let ids := sample.candidates.map (·.nativeId)
  let measured := sample.measuredCandidates.getD []
  !ids.isEmpty && ids.eraseDups == ids && sample.tokenBudget > 0 &&
    sample.admitted == (expected sample.candidates sample.workspaceCap).map (·.nativeId) &&
    sample.issued.all (fun ids => ids.eraseDups == ids) &&
    (measured.map (·.nativeId)).eraseDups.length == measured.length &&
    measured.all (fun row => !row.offerId.isEmpty && ids.contains row.nativeId)

def estimate (sample : Sample) : Nat :=
  (sample.candidates.take sample.admitted.length |>.map (·.estimatedCompute)).sum + sample.generationEstimate

def forwardMatches (sample : Sample) : Bool :=
  sample.issued.any fun issued => issued.mergeSort == sample.admitted.mergeSort

private def admittedKv (sample : Sample) : Nat :=
  (sample.candidates.take sample.admitted.length |>.map (·.attended)).sum

/-- A diagnostic for unused capacity after the existing prefix gate. It preserves
the admitted prefix and asks whether one smaller request behind the first deferred
request would fit both limits at the scheduler's recorded estimates. -/
def singleBackfill (sample : Sample) : Option Context := do
  let cap ← sample.workspaceCap
  let usedKv := admittedKv sample
  let usedCompute := estimate sample
  if usedKv > cap || usedCompute > sample.tokenBudget then none
  else
    (sample.candidates.drop (sample.admitted.length + 1)).find? fun ctx =>
      0 < ctx.attended && ctx.attended ≤ cap - usedKv && ctx.estimatedCompute ≤ sample.tokenBudget - usedCompute

theorem addingOneFits (used next limit : Nat) (baselineFits : used ≤ limit)
    (withinRemainder : next ≤ limit - used) : used + next ≤ limit := by omega

private def uniqueOffers (rows : List MeasuredCandidate) : Nat :=
  (rows.foldl (fun (known : Std.HashSet String) row => known.insert row.offerId) {}).size

private def tokenDistribution (values : List Nat) : Json :=
  let sorted := values.mergeSort
  let atPercentile (p : Nat) := sorted[(p * sorted.length + 99) / 100 - 1]?
  Json.mkObj [("p50Tokens", toJson (atPercentile 50)), ("p90Tokens", toJson (atPercentile 90)),
              ("maxTokens", toJson sorted.getLast?)]

def summarize (samples : List Sample) : List (String × Json) :=
  let matched := samples.filter forwardMatches
  let capped := samples.filter (·.workspaceCap.isSome)
  let bounded := matched.filter fun sample => 10 * estimate sample ≥ 9 * sample.tokenBudget
  let backfill := matched.filterMap fun sample => (singleBackfill sample).map fun ctx => (sample, ctx)
  let measured := samples.flatMap fun sample => sample.measuredCandidates.getD []
  let measuredDeferred := matched.flatMap fun sample =>
    (sample.measuredCandidates.getD []).filter fun row => !sample.admitted.contains row.nativeId
  let measuredBackfill := backfill.flatMap fun (sample, ctx) =>
    (sample.measuredCandidates.getD []).filter fun row => row.nativeId == ctx.nativeId
  [("rankSamples", toJson samples.length), ("samplesWithWorkspaceCap", toJson capped.length),
   ("samplesWithWorkspaceDeferrals", toJson (capped.countP fun s => s.admitted.length < s.candidates.length)),
   ("deferredContexts", toJson (capped.map fun s => s.candidates.length - s.admitted.length).sum),
   ("workspaceCaps", toJson (capped.filterMap (·.workspaceCap)).eraseDups.mergeSort),
   ("samplesWithMatchingForward", toJson matched.length),
   ("matchedForwardsAtOrAbove90PercentEstimatedComputeBudget", toJson bounded.length),
   ("matchedForwardComputeEstimateTokens", tokenDistribution (matched.map estimate)),
   ("matchedForwardAttendedKvTokens", tokenDistribution (matched.map admittedKv)),
   ("matchedRankForwardsWithOneFittingBackfill", toJson backfill.length),
   ("hypotheticalBackfillComputeTokens", tokenDistribution (backfill.map (·.2.estimatedCompute))),
   ("hypotheticalBackfillAttendedKvTokens", tokenDistribution (backfill.map (·.2.attended))),
   ("independentlyJoinedCandidateOffers", toJson (uniqueOffers measured)),
   ("independentlyJoinedDeferredOffersInMatchedForwards", toJson (uniqueOffers measuredDeferred)),
   ("independentlyJoinedOffersFittingBackfill", toJson (uniqueOffers measuredBackfill))]

end DynamoVerification.PrefillWorkspace
