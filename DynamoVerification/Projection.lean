import Std

namespace DynamoVerification.Projection

structure WorkerRank where
  workerId : Nat
  rank : Nat
  deriving DecidableEq, Hashable

structure ActivePrompt where
  workerRank : WorkerRank
  sequence : List Nat

structure Blocks where
  overlapBlocks : Nat
  additionalActiveBlocks : Nat
  deriving DecidableEq

/-- Depth of matching sequence hashes up to the first mismatch or the end of either sequence. -/
def commonPrefixDepth : List Nat → List Nat → Nat
  | left :: restLeft, right :: restRight =>
    if left = right then commonPrefixDepth restLeft restRight + 1 else 0
  | _, _ => 0

/-- A snapshot oracle over complete active registrations at a single worker and DP rank. -/
def overlapDepth (query : List Nat) (workerRank : WorkerRank) : List ActivePrompt → Nat
  | [] => 0
  | prompt :: rest =>
    let otherDepth := overlapDepth query workerRank rest
    if prompt.workerRank = workerRank then max (commonPrefixDepth query prompt.sequence) otherDepth
    else otherDepth

/-- Project membership-dependent blocks from a fixed snapshot of active prompts. -/
def project (prompts : List ActivePrompt) (workerRank : WorkerRank) (query : Option (List Nat)) : Blocks :=
  let sequence := query.getD []
  let overlap := overlapDepth sequence workerRank prompts
  ⟨overlap, sequence.length - overlap⟩

theorem commonPrefixDepth_le_query (query prompt : List Nat) : commonPrefixDepth query prompt ≤ query.length := by
  induction query generalizing prompt with
  | nil => simp [commonPrefixDepth]
  | cons hash query ih =>
    cases prompt with
    | nil => simp [commonPrefixDepth]
    | cons other prompt =>
      simp only [commonPrefixDepth, List.length_cons]
      split
      · exact Nat.succ_le_succ (ih prompt)
      · exact Nat.zero_le _

theorem overlapDepth_le_iff (query : List Nat) (workerRank : WorkerRank) (prompts : List ActivePrompt) (depth : Nat) :
    overlapDepth query workerRank prompts ≤ depth ↔
      ∀ prompt ∈ prompts, prompt.workerRank = workerRank → commonPrefixDepth query prompt.sequence ≤ depth := by
  induction prompts with
  | nil => simp [overlapDepth]
  | cons prompt rest ih =>
    by_cases sameRank : prompt.workerRank = workerRank <;>
      simp [overlapDepth, sameRank, Nat.max_le, ih]

theorem project_partition (prompts : List ActivePrompt) (workerRank : WorkerRank) (query : Option (List Nat)) :
    let projection := project prompts workerRank query
    projection.overlapBlocks + projection.additionalActiveBlocks = (query.getD []).length := by
  change overlapDepth (query.getD []) workerRank prompts +
    ((query.getD []).length - overlapDepth (query.getD []) workerRank prompts) = (query.getD []).length
  apply Nat.add_sub_of_le
  exact (overlapDepth_le_iff _ _ _ _).mpr (fun prompt _ _ => commonPrefixDepth_le_query _ prompt.sequence)

end DynamoVerification.Projection
