import DynamoVerification.Projection

namespace DynamoVerification.ProjectionFusion

open DynamoVerification.Projection (WorkerRank)

/-- One fixed observation on the query path. Lists enumerate the entries of the Rust sets and maps. -/
structure Edge where
  matchingBlocks : Nat
  fullRanks : List WorkerRank
  cutoffs : List (WorkerRank × Nat)

private def Edge.covers (edge : Edge) (rank : WorkerRank) : Bool :=
  decide (rank ∈ edge.fullRanks)

private def Edge.contribution (edge : Edge) (rank : WorkerRank) : Nat :=
  min ((edge.cutoffs.lookup rank).getD 0) edge.matchingBlocks

private def Edge.refines (edge : Edge) (activeCount : Nat) : Bool :=
  !edge.cutoffs.isEmpty || edge.fullRanks.length != activeCount

private def Edge.initialDepth (edge : Edge) (rank : WorkerRank) : Option Nat :=
  let blocks := edge.contribution rank
  if blocks > 0 then some blocks else none

private structure SeparateEntry where
  active : Bool
  depth : Option Nat

private def SeparateEntry.encoded (entry : SeparateEntry) : Option Nat :=
  if entry.active then some 0 else entry.depth

private def startSeparate (edge : Edge) (rank : WorkerRank) : SeparateEntry :=
  ⟨edge.covers rank, edge.initialDepth rank⟩

private def advanceSeparate (edge : Edge) (depth count : Nat) (rank : WorkerRank)
    (entry : SeparateEntry) : SeparateEntry :=
  if entry.active && !edge.covers rank then
    if !edge.cutoffs.isEmpty then ⟨false, some (depth + edge.contribution rank)⟩
    else if edge.fullRanks.length != count then ⟨false, some depth⟩
    else entry
  else entry

private def activeCount (tracked : List WorkerRank) (separate : WorkerRank → SeparateEntry) : Nat :=
  tracked.countP (fun rank => (separate rank).active)

private structure FusedState where
  pendingCount : Nat
  entries : WorkerRank → Option Nat

private def startFused (edge : Edge) : FusedState :=
  ⟨edge.fullRanks.length, fun rank =>
    match edge.initialDepth rank with
    | some depth => some depth
    | none => if edge.covers rank then some 0 else none⟩

private def advanceFusedEntry (edge : Edge) (depth count : Nat) (rank : WorkerRank)
    (entry : Option Nat) : Option Nat :=
  if edge.refines count && entry == some 0 && !edge.covers rank then
    some (depth + edge.contribution rank)
  else entry

private def advanceFused (tracked : List WorkerRank) (edge : Edge) (depth : Nat) (fused : FusedState) : FusedState :=
  let count := fused.pendingCount
  let resolved := tracked.countP (fun rank => fused.entries rank == some 0 && !edge.covers rank)
  ⟨if edge.refines count then count - resolved else count,
    fun rank => advanceFusedEntry edge depth count rank (fused.entries rank)⟩

private structure Agreement (tracked : List WorkerRank) (separate : WorkerRank → SeparateEntry)
    (fused : FusedState) : Prop where
  depthPositive : ∀ rank, (separate rank).depth ≠ some 0
  entries : ∀ rank, (separate rank).encoded = fused.entries rank
  count : activeCount tracked separate = fused.pendingCount
  activeTracked : ∀ rank, (separate rank).active → rank ∈ tracked

private theorem start_agrees (first : Edge)
    (disjoint : ∀ rank ∈ first.fullRanks, first.cutoffs.lookup rank = none) :
    Agreement first.fullRanks (startSeparate first) (startFused first) := by
  constructor
  · intro rank
    simp only [startSeparate, Edge.initialDepth]
    split
    · rename_i positive
      simp [Nat.ne_of_gt positive]
    · simp
  · intro rank
    cases covered : first.covers rank with
    | false =>
      simp only [startSeparate, startFused, SeparateEntry.encoded, covered, Bool.false_eq_true, if_false]
      cases first.initialDepth rank <;> rfl
    | true =>
      have missing := disjoint rank (by simpa [Edge.covers] using covered)
      simp [startSeparate, startFused, SeparateEntry.encoded, covered, Edge.initialDepth, Edge.contribution, missing]
  · simp [activeCount, startSeparate, startFused, Edge.covers]
  · intro rank member
    simpa [startSeparate, Edge.covers] using member

private theorem encoded_pending (entry : SeparateEntry) (positive : entry.depth ≠ some 0) :
    (entry.encoded == some 0) = entry.active := by
  cases active : entry.active <;> simp [SeparateEntry.encoded, active, positive]

private theorem advance_entry_agrees (edge : Edge) (depth count : Nat) (rank : WorkerRank)
    (entry : SeparateEntry) (valid : entry.depth ≠ some 0) (depthPositive : 0 < depth) :
    let next := advanceSeparate edge depth count rank entry
    next.depth ≠ some 0 ∧ next.encoded = advanceFusedEntry edge depth count rank entry.encoded ∧
      next.active = (entry.active && (!edge.refines count || edge.covers rank)) := by
  cases active : entry.active with
  | false =>
    simp [advanceSeparate, advanceFusedEntry, SeparateEntry.encoded, active, valid]
  | true =>
    cases covered : edge.covers rank with
    | true =>
      simp [advanceSeparate, advanceFusedEntry, SeparateEntry.encoded, active, covered, valid]
    | false =>
      cases empty : edge.cutoffs.isEmpty with
      | false =>
        simp [advanceSeparate, advanceFusedEntry, SeparateEntry.encoded, Edge.refines,
          active, covered, empty, Nat.ne_of_gt depthPositive]
      | true =>
        have noCutoffs := List.isEmpty_iff.mp empty
        have zero : edge.contribution rank = 0 := by simp [Edge.contribution, noCutoffs]
        by_cases same : edge.fullRanks.length = count <;>
          simp [advanceSeparate, advanceFusedEntry, SeparateEntry.encoded, Edge.refines,
            active, covered, empty, same, zero, valid, Nat.ne_of_gt depthPositive]

private theorem count_partition (ranks : List WorkerRank) (pending covers : WorkerRank → Bool) :
    ranks.countP pending =
      ranks.countP (fun rank => pending rank && covers rank) +
      ranks.countP (fun rank => pending rank && !covers rank) := by
  induction ranks with
  | nil => simp
  | cons rank rest ih =>
    simp only [List.countP_cons]
    cases pending rank <;> cases covers rank <;> simp_all <;> omega

private theorem advance_agrees (tracked : List WorkerRank) (edge : Edge) (depth : Nat)
    (separate : WorkerRank → SeparateEntry) (fused : FusedState) (agreement : Agreement tracked separate fused)
    (depthPositive : 0 < depth) :
    Agreement tracked (fun rank => advanceSeparate edge depth (activeCount tracked separate) rank (separate rank))
      (advanceFused tracked edge depth fused) := by
  let active := fun rank => (separate rank).active
  rw [agreement.count]
  have next := fun rank => advance_entry_agrees edge depth fused.pendingCount rank (separate rank)
    (agreement.depthPositive rank) depthPositive
  constructor
  · exact fun rank => (next rank).1
  · intro rank
    simpa only [advanceFused, ← agreement.entries rank] using (next rank).2.1
  · have marker : (fun rank => fused.entries rank == some 0) = active := by
      funext rank
      rw [← agreement.entries rank, encoded_pending _ (agreement.depthPositive rank)]
    have stillActive : (fun rank =>
        (advanceSeparate edge depth fused.pendingCount rank (separate rank)).active) =
        (fun rank => active rank && (!edge.refines fused.pendingCount || edge.covers rank)) := by
      funext rank
      exact (next rank).2.2
    have count : tracked.countP active = fused.pendingCount := agreement.count
    simp only [activeCount, advanceFused, stillActive]
    by_cases refine : edge.refines fused.pendingCount = true
    · have partition := count_partition tracked active edge.covers
      rw [count] at partition
      simp only [refine, Bool.not_true, Bool.false_or, if_true]
      have removed : (fun rank => fused.entries rank == some 0 && !edge.covers rank) =
          (fun rank => active rank && !edge.covers rank) := by
        funext rank
        rw [show (fused.entries rank == some 0) = active rank from congrFun marker rank]
      rw [removed]
      omega
    · simp [Bool.eq_false_iff.mpr refine, count]
  · intro rank kept
    rw [(next rank).2.2] at kept
    exact agreement.activeTracked rank (Bool.and_eq_true_iff.mp kept).1

private def finishSeparate (depth : Nat) (entry : SeparateEntry) : Option Nat :=
  if entry.active then some depth else entry.depth

private def finishFused (depth : Nat) (fused : FusedState) (rank : WorkerRank) : Option Nat :=
  if fused.pendingCount > 0 && fused.entries rank == some 0 then some depth else fused.entries rank

private theorem finish_agrees (tracked : List WorkerRank) (depth : Nat) (separate : WorkerRank → SeparateEntry)
    (fused : FusedState) (agreement : Agreement tracked separate fused) (rank : WorkerRank) :
    finishSeparate depth (separate rank) = finishFused depth fused rank := by
  by_cases active : (separate rank).active
  · have remaining : 0 < activeCount tracked separate :=
      List.countP_pos_iff.mpr ⟨rank, agreement.activeTracked rank active, active⟩
    rw [agreement.count] at remaining
    simp [finishSeparate, finishFused, ← agreement.entries rank, SeparateEntry.encoded, active, remaining]
  · simp [finishSeparate, finishFused, ← agreement.entries rank, SeparateEntry.encoded,
      Bool.eq_false_iff.mpr active, agreement.depthPositive rank]

private def walkSeparate (tracked : List WorkerRank) (depth : Nat)
    (separate : WorkerRank → SeparateEntry) : List Edge → WorkerRank → Option Nat
  | [] => fun rank => finishSeparate depth (separate rank)
  | edge :: rest =>
    let count := activeCount tracked separate
    if count = 0 then fun rank => finishSeparate depth (separate rank)
    else walkSeparate tracked (depth + edge.matchingBlocks)
      (fun rank => advanceSeparate edge depth count rank (separate rank)) rest

private def walkFused (tracked : List WorkerRank) (depth : Nat)
    (fused : FusedState) : List Edge → WorkerRank → Option Nat
  | [] => finishFused depth fused
  | edge :: rest =>
    if fused.pendingCount = 0 then finishFused depth fused
    else walkFused tracked (depth + edge.matchingBlocks) (advanceFused tracked edge depth fused) rest

private theorem walk_agrees (tracked : List WorkerRank) (edges : List Edge) (depth : Nat)
    (separate : WorkerRank → SeparateEntry) (fused : FusedState) (agreement : Agreement tracked separate fused)
    (positive : 0 < depth) : walkSeparate tracked depth separate edges = walkFused tracked depth fused edges := by
  induction edges generalizing depth separate fused with
  | nil => exact funext (finish_agrees tracked depth separate fused agreement)
  | cons edge rest ih =>
    by_cases noActive : fused.pendingCount = 0
    · simpa only [walkSeparate, walkFused, agreement.count, noActive, if_true] using
        funext (finish_agrees tracked depth separate fused agreement)
    · simp only [walkSeparate, walkFused, agreement.count, noActive, if_false]
      apply ih
      · simpa only [agreement.count] using advance_agrees tracked edge depth separate fused agreement positive
      · omega

def separateDepths : List Edge → WorkerRank → Option Nat
  | [] => fun _ => none
  | first :: rest => walkSeparate first.fullRanks first.matchingBlocks (startSeparate first) rest

/-- A first edge can continue if it consumed its whole label, the query has blocks left,
    a full rank can continue, and the next query block names a child under the read guard. -/
def firstEdgeHasNext (first : Edge) (edgeBlocks queryBlocks : Nat) (hasMatchingChild : Bool) : Bool :=
  !first.fullRanks.isEmpty && (first.matchingBlocks == edgeBlocks) &&
    decide (first.matchingBlocks < queryBlocks) && hasMatchingChild

/-- On a terminal first edge, take a bounded copy of the full ranks and assign their depths
    after releasing the guard. A cutoff rank keeps its depth from the guarded read. -/
def boundedTerminalSnapshotDepths (capacity edgeBlocks queryBlocks : Nat) (hasMatchingChild : Bool)
    (first : Edge) (rest : List Edge) : WorkerRank → Option Nat :=
  if firstEdgeHasNext first edgeBlocks queryBlocks hasMatchingChild = false ∧
      first.fullRanks.length ≤ capacity then
    let snapshot := first.fullRanks.take capacity
    fun rank => if rank ∈ snapshot then some first.matchingBlocks else first.initialDepth rank
  else separateDepths (first :: rest)

/-- The bounded snapshot preserves every rank's depth on the same observed path. The path
    observation must end at the first edge when the guarded continuation check fails. -/
theorem boundedTerminalSnapshotDepths_eq_separateDepths (capacity edgeBlocks queryBlocks : Nat)
    (hasMatchingChild : Bool) (first : Edge) (rest : List Edge)
    (pathEnds : firstEdgeHasNext first edgeBlocks queryBlocks hasMatchingChild = false → rest = []) :
    boundedTerminalSnapshotDepths capacity edgeBlocks queryBlocks hasMatchingChild first rest =
      separateDepths (first :: rest) := by
  by_cases useSnapshot : firstEdgeHasNext first edgeBlocks queryBlocks hasMatchingChild = false ∧
      first.fullRanks.length ≤ capacity
  · rw [boundedTerminalSnapshotDepths, if_pos useSnapshot, List.take_of_length_le useSnapshot.2,
      pathEnds useSnapshot.1]
    funext rank
    simp [separateDepths, walkSeparate, startSeparate, finishSeparate, Edge.covers]
  · simp [boundedTerminalSnapshotDepths, useSnapshot]

def fusedDepths : List Edge → WorkerRank → Option Nat
  | [] => fun _ => none
  | first :: rest => walkFused first.fullRanks first.matchingBlocks (startFused first) rest

/-- On the same sequential path observations the two representations report identical depths.
    The first edge consumes a block and its full ranks have no cutoff entries. The edge list
    fixes the path and its end, so this theorem concerns membership accumulation over that list. -/
theorem fusedDepths_eq_separateDepths (first : Edge) (rest : List Edge) (positive : 0 < first.matchingBlocks)
    (disjoint : ∀ rank ∈ first.fullRanks, first.cutoffs.lookup rank = none) :
    fusedDepths (first :: rest) = separateDepths (first :: rest) := by
  exact (walk_agrees first.fullRanks rest first.matchingBlocks (startSeparate first) (startFused first)
    (start_agrees first disjoint) positive).symm

end DynamoVerification.ProjectionFusion
