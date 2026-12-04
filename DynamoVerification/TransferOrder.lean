import Std

namespace DynamoVerification.TransferOrder

private def insertByStart (start : α → Nat) (source : α) : List α → List α
  | [] => [source]
  | next :: rest =>
    if start source ≤ start next then source :: next :: rest
    else next :: insertByStart start source rest

private theorem insertAtBoundary (start : α → Nat) (source : α) (before after : List α)
    (smaller : ∀ item ∈ before, start item < start source)
    (larger : ∀ item ∈ after, start source ≤ start item) :
    insertByStart start source (before ++ after) = before ++ source :: after := by
  induction before with
  | nil =>
    cases after with
    | nil => rfl
    | cons item tail => simp [insertByStart, larger item (by simp)]
  | cons item rest ih =>
    have h := smaller item (by simp)
    simp only [List.cons_append, insertByStart, if_neg (Nat.not_le_of_lt h), List.cons.injEq, true_and]
    exact ih (fun item member => smaller item (List.mem_cons_of_mem _ member))

private theorem insertRoot (start : α → Nat) (source : α) (zero : start source = 0)
    (tail : List α) : insertByStart start source tail = source :: tail := by
  cases tail <;> simp [insertByStart, zero]

private def compareStart (start : α → Nat) (left right : α) : Bool :=
  decide (start left ≤ start right)

private theorem sortCons (start : α → Nat) (source : α) (sources : List α) :
    (source :: sources).mergeSort (compareStart start) =
      insertByStart start source (sources.mergeSort (compareStart start)) := by
  have trans : ∀ a b c, compareStart start a b → compareStart start b c → compareStart start a c := by
    intro a b c ab bc
    simp only [compareStart, decide_eq_true_eq] at *
    exact Nat.le_trans ab bc
  have total : ∀ a b, (compareStart start a b || compareStart start b a) = true := by
    intro a b
    simpa [compareStart] using Nat.le_total (start a) (start b)
  obtain ⟨before, after, whole, tail, earlier⟩ := List.mergeSort_cons trans total source sources
  have sorted := List.sorted_mergeSort trans total (source :: sources)
  rw [whole] at sorted
  have remaining := (List.pairwise_append.mp sorted).2.1
  rw [whole, tail, insertAtBoundary]
  · intro item member
    have h := earlier item member
    simpa [compareStart, Nat.not_le] using h
  · intro item member
    have h := (List.pairwise_cons.mp remaining).1 item member
    simpa [compareStart] using h

def rootFirstOrder (start : α → Nat) (sources : List α) : List α :=
  sources.filter (fun item => start item == 0) ++
    (sources.filter (fun item => start item != 0)).mergeSort (compareStart start)

private theorem insertAfterRoots (start : α → Nat) (source : α) (positive : 0 < start source)
    (roots tail : List α) (zero : ∀ root ∈ roots, start root = 0) :
    insertByStart start source (roots ++ tail) = roots ++ insertByStart start source tail := by
  induction roots with
  | nil => rfl
  | cons root rest ih =>
    have h : ¬ start source ≤ start root := by
      rw [zero root (by simp)]
      omega
    simp only [List.cons_append, insertByStart, if_neg h, List.cons.injEq, true_and]
    exact ih (fun item member => zero item (List.mem_cons_of_mem _ member))

/-- Stable sorting everything and offering roots before stably sorted continuations
    produce precisely the same list, including the order of equal keys. -/
theorem rootFirstOrder_eq_sort (start : α → Nat) (sources : List α) :
    rootFirstOrder start sources = sources.mergeSort (compareStart start) := by
  induction sources with
  | nil => rfl
  | cons source rest ih =>
    rw [sortCons, ← ih]
    unfold rootFirstOrder
    by_cases zero : start source = 0
    · simp [zero, insertRoot start source zero]
    · have positive : 0 < start source := Nat.pos_of_ne_zero zero
      simp only [List.filter_cons, beq_iff_eq, zero, if_false, bne_iff_ne, if_pos zero]
      rw [sortCons, insertAfterRoots start source positive]
      intro item member
      simpa using (List.mem_filter.mp member).2

def sortAfterLeadingRoots (start : α → Nat) : List α → List α
  | [] => []
  | source :: rest =>
    if start source = 0 then source :: sortAfterLeadingRoots start rest
    else (source :: rest).mergeSort (compareStart start)

/-- Leading roots need no sort even when the remaining suffix contains interleaved roots. -/
theorem sortAfterLeadingRoots_eq_sort (start : α → Nat) (sources : List α) :
    sortAfterLeadingRoots start sources = sources.mergeSort (compareStart start) := by
  induction sources with
  | nil => simp [sortAfterLeadingRoots]
  | cons source rest ih =>
    by_cases zero : start source = 0
    · simp [sortAfterLeadingRoots, zero, ih, sortCons, insertRoot start source zero]
    · simp [sortAfterLeadingRoots, zero]

/-- Any stateful offer function receives identical ordered inputs. -/
theorem foldOffers_eq (start : α → Nat) (offer : σ → α → σ) (initial : σ) (sources : List α) :
    (rootFirstOrder start sources).foldl offer initial =
      (sources.mergeSort (compareStart start)).foldl offer initial := by
  rw [rootFirstOrder_eq_sort]

end DynamoVerification.TransferOrder
