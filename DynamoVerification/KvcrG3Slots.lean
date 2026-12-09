import Lean

namespace DynamoVerification.KvcrG3Slots

private theorem pieceCount_le_slotCount (widths : List Nat)
    (positive : ∀ width ∈ widths, 0 < width) : widths.length ≤ widths.sum := by
  induction widths with
  | nil => simp
  | cons width rest ih =>
    have headPositive := positive width (by simp)
    have tailBound := ih (by
      intro w member
      exact positive w (by simp [member]))
    simp only [List.length_cons, List.sum_cons]
    omega

/-- Widths come from KVCR's configured allocation unit. If each stored piece
uses at least one slot and the block has exactly as many slots as pieces,
each piece uses one slot. -/
theorem width_eq_one (widths : List Nat) (positive : ∀ width ∈ widths, 0 < width)
    (equalCounts : widths.sum = widths.length) (wanted : Nat) (member : wanted ∈ widths) :
    wanted = 1 := by
  induction widths with
  | nil => simp at member
  | cons width rest ih =>
    have headPositive := positive width (by simp)
    have tailPositive : ∀ w ∈ rest, 0 < w := by
      intro w inRest
      exact positive w (by simp [inRest])
    have tailBound := pieceCount_le_slotCount rest tailPositive
    simp only [List.length_cons, List.sum_cons] at equalCounts
    simp only [List.mem_cons] at member
    rcases member with same | inRest
    · omega
    · exact ih tailPositive (by omega) inRest

/-- KVCR places stored pieces in layout order. With equal counts, the total
width of a prefix of pieces is its length, so a valid piece index is also its
first (and only) position in the block's ordered slots. -/
theorem piece_start_slot (widths : List Nat) (positive : ∀ width ∈ widths, 0 < width)
    (equalCounts : widths.sum = widths.length) (index : Nat) (inRange : index ≤ widths.length) :
    (widths.take index).sum = index := by
  have widthsOne : ∀ width ∈ widths, width = 1 := fun w member =>
    width_eq_one widths positive equalCounts w member
  have widthsReplicate : widths = List.replicate widths.length 1 := by
    exact List.eq_replicate_iff.mpr ⟨rfl, widthsOne⟩
  rw [widthsReplicate]
  simp [Nat.min_eq_left inRange]

end DynamoVerification.KvcrG3Slots
