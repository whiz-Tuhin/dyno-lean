import Lean

namespace DynamoVerification.KvcrJournalLayout

/-- A valid journal starts after a 4 KiB header. An eight-byte-aligned consumed
cursor leaves at least six contiguous bytes for the wire header. The key and
payload may still wrap. -/
theorem headerFits (journalBytes consumed : Nat)
    (hasRing : 4096 < journalBytes)
    (pageAligned : journalBytes % 4096 = 0)
    (cursorAligned : consumed % 8 = 0) :
    consumed % (journalBytes - 4096) + 6 ≤ journalBytes - 4096 := by
  let capacity := journalBytes - 4096
  have capacityPositive : 0 < capacity := by omega
  have capacityAligned : capacity % 8 = 0 := by omega
  have offsetInRing : consumed % capacity < capacity := Nat.mod_lt _ capacityPositive
  have offsetAligned : consumed % capacity % 8 = 0 := by
    rw [Nat.mod_mod_of_dvd consumed (Nat.dvd_iff_mod_eq_zero.mpr capacityAligned), cursorAligned]
  change consumed % capacity + 6 ≤ capacity
  omega

end DynamoVerification.KvcrJournalLayout
