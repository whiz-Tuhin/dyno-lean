import Lean

namespace DynamoVerification.KvcrPeerLayout

/-- A single named piece has a usable slot only when its label is unique. -/
def uniqueSlot (layout : List String) (label : String) : Option Nat :=
  match layout.zipIdx.filterMap fun (name, slot) => if name == label then some slot else none with
  | [slot] => some slot
  | _ => none

def readPiece (layout : List String) (slots : List α) (label : String) : Option α :=
  (uniqueSlot layout label).bind (slots[·]?)

def readIndexedPiece (slots : List α) (index : String → Option Nat) (label : String) : Option α :=
  (index label).bind (slots[·]?)

/-- If the published label index stores the unique slot, a direct lookup returns
the same buffer, including a miss for absent or repeated labels. -/
theorem indexedPieceMatches (layout : List String) (slots : List α) (index : String → Option Nat)
    (publishedIndex : ∀ label, index label = uniqueSlot layout label) (label : String) :
    readIndexedPiece slots index label = readPiece layout slots label := by
  simp [readIndexedPiece, readPiece, publishedIndex label]

example : readPiece ["a", "b"] [17, 42] "a" = some 17 := by decide
example : readPiece ["a", "b"] [17, 42] "b" = some 42 := by decide
example : readPiece ["a", "a"] [17, 42] "a" = none := by decide
example : readPiece ["a", "b"] [17, 42] "c" = none := by decide

end DynamoVerification.KvcrPeerLayout
