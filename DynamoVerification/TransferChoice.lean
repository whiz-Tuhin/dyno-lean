import Std

namespace DynamoVerification.TransferChoice

structure Source where
  id : Nat
  start : Nat
  endBlock : Nat
  deriving DecidableEq

private def better (candidate current : Source) : Bool :=
  candidate.endBlock > current.endBlock ||
    (candidate.endBlock == current.endBlock && candidate.id < current.id)

/-- Oracle for distinct worker sources of one type, with no topology or attachments. -/
def sourceFor (sources : List Source) (localPrefix : Nat) : Option Source :=
  sources.foldl (fun best candidate =>
    if candidate.start ≤ localPrefix ∧ localPrefix < candidate.endBlock then
      match best with
      | none => some candidate
      | some current => if better candidate current then some candidate else best
    else best) none

structure RankedSource where
  id : Nat
  prefixBlocks : Nat
  attachment : Option Nat
  deriving DecidableEq

structure TopSources where
  best : RankedSource
  runnerUp : Option RankedSource
  deriving DecidableEq

def outranks (source current : RankedSource) : Bool :=
  source.prefixBlocks > current.prefixBlocks ||
    (source.prefixBlocks == current.prefixBlocks && source.id < current.id)

def sharesAttachment (source current : RankedSource) : Bool :=
  source.attachment.isSome && source.attachment == current.attachment

/-- Keep the longest prefix, then the best source not attached to the same worker. -/
def offer (top : TopSources) (source : RankedSource) : TopSources :=
  if outranks source top.best then
    ⟨source, if sharesAttachment source top.best then top.runnerUp else some top.best⟩
  else if !(sharesAttachment source top.best) && (top.runnerUp.all (outranks source)) then
    { top with runnerUp := some source }
  else top

theorem strictly_shorter_does_not_outrank (source current : RankedSource)
    (shorter : source.prefixBlocks < current.prefixBlocks) : outranks source current = false := by
  simp [outranks, Nat.not_lt_of_ge (Nat.le_of_lt shorter), Nat.ne_of_lt shorter]

/-- Under the top-two invariant, the candidate fast path leaves both choices intact.
    Attachment and source order can matter at a tie, so the bound is strict. -/
theorem dominated_offer_keeps_choices (top : TopSources) (runner source : RankedSource)
    (retained : top.runnerUp = some runner) (ordered : runner.prefixBlocks ≤ top.best.prefixBlocks)
    (dominated : source.prefixBlocks < runner.prefixBlocks) : offer top source = top := by
  have best := strictly_shorter_does_not_outrank source top.best (Nat.lt_of_lt_of_le dominated ordered)
  have next := strictly_shorter_does_not_outrank source runner dominated
  simp [offer, retained, best, next]

end DynamoVerification.TransferChoice
