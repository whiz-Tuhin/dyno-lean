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

end DynamoVerification.TransferChoice
