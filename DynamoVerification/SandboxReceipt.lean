import DynamoVerification.Artifact

namespace DynamoVerification.SandboxReceipt

open Lean Artifact

inductive Candidate where
  | fix | unchanged
  deriving BEq, DecidableEq, FromJson, ToJson

structure Key where
  scope : String
  runId : String
  deriving BEq, DecidableEq, FromJson, ToJson

structure Receipt where
  key : Key
  candidate : Candidate
  status : String
  baselineReproduced : Bool
  baselineExitCode : Nat
  candidateExitCode : Nat
  deriving BEq, FromJson, ToJson

inductive Action where
  | lookup | submit | loseReply | failBeforeCommit
  deriving BEq, DecidableEq, FromJson, ToJson

inductive Reply where
  | returned | missing | lost | conflict | unavailable
  deriving BEq, FromJson, ToJson

structure Step where
  action : Action
  key : Key
  candidate : Candidate
  deriving BEq, FromJson, ToJson

structure Observation where
  reply : Reply
  receipt : Option Receipt
  verifierStarts : Nat
  deriving BEq, FromJson, ToJson

def fixtureReceipt (key : Key) : Candidate → Receipt
  | .fix => ⟨key, .fix, "verified", true, 1, 0⟩
  | .unchanged => ⟨key, .unchanged, "failed", true, 1, 1⟩

/-- Replay the serial transaction for one scoped run identity. The start count includes
an invocation that fails before committing. The failure injector can hide a reply after commit. -/
def transact (stored : Option Receipt) (step : Step) : Option Receipt × Observation :=
  match step.action, stored with
  | .lookup, none => (stored, ⟨.missing, none, 0⟩)
  | .lookup, some receipt => (stored, ⟨.returned, some receipt, 0⟩)
  | action, some receipt =>
    if receipt.candidate = step.candidate then
      if action = .loseReply then (stored, ⟨.lost, none, 0⟩)
      else (stored, ⟨.returned, some receipt, 0⟩)
    else (stored, ⟨.conflict, none, 0⟩)
  | .failBeforeCommit, none => (none, ⟨.unavailable, none, 1⟩)
  | action, none =>
    let receipt := fixtureReceipt step.key step.candidate
    if action = .loseReply then (some receipt, ⟨.lost, none, 1⟩)
    else (some receipt, ⟨.returned, some receipt, 1⟩)

theorem committedRetry (receipt : Receipt) :
    transact (some receipt) ⟨.submit, receipt.key, receipt.candidate⟩ =
      (some receipt, ⟨.returned, some receipt, 0⟩) := by
  simp [transact]

theorem changedInputPreservesCommit (receipt : Receipt) (candidate : Candidate)
    (changed : receipt.candidate ≠ candidate) :
    transact (some receipt) ⟨.submit, receipt.key, candidate⟩ =
      (some receipt, ⟨.conflict, none, 0⟩) := by
  simp [transact, changed]

theorem replyLossRecovers (key : Key) (candidate : Candidate) :
    let committed := (transact none ⟨.loseReply, key, candidate⟩).1
    transact committed ⟨.lookup, key, candidate⟩ =
      (some (fixtureReceipt key candidate), ⟨.returned, some (fixtureReceipt key candidate), 0⟩) := by
  rfl

private def opposite : Candidate → Candidate
  | .fix => .unchanged
  | .unchanged => .fix

def plans : List (List Step) := [.fix, .unchanged].map fun candidate =>
  let primary : Key := ⟨"tenant-a", "run-1"⟩
  let otherRun : Key := ⟨"tenant-a", "run-2"⟩
  let otherScope : Key := ⟨"tenant-b", "run-1"⟩
  let changed := opposite candidate
  [⟨.lookup, primary, candidate⟩,
   ⟨.loseReply, primary, candidate⟩,
   ⟨.lookup, primary, candidate⟩,
   ⟨.lookup, otherScope, candidate⟩,
   ⟨.submit, primary, changed⟩,
   ⟨.lookup, primary, candidate⟩,
   ⟨.submit, primary, candidate⟩,
   ⟨.failBeforeCommit, otherRun, changed⟩,
   ⟨.lookup, otherRun, changed⟩,
   ⟨.submit, otherRun, changed⟩,
   ⟨.lookup, primary, candidate⟩,
   ⟨.lookup, otherRun, changed⟩]

def replay (plan : List Step) : List Observation :=
  let initial : (Key → Option Receipt) × List Observation := ((fun _ => none), [])
  let (_, reversed) := plan.foldl (fun (store, observations) step =>
    let (stored, observation) := transact (store step.key) step
    (fun key => if key = step.key then stored else store key, observation :: observations))
    initial
  reversed.reverse

structure Run where
  plan : List Step
  observations : List Observation
  deriving FromJson

structure Capture where
  schemaVersion : Nat
  kind : String
  runs : List Run
  deriving FromJson

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error error => invalidInput error
  | .ok (capture : Capture) =>
    if capture.schemaVersion != 1 || capture.kind != "sandbox-receipt" then
      invalidInput "Expected a sandbox receipt capture"
    else if capture.runs.map (·.plan) != plans then
      ⟨.rejected, "Sandbox receipt scenario coverage changed", [], none⟩
    else if let some runIndex := capture.runs.findIdx? (fun run =>
        run.observations != replay run.plan) then
      ⟨.rejected, "Sandbox receipt outcome, identity or verifier start count changed",
        [("runOrdinal", toJson runIndex)], none⟩
    else
      let rows := capture.runs.flatMap (·.observations)
      ⟨.accepted, "Local sandbox receipt traces match the scoped retry model",
        [("scenarios", toJson capture.runs.length), ("operations", toJson rows.length),
         ("lostReplies", toJson (rows.countP (·.reply == .lost))),
         ("totalVerifierStarts", toJson (rows.map (·.verifierStarts)).sum)], none⟩

end DynamoVerification.SandboxReceipt
