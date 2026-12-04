import Std

namespace DynamoVerification.Pipeline

-- Slots are half-open. Prefill and transfer take one slot each. Decode
-- occupies two consecutive slots on one of two workers.
structure ScheduledRequest where
  request : Nat
  arrival : Nat
  prefill : Nat
  transfer : Nat
  decode : Nat
  decodeWorker : Fin 2

def OnTime (horizon : Nat) (job : ScheduledRequest) : Prop :=
  job.arrival ≤ job.prefill ∧ job.prefill + 1 ≤ job.transfer ∧
    job.transfer + 1 ≤ job.decode ∧ job.decode + 2 ≤ horizon

def DecodeDisjoint (a b : ScheduledRequest) : Prop :=
  a.decodeWorker ≠ b.decodeWorker ∨ a.decode + 2 ≤ b.decode ∨ b.decode + 2 ≤ a.decode

instance (horizon : Nat) (job : ScheduledRequest) : Decidable (OnTime horizon job) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _))

instance (a b : ScheduledRequest) : Decidable (DecodeDisjoint a b) :=
  inferInstanceAs (Decidable (_ ∨ _ ∨ _))

-- A schedule lists its counted completions in order of prefill start.
def Feasible (workload : List (Nat × Nat)) (horizon : Nat) (jobs : List ScheduledRequest) : Prop :=
  (∀ job ∈ jobs, (job.request, job.arrival) ∈ workload ∧ OnTime horizon job) ∧
    jobs.Pairwise (fun a b => a.request ≠ b.request) ∧
    jobs.Pairwise (fun a b => a.prefill < b.prefill) ∧
    jobs.Pairwise (fun a b => a.transfer ≠ b.transfer) ∧
    jobs.Pairwise DecodeDisjoint

instance (workload : List (Nat × Nat)) (horizon : Nat) (jobs : List ScheduledRequest) :
    Decidable (Feasible workload horizon jobs) := by
  unfold Feasible
  infer_instance

def qualifies (workload : List (Nat × Nat)) (horizon target : Nat) (jobs : List ScheduledRequest) : Bool :=
  decide (Feasible workload horizon jobs ∧ target ≤ jobs.length)

theorem qualifiesExactly (workload : List (Nat × Nat)) (horizon target : Nat) (jobs : List ScheduledRequest) :
    qualifies workload horizon target jobs = true ↔ Feasible workload horizon jobs ∧ target ≤ jobs.length := by
  simp [qualifies]

theorem earliestCompletion (horizon : Nat) (job : ScheduledRequest) (onTime : OnTime horizon job) :
    job.prefill + 4 ≤ horizon := by
  unfold OnTime at onTime
  omega

private theorem distinctStartsBound (jobs : List ScheduledRequest) (lo hi : Nat)
    (ordered : jobs.Pairwise (fun a b => a.prefill < b.prefill))
    (bounds : ∀ job ∈ jobs, lo ≤ job.prefill ∧ job.prefill < hi) :
    jobs.length ≤ hi - lo := by
  induction jobs generalizing lo with
  | nil => simp
  | cons head tail ih =>
    rw [List.pairwise_cons] at ordered
    have headBounds := bounds head (by simp)
    have tailBound := ih (head.prefill + 1) ordered.2 (by
      intro job member
      have afterHead := ordered.1 job member
      have inBounds := bounds job (List.mem_cons_of_mem head member)
      omega)
    simp only [List.length_cons]
    omega

theorem completionsUpperBound (workload : List (Nat × Nat)) (horizon : Nat)
    (jobs : List ScheduledRequest) (feasible : Feasible workload horizon jobs) :
    jobs.length ≤ horizon - 3 := by
  rcases feasible with ⟨onTime, _, ordered, _, _⟩
  have cap := distinctStartsBound jobs 0 (horizon - 3) ordered (by
    intro job member
    have early := earliestCompletion horizon job (onTime job member).2
    omega)
  simpa using cap

def exampleWorkload : List (Nat × Nat) := [(0, 0), (1, 0), (2, 0), (3, 0)]

def exampleSchedule : List ScheduledRequest :=
  [⟨0, 0, 0, 1, 2, 0⟩, ⟨1, 0, 1, 2, 3, 1⟩]

theorem fiveSlotBoundTight :
    (∀ jobs, Feasible exampleWorkload 5 jobs → jobs.length ≤ 2) ∧
      (∃ jobs, Feasible exampleWorkload 5 jobs ∧ jobs.length = 2) := by
  constructor
  · intro jobs feasible
    exact completionsUpperBound exampleWorkload 5 jobs feasible
  · exact ⟨exampleSchedule, by decide, by decide⟩

example : qualifies exampleWorkload 5 2 exampleSchedule = true := rfl
example : qualifies exampleWorkload 5 2 [] = false := rfl

-- Put both decodes on the same worker. The overlapping intervals must fail the checker.
example : ¬ Feasible exampleWorkload 5 [⟨0, 0, 0, 1, 2, 0⟩, ⟨1, 0, 1, 2, 3, 0⟩] := by decide

#eval decide (Feasible exampleWorkload 5 exampleSchedule)
#eval exampleSchedule.length

end DynamoVerification.Pipeline
