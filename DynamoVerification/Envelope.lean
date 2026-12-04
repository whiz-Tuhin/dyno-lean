import Std

namespace DynamoVerification.Envelope

/-- A serial, unit-slot prefill stage, a serial handoff (zero slots allowed), and decode lanes. -/
structure Profile where
  horizon : Nat
  handoffSlots : Nat
  decodeSlots : Nat
  decodeWorkers : Nat

structure Job where
  request : Nat
  arrival : Nat
  prefill : Nat
  transfer : Nat
  decode : Nat
  decodeWorker : Nat

def OnTime (profile : Profile) (job : Job) : Prop :=
  job.arrival ≤ job.prefill ∧ job.prefill + 1 ≤ job.transfer ∧
  job.transfer + profile.handoffSlots ≤ job.decode ∧ job.decode + profile.decodeSlots ≤ profile.horizon ∧
  job.decodeWorker < profile.decodeWorkers

instance (profile : Profile) (job : Job) : Decidable (OnTime profile job) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _ ∧ _))

def handoffUse (profile : Profile) (jobs : List Job) : List Nat :=
  jobs.flatMap fun job => List.range' job.transfer profile.handoffSlots

def decodeUse (profile : Profile) (jobs : List Job) : List (Nat × Nat) :=
  jobs.flatMap fun job => (List.range' job.decode profile.decodeSlots).map (job.decodeWorker, ·)

def Feasible (offered : List (Nat × Nat)) (profile : Profile) (jobs : List Job) : Prop :=
  (∀ job ∈ jobs, (job.request, job.arrival) ∈ offered ∧ OnTime profile job) ∧
  (jobs.map Job.request).Nodup ∧ (jobs.map Job.prefill).Nodup ∧
  (handoffUse profile jobs).Nodup ∧ (decodeUse profile jobs).Nodup

instance (offered : List (Nat × Nat)) (profile : Profile) (jobs : List Job) :
    Decidable (Feasible offered profile jobs) := by
  unfold Feasible
  infer_instance

def prefillCap (profile : Profile) : Nat := profile.horizon - (profile.handoffSlots + profile.decodeSlots)

def handoffWindow (profile : Profile) : Nat := profile.horizon - (1 + profile.decodeSlots)

def handoffCap (profile : Profile) : Nat :=
  if profile.handoffSlots = 0 then prefillCap profile else handoffWindow profile / profile.handoffSlots

def decodeWindow (profile : Profile) : Nat := profile.horizon - (1 + profile.handoffSlots)

def decodeCap (profile : Profile) : Nat := profile.decodeWorkers * decodeWindow profile / profile.decodeSlots

def upperBound (offered : List (Nat × Nat)) (profile : Profile) : Nat :=
  min offered.length (min (prefillCap profile) (min (handoffCap profile) (decodeCap profile)))

private theorem packing [DecidableEq α] (used available : List α) (unique : used.Nodup)
    (fits : ∀ item ∈ used, item ∈ available) : used.length ≤ available.length := by
  induction used generalizing available with
  | nil => simp
  | cons first rest ih =>
    rcases List.nodup_cons.mp unique with ⟨fresh, tailUnique⟩
    have present := fits first (by simp)
    have tailBound := ih (available.erase first) tailUnique (by
      intro item member
      have different : item ≠ first := by
        intro equal
        subst item
        exact fresh member
      exact (List.mem_erase_of_ne different).2 (fits item (List.mem_cons_of_mem first member)))
    have positive := List.length_pos_of_mem present
    rw [List.length_erase_of_mem present] at tailBound
    simp only [List.length_cons]
    omega

private theorem flatMapLength (items : List α) (expand : α → List β) (width : Nat)
    (sized : ∀ item, (expand item).length = width) :
    (items.flatMap expand).length = items.length * width := by
  induction items with
  | nil => simp
  | cons item rest ih => simp [List.flatMap_cons, sized, ih, Nat.succ_mul, Nat.add_comm]

theorem completionsUpperBound (offered : List (Nat × Nat)) (profile : Profile) (jobs : List Job)
    (positive : 0 < profile.decodeSlots) (feasible : Feasible offered profile jobs) :
    jobs.length ≤ upperBound offered profile := by
  rcases feasible with ⟨valid, requests, prefill, handoff, decode⟩
  have demandBound := packing (jobs.map Job.request) (offered.map Prod.fst) requests (by
    intro request h
    rcases List.mem_map.mp h with ⟨job, member, rfl⟩
    exact List.mem_map.mpr ⟨(job.request, job.arrival), (valid job member).1, rfl⟩)
  have prefillBound := packing (jobs.map Job.prefill) (List.range (prefillCap profile)) prefill (by
    intro slot h
    rcases List.mem_map.mp h with ⟨job, member, rfl⟩
    have ⟨_, hop, start, finish, _⟩ := (valid job member).2
    apply List.mem_range.mpr
    unfold prefillCap
    omega)
  have handoffBound : jobs.length ≤ handoffCap profile := by
    by_cases immediate : profile.handoffSlots = 0
    · simpa [handoffCap, immediate] using prefillBound
    · have occupied := packing (handoffUse profile jobs) (List.range' 1 (handoffWindow profile)) handoff (by
        intro slot h
        rcases List.mem_flatMap.mp h with ⟨job, member, used⟩
        have ⟨_, hop, start, finish, _⟩ := (valid job member).2
        have bounds := List.mem_range'_1.mp used
        apply List.mem_range'_1.mpr
        unfold handoffWindow
        omega)
      have lengthUsed := flatMapLength jobs (fun job => List.range' job.transfer profile.handoffSlots)
        profile.handoffSlots (by simp)
      unfold handoffUse at occupied
      rw [lengthUsed, List.length_range'] at occupied
      simpa [handoffCap, immediate] using (Nat.le_div_iff_mul_le (Nat.pos_of_ne_zero immediate)).2 occupied
  let possible := (List.range profile.decodeWorkers).flatMap fun worker =>
    (List.range' (1 + profile.handoffSlots) (decodeWindow profile)).map (worker, ·)
  have decodeBound := packing (decodeUse profile jobs) possible decode (by
    intro cell h
    rcases List.mem_flatMap.mp h with ⟨job, member, used⟩
    rcases List.mem_map.mp used with ⟨tick, tickUsed, rfl⟩
    have ⟨_, hop, start, finish, workerValid⟩ := (valid job member).2
    have bounds := List.mem_range'_1.mp tickUsed
    apply List.mem_flatMap.mpr
    refine ⟨job.decodeWorker, List.mem_range.mpr workerValid, List.mem_map.mpr ⟨tick, ?_, rfl⟩⟩
    apply List.mem_range'_1.mpr
    unfold decodeWindow
    omega)
  have lengthUsed := flatMapLength jobs
    (fun job => (List.range' job.decode profile.decodeSlots).map (job.decodeWorker, ·)) profile.decodeSlots (by simp)
  have lengthAvailable : possible.length = profile.decodeWorkers * decodeWindow profile := by
    simpa [possible] using flatMapLength (List.range profile.decodeWorkers)
      (fun worker => (List.range' (1 + profile.handoffSlots) (decodeWindow profile)).map (worker, ·))
      (decodeWindow profile) (by simp)
  unfold decodeUse at decodeBound
  rw [lengthUsed, lengthAvailable] at decodeBound
  exact Nat.le_min.mpr ⟨by simpa using demandBound,
    Nat.le_min.mpr ⟨by simpa using prefillBound,
      Nat.le_min.mpr ⟨handoffBound, (Nat.le_div_iff_mul_le positive).2 decodeBound⟩⟩⟩

theorem tightWitnessIsOptimal (offered : List (Nat × Nat)) (profile : Profile) (witness : List Job)
    (positive : 0 < profile.decodeSlots) (feasibleWitness : Feasible offered profile witness)
    (tight : witness.length = upperBound offered profile) :
    Feasible offered profile witness ∧
      ∀ alternative, Feasible offered profile alternative → alternative.length ≤ witness.length := by
  refine ⟨feasibleWitness, ?_⟩
  intro alternative feasible
  rw [tight]
  exact completionsUpperBound offered profile alternative positive feasible

end DynamoVerification.Envelope
