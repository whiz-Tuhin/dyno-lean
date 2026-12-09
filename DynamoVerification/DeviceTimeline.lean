import Std

namespace DynamoVerification.DeviceTimeline

structure Observation where
  offerId : String
  attemptId : String
  batchId : Nat
  kvUsableNs : Nat
  scheduledNs : Nat
  launchNs : Nat
  deviceStartNs : Nat
  deviceEndNs : Nat

def ordered (row : Observation) : Prop :=
  0 < row.batchId ∧
  row.kvUsableNs ≤ row.scheduledNs ∧ row.scheduledNs ≤ row.launchNs ∧
  row.launchNs ≤ row.deviceStartNs ∧ row.deviceStartNs < row.deviceEndNs

instance (row : Observation) : Decidable (ordered row) := by
  unfold ordered
  infer_instance

theorem deviceWaitPartitions (row : Observation) (valid : ordered row) :
    (row.scheduledNs - row.kvUsableNs) + (row.launchNs - row.scheduledNs) +
        (row.deviceStartNs - row.launchNs) = row.deviceStartNs - row.kvUsableNs := by
  unfold ordered at valid
  omega

def check (offers : List String) (rows : List Observation) : Bool :=
  decide ((offers.Nodup) ∧ rows.map Observation.offerId = offers ∧
    (rows.map Observation.attemptId).Nodup ∧ rows.Pairwise (fun first second =>
      first.batchId = second.batchId → first.scheduledNs = second.scheduledNs ∧
        first.launchNs = second.launchNs ∧ first.deviceStartNs = second.deviceStartNs ∧
        first.deviceEndNs = second.deviceEndNs)) &&
  rows.all (fun row => !row.offerId.isEmpty && !row.attemptId.isEmpty && decide (ordered row))

structure ScopedObservation where
  clockDomain : String
  row : Observation

/-- Batch and engine-attempt IDs are compared only within their own worker clock domain. -/
def checkScoped (offers : List (String × String)) (samples : List ScopedObservation) : Bool :=
  !offers.isEmpty && decide ((offers.map Prod.fst).Nodup) &&
    samples.map (fun sample => (sample.row.offerId, sample.clockDomain)) == offers &&
    (offers.map Prod.snd).eraseDups.all (fun domain =>
      !domain.isEmpty &&
      let domainOffers := offers.filterMap fun (offer, expected) => if expected == domain then some offer else none
      let domainRows := samples.filterMap fun sample =>
        if sample.clockDomain == domain then some sample.row else none
      check domainOffers domainRows)

end DynamoVerification.DeviceTimeline
