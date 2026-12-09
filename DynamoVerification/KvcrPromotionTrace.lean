import DynamoVerification.Artifact

namespace DynamoVerification.KvcrPromotionTrace

open Lean Artifact

private structure Event where
  event : String
  ordinal : Option Nat := none
  job : Option Nat := none
  key : Option String := none
  keys : Option (Array String) := none
  scheduled : Option (Array (Option Nat × Nat)) := none
  deriving FromJson

private structure Trace where
  schemaVersion : Nat
  offers : Nat
  events : Array Event
  deriving FromJson

private def keySet (keys : Array String) : Std.HashSet String :=
  Std.HashSet.ofList keys.toList

private def validate (trace : Trace) : Except String (List (String × Json)) := do
  if trace.schemaVersion != 1 || trace.offers != 120 then
    throw "kvcr_trace_plan"
  let mut offers : Std.HashSet Nat := ∅
  let mut scheduled : Std.HashSet Nat := ∅
  let mut jobs : Std.HashMap Nat (Nat × Std.HashSet String) := ∅
  let mut submitted : Std.HashSet Nat := ∅
  let mut committed : Std.HashSet (Nat × String) := ∅
  let mut preparedFromPromotion : Std.HashSet (Nat × String) := ∅
  let mut completedJobs := 0
  let mut copiedBlocks := 0
  let mut repeatedBlocks := 0
  let mut allocationFailures := 0
  for row in trace.events do
    if row.event == "batch" then
      let batch := row.scheduled.getD #[]
      if batch.isEmpty then
        throw "kvcr_trace_empty_batch"
      let mut members : Std.HashSet Nat := ∅
      for (ordinal, tokens) in batch do
        if tokens == 0 then
          throw "kvcr_trace_empty_schedule"
        if let some index := ordinal then
          if !offers.contains index || members.contains index then
            throw "kvcr_trace_unknown_or_duplicate_batch_offer"
          members := members.insert index
          scheduled := scheduled.insert index
      if members.isEmpty then
        throw "kvcr_trace_batch_outside_workload"
    else
      let some ordinal := row.ordinal | throw "kvcr_trace_missing_ordinal"
      if row.event == "offer" then
        if ordinal >= trace.offers || offers.contains ordinal then
          throw "kvcr_trace_unknown_or_duplicate_offer"
        offers := offers.insert ordinal
      else
        if !offers.contains ordinal then
          throw "kvcr_trace_unknown_offer"
        let rawKeys := row.keys.getD #[]
        let keys := keySet rawKeys
        if keys.size != rawKeys.size || rawKeys.any String.isEmpty then
          throw "kvcr_trace_invalid_keys"
        match row.event with
        | "promotion" =>
          let some job := row.job | throw "kvcr_trace_missing_job"
          if submitted.contains job || keys.isEmpty then
            throw "kvcr_trace_duplicate_or_empty_promotion"
          jobs := jobs.insert job (ordinal, keys)
          submitted := submitted.insert job
        | "promotion-completion" =>
          let some job := row.job | throw "kvcr_trace_missing_job"
          let some (owner, expected) := jobs[job]? | throw "kvcr_trace_unknown_promotion"
          if owner != ordinal || rawKeys.any (fun key => !expected.contains key) then
            throw "kvcr_trace_promotion_owner_or_key"
          jobs := jobs.erase job
          completedJobs := completedJobs + 1
          for key in rawKeys do
            copiedBlocks := copiedBlocks + 1
            if committed.contains (ordinal, key) then
              repeatedBlocks := repeatedBlocks + 1
            committed := committed.insert (ordinal, key)
        | "prepare-load" =>
          for key in rawKeys do
            if committed.contains (ordinal, key) then
              preparedFromPromotion := preparedFromPromotion.insert (ordinal, key)
        | "allocation-failure" =>
          if row.key.isNone || row.key == some "" then
            throw "kvcr_trace_missing_failed_key"
          allocationFailures := allocationFailures + 1
        | _ => throw "kvcr_trace_unknown_event"
  if offers.size != trace.offers || !jobs.isEmpty then
    throw "kvcr_trace_incomplete"
  return [("offers", toJson offers.size), ("scheduledOffers", toJson scheduled.size),
    ("completedJobs", toJson completedJobs), ("copiedBlocks", toJson copiedBlocks),
    ("sameOfferRepeatedBlocks", toJson repeatedBlocks), ("allocationFailures", toJson allocationFailures),
    ("distinctPreviouslyPromotedBlocksPreparedForLoad", toJson preparedFromPromotion.size)]

/-- Check which synthetic offer owned each observed promotion. A later prepare
for the same offer and key records intent to load and does not imply GPU reuse. -/
def check (input : Json) : Verdict :=
  match fromJson? input with
  | .error message => invalidInput message
  | .ok trace =>
    match validate trace with
    | .error reason => ⟨.rejected, reason, [], some 0⟩
    | .ok details => ⟨.accepted, "kvcr_trace_ownership_matches", details, some 1⟩

end DynamoVerification.KvcrPromotionTrace
