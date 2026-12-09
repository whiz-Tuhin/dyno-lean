import DynamoVerification.Artifact

namespace DynamoVerification.KvcrG3Loaded

open Lean Artifact

private structure Offer where
  ordinal : Nat
  dispatchDelayNs : Nat
  ttftNs : Nat
  elapsedNs : Nat
  outputIds : Array Nat
  deriving FromJson

private structure Metrics where
  diskDeliveredBlocks : Nat
  diskDeliveredBytes : Nat
  diskCompletedOperations : Nat
  tierReadBytes : Nat
  externalPromptTokens : Nat
  localRestoredBlocks : Nat
  gpuCachedPromptTokens : Nat
  computedPromptTokens : Nat
  deriving FromJson

private structure Round where
  arm : String
  keysByOffer : Array (Array String)
  historyThrough : Nat
  wallNs : Nat
  metrics : Metrics
  offers : Array Offer
  deriving FromJson

private structure Receipt where
  kind : String
  schemaVersion : Nat
  offeredRps : Nat
  blockBytes : Nat
  ttftSloNs : Nat
  completionSloNs : Nat
  allocatedGpus : Nat
  prefixWidths : Array Nat
  rounds : Array Round
  batchInvariant : Option Bool
  nativeReadPolicy : Option Bool
  deriving FromJson

private def qualifies (receipt : Receipt) (row : Offer) : Bool :=
  row.outputIds.size == 2 && row.ttftNs + row.dispatchDelayNs ≤ receipt.ttftSloNs &&
    row.elapsedNs + row.dispatchDelayNs ≤ receipt.completionSloNs

private def checkRound (receipt : Receipt) (stock row : Round) : Except String Unit := do
  let count := receipt.prefixWidths.size
  let expectedTokens := receipt.prefixWidths.foldl (fun n width => n + max width 256 + 32) 0
  let maxReused := receipt.prefixWidths.foldl (· + ·) 0
  if row.historyThrough == 0 || row.wallNs < (count - 1) * 1_000_000_000 / receipt.offeredRps ||
      row.keysByOffer.size != count || row.keysByOffer != stock.keysByOffer || row.offers.size != count then
    throw "g3_loaded_offer_clock_or_seed_state_changed"
  for i in [:count] do
    let some keys := row.keysByOffer[i]? | throw "g3_loaded_missing_seed_keys"
    let some offer := row.offers[i]? | throw "g3_loaded_missing_offer"
    if keys.size != receipt.prefixWidths[i]! / 64 || keys.any (·.length != 64) then
      throw "g3_loaded_seed_does_not_match_offered_prefix"
    if offer.ordinal != i || offer.dispatchDelayNs > 15_000_000 ||
        !(offer.outputIds.isEmpty || (offer.outputIds.size == 2 && offer.ttftNs > 0 && offer.elapsedNs ≥ offer.ttftNs)) then
      throw "g3_loaded_client_did_not_record_the_fixed_offer"
    if !offer.outputIds.isEmpty &&
        (i * 1_000_000_000 / receipt.offeredRps + offer.dispatchDelayNs + offer.elapsedNs > row.wallNs) then
      throw "g3_loaded_response_ended_after_the_round"
  let allKeys := row.keysByOffer.toList.flatMap Array.toList
  if allKeys.eraseDups.length != allKeys.length then throw "g3_loaded_seed_keys_are_shared"
  let metrics := row.metrics
  if metrics.diskDeliveredBytes != metrics.diskDeliveredBlocks * receipt.blockBytes ||
      metrics.tierReadBytes != metrics.diskDeliveredBytes || metrics.localRestoredBlocks != 0 ||
      metrics.gpuCachedPromptTokens != 0 || metrics.externalPromptTokens > maxReused ||
      metrics.externalPromptTokens > metrics.diskDeliveredBlocks * 64 ||
      (row.offers.all (fun o => !o.outputIds.isEmpty) &&
        metrics.externalPromptTokens + metrics.computedPromptTokens != expectedTokens) then
    throw "g3_loaded_native_bytes_or_prompt_accounting_disagree"
  if row.arm == "skip" &&
      (metrics.diskDeliveredBlocks != 0 || metrics.diskCompletedOperations != 0 || metrics.externalPromptTokens != 0) then
    throw "g3_loaded_skip_still_reads_disk"

private def checkRows (receipt : Receipt) : Except String Verdict := do
  if receipt.rounds.map (·.arm) != #["restore", "restore", "restore", "skip", "skip", "restore"] ||
      receipt.prefixWidths.size != 120 ||
      (receipt.prefixWidths.filter (· == 0)).size != 60 || (receipt.prefixWidths.filter (· == 256)).size != 30 ||
      (receipt.prefixWidths.filter (· == 768)).size != 30 then
    throw "g3_loaded_arm_plan_or_mix_changed"
  let some stock := receipt.rounds[0]? | throw "g3_loaded_missing_reference"
  receipt.rounds.forM (checkRound receipt stock)
  let seedOutputs := stock.offers.map (·.outputIds)
  let quality := seedOutputs.all (·.size == 2) && receipt.rounds.all (fun r => r.offers.map (·.outputIds) == seedOutputs)
  let engaged := receipt.rounds.all (fun r => r.arm != "restore" || r.metrics.diskDeliveredBlocks > 0)
  let reused := receipt.rounds.all (fun r => r.arm != "restore" || r.metrics.externalPromptTokens > 0)
  let counts := receipt.rounds.map (fun r => (r.offers.filter (qualifies receipt)).size)
  let byWidth := receipt.rounds.map fun r => #[0, 256, 768].map fun width =>
    (r.offers.filter (fun offer => receipt.prefixWidths[offer.ordinal]! == width && qualifies receipt offer)).size
  let rates := receipt.rounds.mapIdx (fun i r => counts[i]! * 1_000_000_000_000_000 / (r.wallNs * receipt.allocatedGpus))
  let drift := max rates[0]! rates[1]! - min rates[0]! rates[1]!
  let gain := quality && engaged && reused && rates[3]! > rates[2]! + drift && rates[4]! > rates[5]! + drift
  let countDrift := max counts[0]! counts[1]! - min counts[0]! counts[1]!
  let countGain := quality && engaged && reused &&
    counts[3]! > counts[2]! + countDrift && counts[4]! > counts[5]! + countDrift
  -- Preserve the historical 96 requests/s verdict. The new holdouts also
  -- distinguish an increase in on-time completions from a shorter drain.
  let holdoutDetails := if receipt.offeredRps != 96 then
    [("onTimeCountGainBeyondControlDrift", toJson countGain), ("sameBuildOnTimeCountDrift", toJson countDrift)]
    else []
  return ⟨.accepted, "fixed_g3_offers_and_native_storage_path_checked",
    ([("onTimeByRound", toJson counts), ("onTimeByPrefixWidth", toJson byWidth),
     ("qualityMatches", toJson quality), ("storageEngaged", toJson engaged), ("creditedReuseInEveryRestore", toJson reused),
     ("goodputGainBeyondControlDrift", toJson gain)] ++ holdoutDetails), none⟩

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error reason => invalidInput reason
  | .ok (receipt : Receipt) =>
    let kindMatches := if receipt.nativeReadPolicy == some true then
      receipt.kind == "kvcr-g3-loaded-native-policy" && receipt.batchInvariant == some true && receipt.offeredRps == 192
      else receipt.kind == "kvcr-g3-loaded"
    if receipt.schemaVersion != 1 || !kindMatches || ![32, 96, 192].contains receipt.offeredRps ||
        receipt.blockBytes != 7340032 || receipt.allocatedGpus == 0 || receipt.ttftSloNs != 100000000 ||
        receipt.completionSloNs != 250000000 then
      invalidInput "expected the pinned fixed-offer G3 load comparison"
    else
      match checkRows receipt with
      | .error reason => ⟨.rejected, reason, [], none⟩
      | .ok verdict => verdict

end DynamoVerification.KvcrG3Loaded
