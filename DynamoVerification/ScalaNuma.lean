import Lean

namespace DynamoVerification.ScalaNuma

open Lean

structure Binding where
  rank : Nat
  host : String
  numaNode : Nat
  deriving FromJson

structure Arm where
  bindings : List Binding
  concurrency : Nat
  inputTokens : Nat
  outputLimit : Nat
  completed : Bool
  decodeTokens : Nat
  windowNs : Nat
  decodePrograms : Nat
  rankH2dBytes : Nat
  rankD2hBytes : Nat
  engineTokensPerSecMilli : Nat
  deriving FromJson

structure Pair where
  localArm : Arm
  oppositeArm : Arm
  deriving FromJson

def Arm.tokensPerSecMilli (arm : Arm) : Nat := arm.decodeTokens * 10^12 / arm.windowNs

def Arm.valid (arm : Arm) : Bool :=
  let hosts := (arm.bindings.map (·.host)).eraseDups
  arm.bindings.map (·.rank) == List.range 8 &&
    hosts.length == 2 && hosts.all (fun name =>
      let banks := (arm.bindings.filter (·.host == name)).map (·.numaNode) |>.mergeSort
      banks == [0, 0, 1, 1]) &&
    arm.bindings.all (fun bind => !bind.host.isEmpty && bind.numaNode ≤ 1) &&
    arm.completed && arm.concurrency > 0 && arm.inputTokens > 0 && arm.outputLimit > 0 &&
    arm.decodeTokens > 0 && arm.decodeTokens ≤ arm.concurrency * arm.outputLimit &&
    arm.windowNs > 0 && arm.decodePrograms > 0 && arm.rankH2dBytes > 0 &&
    arm.engineTokensPerSecMilli > 0 &&
    arm.tokensPerSecMilli * 100 ≤ arm.engineTokensPerSecMilli * 105 &&
    arm.engineTokensPerSecMilli * 95 ≤ arm.tokensPerSecMilli * 100

def Pair.valid (pair : Pair) : Bool :=
  let a := pair.localArm
  let b := pair.oppositeArm
  a.valid && b.valid && (a.bindings.zip b.bindings).all (fun (localRank, flippedRank) =>
    localRank.host == flippedRank.host && localRank.numaNode + flippedRank.numaNode == 1) &&
    a.concurrency == b.concurrency && a.inputTokens == b.inputTokens && a.outputLimit == b.outputLimit &&
    a.decodeTokens == b.decodeTokens && a.decodePrograms == b.decodePrograms &&
    a.rankH2dBytes == b.rankH2dBytes && a.rankD2hBytes == b.rankD2hBytes

private def summarizedArm (arm : Arm) : Json := Json.mkObj [
  ("clientTokensPerSecMilli", toJson arm.tokensPerSecMilli),
  ("engineTokensPerSecMilli", toJson arm.engineTokensPerSecMilli),
  ("clientStepEstimateNs", toJson (arm.windowNs * arm.concurrency / arm.decodeTokens)),
  ("clientDecodeWindowNs", toJson arm.windowNs)]

def summarize (pair : Pair) : List (String × Json) :=
  [ ("verifiedRankBindingsPerArm", toJson pair.localArm.bindings.length),
    ("matchedDecodeTokensPerArm", toJson pair.localArm.decodeTokens),
    ("matchedDecodePrograms", toJson pair.localArm.decodePrograms),
    ("sampledRankH2dBytesPerArm", toJson pair.localArm.rankH2dBytes),
    ("sampledRankH2dBytesPerProgram", toJson (pair.localArm.rankH2dBytes / pair.localArm.decodePrograms)),
    ("localToOppositeDecodeRateRatioMilli", toJson (pair.oppositeArm.windowNs * 1000 / pair.localArm.windowNs)),
    ("local", summarizedArm pair.localArm), ("opposite", summarizedArm pair.oppositeArm)]

structure CopyExperiment where
  soloOpposite : List (List Nat)
  fourLocal : List (List Nat)
  fourOpposite : List (List Nat)
  deriving FromJson

def CopyExperiment.valid (input : CopyExperiment) : Bool :=
  input.soloOpposite.length == 2 && input.fourLocal.length == 4 && input.fourOpposite.length == 4 &&
    (input.soloOpposite ++ input.fourLocal ++ input.fourOpposite).all (fun rates =>
      rates.length == 3 && rates.all (· > 0))

private def median (rates : List Nat) : Nat :=
  (rates.mergeSort)[rates.length / 2]?.getD 0

def CopyExperiment.summarize (input : CopyExperiment) : List (String × Json) :=
  let localRates := input.fourLocal.map median
  let oppositeRates := input.fourOpposite.map median
  let soloRates := input.soloOpposite.map median
  let noSharing := 2 * soloRates.sum
  [ ("soloOppositeMilliGBps", toJson soloRates),
    ("fourLocalMilliGBps", toJson localRates),
    ("fourOppositeMilliGBps", toJson oppositeRates),
    ("fourOppositeNoSharingProjectionMilliGBps", toJson noSharing),
    ("oppositeFractionOfProjectionPermille", toJson (oppositeRates.map fun rate => rate * 1000 / noSharing)),
    ("allOppositeBelowAllLocal", toJson (oppositeRates.all fun rate => localRates.all (· > rate))) ]

structure ResidencyTrial where
  promptDigests : List String
  outputDigests : List String
  windowNs : Nat
  decodeTokens : Nat
  sampledRankH2dBytes : Nat
  sampledRankPrograms : Nat
  deriving FromJson

def ResidencyTrial.valid (trial : ResidencyTrial) : Bool :=
  trial.promptDigests.length == 48 && trial.promptDigests.eraseDups.length == 48 &&
    trial.outputDigests.length == 48 &&
    (trial.promptDigests ++ trial.outputDigests).all (fun digest => digest.length == 64) &&
    0 < trial.windowNs && 0 < trial.decodeTokens && trial.decodeTokens ≤ 48 * 512 &&
    0 < trial.sampledRankH2dBytes && 0 < trial.sampledRankPrograms

def ResidencyTrial.bytesPerProgram (trial : ResidencyTrial) : Nat :=
  trial.sampledRankH2dBytes / trial.sampledRankPrograms

def ResidencyTrial.rate (trial : ResidencyTrial) : Nat := trial.decodeTokens * 10^12 / trial.windowNs

structure ResidencyPair where
  stock : List ResidencyTrial
  resident : List ResidencyTrial
  residentMlaLayers : List Nat
  deriving FromJson

def ResidencyPair.valid (pair : ResidencyPair) : Bool :=
  let trials := pair.stock ++ pair.resident
  pair.residentMlaLayers == [3, 7, 11, 15] && pair.stock.length == 2 && pair.resident.length == 2 &&
    trials.all ResidencyTrial.valid &&
    (trials.map (·.promptDigests)).eraseDups.length == 1

def ResidencyPair.summarize (pair : ResidencyPair) : List (String × Json) :=
  let stockRates := pair.stock.map (·.rate)
  let residentRates := pair.resident.map (·.rate)
  let stockBytes := pair.stock.map (·.bytesPerProgram)
  let residentBytes := pair.resident.map (·.bytesPerProgram)
  let outputs := (pair.stock ++ pair.resident).map (·.outputDigests)
  let reference := outputs.headD []
  let mismatches := outputs.map fun row => (row.zip reference).countP fun (observed, expected) => observed != expected
  [ ("matchedPromptCountPerTrial", toJson (48 : Nat)),
    ("stockDecodeMilliTokensPerSec", toJson stockRates),
    ("residentDecodeMilliTokensPerSec", toJson residentRates),
    ("stockSampledRankBytesPerProgram", toJson stockBytes),
    ("residentSampledRankBytesPerProgram", toJson residentBytes),
    ("outputMismatchesRelativeToFirstStockTrial", toJson mismatches),
    ("exactOutputParity", toJson (mismatches.all (· == 0))),
    ("allResidentRatesAboveStock", toJson (residentRates.all fun rate => stockRates.all (· < rate))),
    ("allResidentByteCountsBelowStock", toJson (residentBytes.all fun bytes => stockBytes.all (· > bytes))),
    ("uniformMlaByteReductionPermille", toJson (pair.residentMlaLayers.length * 1000 / 24)) ]

end DynamoVerification.ScalaNuma
