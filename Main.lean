import DynamoVerification
import DynamoVerification.GeneratedKvRead
import DynamoVerification.GeneratedKvcrJournal
import DynamoVerification.GeneratedKvcrGuardWake
import DynamoVerification.GeneratedLifecycle
import DynamoVerification.KvcrActiveWake
import DynamoVerification.KvcrSglangG3
import DynamoVerification.KvcrStagedGpu
import DynamoVerification.KvcrSglangGraph
import DynamoVerification.KvcrG3Returning
import DynamoVerification.KvcrG3Loaded
import DynamoVerification.KvcrG3QueryAdmission
import DynamoVerification.KvcrPosixCoalesce
import DynamoVerification.KvcrPosixShortRead
import DynamoVerification.KvcrHiCacheCheckpoint
import DynamoVerification.KvcrVllmReadPolicy
import DynamoVerification.GlmPairWitness
import DynamoVerification.KvcrGuardFailover
import DynamoVerification.KvcrGuardDiskGeneration
import DynamoVerification.KvcrG2Allocation
import DynamoVerification.KvcrReturningTurn
import DynamoVerification.KvcrPromotionTrace
import DynamoVerification.KvcrPromotionBudget
import DynamoVerification.KvcrOutputIsolation
import DynamoVerification.AffinityEngineAncestry
import DynamoVerification.AffinityResetWire
import DynamoVerification.RubinBudgetCrossover
import DynamoVerification.SandboxReceipt
import DynamoVerification.NativeConsumer
import DynamoVerification.KimiStorePressure

open Lean DynamoVerification.Artifact

private def usage := "dyno-lean replay <trace.json> | dyno-lean replay-batch <traces.jsonl> | dyno-lean check-schedule <workload.json> <candidate.json> | dyno-lean check-transfer <observations.json> | dyno-lean check-hashes <observations.json> | dyno-lean check-projections <observations.json> | dyno-lean check-picker <observations.json> | dyno-lean check-engine-replay <workload.json> <completions.json> | dyno-lean check-handoff <workload.json> <observations.json> | dyno-lean check-codesign <workload.json> <observations.json> | dyno-lean check-live-serving <observations.json> | dyno-lean check-resource-floor <observation.json> | dyno-lean check-decode-readiness <workload.json> <observations.json>" ++
  " | dyno-lean check-receive-boundaries <workload.json> <observations.json> | dyno-lean check-device-timeline <workload.json> <observations.json>" ++
  " | dyno-lean check-passive-handoff <workload.json> <observations.json> | dyno-lean check-ready-first <observations.json>" ++
  " | dyno-lean check-admission-expiry <observations.json> | dyno-lean check-admission-expiry-actor <observations.json>" ++
  " | dyno-lean check-admission-budget-actor <observations.json>" ++
  " | dyno-lean check-admission-budget-http <observations.json> | dyno-lean check-admission-budget-http-ab <observations.json>" ++
  " | dyno-lean check-decode-graph <observations.json> | dyno-lean check-decode-graph-bound <observations.json>" ++
  " | dyno-lean check-decode-length-batches <observations.json> | dyno-lean check-hard-affinity <receipt.json>" ++
  " | dyno-lean check-event-residency <receipt.json> | dyno-lean check-frontend-pressure <receipt.json>" ++
  " | dyno-lean check-same-worker-quality <receipt.json> | dyno-lean check-one-turn-guard-replay <receipt.json>" ++
  " | dyno-lean check-router-local-observation <receipt.json> | dyno-lean check-normal-guard-replay <receipt.json>" ++
  " | dyno-lean check-dspark-crossover <receipt.json> | dyno-lean check-live-route-pair-observation <receipt.json>" ++
  " | dyno-lean check-primary-route-residency <receipt.json> | dyno-lean check-live-retained-affinity <receipt.json>" ++
  " | dyno-lean check-affinity-calibration <receipt.json> | dyno-lean check-affinity-wheel-readback <architecture> <receipt.json>" ++
  " | dyno-lean check-affinity-http-crossover <receipt.json> | dyno-lean check-affinity-dispatch-load <receipt.json>" ++
  " | dyno-lean check-affinity-home-recovery <receipt.json> | dyno-lean check-affinity-home-tracking <receipt.json>" ++
  " | dyno-lean check-affinity-transport-boundary <receipt.json>" ++
  " | dyno-lean check-affinity-engine-ancestry <receipt.json>" ++
  " | dyno-lean check-affinity-reset-wire <receipt.json>" ++
  " | dyno-lean check-decode-wait-audit <receipt.json> | dyno-lean check-serving-trace-tail <receipt.json>" ++
  " | dyno-lean check-serving-first-token <receipt.json> | dyno-lean check-frontend-wire-tokens <receipt.json>" ++
  " | dyno-lean check-serving-first-token-chain <receipt.json>" ++
  " | dyno-lean check-serving-joint-host-ceiling <receipt.json>" ++
  " | dyno-lean check-first-token-queue-vote <receipt.json>" ++
  " | dyno-lean check-first-token-flush <receipt.json>" ++
  " | dyno-lean check-glm-idle-batch <receipt.json>" ++
  " | dyno-lean check-glm-early-receive <receipt.json>" ++
  " | dyno-lean check-glm-adp-padding <receipt.json>" ++
  " | dyno-lean check-glm-adp-elision <receipt.json>" ++
  " | dyno-lean check-glm-adp-elision-trial <receipt.json>" ++
  " | dyno-lean check-glm-dep16-padding-observer <receipt.json>" ++
  " | dyno-lean check-serving-advance-screen <receipt.json>" ++
  " | dyno-lean check-serving-stage-advance <receipt.json>" ++
  " | dyno-lean check-worker-prefill-windows <receipt.json>" ++
  " | dyno-lean check-kimi-store-rank-holdout <receipt.json>" ++
  " | dyno-lean check-kimi-store-exposed-wait <receipt.json>" ++
  " | dyno-lean check-glm-arrival-replay <receipt.json>" ++
  " | dyno-lean check-cohort-wait-upper-bound <receipt.json>" ++
  " | dyno-lean check-kimi-decode-capacity <receipt.json>" ++
  " | dyno-lean check-kimi-store-pressure <receipt.json>" ++
  " | dyno-lean check-kimi-live-pressure <observations.json>" ++
  " | dyno-lean check-cohort-first-token-path <receipt.json>" ++
  " | dyno-lean check-prefill-observer-envelope <receipt.json>" ++
  " | dyno-lean check-prefill-pool-timing <receipt.json>" ++
  " | dyno-lean check-scala-numa-pair <receipt.json> | dyno-lean check-scala-copy-concurrency <receipt.json>" ++
  " | dyno-lean check-scala-residency-pair <receipt.json>" ++
  " | dyno-lean check-prefill-gpu-timing <receipt.json>" ++
  " | dyno-lean check-prefill-workspace <receipt.json>" ++
  " | dyno-lean check-kv-read-drain <receipt.json>" ++
  " | dyno-lean generate-kvcr-g3-query-admission | dyno-lean check-kvcr-g3-query-admission <receipt.json>" ++
  " | dyno-lean check-kvcr-posix-coalesce <receipt.json>" ++
  " | dyno-lean check-kvcr-posix-short-read <receipt.json>" ++
  " | dyno-lean check-kvcr-hicache-g3-checkpoints <receipt.json>" ++
  " | dyno-lean check-kvcr-vllm-g3-read-policy <receipt.json>" ++
  " | dyno-lean check-kvcr-vllm-peer-eligibility <receipt.json>" ++
  " | dyno-lean check-native-peer-overlap <receipt.json> | dyno-lean check-native-pool-poll <receipt.json>" ++
  " | dyno-lean check-native-consumer <capture.json>" ++
  " | dyno-lean check-glm-serving-overlap <receipt.json>" ++
  " | dyno-lean check-glm-pair-witness <receipt.json>" ++
  " | dyno-lean check-scheduler-budget <receipt.json>" ++
  " | dyno-lean check-rubin-budget-crossover <receipt.json>" ++
  " | dyno-lean check-agentx-primer-budget <receipt.json>" ++
  " | dyno-lean check-cold-prefill-replay <receipt.json>" ++
  " | dyno-lean check-cold-prefill-spill <receipt.json>" ++
  " | dyno-lean check-prefill-reuse-shadow <receipt.json> | dyno-lean check-kimi-ht1-handoff-identity <receipt.json>" ++
  " | dyno-lean check-decode-peer-registration <receipt.json>" ++
  " | dyno-lean check-device-activity <receipt.json> | dyno-lean check-native-forward-cadence <receipt.json>" ++
  " | dyno-lean check-hybrid-window-reuse <receipt.json> | dyno-lean check-ergo-prefill-trace <receipt.json>" ++
  " | dyno-lean check-affinity-tail <receipt.json> | dyno-lean check-affinity-stock-observation <receipt.json>" ++
  " | dyno-lean check-affinity-native-tail <receipt.json>" ++
  " | dyno-lean generate-kv-read-tests <max-transfers> | dyno-lean check-generated-kv-read-tests <captures.json>" ++
  " | dyno-lean generate-kvcr-journal-tests | dyno-lean check-generated-kvcr-journal-tests <captures.json>" ++
  " | dyno-lean generate-kvcr-guard-wake-tests | dyno-lean check-generated-kvcr-guard-wake-tests <captures.json>" ++
  " | dyno-lean generate-kvcr-active-wake | dyno-lean check-kvcr-active-wake <captures.json>" ++
  " | dyno-lean check-kvcr-guard-failover <receipt.json>" ++
  " | dyno-lean check-kvcr-guard-disk-generation <receipt.json>" ++
  " | dyno-lean check-kvcr-guard-disk-fallback <receipt.json>" ++
  " | dyno-lean check-kvcr-nvme-depth <receipt.json>" ++
  " | dyno-lean check-kvcr-sglang-g3 <receipt.json>" ++
  " | dyno-lean check-kvcr-staged-gpu <receipt.json>" ++
  " | dyno-lean check-kvcr-sglang-graph <receipt.json>" ++
  " | dyno-lean check-kvcr-g3-returning <receipt.json>" ++
  " | dyno-lean check-kvcr-g3-loaded <receipt.json>" ++
  " | dyno-lean check-kvcr-peer-partial-claims <receipt.json>" ++
  " | dyno-lean generate-kvcr-g2-allocation-tests | dyno-lean check-kvcr-g2-allocation <receipt.json>" ++
  " | dyno-lean check-kvcr-vllm-pressure <receipt.json>" ++
  " | dyno-lean check-kvcr-g2-group-pressure <receipt.json>" ++
  " | dyno-lean check-kvcr-g2-serving-pressure <receipt.json>" ++
  " | dyno-lean check-kvcr-returning-turn <receipt.json>" ++
  " | dyno-lean check-kvcr-promotion-trace <receipt.json>" ++
  " | dyno-lean check-kvcr-promotion-budget <receipt.json>" ++
  " | dyno-lean check-kvcr-output-isolation <receipt.json>" ++
  " | dyno-lean check-kvcr-eviction-claim <receipt.json>" ++
  " | dyno-lean check-kvcr-tier-metadata <receipt.json>" ++
  " | dyno-lean generate-sandbox-receipt-tests | dyno-lean check-sandbox-receipt <capture.json>" ++
  " | dyno-lean generate-slot-tests <depth> | dyno-lean generate-slot-routing-tests <depth>"

private def readFile (path : String) : IO (Except String String) := do
  try
    return .ok (← IO.FS.readFile path)
  catch error =>
    return .error s!"{path}: {error}"

private def readArtifact (path : String) : IO (Except String Json) := do
  return (← readFile path) >>= fun content =>
    (Json.parse content).mapError (fun message => s!"{path}: {message}")

private def run (args : List String) : IO (Except String Verdict) := do
  match args with
  | ["replay", path] =>
    return (← readArtifact path).map checkTraceArtifact
  | ["replay-batch", path] =>
    return (← readFile path).map checkTraceBatch
  | ["check-transfer", path] =>
    return (← readArtifact path).map checkTransferArtifact
  | ["check-hashes", path] =>
    return (← readArtifact path).map checkHashArtifact
  | ["check-projections", path] =>
    return (← readArtifact path).map checkProjectionArtifact
  | ["check-picker", path] =>
    return (← readArtifact path).map checkPickerArtifact
  | ["check-admission-expiry", path] =>
    return (← readArtifact path).map checkAdmissionExpiry
  | ["check-admission-expiry-actor", path] =>
    return (← readArtifact path).map checkAdmissionExpiryActor
  | ["check-admission-budget-actor", path] =>
    return (← readArtifact path).map checkAdmissionBudgetActor
  | ["check-admission-budget-http", path] =>
    return (← readArtifact path).map checkAdmissionBudgetHttp
  | ["check-admission-budget-http-ab", path] =>
    return (← readArtifact path).map checkAdmissionBudgetHttpAb
  | ["check-live-serving", path] =>
    return (← readArtifact path).map checkLiveServingArtifact
  | ["check-resource-floor", path] =>
    return (← readArtifact path).map checkResourceFloorArtifact
  | ["check-scala-numa-pair", path] =>
    return (← readArtifact path).map checkScalaNumaArtifact
  | ["check-scala-copy-concurrency", path] =>
    return (← readArtifact path).map checkScalaCopyExperimentArtifact
  | ["check-scala-residency-pair", path] =>
    return (← readArtifact path).map checkScalaResidencyArtifact
  | ["check-scheduler-budget", path] =>
    return (← readArtifact path).map checkSchedulerBudgetArtifact
  | ["check-rubin-budget-crossover", path] =>
    return (← readArtifact path).map DynamoVerification.RubinBudgetCrossover.check
  | ["check-decode-readiness", workloadPath, observationsPath] =>
    match ← readArtifact workloadPath with
    | .error message => return .error message
    | .ok workload => return (← readArtifact observationsPath).map (checkDecodeReadinessArtifacts workload)
  | ["check-receive-boundaries", workloadPath, observationsPath] =>
    match ← readArtifact workloadPath with
    | .error message => return .error message
    | .ok workload => return (← readArtifact observationsPath).map (checkReceiveBoundaryArtifacts workload)
  | ["check-engine-replay", workloadPath, completionsPath] =>
    match ← readArtifact workloadPath with
    | .error message => return .error message
    | .ok workload => return (← readArtifact completionsPath).map (checkEngineReplayArtifacts workload)
  | ["check-handoff", workloadPath, observationsPath] =>
    match ← readArtifact workloadPath with
    | .error message => return .error message
    | .ok workload => return (← readArtifact observationsPath).map (checkHandoffArtifacts workload)
  | ["check-codesign", workloadPath, observationsPath] =>
    match ← readArtifact workloadPath with
    | .error message => return .error message
    | .ok workload => return (← readArtifact observationsPath).map (checkCoDesignArtifacts workload)
  | ["check-device-timeline", workloadPath, observationsPath] =>
    match ← readArtifact workloadPath with
    | .error message => return .error message
    | .ok workload => return (← readArtifact observationsPath).map (checkDeviceTimelineArtifacts workload)
  | ["check-passive-handoff", workloadPath, observationsPath] =>
    match ← readArtifact workloadPath with
    | .error message => return .error message
    | .ok workload => return (← readArtifact observationsPath).map (checkPassiveHandoffArtifacts workload)
  | ["check-ready-first", path] => return (← readArtifact path).map checkReadyFirstArtifacts
  | ["check-decode-wait-audit", path] => return (← readArtifact path).map checkDecodeWaitAudit
  | ["check-serving-trace-tail", path] => return (← readArtifact path).map checkServingTraceTail
  | ["check-serving-first-token", path] => return (← readArtifact path).map checkServingFirstToken
  | ["check-serving-first-token-chain", path] => return (← readArtifact path).map checkServingFirstTokenChain
  | ["check-serving-joint-host-ceiling", path] => return (← readArtifact path).map checkJointHostCeiling
  | ["check-first-token-queue-vote", path] => return (← readArtifact path).map checkFirstTokenQueueVote
  | ["check-first-token-flush", path] => return (← readArtifact path).map checkFirstTokenFlush
  | ["check-glm-idle-batch", path] => return (← readArtifact path).map checkIdleBatchTrial
  | ["check-glm-early-receive", path] => return (← readArtifact path).map checkEarlyReceiveTrial
  | ["check-glm-adp-padding", path] => return (← readArtifact path).map checkAdpPaddingTrace
  | ["check-glm-adp-elision", path] => return (← readArtifact path).map checkAdpElisionFixture
  | ["check-glm-adp-elision-trial", path] => return (← readArtifact path).map checkAdpElisionTrial
  | ["check-glm-dep16-padding-observer", path] => return (← readArtifact path).map checkDep16PaddingObserver
  | ["check-frontend-wire-tokens", path] => return (← readArtifact path).map checkFrontendWireTokens
  | ["check-serving-advance-screen", path] => return (← readArtifact path).map checkServingAdvanceScreen
  | ["check-serving-stage-advance", path] => return (← readArtifact path).map checkServingStageAdvance
  | ["check-worker-prefill-windows", path] => return (← readArtifact path).map checkWorkerPrefillWindows
  | ["check-kimi-store-rank-holdout", path] => return (← readArtifact path).map checkKimiStoreRankHoldout
  | ["check-kimi-store-exposed-wait", path] => return (← readArtifact path).map checkKimiStoreWait
  | ["check-glm-arrival-replay", path] => return (← readArtifact path).map checkGlmArrivalReplay
  | ["check-cohort-wait-upper-bound", path] => return (← readArtifact path).map checkCohortWaitUpperBound
  | ["check-kimi-decode-capacity", path] => return (← readArtifact path).map checkKimiDecodeCapacity
  | ["check-kimi-store-pressure", path] => return (← readArtifact path).map DynamoVerification.KimiStorePressure.check
  | ["check-kimi-live-pressure", path] => return (← readArtifact path).map DynamoVerification.KimiStorePressure.checkLive
  | ["check-cohort-first-token-path", path] => return (← readArtifact path).map checkCohortFirstTokenPath
  | ["check-prefill-observer-envelope", path] => return (← readArtifact path).map checkPrefillObserverEnvelope
  | ["check-prefill-pool-timing", path] => return (← readArtifact path).map checkPrefillPoolTiming
  | ["check-prefill-gpu-timing", path] => return (← readArtifact path).map checkPrefillGpuTiming
  | ["check-prefill-workspace", path] => return (← readArtifact path).map checkPrefillWorkspace
  | ["check-kv-read-drain", path] => return (← readArtifact path).map checkKvReadDrain
  | ["check-generated-kv-read-tests", path] =>
    return (← readArtifact path).map DynamoVerification.GeneratedKvRead.checkBatch
  | ["check-generated-kvcr-journal-tests", path] =>
    return (← readArtifact path).map DynamoVerification.GeneratedKvcrJournal.checkBatch
  | ["check-generated-kvcr-guard-wake-tests", path] =>
    return (← readArtifact path).map DynamoVerification.GeneratedKvcrGuardWake.checkBatch
  | ["check-kvcr-active-wake", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrActiveWake.check
  | ["check-kvcr-guard-failover", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrGuardFailover.check
  | ["check-kvcr-nvme-depth", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrNvmeQueueDepth.check
  | ["check-kvcr-sglang-g3", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrSglangG3.check
  | ["check-kvcr-staged-gpu", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrStagedGpu.check
  | ["check-kvcr-sglang-graph", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrSglangGraph.check
  | ["check-kvcr-g3-returning", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrG3Returning.check
  | ["check-kvcr-g3-loaded", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrG3Loaded.check
  | ["check-kvcr-g3-query-admission", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrG3QueryAdmission.check
  | ["check-kvcr-posix-coalesce", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrPosixCoalesce.check
  | ["check-kvcr-posix-short-read", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrPosixShortRead.check
  | ["check-kvcr-hicache-g3-checkpoints", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrHiCacheCheckpoint.check
  | ["check-kvcr-vllm-g3-read-policy", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrVllmReadPolicy.check
  | ["check-kvcr-vllm-peer-eligibility", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrVllmReadPolicy.checkEligibility
  | ["check-kvcr-guard-disk-generation", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrGuardDiskGeneration.check
  | ["check-kvcr-guard-disk-fallback", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrGuardDiskGeneration.checkFallback
  | ["check-kvcr-peer-partial-claims", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrPeerPartialClaims.checkNative
  | ["check-kvcr-g2-allocation", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrG2Allocation.check
  | ["check-kvcr-vllm-pressure", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrG2Allocation.checkPressure
  | ["check-kvcr-g2-group-pressure", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrG2Allocation.checkGroupPressure
  | ["check-kvcr-g2-serving-pressure", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrG2Allocation.checkServingPressure
  | ["check-kvcr-returning-turn", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrReturningTurn.check
  | ["check-kvcr-promotion-trace", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrPromotionTrace.check
  | ["check-kvcr-promotion-budget", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrPromotionBudget.check
  | ["check-kvcr-output-isolation", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrOutputIsolation.check
  | ["check-kvcr-eviction-claim", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrG2Allocation.checkEvictionClaim
  | ["check-kvcr-tier-metadata", path] =>
    return (← readArtifact path).map DynamoVerification.KvcrTierMetadata.check
  | ["check-sandbox-receipt", path] =>
    return (← readArtifact path).map DynamoVerification.SandboxReceipt.check
  | ["check-native-peer-overlap", path] => return (← readArtifact path).map checkNativePeerOverlap
  | ["check-native-consumer", path] => return (← readArtifact path).map DynamoVerification.NativeConsumer.check
  | ["check-native-pool-poll", path] => return (← readArtifact path).map checkNativePoolPoll
  | ["check-glm-serving-overlap", path] => return (← readArtifact path).map checkGlmServingOverlap
  | ["check-glm-pair-witness", path] => return (← readArtifact path).map DynamoVerification.GlmPairWitness.check
  | ["check-agentx-primer-budget", path] => return (← readArtifact path).map checkAgentXPrimerBudget
  | ["check-decode-peer-registration", path] =>
    return (← readArtifact path).map checkDecodePeerRegistration
  | ["check-device-activity", path] => return (← readArtifact path).map checkDeviceActivity
  | ["check-native-forward-cadence", path] => return (← readArtifact path).map checkNativeForwardCadence
  | ["check-hybrid-window-reuse", path] => return (← readArtifact path).map checkHybridWindowReuse
  | ["check-ergo-prefill-trace", path] => return (← readArtifact path).map checkErgoPrefillTrace
  | ["check-affinity-tail", path] => return (← readArtifact path).map checkAffinityTail
  | ["check-affinity-native-tail", path] => return (← readArtifact path).map (checkAffinityTail · true)
  | ["check-affinity-stock-observation", path] => return (← readArtifact path).map checkAffinityStockObservation
  | ["check-cold-prefill-replay", path] => return (← readArtifact path).map checkColdPrefillReplay
  | ["check-cold-prefill-spill", path] => return (← readArtifact path).map checkColdPrefillSpill
  | ["check-prefill-reuse-shadow", path] => return (← readArtifact path).map checkPrefillReuseShadow
  | ["check-kimi-ht1-handoff-identity", path] => return (← readArtifact path).map checkKimiHt1HandoffIdentity
  | ["check-decode-graph", path] => return (← readArtifact path).map checkDecodeGraphArtifacts
  | ["check-decode-graph-bound", path] => return (← readArtifact path).map checkDecodeGraphBoundArtifacts
  | ["check-decode-length-batches", path] => return (← readArtifact path).map checkDecodeLengthBatchArtifacts
  | ["check-hard-affinity", path] => return (← readArtifact path).map checkHardAffinityReceipt
  | ["check-one-turn-guard-replay", path] => return (← readArtifact path).map checkOneTurnGuardReplay
  | ["check-normal-guard-replay", path] => return (← readArtifact path).map checkNormalGuardReplay
  | ["check-dspark-crossover", path] => return (← readArtifact path).map checkDsparkCrossover
  | ["check-event-residency", path] => return (← readArtifact path).map checkEventResidency
  | ["check-frontend-pressure", path] => return (← readArtifact path).map checkFrontendPressure
  | ["check-router-local-observation", path] => return (← readArtifact path).map checkRouterLocalObservation
  | ["check-live-route-pair-observation", path] => return (← readArtifact path).map checkLiveRoutePairObservation
  | ["check-primary-route-residency", path] => return (← readArtifact path).map checkPrimaryRouteResidency
  | ["check-live-retained-affinity", path] => return (← readArtifact path).map checkLiveRetainedAffinity
  | ["check-affinity-dispatch-load", path] => return (← readArtifact path).map checkAffinityDispatchLoad
  | ["check-affinity-home-recovery", path] => return (← readArtifact path).map checkAffinityHomeRecovery
  | ["check-affinity-home-tracking", path] => return (← readArtifact path).map checkAffinityHomeTracking
  | ["check-affinity-transport-boundary", path] => return (← readArtifact path).map checkAffinityTransportBoundary
  | ["check-affinity-engine-ancestry", path] =>
    return (← readArtifact path).map DynamoVerification.AffinityEngineAncestry.check
  | ["check-affinity-reset-wire", path] =>
    return (← readArtifact path).map DynamoVerification.AffinityResetWire.check
  | ["check-affinity-calibration", path] => return (← readArtifact path).map checkAffinityCalibration
  | ["check-affinity-http-crossover", path] => return (← readArtifact path).map checkAffinityHttpCrossover
  | ["check-affinity-wheel-readback", architecture, path] =>
    return (← readArtifact path).map (checkAffinityWheelReadback · architecture)
  | ["check-same-worker-quality", path] => return (← readArtifact path).map checkSameWorkerQuality
  | ["check-schedule", challengePath, candidatePath] =>
    match ← readArtifact challengePath with
    | .error message => return .error message
    | .ok challenge =>
      return (← readFile candidatePath).map fun content => checkScheduleArtifacts challenge (Json.parse content)
  | _ => return .error usage

def main (args : List String) : IO UInt32 := do
  if args == ["--version"] then
    IO.println "dyno-lean 0.3.0-dev"
    return 0
  if args == ["--help"] || args == ["-h"] then
    IO.println usage
    return 0
  if let ["generate-kv-read-tests", text] := args then
    if let some transfers := text.toNat? then
      if 1 ≤ transfers ∧ transfers ≤ 4 then
        DynamoVerification.GeneratedKvRead.emit transfers
        return 0
    IO.println (invalidInput "generate-kv-read-tests expects a maximum between 1 and 4 transfers").json.compress
    return 2
  if args == ["generate-kvcr-journal-tests"] then
    DynamoVerification.GeneratedKvcrJournal.emit
    return 0
  if args == ["generate-kvcr-g3-query-admission"] then
    IO.println (toJson DynamoVerification.KvcrG3QueryAdmission.plans).compress
    return 0
  if args == ["generate-kvcr-guard-wake-tests"] then
    DynamoVerification.GeneratedKvcrGuardWake.emit
    return 0
  if args == ["generate-kvcr-active-wake"] then
    DynamoVerification.KvcrActiveWake.emit
    return 0
  if args == ["generate-kvcr-g2-allocation-tests"] then
    IO.println DynamoVerification.KvcrG2Allocation.plans.compress
    return 0
  if args == ["generate-sandbox-receipt-tests"] then
    IO.println (toJson DynamoVerification.SandboxReceipt.plans).compress
    return 0
  if let ["generate-slot-tests", text] := args then
    if let some depth := text.toNat? then
      if 1 ≤ depth ∧ depth ≤ 8 then
        DynamoVerification.GeneratedLifecycle.emit depth
        return 0
    IO.println (invalidInput "generate-slot-tests expects a depth from 1 to 8").json.compress
    return 2
  if let ["generate-slot-routing-tests", text] := args then
    if let some depth := text.toNat? then
      if 1 ≤ depth ∧ depth ≤ 6 then
        DynamoVerification.GeneratedLifecycle.emitRouted depth
        return 0
    IO.println (invalidInput "generate-slot-routing-tests expects a depth from 1 to 6").json.compress
    return 2
  let verdict := match ← run args with
    | .ok verdict => verdict
    | .error message => invalidInput message
  IO.println verdict.json.compress
  return verdict.status.exitCode
