import DynamoVerification.Artifact

namespace DynamoVerification.KvcrVllmReadPolicy

open Lean Artifact

inductive Source where
  | dram | peer | disk | absent
  deriving BEq, DecidableEq, Repr

/-- A delivery resolves the current state after an earlier successful lookup.
A selected peer can disappear during that interval. -/
def select (allowDisk localReady selectedPeer disk : Bool) : Source :=
  if selectedPeer then .peer
  else if localReady then .dram
  else if allowDisk && disk then .disk
  else .absent

theorem excludedDiskRemainsExcluded (localReady selectedPeer disk : Bool) :
    select false localReady selectedPeer disk ≠ .disk := by
  cases localReady <;> cases selectedPeer <;> cases disk <;> decide

private structure Observation where
  case : String
  lookup : String
  success : Bool
  diskBytes : Nat
  destination : String
  uniformDestination : Bool
  posixReadDescriptors : Option Nat
  peerDeliveryCalls : Option Nat
  deriving FromJson

private structure Capture where
  schemaVersion : Nat
  kind : String
  pageBytes : Nat
  constructorChecks : Array String
  diskOnlyLookup : String
  claimsDrained : Bool
  scenarios : Array Observation
  deriving FromJson

private def matchesOutcome (pageBytes : Nat) (row : Observation) (name : String) (source : Source) : Bool :=
  let destination := match source with
    | .dram => "dram"
    | .peer => "peer"
    | .disk => "disk"
    | .absent => "sentinel"
  row.case == name && row.lookup == "hit" && row.success == (source != .absent) &&
    row.diskBytes == (if source == .disk then pageBytes else 0) &&
    row.destination == destination && row.uniformDestination

private def checkCapture (j : Json) : Except String Unit := do
  let capture : Capture ← fromJson? j
  if capture.schemaVersion != 1 || capture.kind != "kvcr-vllm-g3-read-policy" ||
      capture.pageBytes == 0 || capture.diskOnlyLookup != "miss" || !capture.claimsDrained then
    throw "unexpected vLLM tier exclusion capture"
  let sources ← j.getObjVal? "sources"
  if (← sources.getObjValAs? String "vllmAdapter") != "5242173c98ee2e0548692d5ed445d1c205e4f031a829b0416d386f54905f4906" ||
      (← sources.getObjValAs? String "kvcrApi") != "cf3aaa0b310e5d273a5d55bb1e671a74c5ffefd5023f47e69bd94c84beb07db4" ||
      (← sources.getObjValAs? String "kvcrCore") != "a2964957cbb410abd6aa39b15ccb2774df3415c39c9dbd10f052048c9eef6224" then
    throw "unexpected vLLM or KVCR sources"
  let boolean := "KVCR allow_g3_reads must be a boolean"
  if capture.constructorChecks != #[boolean, boolean, "KVCR allow_g3_reads requires tier-selective reads"] then
    throw "invalid read policy or incompatible KVCR reached worker setup"
  let cases := #[
    ("g2HitThenSpill", select false false false true),
    ("defaultDisk", select true false false true),
    ("eligiblePeer", select false false true true),
    ("expiredPeer", select false false false true)]
  if capture.scenarios.size != cases.size then throw "missing delivery scenarios"
  for ((name, source), observation) in cases.toList.zip capture.scenarios.toList do
    if !(matchesOutcome capture.pageBytes observation name source) then
      throw s!"{name}: observed source, destination or disk bytes differed"

def check (j : Json) : Verdict :=
  match checkCapture j with
  | .ok () => ⟨.accepted, "vLLM preserved the KVCR tier choice through delivery",
      [("deliveryScenarios", toJson (4 : Nat)), ("configurationChecks", toJson (3 : Nat))], none⟩
  | .error reason => ⟨.rejected, reason, [], none⟩

private def checkEligibilityArm (j : Json) (candidate : Bool) : Except String Unit := do
  let arm : Capture ← fromJson? j
  if (← j.getObjValAs? Bool "unadvertisedSpill") != true || arm.pageBytes != 4096 ||
      arm.diskOnlyLookup != "miss" || !arm.claimsDrained then
    throw "expected the peer eligibility fixture with drained claims"
  let sources ← j.getObjVal? "sources"
  let api := if candidate then "d8a473012b5ae51015a544fdcc1c14702e1eb6771403dc3c28e566b08a78ed68"
             else "cf3aaa0b310e5d273a5d55bb1e671a74c5ffefd5023f47e69bd94c84beb07db4"
  let core := if candidate then "9f3dfc957a30cc8d6d53315ac959dfcc5cebff8e04e513de10c0671e8d462b59"
              else "a2964957cbb410abd6aa39b15ccb2774df3415c39c9dbd10f052048c9eef6224"
  if (← sources.getObjValAs? String "vllmAdapter") != "5242173c98ee2e0548692d5ed445d1c205e4f031a829b0416d386f54905f4906" ||
      (← sources.getObjValAs? String "kvcrApi") != api || (← sources.getObjValAs? String "kvcrCore") != core then
    throw "unexpected KVCR or vLLM source for peer eligibility"
  let expected := #[
    ("g2HitThenSpill", if candidate then Source.absent else .peer, 0, if candidate then 0 else 1),
    ("defaultDisk", .disk, 1, 0), ("eligiblePeer", .peer, 0, 1),
    ("expiredPeer", .absent, 0, if candidate then 0 else 1)]
  if arm.scenarios.size != expected.size then throw "missing eligibility cases"
  for ((name, source, reads, dispatches), observed) in expected.toList.zip arm.scenarios.toList do
    if !matchesOutcome arm.pageBytes observed name source || observed.posixReadDescriptors != some reads ||
        observed.peerDeliveryCalls != some dispatches then
      throw s!"{name}: destination, native disk reads or peer dispatch differed"

private def checkPartialHint (j : Json) (opportunistic : Bool) : Except String Unit := do
  if (← j.getObjValAs? String "kind") != "kvcr-native-partial-peer-read-policy" ||
      (← j.getObjValAs? Bool "opportunisticQuery") != opportunistic ||
      (← j.getObjValAs? Nat "diskBytes") != 0 || (← j.getObjValAs? Nat "pageBytes") != 4096 then
    throw "unexpected partial peer hint replay"
  let queries ← j.getObjVal? "query"
  let destinations ← j.getObjVal? "destinations"
  for (key, eligible, byte) in #[ ("1", true, "a"), ("2", opportunistic, if opportunistic then "b" else "?") ] do
    let observed ← destinations.getObjVal? key
    if (← queries.getObjValAs? String key) != (if eligible then "FETCHABLE" else "MISS") ||
        (← observed.getObjValAs? Bool "success") != eligible || (← observed.getObjValAs? Bool "uniform") != true ||
        (← observed.getObjValAs? String "byte") != byte then
      throw s!"partial peer hint: lookup and delivery disagreed for key {key}"

def checkEligibility (j : Json) : Verdict :=
  let result : Except String Unit := do
    if (← j.getObjValAs? String "kind") != "kvcr-vllm-peer-eligibility" ||
        (← j.getObjValAs? Nat "schemaVersion") != 1 then throw "unexpected peer eligibility receipt"
    checkEligibilityArm (← j.getObjVal? "stock") false
    checkEligibilityArm (← j.getObjVal? "candidate") true
    checkPartialHint (← j.getObjVal? "partialExplicitOnly") false
    checkPartialHint (← j.getObjVal? "partialOpportunistic") true
  match result with
  | .ok () => ⟨.accepted, "strict KVCR delivery agrees with per-key peer eligibility after eviction",
      [("stockUnadvertisedPeerDispatches", toJson (1 : Nat)), ("candidateUnadvertisedPeerDispatches", toJson (0 : Nat)),
       ("checkedServingAdapterCasesPerArm", toJson (4 : Nat)), ("partialHintCases", toJson (2 : Nat))], none⟩
  | .error reason => ⟨.rejected, reason, [], none⟩

end DynamoVerification.KvcrVllmReadPolicy
