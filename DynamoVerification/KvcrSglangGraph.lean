import DynamoVerification.Artifact

namespace DynamoVerification.KvcrSglangGraph

open Lean Artifact

/-- Graph replay can read every layer it captured. Completion of one layer
is evidence only for that layer when the counter uses independent futures. -/
def readyToRead (reads ready : List Nat) : Prop :=
  ∀ layer ∈ reads, layer ∈ ready

theorem lastReadyDoesNotCoverGraph : ¬ readyToRead [0, 1, 15] [15] := by
  intro ready
  have first := ready 0 (by simp)
  simp at first

theorem graphReadyAfterEveryReadWaits {reads waits ready : List Nat}
    (covered : ∀ layer ∈ reads, layer ∈ waits) (observed : readyToRead waits ready) :
    readyToRead reads ready :=
  fun layer mem => observed layer (covered layer mem)

private structure NativeRead where
  layers : Array Nat
  fileBytes : Nat
  deriving BEq, FromJson

private structure Row where
  implementation : String
  case : String
  initiallyReady : Array Nat
  completionOrder : Array Nat
  waitedLayers : Array Nat
  firstEvent : String
  landed : Bool
  snapshotSha256 : Array String
  nativeReads : Array NativeRead
  deriving FromJson

private structure Receipt where
  schemaVersion : Nat
  kind : String
  mode : String
  status : String
  sglangRevision : String
  pageBytes : Nat
  keys : Nat
  layers : Nat
  observedLayers : Array Nat
  rows : Array Row
  deriving FromJson

private def payloads (gpu : Bool) : (String × Array String) :=
  if gpu then
    ("043e238a765f7cfbc62596a50e53c8ffb6b188a99357b0ebede251725d67589f",
      #["32320be5917054ddb52bcdc029540f6b06a6b6d94d241fb089a7edd23fba9f9f",
        "8125808d4d06224ea75e6e501f4967f9f8928cb4e3be465d54f8548238d7e72e",
        "fddcfa1c3d7a0edf1d7496db35fb2a9f59e60b12c733e375b8a6834d4e7e3c7c"])
  else
    ("2d864c0b789a43214eee8524d3182075125e5ca2cd527f3582ec87ffd94076bc",
      #["5653a0fe4088b21c2d630fde39b697b8b2462c6163d98e2b5ea7754ba55bd79d",
        "abc1a7ff9ba7eb6b48e7618ad814c944914f11f413b2fcfe9921b65a453087ce",
        "a0663add55d5da209b4dd2a8b000d66d8a0c999875841c23c9843e049a757548"])

private def checkRow (receipt : Receipt) (row : Row) (impl kind : String) (gpu : Bool) : Except String Unit := do
  let eager := kind == "eager-head-first"
  let reversed := kind == "full-last-first" || kind == "external-last-first"
  let initial := if eager then #[0] else if reversed then #[15] else receipt.observedLayers
  let missing := if eager then #[1, 15] else if reversed then #[0, 1] else #[]
  let candidate := impl == "candidate"
  let expectedWaits := if eager then #[0] else if candidate then (List.range receipt.layers).toArray else #[15]
  let (poison, exact) := payloads gpu
  let expectedBytes := if eager then exact.extract 0 1 else if reversed && !candidate then #[poison, poison, exact[2]!] else exact
  let expectedGroups := if missing.isEmpty then #[initial] else #[initial, missing]
  let expectedReads := if gpu then expectedGroups.map (fun layers => ⟨layers, layers.size * receipt.keys * receipt.pageBytes⟩) else #[]
  if row.implementation != impl || row.case != kind || row.initiallyReady != initial ||
      row.completionOrder != initial ++ missing || row.nativeReads != expectedReads then
    throw "graph_comparison_did_not_execute_the_pinned_load_order"
  if row.waitedLayers != expectedWaits || row.firstEvent != (if candidate && reversed then "parked" else "captured") then
    throw "graph_did_not_wait_for_the_expected_layer_set"
  if row.snapshotSha256 != expectedBytes || !row.landed then
    throw "graph_snapshot_or_final_load_outcome_differs_from_the_expected_layer_bytes"

private def checkRows (receipt : Receipt) (gpu : Bool) : Except String Unit := do
  let cases := #["full-last-first", "external-last-first", "full-in-order", "eager-head-first"]
  if receipt.rows.size != 8 then throw "missing_graph_comparison_rows"
  for arm in [:2] do
    for i in [:cases.size] do
      let some row := receipt.rows[arm * cases.size + i]? | throw "missing_graph_comparison_row"
      checkRow receipt row (if arm == 0 then "stock" else "candidate") cases[i]! gpu

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error reason => invalidInput reason
  | .ok (receipt : Receipt) =>
    let gpu := receipt.mode == "native-posix-cuda-graph"
    if receipt.schemaVersion != 1 || receipt.kind != "kvcr-sglang-graph-g3" || receipt.status != "qualified" ||
        receipt.sglangRevision != "36161d7ed684de5fbbb534db4797cbe4701e24c8" ||
        !(gpu || receipt.mode == "cpu-source-fixture") || receipt.keys != 8 || receipt.layers != 16 ||
        receipt.observedLayers != #[0, 1, 15] || receipt.pageBytes != (if gpu then 65536 else 4096) then
      invalidInput "expected pinned SGLang graph and eager layer-read controls"
    else
      match checkRows receipt gpu with
      | .error reason => ⟨.rejected, reason, [], none⟩
      | .ok () => ⟨.accepted, "independent_last_layer_readiness_does_not_cover_full_graph_reads",
                    [("checkedArms", toJson receipt.rows.size), ("stockPrematureReadArms", toJson (2 : Nat)),
                     ("candidatePrematureReadArms", toJson (0 : Nat)), ("nativeCudaGraph", toJson gpu)], none⟩

end DynamoVerification.KvcrSglangGraph
