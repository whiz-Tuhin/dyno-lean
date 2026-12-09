import DynamoVerification.Artifact

open Lean

namespace DynamoVerification.KvcrPosixCoalesce

open Artifact

structure SlotMap where
  file : Nat
  fileSlot : Nat
  region : String
  destinationSlot : Nat
  deriving BEq, Repr

def run (file fileSlot : Nat) (region : String) (destinationSlot units : Nat) : List SlotMap :=
  (List.range units).map fun offset =>
    ⟨file, fileSlot + offset, region, destinationSlot + offset⟩

/-- Merging adjacent equally sized file and destination runs preserves the ordered slots. -/
theorem run_append (file fileSlot : Nat) (region : String) (destinationSlot left right : Nat) :
    run file fileSlot region destinationSlot (left + right) =
      run file fileSlot region destinationSlot left ++
        run file (fileSlot + left) region (destinationSlot + left) right := by
  simp [run, List.range_add, List.map_map, Function.comp_def, Nat.add_assoc]

structure NativePair where
  file : Nat
  fileOffset : Nat
  region : String
  destinationOffset : Nat
  bytes : Nat
  deriving BEq, Repr

def parsePair (j : Json) : Except String NativePair := do
  let fields ← j.getArr?
  if fields.size != 5 then throw "native pair width"
  return ⟨← fields[0]!.getNat?, ← fields[1]!.getNat?, ← fields[2]!.getStr?,
    ← fields[3]!.getNat?, ← fields[4]!.getNat?⟩

def expand (slotBytes : Nat) (pair : NativePair) : Except String (List SlotMap) := do
  if pair.bytes == 0 || pair.bytes % slotBytes != 0 ||
      pair.fileOffset % slotBytes != 0 || pair.destinationOffset % slotBytes != 0 then
    throw s!"empty or unaligned descriptor {repr pair}"
  return run pair.file (pair.fileOffset / slotBytes) pair.region
    (pair.destinationOffset / slotBytes) (pair.bytes / slotBytes)

def expected (pieceSlots stripes stride keys localKeys : Nat) (fill : Bool) : List SlotMap :=
  (List.range keys).flatMap fun key =>
    let selected := if fill then List.range (pieceSlots + 1)
      else [pieceSlots] ++ List.range pieceSlots
    selected.map fun unit =>
      let slot := (key * (pieceSlots + 1) + unit) * stride
      let small := unit == pieceSlots
      let region := if small then "small" else "large"
      let region := if fill then region ++ "_g2" else region
      let destinationIndex := if fill then localKeys else key
      let destination := if small then destinationIndex else destinationIndex * pieceSlots + unit
      ⟨slot % stripes, slot / stripes, region, destination⟩

def checkNative (j : Json) (caseName variant : String) (slotBytes pieces stripes stride keys localKeys : Nat)
    (fill : Bool) : Except String Unit := do
  let pairs ← (← (← j.getObjVal? (if fill then "nativeFillPairs" else "nativePairs")).getArr?).toList.mapM parsePair
  let maps ← pairs.mapM (expand slotBytes)
  let keys := if fill then 1 else keys
  let expectedCount := keys * (if caseName == "dense" && variant == "candidate" then 2 else pieces + 1)
  if pairs.length != expectedCount then throw "native pair count does not match the geometry"
  if maps.flatten != expected pieces stripes stride keys localKeys fill then
    throw "native file or destination mapping does not match the fixture"

def checkArm (j : Json) (expectedLocalKeys : Nat) : Except String (Nat × Nat) := do
  let caseName ← j.getObjValAs? String "case"
  let variant ← j.getObjValAs? String "variant"
  let backend ← j.getObjValAs? String "backend"
  let slotBytes ← j.getObjValAs? Nat "slotBytes"
  let pieceSlots ← j.getObjValAs? Nat "slotsPerLargePiece"
  let stripes ← j.getObjValAs? Nat "fileCount"
  let stride ← j.getObjValAs? Nat "allocationStrideSlots"
  let keys ← j.getObjValAs? Nat "diskKeys"
  let localKeys ← j.getObjValAs? Nat "localKeys"
  let listener ← j.getObjValAs? Bool "nixlMetadataListener"
  if !["dense", "striped", "fragmented", "single"].contains caseName ||
      !["stock", "candidate"].contains variant || backend != "POSIX" ||
      slotBytes == 0 || keys != 4 || localKeys != expectedLocalKeys || listener ||
      pieceSlots != (if caseName == "single" then 1 else 64) ||
      stripes != (if caseName == "striped" then 3 else 1) ||
      stride != (if caseName == "fragmented" then 2 else 1) then
    throw "unexpected native fixture configuration"
  if localKeys == 1 then
    let localBackend ← j.getObjValAs? String "localCopyBackend"
    if localBackend != "UCX" || caseName != "dense" then
      throw "unexpected mixed fixture configuration"
  checkNative j caseName variant slotBytes pieceSlots stripes stride keys localKeys false
  checkNative j caseName variant slotBytes pieceSlots stripes stride keys localKeys true
  let rounds ← (← j.getObjVal? "rounds").getArr?
  if rounds.size != 1 then throw "unexpected round count"
  let times ← rounds[0]!.getObjValAs? (Array Nat) "timesNs"
  let physical ← rounds[0]!.getObjValAs? Nat "physicalReadBytes"
  let declared ← j.getObjValAs? Nat "physicalReadBytesPerTrial"
  if times.size != 40 || times.any (· == 0) || declared != keys * (pieceSlots + 1) * slotBytes ||
      physical != declared * times.size then
    throw "sample count or physical reads do not match the fixture"
  return (times.size, physical)

def checkPairing (j : Json) (arms : Array Json) : Except String (Array Nat) := do
  let repeatIndex ← j.getObjValAs? Nat "repeat"
  let caseName ← j.getObjValAs? String "case"
  let comparison ← j.getObjValAs? String "comparison"
  let cpus ← j.getObjValAs? (Array Nat) "cpus"
  let pairs ← j.getObjValAs? (Array (Array Nat)) "pairs"
  if pairs.size != 4 || !["aa", "ab"].contains comparison || cpus.size != 3 || repeatIndex > 1 then
    throw "unexpected pairing configuration"
  let mut ids : Array Nat := #[]
  for pairIndex in [:pairs.size] do
    let pair := pairs[pairIndex]!
    if pair.size != 2 then throw "missing comparison arm"
    for arm in [:pair.size] do
      let index := pair[arm]!
      let some row := arms[index]? | throw "missing arm index"
      if (← row.getObjValAs? Nat "repeat") != repeatIndex ||
          (← row.getObjValAs? Nat "pair") != pairIndex ||
          (← row.getObjValAs? String "case") != caseName ||
          (← row.getObjValAs? String "comparison") != comparison ||
          (← row.getObjValAs? (Array Nat) "cpus") != cpus ||
          (← row.getObjValAs? Nat "arm") != arm ||
          (← row.getObjValAs? Nat "position") != (if pairIndex % 2 == 0 then arm else 1 - arm) ||
          (← row.getObjValAs? String "variant") != (if comparison == "ab" && arm == 1 then "candidate" else "stock") then
        throw "the recorded pair does not match run order or arm"
      ids := ids.push index
  return ids

def checkReceipt (j : Json) : Except String (Nat × Nat) := do
  if (← j.getObjValAs? Nat "schemaVersion") != 1 then
    throw "unknown coalescing capture schema"
  let arms ← (← j.getObjVal? "arms").getArr?
  let comparisons ← (← j.getObjVal? "comparisons").getArr?
  let some first := arms[0]? | throw "missing coalescing comparisons"
  let mixed := (← first.getObjValAs? Nat "localKeys") == 1
  if arms.size != (if mixed then 16 else 128) || comparisons.size != (if mixed then 2 else 16) then
    throw "unexpected manifest size"
  let sourceIds ← arms.toList.mapM fun arm => do
    let variant ← arm.getObjValAs? String "variant"
    let digest ← arm.getObjValAs? String "sourceSha256"
    return (variant, digest)
  let digests variant := (sourceIds.filterMap fun (name, digest) =>
    if name == variant then some digest else none).eraseDups
  if digests "stock" != ["dcc57859e23f19a84c461e8639348b56ba12fb551ea43423561bc17dfc3d624a"] then
    throw "unexpected stock source digest"
  let oneFile := "9ae73a1802e398229894b3b5d3164a31006bc843c586010a5a02e96be2641855"
  let initial := "9fee893395e6500ad92747ad6d64b08964c26eb173cabdaaa971959e54e1ed26"
  if digests "candidate" != [oneFile] && (mixed || digests "candidate" != [initial]) then
    throw "unexpected candidate source digest"
  for repeatIndex in (if mixed then [0] else [0, 1]) do
    for fixture in (if mixed then ["dense"] else ["dense", "striped", "fragmented", "single"]) do
      for comparison in ["aa", "ab"] do
        let count := comparisons.toList.countP fun row =>
          (row.getObjValAs? Nat "repeat").toOption == some repeatIndex &&
          (row.getObjValAs? String "case").toOption == some fixture &&
          (row.getObjValAs? String "comparison").toOption == some comparison
        if count != 1 then throw "missing or duplicate experiment cell"
  let paired ← comparisons.toList.mapM (checkPairing · arms)
  let ids := paired.flatMap Array.toList
  if ids.mergeSort != List.range arms.size then throw "duplicate or missing arm"
  let values ← arms.toList.mapM (checkArm · (if mixed then 1 else 0))
  let timings := values.map Prod.fst
  let bytes := values.map Prod.snd
  return (timings.sum, bytes.sum)

def check (j : Json) : Verdict :=
  match checkReceipt j with
  | .ok (deliveries, bytes) =>
    ⟨.accepted, "POSIX native source and destination slots match",
      [("deliveries", toJson deliveries), ("physicalReadBytes", toJson bytes)], none⟩
  | .error error =>
    ⟨.rejected, "POSIX native coalescing witness failed", [("message", toJson error)], none⟩

end DynamoVerification.KvcrPosixCoalesce
