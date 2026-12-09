import DynamoVerification.KvReadDrain

namespace DynamoVerification.NativePeerOverlap

open Lean

structure Trial where
  mode : String
  elapsedNs : Nat
  cpuNs : Option Nat := none
  exactBytes : Bool
  events : List KvReadDrain.Event
  deriving FromJson

private def expectedOrder (mode : String) : List (String × Option Nat × Option Bool) :=
  let submit := fun id => ("submitted", some id, none)
  let terminal := fun id => ("terminal", some id, some false)
  (if mode == "serial" then [submit 1, terminal 1, submit 2, terminal 2]
   else [submit 1, submit 2, terminal 1, terminal 2]) ++
  [("leaseReleased", none, none), ("published", none, some false)]

def Trial.valid (trial : Trial) : Bool :=
  trial.exactBytes && trial.elapsedNs > 0 &&
    (trial.events.map fun e => (e.event, e.transfer, e.failed)) == expectedOrder trial.mode &&
    (KvReadDrain.check trial.events).isSome

structure Cell where
  bytesPerPeer : Nat
  serialControl : List (List Trial)
  contrasts : List (List Trial)
  deriving FromJson

private def follows (modes : List String) (trials : List Trial) : Bool :=
  let offered := modes.flatMap (List.replicate 7)
  offered == trials.map (·.mode) && trials.all Trial.valid

def Cell.valid (cell : Cell) : Bool :=
  cell.bytesPerPeer > 0 &&
    (match cell.serialControl with
     | [before, after] => follows ["serial", "serial"] before && follows ["serial", "serial"] after
     | _ => false) &&
    (match cell.contrasts with
     | [ab, ba, reverseBa, reverseAb] =>
         follows ["serial", "overlap"] ab && follows ["overlap", "serial"] ba &&
         follows ["overlap", "serial"] reverseBa && follows ["serial", "overlap"] reverseAb
     | _ => false)

private def median (values : List Nat) : Nat :=
  values.mergeSort[values.length / 2]?.getD 0

def summarize (cell : Cell) : List (String × Json) :=
  let aa := cell.serialControl.map fun trials =>
    ((median ((trials.take 7).map (·.elapsedNs)) : Int) - median ((trials.drop 7).map (·.elapsedNs))).natAbs
  let contrasts := cell.contrasts.map fun trials =>
    let serial := trials.filter (·.mode == "serial")
    let overlap := trials.filter (·.mode == "overlap")
    let serialNs := median (serial.map (·.elapsedNs))
    let overlapNs := median (overlap.map (·.elapsedNs))
    let cpu := if trials.all (·.cpuNs.isSome) then
      [("serialCpuMedianNs", toJson (median (serial.filterMap (·.cpuNs)))),
       ("overlapCpuMedianNs", toJson (median (overlap.filterMap (·.cpuNs))))] else []
    let saved := (serialNs : Int) - overlapNs
    (saved, Json.mkObj ([("serialMedianNs", toJson serialNs), ("overlapMedianNs", toJson overlapNs),
       ("savedNs", toJson saved)] ++ cpu))
  let drift := aa.foldl max 0
  [("bytesPerPeer", toJson cell.bytesPerPeer), ("trials", toJson ((cell.serialControl ++ cell.contrasts).map List.length).sum),
   ("serialRepeatDriftNs", toJson aa), ("maxSerialRepeatDriftNs", toJson drift),
   ("contrasts", toJson (contrasts.map (·.2))),
   ("gainBeyondControlDriftInBothOrders", toJson (contrasts.all fun (saved, _) => saved > Int.ofNat drift))]

structure BackgroundRead where
  bytesPerPeer : Nat
  pendingAfterForegroundSubmissions : List Nat
  exactBytes : Bool
  events : List KvReadDrain.Event
  deriving FromJson

private def BackgroundRead.valid (sample : BackgroundRead) (expectedBytes : Nat) : Bool :=
  let submit := fun id => ("submitted", some id, none)
  let terminal := fun id => ("terminal", some id, some false)
  sample.bytesPerPeer == expectedBytes && expectedBytes > 0 && sample.exactBytes &&
    (sample.events.map fun e => (e.event, e.transfer, e.failed)) == [submit 1, submit 2, terminal 1, terminal 2] &&
    (sample.pendingAfterForegroundSubmissions == [] || sample.pendingAfterForegroundSubmissions == [1] ||
     sample.pendingAfterForegroundSubmissions == [2] || sample.pendingAfterForegroundSubmissions == [1, 2])

structure PollTrial where
  pollUs : Nat
  peerOrder : List Nat
  trial : Trial
  background : Option BackgroundRead := none
  deriving FromJson

structure PollCell where
  bytesPerPeer : Nat
  backgroundBytesPerPeer : Option Nat := none
  stockControl : List (List PollTrial)
  contrasts : List (List PollTrial)
  deriving FromJson

private def pollFollows (delays peers : List Nat) (background : Option Nat) (trials : List PollTrial) : Bool :=
  delays.flatMap (List.replicate 7) == trials.map (·.pollUs) && trials.all fun row =>
    row.peerOrder == peers && row.trial.mode == "overlap" && row.trial.valid && (row.trial.cpuNs.getD 0 > 0) &&
      match background, row.background with
      | none, none => true
      | some expected, some seen => seen.valid expected
      | _, _ => false

def PollCell.valid (cell : PollCell) : Bool :=
  let follows := fun delays peers => pollFollows delays peers cell.backgroundBytesPerPeer
  cell.bytesPerPeer > 0 &&
    (match cell.stockControl with
     | [forward, reverse] => follows [200, 200] [1, 2] forward && follows [200, 200] [2, 1] reverse
     | _ => false) &&
    (match cell.contrasts with
     | [ab, ba, reverseBa, reverseAb] =>
         follows [200, 0] [1, 2] ab && follows [0, 200] [1, 2] ba &&
         follows [0, 200] [2, 1] reverseBa && follows [200, 0] [2, 1] reverseAb
     | _ => false)

def summarizePoll (cell : PollCell) : List (String × Json) :=
  let elapsed := fun (rows : List PollTrial) => median (rows.map (·.trial.elapsedNs))
  let cpu := fun (rows : List PollTrial) => median (rows.filterMap (·.trial.cpuNs))
  let stockDrift := cell.stockControl.map fun rows => ((elapsed (rows.take 7) : Int) - elapsed (rows.drop 7)).natAbs
  let maxDrift := stockDrift.foldl max 0
  let trials := (cell.stockControl ++ cell.contrasts).flatten
  let active := trials.countP fun row => row.background.any (! ·.pendingAfterForegroundSubmissions.isEmpty)
  let backgroundEngaged := cell.backgroundBytesPerPeer.isNone || active == trials.length
  let results := cell.contrasts.map fun rows =>
    let stock := rows.filter (·.pollUs == 200)
    let fast := rows.filter (·.pollUs == 0)
    let stockNs := elapsed stock
    let fastNs := elapsed fast
    let stockCpu := cpu stock
    let fastCpu := cpu fast
    let saved := (stockNs : Int) - fastNs
    let passes := saved > Int.ofNat maxDrift && fastCpu * 100 ≤ stockCpu * 105
    (passes, Json.mkObj [("stockMedianNs", toJson stockNs), ("fastMedianNs", toJson fastNs),
      ("savedNs", toJson saved), ("stockCpuMedianNs", toJson stockCpu), ("fastCpuMedianNs", toJson fastCpu)])
  [("bytesPerPeer", toJson cell.bytesPerPeer), ("trials", toJson trials.length),
   ("stockRepeatDriftNs", toJson stockDrift), ("maxStockRepeatDriftNs", toJson maxDrift),
   ("contrasts", toJson (results.map (·.2))),
   ("clearsDriftAndCpuGateInBothOrders", toJson (backgroundEngaged && results.all (·.1)))] ++
  (if cell.backgroundBytesPerPeer.isNone then [] else [
    ("backgroundBytesPerPeer", toJson cell.backgroundBytesPerPeer), ("backgroundActiveTrials", toJson active),
    ("backgroundFullyEngaged", toJson backgroundEngaged)])

end DynamoVerification.NativePeerOverlap
