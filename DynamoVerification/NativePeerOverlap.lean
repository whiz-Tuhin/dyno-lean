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

end DynamoVerification.NativePeerOverlap
