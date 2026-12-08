import Lean

open Lean

namespace ConditionalShortLoad

def staticBypass (tokens : Nat) (decodeBusy : Bool) : Bool :=
  decide (tokens < 128) && !decodeBusy

def loadBypass (tokens : Nat) (decodeBusy : Bool) (prefillBusy : Option Bool) : Bool :=
  staticBypass tokens decodeBusy && (prefillBusy == some true)

theorem loadBypass_requires_static (tokens : Nat) (decodeBusy : Bool) (prefillBusy : Option Bool)
    (bypassed : loadBypass tokens decodeBusy prefillBusy = true) :
    staticBypass tokens decodeBusy = true :=
  (Bool.and_eq_true_iff.mp bypassed).1

theorem loadBypass_rejects_long (tokens : Nat) (decodeBusy : Bool) (prefillBusy : Option Bool)
    (long : 128 ≤ tokens) : loadBypass tokens decodeBusy prefillBusy = false := by
  simp [loadBypass, staticBypass, Nat.not_lt.mpr long]

theorem loadBypass_preserves_decode_veto (tokens : Nat) (prefillBusy : Option Bool) :
    loadBypass tokens true prefillBusy = false := by
  simp [loadBypass, staticBypass]

theorem loadBypass_requires_observed_busy_prefill (tokens : Nat) (decodeBusy : Bool) :
    loadBypass tokens decodeBusy none = false := by
  simp [loadBypass]

def cases : List Json :=
  [64, 127, 128, 256].flatMap fun tokens =>
    [false, true].flatMap fun prefillBusy =>
      [false, true].flatMap fun guardBusy =>
        let policies := [
          ("experimental_short_prompt", staticBypass tokens guardBusy),
          ("experimental_short_prefill_load", loadBypass tokens guardBusy (some prefillBusy))]
        policies.map fun (policy, bypass) =>
          Json.mkObj [("policy", toJson policy), ("tokens", toJson tokens),
            ("prefillBusy", toJson prefillBusy), ("guardBusy", toJson guardBusy), ("local", toJson bypass)]

end ConditionalShortLoad

def main : IO Unit :=
  IO.println (Json.arr ConditionalShortLoad.cases.toArray).compress
