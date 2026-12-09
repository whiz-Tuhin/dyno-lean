import DynamoVerification.Artifact

namespace DynamoVerification.KvcrSglangG3

open Lean Artifact

/-- A compatible disk tier, lookup admission and confirmation without
whole-page staging are separate prerequisites for a direct sparse read. -/
def directEligible (diskEnabled diskAdmitted noWholePageStaging : Bool) : Bool :=
  diskEnabled && diskAdmitted && noWholePageStaging

theorem lookupMissPreventsDirectRead (diskEnabled noWholePageStaging : Bool) :
    directEligible diskEnabled false noWholePageStaging = false := by
  cases diskEnabled <;> rfl

private structure Hits where
  spilled : Array Nat
  hot : Array Nat
  missing : Array Nat
  deriving FromJson

private structure Fetch where
  count : Nat
  labels : Array String
  deriving BEq, FromJson

private structure Observation where
  revision : String
  deliveryWindow : Nat
  pageBytes : Nat
  rejectsG3Option : Bool
  directIo : Bool
  queryBefore : Array (Array (Option String))
  lookup : Hits
  readAfterSpill : Array (Option String)
  sparseReadBytes : Nat
  sparseBytesExact : Bool
  forcedConfirm : Bool
  confirmReadBytes : Nat
  confirmFetches : Array Fetch
  confirmBytesExact : Bool
  queryAfterConfirm : Array (Option String)
  claimsDrained : Bool
  deriving FromJson

private structure Receipt where
  schemaVersion : Nat
  kind : String
  kvcrRevision : String
  backend : String
  destination : String
  rows : Array Observation
  deriving FromJson

private def g3 : Array (Option String) := #[some "FETCHABLE", some "G3"]
private def g2 : Array (Option String) := #[some "HIT", some "DRAM"]
private def absent : Array (Option String) := #[some "MISS", none]

private def checkRow (row : Observation) : Except String Unit := do
  if row.pageBytes == 0 || !row.directIo || row.queryBefore != #[g3, g2, absent] then
    throw "spill_and_hot_and_missing_controls_not_realized"
  if !row.rejectsG3Option || row.lookup.spilled != #[] || row.lookup.hot != #[1] || row.lookup.missing != #[] then
    throw "unexpected_sglang_lookup_or_runtime_gate"
  if row.readAfterSpill != g3 || !row.sparseBytesExact || row.sparseReadBytes != row.pageBytes then
    throw "public_sparse_g3_delivery_did_not_preserve_disk_residency"
  if !row.forcedConfirm || row.confirmFetches != #[⟨1, #["p:l0", "p:l1"]⟩] ||
      !row.confirmBytesExact || row.confirmReadBytes != 2 * row.pageBytes || row.queryAfterConfirm != g2 || !row.claimsDrained then
    throw "forced_confirmation_did_not_stage_and_release_full_layout"

def check (json : Json) : Verdict :=
  match fromJson? json with
  | .error reason => invalidInput reason
  | .ok (receipt : Receipt) =>
    if receipt.schemaVersion != 1 || receipt.kind != "kvcr-sglang-g3-reachability" ||
        receipt.kvcrRevision != "4efd043359cfa6971125f105cb4a8604c7a28479" ||
        receipt.backend != "POSIX" || receipt.destination != "DRAM" ||
        receipt.rows.map (fun row => (row.revision, row.deliveryWindow)) !=
          #[("b671a0a1e306e9da44313dccf36a458ccd304ded", 4),
            ("36161d7ed684de5fbbb534db4797cbe4701e24c8", 64)] then
      invalidInput "expected both pinned SGLang linker arms on native KVCR host storage"
    else
      match receipt.rows.forM checkRow with
      | .error reason => ⟨.rejected, reason, [], none⟩
      | .ok () => ⟨.accepted, "sglang_lookup_excludes_spilled_pages_and_forced_confirmation_stages_all_layers",
                    [("checkedLinkerRevisions", toJson receipt.rows.size),
                     ("directEngineG3Qualified", toJson (receipt.rows.any fun row =>
                       directEligible (!row.rejectsG3Option) (!row.lookup.spilled.isEmpty) row.confirmFetches.isEmpty))], none⟩

end DynamoVerification.KvcrSglangG3
