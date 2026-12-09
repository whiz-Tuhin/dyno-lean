"""Replay Lean-generated cross-attachment invalidation cases on real KVCR journals."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LEAN = ROOT / ".lake" / "build" / "bin" / "dyno-lean"
DEFAULT_KVCR_SOURCE = ROOT / ".lake" / "kvcr-lean-campaign"
DEFAULT_KVCR_PYTHON = ROOT / ".lake" / "kvcr-venv" / "bin" / "python"
KVCR_REVISION = "4efd043359cfa6971125f105cb4a8604c7a28479"
PLAN_KIND = "kvcr-journal-invalidation-test"
CAPTURE_KIND = "kvcr-journal-invalidation-captures"
REPORT_KIND = "dyno-lean-kvcr-journal-campaign"
_RECORD_TYPE_CORRUPTION = 65535


class InfrastructureError(RuntimeError):
    """The campaign could not run or could not verify its source identity."""


def run_process(command, *, stdin=None, env=None, timeout=90):
    return subprocess.run([str(part) for part in command], input=stdin, text=True,
                          capture_output=True, timeout=timeout, env=env)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_snapshot(path: Path) -> dict:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise InfrastructureError(f"expected a regular file: {path}")
    return {"path": str(resolved), "sha256": sha256(resolved)}


def source_snapshot(source: Path, expected_revision: str) -> dict:
    def git(*args):
        result = run_process(["git", "-C", source, *args], timeout=15)
        if result.returncode:
            raise InfrastructureError(result.stderr.strip() or f"git {' '.join(args)} failed")
        return result.stdout.strip()

    revision = git("rev-parse", "HEAD")
    changes = git("status", "--porcelain", "--untracked-files=normal").splitlines()
    return {"path": str(source.resolve()), "revision": revision,
            "expectedRevision": expected_revision, "matchesExpectedRevision": revision == expected_revision,
            "cleanWorkingTree": not changes, "workingTreeChanges": changes}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def generated_plans(lean: Path) -> list[dict]:
    result = run_process([lean, "generate-kvcr-journal-tests"])
    if result.returncode:
        raise InfrastructureError(f"Lean could not generate KVCR journal plans: {result.stderr or result.stdout}")
    try:
        plans = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise InfrastructureError(f"Lean emitted invalid KVCR journal JSON: {error}") from error
    if (len(plans) != 4 or any(plan.get("kind") != PLAN_KIND for plan in plans)
            or len({plan.get("caseId") for plan in plans}) != 4):
        raise InfrastructureError("Lean did not emit the exact four KVCR invalidation plans")
    return plans


def _capture_plan(plan: dict) -> dict:
    """Run one generated trace against independent real mmap attachments."""
    source = Path(os.environ["KVCR_SOURCE_DIR"])
    source_python = str(source / "src")
    if source_python not in sys.path:
        sys.path.insert(0, source_python)
    from kvcr.service import memmap
    from kvcr.service.memory import KVCRPoolAttachment, _KVCRPoolOwner
    from kvcr.service.recovery_journal import (
        RecoveryJournal,
        RecoveryJournalError,
        _JOURNAL_HEADER_BYTES,
        _RECORD_BLOCK,
    )

    if plan.get("kind") != PLAN_KIND or plan.get("corruptRecordType") != _RECORD_TYPE_CORRUPTION:
        raise ValueError("worker received a non-journal-invalidation plan")
    if plan.get("writerAttachment") not in {"existing", "late"}:
        raise ValueError("worker received an unsupported writer attachment mode")
    if plan.get("publicationPolicy") not in {"stock", "shared-invalid-check"}:
        raise ValueError("worker received an unsupported publication policy")
    expected_actions = ["reset-journal", "publish-seed", "corrupt-seed-frame", "reader-consume-corrupt"]
    if plan["writerAttachment"] == "late":
        expected_actions.append("attach-writer-after-invalidation")
    expected_actions.append("publish-after-invalidation")
    if plan.get("actions") != expected_actions:
        raise ValueError("worker received an unexpected or reordered action sequence")

    def run_case() -> dict:
        with tempfile.TemporaryDirectory(prefix="dyno-lean-kvcr-journal-") as directory:
            owner = _KVCRPoolOwner.allocate(
                pool_id="lean-journal",
                pool_size_bytes=3 * 4096,
                journal_bytes=2 * 4096,
                pool_dir=directory,
            )
            writer_pool = reader_pool = late_pool = None
            try:
                # The writer and reader have independent mappings to one pool file,
                # matching the cross-process visibility boundary without a process race.
                writer_pool = KVCRPoolAttachment.attach(owner.spec)
                reader_pool = KVCRPoolAttachment.attach(owner.spec)
                seed_writer = RecoveryJournal(writer_pool)
                reader = RecoveryJournal(reader_pool)
                seed_writer.reset()

                real_publish = RecoveryJournal.publish

                def shared_invalid_check(journal, *args, **kwargs):
                    # In-memory counterfactual only: acquire-check the shared
                    # invalid flag before the stock cached-writer fast path.
                    if journal.is_invalid():
                        journal._invalid_local = True
                        return False
                    return real_publish(journal, *args, **kwargs)

                context = (patch.object(RecoveryJournal, "publish", shared_invalid_check)
                           if plan["publicationPolicy"] == "shared-invalid-check" else nullcontext())
                with context:
                    seed_accepted = seed_writer.publish(_RECORD_BLOCK, b"seed", b"record")
                    seed_cursor = seed_writer._published.load_acquire()
                    events = [{"actor": "writer", "event": "seed-published", "accepted": seed_accepted,
                               "invalid": seed_writer.is_invalid(), "raised": False,
                               "published": seed_cursor, "consumed": seed_writer._consumed.load_acquire()}]

                    frame_type_offset = _JOURNAL_HEADER_BYTES + 2
                    reader_pool._require_mapping()[frame_type_offset:frame_type_offset + 2] = (
                        _RECORD_TYPE_CORRUPTION.to_bytes(2, "little")
                    )
                    reader_error = ""
                    try:
                        reader.read_next()
                    except RecoveryJournalError as error:
                        reader_error = str(error)
                    reader_invalid = reader.is_invalid()
                    invalidated_cursor = reader._published.load_acquire()
                    consumed_cursor = reader._consumed.load_acquire()
                    events.append({"actor": "reader", "event": "reader-invalidated", "accepted": False,
                                   "invalid": reader_invalid, "raised": bool(reader_error),
                                   "published": invalidated_cursor, "consumed": consumed_cursor})

                    attempted_writer = seed_writer
                    if plan["writerAttachment"] == "late":
                        late_pool = KVCRPoolAttachment.attach(owner.spec)
                        attempted_writer = RecoveryJournal(late_pool)
                    before_cursor = attempted_writer._published.load_acquire()
                    post_accepted = attempted_writer.publish(_RECORD_BLOCK, b"next", b"record")
                    after_cursor = attempted_writer._published.load_acquire()
                    events.append({"actor": "writer", "event": "post-invalidation-publish",
                                   "accepted": post_accepted, "invalid": reader.is_invalid(), "raised": False,
                                   "published": after_cursor, "consumed": reader._consumed.load_acquire(),
                                   "publishedBefore": before_cursor})
                    return {"plan": plan, "events": events, "readerError": reader_error,
                            "observed": {"seedCursor": seed_cursor,
                                         "invalidatedCursor": invalidated_cursor,
                                         "publishedBeforeAttempt": before_cursor,
                                         "publishedAfterAttempt": after_cursor,
                                         "publishAccepted": post_accepted,
                                         "sharedInvalid": reader_invalid}}
            finally:
                if late_pool is not None:
                    late_pool.close()
                if reader_pool is not None:
                    reader_pool.close()
                if writer_pool is not None:
                    writer_pool.close()
                owner.close()

    # Keep this in an ordinary mmap-backed temp directory; no HugeTLB or GPU is needed.
    with patch.object(memmap, "hugetlb_enabled", False):
        return run_case()


def _capture_reset_holdout() -> dict:
    """Keep a reader across a quiescent reset and require stale cursors to fail closed."""
    source = Path(os.environ["KVCR_SOURCE_DIR"])
    source_python = str(source / "src")
    if source_python not in sys.path:
        sys.path.insert(0, source_python)
    from kvcr.service import memmap
    from kvcr.service.memory import KVCRPoolAttachment, _KVCRPoolOwner
    from kvcr.service.recovery_journal import RecoveryJournal, RecoveryJournalError, _RECORD_BLOCK

    with tempfile.TemporaryDirectory(prefix="dyno-lean-kvcr-reset-holdout-") as directory, \
            patch.object(memmap, "hugetlb_enabled", False):
        owner = _KVCRPoolOwner.allocate(
            pool_id="lean-reset-holdout", pool_size_bytes=3 * 4096,
            journal_bytes=2 * 4096, pool_dir=directory,
        )
        attachments = []
        try:
            attachments = [KVCRPoolAttachment.attach(owner.spec) for _ in range(3)]
            writer, reader, resetter = [RecoveryJournal(attachment) for attachment in attachments]
            writer.reset()
            seeded = [writer.publish(_RECORD_BLOCK, key, payload)
                      for key, payload in ((b"A", b"A"), (b"B", b"B"))]
            first = reader.read_next()
            before_reset = {"published": writer._published.load_acquire(),
                            "consumed": writer._consumed.load_acquire()}
            resetter.reset()
            after_reset = {"published": writer._published.load_acquire(),
                           "consumed": writer._consumed.load_acquire()}
            second = None
            raised = ""
            try:
                second = reader.read_next()
            except RecoveryJournalError as error:
                raised = str(error)
            returned = None if second is None else {
                "recordType": second[0], "keyHex": second[1].hex(), "payloadHex": second[2].hex(),
            }
            observed = {"seedPublishes": seeded,
                        "firstRead": None if first is None else {
                            "recordType": first[0], "keyHex": first[1].hex(), "payloadHex": first[2].hex(),
                        },
                        "cursorBeforeReset": before_reset, "cursorAfterReset": after_reset,
                        "readerResult": returned, "readerError": raised,
                        "sharedInvalidAfterRead": reader.is_invalid()}
            passed = (seeded == [True, True]
                      and first == (_RECORD_BLOCK, b"A", b"A")
                      and before_reset == {"published": 16, "consumed": 8}
                      and after_reset == {"published": 0, "consumed": 0}
                      and second is None
                      and "cursor is invalid" in raised
                      and reader.is_invalid())
            return {"name": "retained-reader-after-quiescent-reset",
                    "expected": {"secondRead": "cursor-invalid-error", "returnedFrame": None,
                                 "sharedInvalid": True},
                    "observed": observed, "status": "passed" if passed else "failed"}
        finally:
            for attachment in reversed(attachments):
                attachment.close()
            owner.close()


def capture_plans(plans: list[dict], python: Path, source: Path) -> tuple[list[dict], str]:
    environment = os.environ.copy()
    environment["KVCR_SOURCE_DIR"] = str(source.resolve())
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    payload = "".join(json.dumps(plan, separators=(",", ":")) + "\n" for plan in plans)
    result = run_process([python, "-B", Path(__file__).resolve(), "--worker-batch"], stdin=payload,
                         env=environment, timeout=120)
    if result.returncode:
        raise InfrastructureError(f"real KVCR journal capture failed: {result.stderr or result.stdout}")
    try:
        captures = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
    except json.JSONDecodeError as error:
        raise InfrastructureError(f"KVCR worker emitted invalid capture JSON: {error}") from error
    if len(captures) != len(plans):
        raise InfrastructureError(f"KVCR worker returned {len(captures)} captures for {len(plans)} plans")
    return captures, result.stderr


def capture_reset_holdout(python: Path, source: Path) -> tuple[dict, str]:
    environment = os.environ.copy()
    environment["KVCR_SOURCE_DIR"] = str(source.resolve())
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    result = run_process([python, "-B", Path(__file__).resolve(), "--worker-reset-holdout"],
                         env=environment, timeout=60)
    if result.returncode:
        raise InfrastructureError(f"retained-reader reset holdout failed: {result.stderr or result.stdout}")
    try:
        return json.loads(result.stdout), result.stderr
    except json.JSONDecodeError as error:
        raise InfrastructureError(f"reset holdout emitted invalid JSON: {result.stderr or error}") from error


def check_captures(lean: Path, captures: list[dict], temporary: Path) -> dict:
    input_path = temporary / "captures.json"
    write_json(input_path, {"schemaVersion": 1, "kind": CAPTURE_KIND, "rows": captures})
    result = run_process([lean, "check-generated-kvcr-journal-tests", input_path])
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise InfrastructureError(f"Lean could not check the captured KVCR trace: {result.stderr or error}") from error
    if result.returncode not in (0, 1) or report.get("reason") != "kvcr_journal_invalidation_checked":
        raise InfrastructureError(f"Lean KVCR replay failed: {result.stderr or result.stdout}")
    return report


def result_rows(report: dict) -> dict[str, dict]:
    details = report.get("details", {})
    rows = details.get("results")
    if not isinstance(rows, list):
        raise InfrastructureError("Lean KVCR report omitted per-case results")
    indexed = {row.get("caseId"): row.get("verdict", {}) for row in rows if isinstance(row, dict)}
    if len(indexed) != 4:
        raise InfrastructureError("Lean KVCR report did not contain all four per-case verdicts")
    return indexed


def classify(captures: list[dict], report: dict, holdout: dict) -> dict:
    statuses = result_rows(report)
    expected = {
        "kvcr-journal-stock-existing": ("rejected", "publication_after_invalidation"),
        "kvcr-journal-stock-late": ("accepted", "publication_rejected_and_cursor_conserved"),
        "kvcr-journal-shared-invalid-check-existing": ("accepted", "publication_rejected_and_cursor_conserved"),
        "kvcr-journal-shared-invalid-check-late": ("accepted", "publication_rejected_and_cursor_conserved"),
    }
    observed = {}
    mismatches = []
    for capture in captures:
        plan = capture["plan"]
        case_id = plan["caseId"]
        verdict = statuses.get(case_id)
        if verdict is None:
            mismatches.append(f"missing Lean verdict for {case_id}")
            continue
        item = {"status": verdict.get("status"), "reason": verdict.get("reason"),
                "observed": capture.get("observed")}
        observed[case_id] = item
        expected_status, expected_reason = expected[case_id]
        if (item["status"], item["reason"]) != (expected_status, expected_reason):
            mismatches.append(
                f"{case_id}: got {item['status']}/{item['reason']}, expected {expected_status}/{expected_reason}"
            )
    if len(observed) != len(expected):
        mismatches.append(f"observed {len(observed)} of {len(expected)} generated cases")
    if holdout.get("status") != "passed":
        mismatches.append("retained-reader-after-quiescent-reset holdout did not reject the stale cursor")
    return {"status": "completed" if not mismatches else "unexpected_model_result",
            "claimVerdict": "stock_cached_writer_publishes_after_invalidation" if not mismatches
            else "unexpected_native_behavior", "caseResults": observed, "holdout": holdout,
            "mismatches": mismatches,
            "interpretation": (
                "The existing writer accepted a post-invalidation frame and advanced the shared cursor. "
                "This is wasted publication on an already-invalid recovery journal; the reader continues "
                "to reject the invalid journal, so this observation is not evidence of corrupt recovery."
            ) if not mismatches else "At least one generated case differed from its expected state-model result."}


def _worker_main() -> int:
    try:
        plans = [json.loads(line) for line in sys.stdin if line.strip()]
        for plan in plans:
            print(json.dumps(_capture_plan(plan), separators=(",", ":")))
        return 0
    except Exception as error:
        print(f"KVCR journal worker error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


def _reset_holdout_worker_main() -> int:
    try:
        print(json.dumps(_capture_reset_holdout(), separators=(",", ":")))
        return 0
    except Exception as error:
        print(f"KVCR reset holdout error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="path for a new receipt directory")
    parser.add_argument("--lean", type=Path, default=DEFAULT_LEAN)
    parser.add_argument("--kvcr-source", type=Path, default=DEFAULT_KVCR_SOURCE)
    parser.add_argument("--kvcr-python", type=Path, default=DEFAULT_KVCR_PYTHON)
    parser.add_argument("--expected-revision", default=KVCR_REVISION)
    args = parser.parse_args(argv)

    output = args.output.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        print(json.dumps({"status": "infrastructure_error",
                          "error": f"could not create fresh output directory {output}: {error}"}),
              file=sys.stderr)
        return 2

    lean = args.lean.expanduser().resolve()
    source = args.kvcr_source.expanduser().resolve()
    # Preserve the venv symlink for invocation: resolving it can escape the
    # locked environment and run the base interpreter without KVCR dependencies.
    python = args.kvcr_python.expanduser().absolute()
    receipt = {"schemaVersion": 1, "kind": REPORT_KIND,
               "createdAt": datetime.now(timezone.utc).isoformat(), "status": "infrastructure_error",
               "expectedSourceRevision": args.expected_revision, "source": None, "binaries": {},
               "plans": [], "captures": [], "leanReport": None, "summary": None,
               "infrastructureError": None, "workerStderr": ""}
    try:
        source_before = source_snapshot(source, args.expected_revision)
        receipt["source"] = {"before": source_before, "after": None}
        if not source_before["matchesExpectedRevision"]:
            raise InfrastructureError(
                f"KVCR source is {source_before['revision']}, expected {args.expected_revision}"
            )
        if not source_before["cleanWorkingTree"]:
            raise InfrastructureError("KVCR source checkout has changes: " + ", ".join(source_before["workingTreeChanges"][:10]))
        binary_start = {"lean": binary_snapshot(lean), "python": binary_snapshot(python)}
        receipt["binaries"] = {key: {**value, "sha256Before": value["sha256"]}
                               for key, value in binary_start.items()}
        plans = generated_plans(lean)
        receipt["plans"] = plans
        started = time.monotonic()
        captures, worker_stderr = capture_plans(plans, python, source)
        receipt["workerStderr"] = worker_stderr
        receipt["captureSeconds"] = round(time.monotonic() - started, 3)
        receipt["captures"] = captures
        holdout, holdout_stderr = capture_reset_holdout(python, source)
        receipt["holdouts"] = [holdout]
        receipt["workerStderr"] += holdout_stderr
        with tempfile.TemporaryDirectory(prefix="dyno-lean-kvcr-check-") as temporary:
            lean_report = check_captures(lean, captures, Path(temporary))
        receipt["leanReport"] = lean_report
        receipt["summary"] = classify(captures, lean_report, holdout)

        source_after = source_snapshot(source, args.expected_revision)
        receipt["source"]["after"] = source_after
        if (not source_after["matchesExpectedRevision"] or not source_after["cleanWorkingTree"]
                or source_after["revision"] != source_before["revision"]):
            raise InfrastructureError("KVCR source identity or clean state changed during the run")
        binary_end = {"lean": binary_snapshot(lean), "python": binary_snapshot(python)}
        for key in ("lean", "python"):
            receipt["binaries"][key]["sha256After"] = binary_end[key]["sha256"]
            if binary_start[key]["sha256"] != binary_end[key]["sha256"]:
                raise InfrastructureError(f"{key} binary changed during the run")
        receipt["status"] = receipt["summary"]["status"]
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, InfrastructureError) as error:
        receipt["infrastructureError"] = str(error)
        if receipt["source"] is not None and receipt["source"]["after"] is None:
            try:
                receipt["source"]["after"] = source_snapshot(source, args.expected_revision)
            except (OSError, subprocess.SubprocessError, InfrastructureError):
                pass

    write_json(output / "receipt.json", receipt)
    print(json.dumps({"status": receipt["status"], "claimVerdict": (receipt.get("summary") or {}).get("claimVerdict"),
                      "receipt": str(output / "receipt.json")}, sort_keys=True))
    return 0 if receipt["status"] == "completed" else 2 if receipt["status"] == "infrastructure_error" else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker-batch"]:
        raise SystemExit(_worker_main())
    if sys.argv[1:] == ["--worker-reset-holdout"]:
        raise SystemExit(_reset_holdout_worker_main())
    raise SystemExit(main())
