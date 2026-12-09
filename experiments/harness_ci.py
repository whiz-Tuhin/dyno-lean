"""Run the versioned Dyno-Lean generated slot models as one CI bundle.

Each family is generated, captured by the Rust Dynamo adapter, and replayed by
Lean in a separate call to :mod:`experiments.generated_tests`. Artifacts are
written only to a new output directory.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from experiments import generated_tests


ROOT = Path(__file__).resolve().parents[1]
DYNAMO = ROOT / "vendor" / "dynamo"
PRESETS = {
    "pre-merge": (("slot-lifecycle", 6, 328), ("slot-routing", 5, 1664)),
    "nightly": (("slot-lifecycle", 8, 8272), ("slot-routing", 6, 12992)),
}
EXIT_CODES = {"passed": 0, "failed": 1, "infrastructure_error": 2, "inconclusive": 3}
SHA_RE = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")


class InfrastructureError(RuntimeError):
    """The run could not produce trustworthy test results."""


def binary_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_snapshot(path: Path) -> dict:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise InfrastructureError(f"binary is not a regular file: {path}")
    return {"path": str(resolved), "sha256": binary_sha256(resolved)}


def inspect_dynamo_checkout(expected_revision: str) -> dict:
    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(DYNAMO), *args], capture_output=True, text=True, timeout=15
        )
        if result.returncode:
            detail = result.stderr.strip() or result.stdout.strip()
            raise InfrastructureError(f"Dynamo checkout git {args[0]} failed: {detail}")
        return result.stdout.strip()

    revision = git("rev-parse", "HEAD")
    status_rows = git("status", "--porcelain", "--untracked-files=normal").splitlines()
    tracked_changes = [row for row in status_rows if not row.startswith("??")]
    untracked_files = [row[3:] for row in status_rows if row.startswith("??")]
    return {
        "path": str(DYNAMO.resolve()),
        "revision": revision,
        "expectedRevision": expected_revision,
        "cleanTrackedSource": not tracked_changes,
        "trackedChanges": tracked_changes,
        "untrackedFiles": untracked_files,
        "cleanWorkingTree": not status_rows,
        "matchesExpectedRevision": revision.lower() == expected_revision.lower(),
    }


def plan_digest(plans: list[dict]) -> str:
    payload = "".join(json.dumps(plan, sort_keys=True, separators=(",", ":")) + "\n"
                      for plan in plans).encode()
    return hashlib.sha256(payload).hexdigest()


def suite_status(report: dict, issues: list[str]) -> str:
    if issues:
        return "infrastructure_error"
    if report.get("status") not in {"passed", "failed", "inconclusive"}:
        return "infrastructure_error"
    if report.get("counts", {}).get("adapter_error", 0) or report.get("counts", {}).get("invalid_input", 0):
        return "infrastructure_error"
    return report["status"]


def safe_replay_name(index: int, case_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_id).strip("._-")[:64] or "case"
    suffix = hashlib.sha256(case_id.encode()).hexdigest()[:10]
    return f"{index:02d}-{slug}-{suffix}.json"


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def junit_document(bundle: dict) -> bytes:
    suites = bundle["suites"]
    totals = {
        "tests": len(suites),
        "failures": sum(suite["status"] == "failed" for suite in suites),
        "errors": sum(suite["status"] == "infrastructure_error" for suite in suites),
        "skipped": sum(suite["status"] == "inconclusive" for suite in suites),
    }
    root = ET.Element("testsuites", {
        "name": "Dyno-Lean generated slot tests",
        "tests": str(totals["tests"]),
        "failures": str(totals["failures"]),
        "errors": str(totals["errors"]),
        "skipped": str(totals["skipped"]),
        "time": f"{sum(suite.get('elapsedSeconds', 0.0) for suite in suites):.3f}",
    })
    for suite in suites:
        report = suite.get("report") or {}
        counts = report.get("counts") or {}
        elapsed = suite.get("elapsedSeconds", 0.0)
        node = ET.SubElement(root, "testsuite", {
            "name": suite["family"], "tests": "1",
            "failures": str(int(suite["status"] == "failed")),
            "errors": str(int(suite["status"] == "infrastructure_error")),
            "skipped": str(int(suite["status"] == "inconclusive")),
            "time": f"{elapsed:.3f}",
        })
        properties = ET.SubElement(node, "properties")
        metadata = {
            "status": suite["status"],
            "family": suite["family"],
            "depth": suite["depth"],
            "expectedCases": suite["expectedCases"],
            "observedCases": report.get("cases", 0),
            "accepted": counts.get("accepted", 0),
            "rejected": counts.get("rejected", 0),
            "inconclusive": counts.get("inconclusive", 0),
            "adapterError": counts.get("adapter_error", 0),
            "requestedDynamoRevision": bundle["expectedDynamoRevision"],
            "observedDynamoRevision": (report.get("dynamoBuild") or {}).get("revision", ""),
            "dynamoTrackedChanges": (report.get("dynamoBuild") or {}).get("trackedChanges", ""),
            "leanSha256": suite.get("binaryDigests", {}).get("lean", {}).get("sha256", ""),
            "nativeSha256": suite.get("binaryDigests", {}).get("native", {}).get("sha256", ""),
            "planSha256": suite.get("planSha256", ""),
        }
        for key, value in metadata.items():
            ET.SubElement(properties, "property", {"name": str(key), "value": str(value)})

        case = ET.SubElement(node, "testcase", {
            "classname": "dyno_lean.generated_tests",
            "name": f"{suite['family']} depth {suite['depth']} ({report.get('cases', 0)} generated cases)",
            "time": f"{elapsed:.3f}",
        })
        if suite["status"] == "failed":
            examples = report.get("counterexamples", [])
            detail = "; ".join(f"{row.get('caseId')}: {row.get('reason')}" for row in examples)
            message = f"{counts.get('rejected', 0)} generated cases rejected"
            if detail:
                message += f"; examples: {detail}"
            ET.SubElement(case, "failure", {"message": message, "type": "GeneratedModelMismatch"}).text = json.dumps(
                examples, sort_keys=True
            )
        elif suite["status"] == "infrastructure_error":
            message = "; ".join(suite.get("issues", [])) or suite.get("error", "infrastructure failure")
            ET.SubElement(case, "error", {"message": message, "type": "InfrastructureError"}).text = message
        elif suite["status"] == "inconclusive":
            message = f"{report.get('totalFailures', 0)} generated cases were inconclusive"
            ET.SubElement(case, "skipped", {"message": message}).text = message
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def run_family(family: str, depth: int, expected_cases: int, lean: Path, native: Path,
               expected_revision: str, output: Path) -> dict:
    started = time.monotonic()
    entry = {"family": family, "depth": depth, "expectedCases": expected_cases,
             "status": "infrastructure_error", "issues": [], "elapsedSeconds": 0.0}
    before = None
    try:
        before = {"lean": binary_snapshot(lean), "native": binary_snapshot(native)}
        entry["binaryDigests"] = {
            key: {"path": before[key]["path"], "sha256": before[key]["sha256"]}
            for key in ("lean", "native")
        }
        plans = generated_tests.generated_plans(lean, depth, family)
        digest = plan_digest(plans)
        if len(plans) != expected_cases:
            raise InfrastructureError(
                f"{family} generator emitted {len(plans)} cases; preset requires {expected_cases}"
            )
        if any(plan.get("kind") != f"{family}-test" for plan in plans):
            raise InfrastructureError(f"{family} generator emitted a plan for the wrong model")
        if any(type(plan.get("schemaVersion")) is not int or plan.get("schemaVersion") != 1
               or not isinstance(plan.get("actions"), list)
               or not 1 <= len(plan["actions"]) <= depth
               for plan in plans):
            raise InfrastructureError(f"{family} generator emitted a malformed or over-depth plan")
        action_sequences = [json.dumps(plan["actions"], sort_keys=True, separators=(",", ":"))
                            for plan in plans]
        if len(action_sequences) != len(set(action_sequences)):
            raise InfrastructureError(f"{family} generator emitted duplicate action sequences")
        observed_depth = max((len(plan["actions"]) for plan in plans), default=0)
        if observed_depth != depth:
            raise InfrastructureError(
                f"{family} generator reached depth {observed_depth}; preset requires depth {depth}"
            )

        report = generated_tests.run_suite(lean, native, plans)
        entry["planSha256"] = digest
        entry["report"] = report
        if report.get("component") != family:
            entry["issues"].append(f"runner reported component {report.get('component')!r}, expected {family!r}")
        if report.get("cases") != expected_cases:
            entry["issues"].append(
                f"runner checked {report.get('cases')} cases; preset requires {expected_cases}"
            )
        counts = report.get("counts")
        statuses = ("accepted", "rejected", "inconclusive", "invalid_input", "adapter_error")
        if not isinstance(counts, dict) or any(type(counts.get(status)) is not int or counts[status] < 0
                                                for status in statuses):
            entry["issues"].append("runner returned malformed per-verdict counts")
        elif sum(counts[status] for status in statuses) != expected_cases:
            entry["issues"].append("runner per-verdict counts do not add up to the preset case count")
        if report.get("status") not in {"passed", "failed", "inconclusive"}:
            entry["issues"].append(f"runner returned an unknown verdict {report.get('status')!r}")
        if report.get("status") == "passed" and (
                not isinstance(counts, dict) or counts.get("accepted") != expected_cases
                or report.get("totalFailures") != 0):
            entry["issues"].append("runner claimed passed without accepting every generated case")
        if report.get("status") == "failed" and (
                not isinstance(counts, dict) or counts.get("rejected", 0) == 0
                or not report.get("counterexamples")):
            entry["issues"].append("runner claimed failed without a rejected-case replay")
        if report.get("maxActions") != depth:
            entry["issues"].append(
                f"runner observed maxActions {report.get('maxActions')!r}; preset requires depth {depth}"
            )
        build = report.get("dynamoBuild")
        if not build:
            entry["issues"].append("native captures did not provide Dynamo build provenance")
        else:
            if build.get("revision", "").lower() != expected_revision.lower():
                entry["issues"].append(
                    "native binary captured Dynamo revision "
                    f"{build.get('revision')!r}, expected {expected_revision!r}"
                )
            if build.get("trackedChanges") is not False:
                entry["issues"].append(
                    f"native binary reports tracked Dynamo source changes: {build.get('trackedChanges')!r}"
                )
        entry["status"] = suite_status(report, entry["issues"])
        replay_files = []
        for index, failure in enumerate(report.get("counterexamples", []), 1):
            replay_plan = failure.get("replay")
            if not isinstance(replay_plan, dict) or replay_plan.get("kind") != f"{family}-test":
                entry["issues"].append(f"counterexample {index} has no replayable {family} plan")
                continue
            name = safe_replay_name(index, str(failure.get("caseId", f"case-{index}")))
            relative = Path("replays") / family / name
            write_json(output / relative, replay_plan)
            replay_files.append({"caseId": failure.get("caseId"), "path": str(relative),
                                 "planSha256": plan_digest([replay_plan])})
        entry["replayFiles"] = replay_files
        if entry["issues"]:
            entry["status"] = "infrastructure_error"
        report_path = Path("suites") / f"{family}.json"
        write_json(output / report_path, report)
        entry["reportFile"] = str(report_path)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, KeyError, InfrastructureError) as error:
        entry["error"] = str(error)
        entry["status"] = "infrastructure_error"
    finally:
        if before is not None:
            for key, path in (("lean", lean), ("native", native)):
                try:
                    after = binary_snapshot(path)
                    digest_info = entry["binaryDigests"][key]
                    digest_info["sha256After"] = after["sha256"]
                    digest_info["consistent"] = digest_info["sha256"] == after["sha256"]
                    if not digest_info["consistent"]:
                        entry["issues"].append(f"{key} binary changed while {family} was running")
                except (OSError, ValueError) as error:
                    entry["issues"].append(f"could not verify {key} binary after {family}: {error}")
                    entry["binaryDigests"][key]["consistent"] = False
        if entry["issues"]:
            entry["status"] = "infrastructure_error"
    entry["elapsedSeconds"] = round(time.monotonic() - started, 3)
    return entry


def overall_status(suites: list[dict]) -> str:
    statuses = {suite["status"] for suite in suites}
    if not statuses.issubset(EXIT_CODES):
        return "infrastructure_error"
    if "infrastructure_error" in statuses:
        return "infrastructure_error"
    if "failed" in statuses:
        return "failed"
    if "inconclusive" in statuses:
        return "inconclusive"
    return "passed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, required=True)
    parser.add_argument("--expected-revision", required=True,
                        help="full Dynamo checkout SHA expected from the tested native binary")
    parser.add_argument("--output", type=Path, required=True,
                        help="path for a new output directory; existing directories are never overwritten")
    parser.add_argument("--lean", type=Path, default=generated_tests.DEFAULT_LEAN)
    parser.add_argument("--native", type=Path, default=generated_tests.DEFAULT_NATIVE)
    args = parser.parse_args(argv)

    requested_revision = args.expected_revision.strip()
    if not SHA_RE.fullmatch(requested_revision):
        parser.error("--expected-revision must be a full 40- or 64-character hexadecimal Git SHA")
    requested_revision = requested_revision.lower()
    output = args.output.expanduser().resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        result = {"schemaVersion": 1, "kind": "dyno-lean-generated-test-bundle",
                  "status": "infrastructure_error", "preset": args.preset,
                  "expectedDynamoRevision": requested_revision,
                  "error": f"could not create fresh output directory {output}: {error}"}
        print(json.dumps(result, sort_keys=True), file=sys.stderr)
        return EXIT_CODES["infrastructure_error"]

    lean = args.lean.expanduser().resolve()
    native = args.native.expanduser().resolve()
    created_at = datetime.now(timezone.utc).isoformat()
    bundle = {
        "schemaVersion": 1,
        "kind": "dyno-lean-generated-test-bundle",
        "createdAt": created_at,
        "status": "infrastructure_error",
        "preset": args.preset,
        "expectedDynamoRevision": requested_revision,
        "binaries": {"lean": {"path": str(lean)}, "native": {"path": str(native)}},
        "dynamoCheckout": {"path": str(DYNAMO.resolve()), "before": None, "after": None},
        "suites": [],
        "errors": [],
    }
    try:
        binary_start = {"lean": binary_snapshot(lean), "native": binary_snapshot(native)}
        bundle["binaries"] = {
            key: {**binary_start[key], "sha256Before": binary_start[key]["sha256"]}
            for key in ("lean", "native")
        }
        preflight = inspect_dynamo_checkout(requested_revision)
        bundle["dynamoCheckout"]["before"] = preflight
        if not preflight["matchesExpectedRevision"]:
            raise InfrastructureError(
                f"Dynamo checkout is {preflight['revision']}, expected {requested_revision}"
            )
        if not preflight["cleanTrackedSource"] or not preflight["cleanWorkingTree"]:
            raise InfrastructureError(
                "Dynamo checkout is not clean; tracked changes: "
                + ", ".join(preflight["trackedChanges"][:10])
                + "; untracked files: " + ", ".join(preflight["untrackedFiles"][:10])
            )
        # Record the executable identity both before and after each family. The
        # per-family boundary catches a binary rebuilt between model runs.
        for family, depth, count in PRESETS[args.preset]:
            suite = run_family(family, depth, count, lean, native, requested_revision, output)
            for key in ("lean", "native"):
                family_digest = suite.get("binaryDigests", {}).get(key, {}).get("sha256")
                if family_digest and family_digest != binary_start[key]["sha256"]:
                    message = f"{key} binary changed before {family} started"
                    suite["issues"].append(message)
                    suite["status"] = "infrastructure_error"
            bundle["suites"].append(suite)
        binary_end = {"lean": binary_snapshot(lean), "native": binary_snapshot(native)}
        for key in ("lean", "native"):
            bundle["binaries"][key]["sha256After"] = binary_end[key]["sha256"]
            if binary_start[key]["sha256"] != binary_end[key]["sha256"]:
                message = f"{key} binary changed during the test bundle"
                bundle["errors"].append(message)
                for suite in bundle["suites"]:
                    if message not in suite["issues"]:
                        suite["issues"].append(message)
                    suite["status"] = "infrastructure_error"
        postflight = inspect_dynamo_checkout(requested_revision)
        bundle["dynamoCheckout"]["after"] = postflight
        if (not postflight["matchesExpectedRevision"] or not postflight["cleanTrackedSource"]
                or not postflight["cleanWorkingTree"]
                or preflight["revision"] != postflight["revision"]):
            message = "Dynamo checkout identity or tracked cleanliness changed during the test bundle"
            bundle["errors"].append(message)
            for suite in bundle["suites"]:
                suite["issues"].append(message)
                suite["status"] = "infrastructure_error"
    except (OSError, subprocess.SubprocessError, ValueError, InfrastructureError) as error:
        bundle["errors"].append(str(error))
        for key, path in (("lean", lean), ("native", native)):
            try:
                snapshot = binary_snapshot(path)
                binary = bundle["binaries"].setdefault(key, {**snapshot})
                binary["sha256After"] = snapshot["sha256"]
            except (OSError, ValueError):
                pass
        if not bundle["suites"]:
            bundle["suites"] = [
                {"family": family, "depth": depth, "expectedCases": count,
                 "status": "infrastructure_error", "issues": [str(error)], "elapsedSeconds": 0.0}
                for family, depth, count in PRESETS[args.preset]
            ]
        else:
            for suite in bundle["suites"]:
                suite["issues"].append(str(error))
                suite["status"] = "infrastructure_error"

    bundle["status"] = overall_status(bundle["suites"])
    write_json(output / "bundle.json", bundle)
    (output / "junit.xml").write_bytes(junit_document(bundle))
    summary = {"status": bundle["status"], "preset": args.preset,
               "expectedDynamoRevision": requested_revision,
               "suites": [{"family": suite["family"], "status": suite["status"],
                           "cases": suite.get("report", {}).get("cases", 0),
                           "issues": suite.get("issues", [])}
                          for suite in bundle["suites"]],
               "bundle": str(output / "bundle.json"), "junit": str(output / "junit.xml")}
    print(json.dumps(summary, sort_keys=True))
    return EXIT_CODES[bundle["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
