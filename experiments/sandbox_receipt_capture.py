"""Execute Lean-generated operations against the local SQLite verdict prototype."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def receipt_body(raw, identities):
    candidate = next(name for name, identity in identities.items() if identity == raw["identity"])
    return {
        "key": {"scope": raw["scope"], "runId": raw["run_id"]},
        "candidate": candidate,
        "status": raw["status"],
        "baselineReproduced": raw["baseline_reproduced"],
        "baselineExitCode": raw["baseline_exit_code"],
        "candidateExitCode": raw["candidate_exit_code"],
    }


def lookup(fixture: Path, database: Path, key: dict) -> dict | None:
    command = [sys.executable, "-B", str(fixture / "verify_receipt.py"), "--db", str(database),
               "--scope", key["scope"], "--run-id", key["runId"], "status"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    if result.returncode == 1 and json.loads(result.stdout) == {
        "scope": key["scope"], "run_id": key["runId"], "status": "unknown",
    }:
        return None
    result.check_returncode()
    return json.loads(result.stdout)


class InjectedEvaluatorFailure(Exception):
    """The verifier started and failed before returning a result to commit."""


def capture_run(prototype, fixture: Path, database: Path, plan: list[dict]) -> dict:
    identities = {candidate: prototype.identity(candidate) for candidate in prototype.CANDIDATES}
    observations = []
    for step in plan:
        action, key, candidate = step["action"], step["key"], step["candidate"]
        raw = None
        starts = 0

        def evaluator(candidate):
            nonlocal starts
            starts += 1
            if action == "failBeforeCommit":
                raise InjectedEvaluatorFailure
            return prototype.evaluate(candidate)

        if action == "lookup":
            raw = lookup(fixture, database, key)
            reply = "missing" if raw is None else "returned"
        elif action in {"submit", "loseReply", "failBeforeCommit"}:
            try:
                raw = prototype.verify(database, key["scope"], key["runId"], candidate, evaluator)
            except InjectedEvaluatorFailure:
                reply = "unavailable"
            except ValueError as error:
                if str(error) != "run ID is bound to different verification inputs":
                    raise
                reply = "conflict"
            else:
                reply = "returned"
                if action == "loseReply":
                    raw = None
                    reply = "lost"
        else:
            raise ValueError(f"Unsupported action: {action}")
        observations.append({"reply": reply, "receipt": receipt_body(raw, identities) if raw else None,
                             "verifierStarts": starts})
    return {"plan": plan, "observations": observations}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lean", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    lean, fixture = args.lean.resolve(), args.fixture.resolve()
    plans = json.loads(subprocess.check_output([lean, "generate-sandbox-receipt-tests"],
                                               text=True, timeout=10))
    sys.path.insert(0, str(fixture))
    import verify_receipt

    with TemporaryDirectory(prefix="dyno-lean-sandbox-receipt-") as directory:
        runs = [capture_run(verify_receipt, fixture, Path(directory) / f"{index}.sqlite", plan)
                for index, plan in enumerate(plans)]
    print(json.dumps({"schemaVersion": 1, "kind": "sandbox-receipt", "runs": runs}))


if __name__ == "__main__":
    main()
