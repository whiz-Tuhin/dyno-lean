#!/usr/bin/env python3
"""Compare the pinned Rust PolicyQueue observation with its Lean oracle."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PINNED_DYNAMO = "e78fed08a42ecde86725f316bb15991086b98f75"


def run_json(command: list[str]) -> dict:
    result = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"command did not emit JSON: {' '.join(command)}\n{result.stdout}") from error


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, help="save the native capture as JSON")
    args = parser.parse_args()

    cargo = shutil.which("cargo")
    lake = shutil.which("lake")
    if cargo is None or lake is None:
        parser.error("cargo and lake must be available on PATH")

    native = run_json(
        [
            cargo,
            "run",
            "--quiet",
            "--locked",
            "--offline",
            "--manifest-path",
            "rust-adapter/Cargo.toml",
            "--bin",
            "admission-queue-deadline",
        ]
    )
    oracle = run_json(
        [lake, "env", "lean", "--run", "DynamoVerification/AdmissionQueue.lean"]
    )

    if args.output:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(native, indent=2) + "\n")

    capture = native.get("capture", {})
    if capture.get("revision") != PINNED_DYNAMO or capture.get("trackedChanges") is not False:
        print(f"unexpected Dynamo provenance: {capture}", file=sys.stderr)
        return 1
    if native.get("scenarios") != oracle.get("scenarios"):
        print("Rust PolicyQueue results differ from the Lean oracle", file=sys.stderr)
        print("native:", json.dumps(native.get("scenarios"), indent=2), file=sys.stderr)
        print("oracle:", json.dumps(oracle.get("scenarios"), indent=2), file=sys.stderr)
        return 1

    print("Rust PolicyQueue matches the Lean oracle (4/4 scenarios).")
    if not args.output:
        print(json.dumps(native, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
