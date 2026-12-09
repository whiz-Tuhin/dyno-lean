"""Check the decode-local intervals in two archived Kimi GB300 timing exports."""

import argparse
import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


DECODE_COLUMNS = {
    "beforeCopyNs": "dq", "copyNs": "dload", "readyToScheduleNs": "dsched", "scheduleToTokenNs": "dfirst",
}
OTHER_COLUMNS = {
    "ingressNs": "fe", "prefillQueueLookupNs": "pq", "storeCopyNs": "pload", "prefillWaitNs": "pwait2",
    "prefillWorkNs": "pcomp", "handoffNs": "p2d", "egressNs": "tail",
}


def nanoseconds(value):
    return int((Decimal(value) * 1_000_000_000).to_integral_value())


def stages(row, columns):
    if any(not row[column] for column in columns.values()):
        return None
    return {label: nanoseconds(row[column]) for label, column in columns.items()}


def audit(path, concurrency, checker):
    raw = path.read_bytes()
    source = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""))
    required = {"ttft", *DECODE_COLUMNS.values(), *OTHER_COLUMNS.values()}
    if not required <= set(source.fieldnames or []):
        raise ValueError(f"{path.name} does not have the required timing columns")
    measurements = [{"ttftNs": nanoseconds(row["ttft"]), "decode": stages(row, DECODE_COLUMNS),
                     "other": stages(row, OTHER_COLUMNS)} for row in source]
    digest = sha256(raw).hexdigest()
    receipt = {"kind": "decode-wait-audit", "schemaVersion": 1, "joinMethod": "prompt-length-and-time",
               "sourceSha256": digest, "rows": measurements}
    with TemporaryDirectory(prefix="kimi-decode-wait-") as directory:
        inputs = Path(directory) / "observations.json"
        inputs.write_text(json.dumps(receipt))
        result = subprocess.run([str(checker), "check-decode-wait-audit", str(inputs)], capture_output=True, text=True)
        if result.returncode:
            raise ValueError(result.stdout or result.stderr)
        verdict = json.loads(result.stdout)
    return {"concurrency": concurrency, "sourceFile": path.name, "sourceSha256": digest, "leanVerdict": verdict}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("half_rung_csv", type=Path)
    parser.add_argument("official_partial_csv", type=Path)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    checker = args.checker.resolve()
    result = {"kind": "kimi-k31-gb300-decode-wait-audit", "schemaVersion": 1, "benchmark": "AgentX",
              "joinMethod": "prompt-length-and-time", "sourceRevision": args.source_revision,
              "cohorts": [audit(args.half_rung_csv, 512, checker), audit(args.official_partial_csv, 1280, checker)]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
