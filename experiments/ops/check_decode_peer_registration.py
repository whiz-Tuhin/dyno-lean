#!/usr/bin/env python3
"""Extract rank-local TensorRT-LLM first-peer observations from one log to stdout."""

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re


MARKER = b"Registering peer in first request"
REGISTRATION = re.compile(
    rb"(\d{2}/\d{2}/\d{4}-\d{2}:\d{2}:\d{2}).*?\[Rank[ :]+(\d+)\]", re.I
)


def extract(log: Path, expected_ranks: int) -> dict:
    digest = hashlib.sha256()
    registrations = []
    with log.open("rb") as source:
        for line_number, line in enumerate(source, 1):
            digest.update(line)
            if MARKER in line:
                match = REGISTRATION.search(line)
                if match is None:
                    raise ValueError(f"missing rank or timestamp on log line {line_number}")
                time = datetime.strptime(match[1].decode("ascii"), "%m/%d/%Y-%H:%M:%S")
                registrations.append((int(match[2]), time))
    if not registrations:
        raise ValueError("no TensorRT-LLM first-peer registration markers")
    origin = min(time for _, time in registrations)
    return {
        "schemaVersion": 1,
        "kind": "trtllm-decode-peer-registration",
        "sourceSha256": digest.hexdigest(),
        "expectedRanks": expected_ranks,
        "registrations": [
            {"rank": rank, "elapsedSeconds": int((time - origin).total_seconds())}
            for rank, time in sorted(registrations)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("expected_ranks", type=int)
    args = parser.parse_args()
    try:
        print(json.dumps(extract(args.log, args.expected_ranks), indent=2))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")
