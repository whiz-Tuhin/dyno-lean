"""Join stock Kimi allocation denials, store retirements and scheduling observations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .kimi_store_load_join import marked_json
from .vllm_prefill_reuse_shadow import STORE_PRESSURE_MARKER


def domain(row):
    return row["scope"], row["clock"], row["pid"], row["pool"]


def capture(logs, scope):
    denials, admissions, retirements, limits = {}, {}, defaultdict(dict), set()
    for row in marked_json(logs, STORE_PRESSURE_MARKER):
        if row["schemaVersion"] != 1 or row["scope"] != scope:
            raise ValueError("unexpected Mooncake pressure record version or scope")
        key = domain(row)
        phase = row["phase"]
        if phase == "denied":
            sample = (*key, row["pressureId"])
            if sample in denials:
                raise ValueError("duplicate allocation denial")
            denials[sample] = row
        elif phase == "scheduled":
            for sample in row["pressureIds"]:
                attempt = (*key, sample)
                if attempt in admissions:
                    raise ValueError("duplicate allocation scheduling event")
                admissions[attempt] = row
        elif phase == "retired":
            jobs = retirements[key]
            if row["storeJob"] in jobs:
                raise ValueError("duplicate store retirement")
            jobs[row["storeJob"]] = row
        elif phase == "sample_limit" and (*key, row["interval"]) not in limits:
            limits.add((*key, row["interval"]))
        else:
            raise ValueError("unexpected or duplicate store pressure record")
    if admissions.keys() - denials.keys():
        raise ValueError("scheduling evidence is missing the same-domain allocation denial")
    windows = []
    for sample, denied in denials.items():
        jobs = retirements.get(sample[:-1], {})
        retired = [jobs[save["id"]] for save in denied["saves"] if save["id"] in jobs]
        windows.append({"denied": denied, "retired": retired, "scheduled": admissions.get(sample)})
    return {"kind": "kimi-mooncake-live-pressure", "schemaVersion": 1, "windows": windows,
            "samplingIntervalsAtLimit": len(limits),
            "prefillLogSha256": [sha256(raw) for raw in logs]}


def verify(lean, observations, expected=("accepted", "rejected", "invalid_input", "inconclusive")):
    return check(lean, observations, expected, command="check-kimi-live-pressure")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill-log", type=Path, action="append", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    observations = capture([path.read_bytes() for path in args.prefill_log], args.scope)
    args.output.write_bytes(json_bytes(observations))
    verdict = verify(args.lean, observations)
    print(json.dumps(verdict, indent=2))
    return {"accepted": 0, "rejected": 1, "invalid_input": 2, "inconclusive": 3}[verdict["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
