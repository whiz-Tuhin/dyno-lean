"""Check how native Kimi AgentX continuations constrain a fixed-offer replay."""

import argparse
from collections import Counter
import json
from pathlib import Path

from dynosim.capture import json_bytes
from .audit_glm_c640 import sha256 as file_sha256
from .check_glm_pair_witness import LEAN
from .glm_c640_arrival_replay import arrival_chains, check_arrival_chains


ARCHIVE = {
    "c96dba5e54715dc13f852a92a522083726acef58f780bc09526eb6e043db749a": ("45687", "1P3D", 9_511),
    "b522e738481a6687b6752589c06b13cc18877113b179453c16710bbe44e3f9f2": ("45722", "1P5D", 9_882),
}
DELAYS_NS = [ms * 1_000_000 for ms in (0, 1, 5, 10, 25, 50, 100)]


def audit(profile, lean):
    digest = file_sha256(profile)
    if digest not in ARCHIVE:
        raise ValueError("use the archived Kimi C56 client export from job 45687 or 45722")
    job, layout, offers = ARCHIVE[digest]
    child_offers = Counter()

    def metadata():
        with profile.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("error"):
                    raise ValueError("the pinned stock profile contains a failed request")
                fields = row["metadata"]
                if fields.get("parent_correlation_id"):
                    child_offers[fields["benchmark_phase"]] += 1
                yield fields

    chains, census = arrival_chains(metadata(), {"warmup": 619, "profiling": offers})
    return {"jobId": job, "layout": layout, "profileSha256": digest, **census,
            "offersReportingParent": dict(child_offers), **check_arrival_chains(chains, lean, DELAYS_NS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    points = sorted((audit(path, args.lean) for path in args.profile), key=lambda point: point["jobId"])
    if len(points) != len({point["jobId"] for point in points}):
        raise ValueError("each archived job must appear only once")
    args.output.write_bytes(json_bytes({"schemaVersion": 1, "kind": "kimi-agentx-archive-arrival-replay", "points": points,
        "measurementScope": "Archived Kimi C56 client clocks with scripted additional duration per turn. "
                            "Verifies same-execution continuation constraints, without modeling forks or joins."}))


if __name__ == "__main__":
    main()
