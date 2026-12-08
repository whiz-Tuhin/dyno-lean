"""Join checked device observations back to the same-node Dynamo receive clock."""

import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import re
from statistics import mean, median

from dynosim.capture import json_bytes, sha256
from .check_handoff_isolation import frontend_trace
from .vllm_decode_gpu_trace import RECEIPT


def clock_base(raw: Path, digest: str) -> int:
    with raw.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("the raw profile does not match the sealed trace digest")
    open_trace = gzip.open if raw.suffix == ".gz" else open
    with open_trace(raw, "rb") as stream:
        header = stream.read(64 * 1024)
    match = re.search(rb'"baseTimeNanoseconds"\s*:\s*(\d+)', header.split(b'"traceEvents"', 1)[0])
    if match is None:
        raise ValueError("the CUDA trace is missing its epoch clock base")
    return int(match.group(1))


def analyze(checked: Path, captures: Path, raw_profiles: Path) -> dict:
    order = json.loads((checked / "results.json").read_bytes())
    plan = json.loads((captures / "plan.json").read_bytes())
    offers = {row["id"]: row for row in plan["requests"][:plan["earlyReceiveDeviceTrace"]]}
    measurements = {}
    raw_digests = {}
    for arm in ("baseline", "engineOnly"):
        capture = captures / "arms" / arm
        sealed = json.loads((capture / RECEIPT).read_bytes())
        expected = order["deviceTiming"]["arms"][arm]["rawTraceSha256"]
        name = Path(sealed["rawTraceName"])
        if name.name != str(name) or expected != sealed["rawTraceSha256"]:
            raise ValueError("invalid normalized CUDA receipt")
        origin = clock_base(raw_profiles / arm / name, expected)
        raw_digests[arm] = expected
        evidence = json.loads((checked / f"device-{arm}-observations.json").read_bytes())["samples"]
        traces, _ = frontend_trace(capture / "frontend-request", {row["offerId"]: offers[row["offerId"]] for row in evidence})
        measurements[arm] = {}
        for row in evidence:
            trace = traces[row["offerId"]]
            received = trace["request_received_ms"] * 1_000_000
            ready = origin + row["kvUsableNs"]
            scheduled = origin + row["scheduledNs"]
            launch = origin + row["launchNs"]
            device = origin + row["deviceStartNs"]
            # Frontend timestamps are integer milliseconds. Allow one millisecond at the end.
            finished = received + round(trace["total_time_ms"] * 1_000_000) + 1_000_000
            if not received <= ready <= scheduled <= launch <= device <= finished:
                raise ValueError("CUDA and frontend timeline disagree on request ordering")
            measurements[arm][row["offerId"]] = (ready - received, scheduled - ready, launch - scheduled,
                                                 device - launch, device - received)
    common = [name for name in offers if all(name in group for group in measurements.values())]
    if not common or len(common) != order["deviceTiming"]["pairedOffers"]:
        raise ValueError("frontend clock comparison does not cover the same checked offers")
    fields = ("frontendToKvVisibleMs", "kvVisibleToBatchMs", "batchToCudaApiMs",
              "cudaApiToFirstDeviceKernelMs", "frontendToFirstDeviceKernelMs")
    changes = {name: [measurements["engineOnly"][key][index] - measurements["baseline"][key][index]
                      for key in common] for index, name in enumerate(fields)}
    return {"schemaVersion": 1, "kind":"frontend-to-decode-device-timing", "slurmJobId":order["slurmJobId"],
            "sequence":order["sequence"], "pairedOffers":len(common), "rawTraceSha256":raw_digests,
            "deviceReceiptSha256":sha256((checked / "results.json").read_bytes()),
            "pairedChangeMs": {key: {"mean": round(mean(values)/1_000_000, 4),
                                      "median": round(median(values)/1_000_000, 4)}
                               for key,values in changes.items()},
            "offersWithEarlierDeviceKernel": sum(value < 0 for value in changes[fields[-1]]),
            "pairedMediansMs": {arm:{name: round(median(group[key][index] for key in common) / 1_000_000, 4)
                                    for index,name in enumerate(fields)} for arm,group in measurements.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checked", "captures", "raw_profiles", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(analyze(args.checked, args.captures, args.raw_profiles)))
