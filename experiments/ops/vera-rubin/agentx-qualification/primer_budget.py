"""Seal a budget crossover and reduce native AgentX exports without prompt text."""

import argparse
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import shutil


REFERENCE = "62b172d73977869e6bb0ac6095345d2cfdca2bc5cb97a9783995e311f469970e"
PROTOCOL = "9248a4b1de36547fae2320dd1ed2b297b7eafd4ade92c4ce2c1788983a3c6f7f"
IMAGE = "129e810e29106f3466ccbaab3f5820f7f43d1e36303ed56a5813a0cfa5042caf"
ARMS = (("control-before", 8192), ("candidate", 16384), ("control-after", 8192))
KEY_FIELDS = ("benchmark_phase", "source_kind", "source_trace_id", "source_outer_idx", "turn_index")
REFERENCE_FILES = ("README.md", "image.sha256", "launch.sbatch", "protocol.json", "quality.py",
                   "run-client.sh", "runner/probe.py", "runner/serve.sh", "verify.py")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(reference, output):
    manifest = reference / "inputs.sha256"
    if digest(manifest) != REFERENCE:
        raise ValueError("Reference stage differs from the checked Rubin AgentX v2 qualification")
    entries = dict((name.removeprefix("./"), checksum)
                   for checksum, name in (line.split(maxsplit=1) for line in manifest.read_text().splitlines()))
    if set(entries) != set(REFERENCE_FILES):
        raise ValueError("Unexpected reference stage files")
    if any(digest(reference / name) != entries[name] for name in REFERENCE_FILES):
        raise ValueError("A deployed reference file differs from the qualification manifest")

    for arm, budget in ARMS:
        stage = output / arm
        (stage / "runner").mkdir(parents=True)
        for name in REFERENCE_FILES:
            shutil.copyfile(reference / name, stage / name)
        launcher = stage / "runner/serve.sh"
        contents = launcher.read_text()
        if contents.count("batch_flags=(--max-num-batched-tokens 8192)") != 1:
            raise ValueError("Reference worker no longer has one explicit 8,192 batch budget")
        launcher.write_text(contents.replace("batch_flags=(--max-num-batched-tokens 8192)",
                                             f"batch_flags=(--max-num-batched-tokens {budget})"))
        (stage / "inputs.sha256").write_text(
            "".join(f"{digest(stage / name)}  ./{name}\n" for name in REFERENCE_FILES)
        )


def metric(row, name, expected_unit):
    data = row["metrics"][name]
    amount = data["value"]
    if data["unit"] != expected_unit or type(amount) not in (int, float) or not isfinite(amount) or amount < 0:
        raise ValueError(f"Invalid native metric {name}")
    if expected_unit == "tokens" and int(amount) != amount:
        raise ValueError(f"Nonintegral native token count {name}")
    return int(amount) if expected_unit == "tokens" else round(amount * 1_000_000)


def load_offers(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    offers = []
    for row in rows:
        info = row["metadata"]
        identity = [info[key] for key in KEY_FIELDS]
        if (info["benchmark_phase"] not in ("warmup", "profiling") or info["source_kind"] != "weka_main"
                or any(value is None for value in identity) or info["was_cancelled"] is not False
                or info["context_overflow_skip"] is not False):
            raise ValueError("Invalid or incomplete native offer")
        timing = info["credit_issued_ns"], info["request_start_ns"], info["request_end_ns"]
        if any(type(value) is not int or value <= 0 for value in timing) or list(timing) != sorted(timing):
            raise ValueError("Native timestamps are missing or out of order")
        first = metric(row, "time_to_first_token", "ms")
        if not 0 < first <= timing[2] - timing[1] + 1_000_000:
            raise ValueError("Native first token falls outside the measured request")
        offers.append({
            "id": sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest(),
            "phase": info["benchmark_phase"],
            "promptTokens": metric(row, "usage_prompt_tokens", "tokens"),
            "cacheReadTokens": metric(row, "usage_prompt_cache_read_tokens", "tokens"),
            "completionTokens": metric(row, "usage_completion_tokens", "tokens"),
            "firstTokenNs": first,
            "startNs": timing[1],
            "creditNs": timing[0],
        })
    if len({row["id"] for row in offers}) != len(offers):
        raise ValueError("Native exports contain duplicate offer identities")
    for phase in ("warmup", "profiling"):
        group = [row for row in offers if row["phase"] == phase]
        if not group:
            raise ValueError(f"Missing native phase {phase}")
        start = min(row["startNs"] for row in group)
        credit = min(row["creditNs"] for row in group)
        for row in group:
            row["startOffsetNs"] = row.pop("startNs") - start
            row["creditOffsetNs"] = row.pop("creditNs") - credit
    return sorted(offers, key=lambda row: (row["phase"], row["id"]))


def capture(output, job_id):
    arms = []
    for name, budget in ARMS:
        stage = output / name
        directory = stage / f"job-{job_id}"
        exit_code = int((stage / "exit-code.txt").read_text())
        arm = {"name": name, "budget": budget, "exitCode": exit_code,
               "inputManifestSha256": digest(stage / "inputs.sha256")}
        arms.append(arm)
        if exit_code != 0:
            continue
        checked_path = directory / "checked.json"
        checked = json.loads(checked_path.read_bytes())
        if (checked["slurmJobId"], checked["protocolSha256"], checked["imageSha256"]) != (job_id, PROTOCOL, IMAGE):
            raise ValueError(f"{name} did not use the pinned qualification protocol")
        values = {int(match) for match in re.findall(r"max_num_batched_tokens\s*=\s*(\d+)",
                                                     (directory / "worker.log").read_text())}
        if values != {budget}:
            raise ValueError(f"{name} did not report the intended worker batch budget")
        with (directory / "gpus.csv").open(newline="") as stream:
            gpu_uuids = [row["uuid"] for row in csv.DictReader(stream, skipinitialspace=True)]
        native_path = directory / "native/profile_export.jsonl"
        arm.update({
            "workerBudget": budget, "gpuUuids": gpu_uuids, "checkedSha256": digest(checked_path),
            "nativeRecordsSha256": digest(native_path), "nativeVerified": checked["verified"],
            "submissionValid": checked["submissionValid"], "quality": checked["qualitySmoke"],
            "profiling": checked["replay"], "offers": load_offers(native_path),
        })
    return {"schemaVersion": 1, "kind": "vera-rubin-agentx-primer-budget", "slurmJobId": job_id,
            "referenceManifestSha256": REFERENCE, "protocolSha256": PROTOCOL, "imageSha256": IMAGE, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("reference", type=Path)
    prep.add_argument("output", type=Path)
    collect = commands.add_parser("capture")
    collect.add_argument("output", type=Path)
    collect.add_argument("job_id")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.reference, args.output)
    else:
        result = capture(args.output, args.job_id)
        (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
