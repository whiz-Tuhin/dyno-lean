"""Join the pinned worker and EngineCore handoff timestamps to client offers."""

import json
from pathlib import Path
from statistics import mean, median
import subprocess

from dynosim.capture import json_bytes, sha256
from .check_handoff_isolation import frontend_trace
from .vllm_passive_handoff import FILE


BOUNDARIES = (
    ("arrivalToPublishMs", "arrivalNs", "publishedNs"),
    ("publishToConsumeMs", "publishedNs", "consumedNs"),
    ("consumeToSubmitMs", "consumedNs", "submittedNs"),
    ("submitToFirstTokenMs", "submittedNs", "firstTokenNs"),
    ("arrivalToFirstTokenMs", "arrivalNs", "firstTokenNs"),
)


def check_phase(directory: Path, plan: dict, order: list[str], launch: dict, output: Path, checker: Path) -> dict:
    samples = {}
    offers = {row["id"]: row for row in plan["requests"]}
    for arm in order:
        source = directory / arm
        raw = (source / FILE).read_bytes()
        if sha256(raw) != launch["arms"][arm]["files"][FILE]:
            raise ValueError("passive trace differs from the sealed launch")
        trace = json.loads(raw)
        client = json.loads((source / "capture.json").read_bytes())
        gate = json.loads((source / "early-receive-before.json").read_bytes())
        if (trace["kind"] != "passive-handoff" or trace["schemaVersion"] != 1
                or trace["overflow"] is not False or trace["enginePid"] != gate["enginePid"]
                or trace["clockDomain"] != client["clockDomain"]):
            raise ValueError("passive handoff requires the same clock and decode worker")
        origin = client["originMonotonicNs"]
        completed = {row["id"]: row for row in client["outcomes"]
                     if row["status"] == "completed" and row["tokenSha256"] == offers[row["id"]]["expectedTokenSha256"]}
        frontend, _ = frontend_trace(source / "frontend-request", {key: offers[key] for key in completed})
        context_to_offer = {row["request_id"]: key for key, row in frontend.items()}
        if len(context_to_offer) != len(frontend):
            raise ValueError("multiple offers share a frontend request")
        joined = {}
        for attempt, row in trace["rows"].items():
            key = context_to_offer.get(row["dynamoId"])
            if key is None or "submittedNs" not in row:
                continue
            if key in joined:
                raise ValueError("multiple completed attempts for the same offer")
            client_row = completed[key]
            joined[key] = {"offerId": key, "attemptId": attempt,
                           "arrivalNs": origin + client_row["arrivalUs"] * 1000,
                           "firstTokenNs": origin + client_row["firstTokenUs"] * 1000,
                           **{name: row[name] for name in
                              ("publishedNs", "consumedNs", "submittedNs", "publishedPass", "consumedPass", "submittedPass")}}
        expected = output / f"{arm}-handoff-workload.json"
        expected.write_bytes(json_bytes({"schemaVersion": 1, "kind": "passive-handoff-workload",
                                         "offerIds": [key for key in offers if key in joined]}))
        observed = output / f"{arm}-handoff-observations.json"
        observed.write_bytes(json_bytes({"schemaVersion": 1, "kind": "passive-handoff-observations",
                                         "samples": [joined[key] for key in offers if key in joined]}))
        checked = subprocess.run([checker, "check-passive-handoff", expected, observed], capture_output=True, timeout=30)
        verdict = json.loads(checked.stdout)
        if checked.returncode or verdict.get("details", {}).get("checkedOffers") != len(joined):
            raise ValueError(f"Lean rejected the passive handoff timeline for {arm}")
        samples[arm] = joined
    return samples


def compare_pairs(samples: dict, pairs: tuple, offered: int) -> list[dict]:
    results = []
    for baseline, candidate in pairs:
        base, change = samples[baseline], samples[candidate]
        common = base.keys() & change.keys()
        deltas = {}
        if common:
            for name, start, end in BOUNDARIES:
                values = [(change[key][end] - change[key][start]) - (base[key][end] - base[key][start]) for key in common]
                deltas[name] = {"mean": round(mean(values) / 1_000_000, 4),
                                "median": round(median(values) / 1_000_000, 4)}
        passes = [change[key]["submittedPass"] - change[key]["publishedPass"]
                  - base[key]["submittedPass"] + base[key]["publishedPass"] for key in common]
        results.append({"baseline": baseline, "candidate": candidate, "commonOffers": len(common),
                        "coverageClear": len(common) * 10 >= offered * 9, "pairedChangeMs": deltas,
                        "offersWithFewerPasses": sum(value < 0 for value in passes),
                        "offersWithMorePasses": sum(value > 0 for value in passes)})
    return results
