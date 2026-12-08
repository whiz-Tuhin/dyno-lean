"""Join the held-out output discrepancies to hash-checked loaded and isolated topology references."""

import argparse
from collections import Counter
import json
from pathlib import Path

from dynosim.capture import json_bytes, sha256
from .check_handoff_isolation import frontend_trace
from .live_engine_codesign import load_plan

RESULTS = Path(__file__).resolve().parent / "results"


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def outputs(path: Path, digest: str) -> dict:
    raw = path.read_bytes()
    if sha256(raw) != digest:
        raise ValueError(f"unsealed capture: {path}")
    rows = json.loads(raw)["outcomes"]
    result = {r["id"]: r["tokenIds"] for r in rows}
    if len(result) != len(rows) or any(r["status"] != "completed" or r["tokenSha256"] != sha256(json_bytes(r["tokenIds"])) for r in rows):
        raise ValueError("expected unique, complete, hash-matched output token vectors")
    return result


def historical(root: Path, receipt: Path) -> tuple:
    checked = read(receipt)
    plan, digest = load_plan(root / "plan.json")
    lean = checked["lean"]["candidate"]
    if lean["verdict"] != "accepted" or checked["planSha256"] != digest:
        raise ValueError("mismatched historical plan or Lean receipt")
    caps = lean["captureSha256"]
    vec = [outputs(root / "candidate" / a / "capture.json", caps[a]) for a in ("baseline", "routerOnly")]
    return plan, *vec, {a: caps[a] for a in ("baseline", "routerOnly")}


def diagnose(held: Path, loaded: Path, isolated: Path, fixture: Path) -> dict:
    current_file = RESULTS / "gb300-conditional-length-abba-4083517.json"
    checked = read(current_file)
    original_loaded = RESULTS / "gb300-loaded-itl-pair-4082335.json"
    original_isolated = RESULTS / "gb300-ttft-pair-4081927.json"
    p, actual_plan_digest = load_plan(held / "plan.json")
    h, aggregate, split, h_digests = historical(loaded, original_loaded)
    i, iso_agg, iso_split, i_digests = historical(isolated, original_isolated)
    if (i["concurrency"] != 1 or checked["planSha256"] != actual_plan_digest or checked["routeQualificationErrors"]
            or checked["slurmJobId"] != "4083517" or checked["qualityClear"] is not False):
        raise ValueError("unexpected current or isolated evidence")
    offers = {o["id"]: o for o in p["requests"]}
    if (p["model"] != h["model"] or p["model"] != i["model"] or len(offers) != 720
            or set(offers) != aggregate.keys() or set(offers) != split.keys()
            or {o["id"] for o in h["requests"]} != set(offers)):
        raise ValueError("mismatched model or historical scored cohort")
    if any({**o, "arrivalUs": offers[o["id"]]["arrivalUs"], "expectedTokenSha256": offers[o["id"]]["expectedTokenSha256"]} != offers[o["id"]] for o in h["requests"]):
        raise ValueError("historical input content differs")
    sensitive = {k for k in offers if aggregate[k] != split[k]}
    classes = {tuple(offers[k]["prompt"]) for k in sensitive}
    groups = []
    vectors = []
    for prompt in sorted(classes):
        ids = sorted(k for k in sensitive if tuple(offers[k]["prompt"]) == prompt)
        iso_ids = [r["id"] for r in i["requests"] if tuple(r["prompt"]) == prompt]
        agg, remote = aggregate[ids[0]], split[ids[0]]
        if (len(iso_ids) != 4 or any(iso_agg[k] != agg or iso_split[k] != remote for k in iso_ids)
                or any(aggregate[k] != agg or split[k] != remote for k in ids)):
            raise ValueError("isolated topology did not reproduce the same per-prompt vectors")
        first = next(j for j, (a, b) in enumerate(zip(agg, remote, strict=True)) if a != b)
        label = ids[0].rsplit("-r", 1)[0]
        groups.append({"promptClass": label, "tokens": len(prompt), "promptSha256": sha256(json_bytes(list(prompt))),
                       "sensitiveOfferIds": ids, "isolatedOfferIds": iso_ids, "firstDivergentTokenOneBased": first + 1,
                       "aggregateTokens": agg, "splitTokens": remote, "commonGeneratedPrefix": agg[:first]})
        vectors.append((label, list(prompt)))
    arms, mismatches = {}, []
    launch_path = held / "arms/launch-receipt.json"
    launch = read(launch_path)
    launch_sha = sha256(launch_path.read_bytes())
    if any(sha256(json_bytes(split[k])) != offer["expectedTokenSha256"] for k, offer in offers.items()):
        raise ValueError("old split output differs from frozen quality reference")
    for arm in p["armOrder"]:
        directory = held / "arms" / arm
        vals = outputs(directory / "capture.json", checked["serving"]["comparison"]["captureSha256"][arm])
        traces, digest = frontend_trace(directory / "frontend-request", offers)
        physical = checked["routes"][f"comparison/{arm}"]
        if (launch_sha != physical["launchSha256"]
                or digest["sha256"] != launch["arms"][arm]["files"]["frontend-request"] or vals.keys() != offers.keys() or traces.keys() != offers.keys()):
            raise ValueError("incomplete or changed offer/trace join")
        local = {k for k, t in traces.items() if t["worker"].get("prefill_worker_id") is None}
        roles = physical["registeredWorkers"]
        for k, trace in traces.items():
            worker = trace["worker"]
            if (worker["decode_worker_id"] != roles["decode"] or k not in local and worker["prefill_worker_id"] != roles["prefill"]):
                raise ValueError("trace worker does not match physically checked registered role")
        mismatched = {k for k in offers if vals[k] != split[k]}
        if (mismatched != sensitive & local or any(vals[k] != (aggregate if k in local else split)[k] for k in offers)):
            raise ValueError("historical route-specific output failed to reproduce")
        arms[arm] = {"splitReferenceMismatches": len(mismatched), "mismatchedOfferIds": sorted(mismatched), "localOffers": len(local),
                     "matchedHistoricalVectorForObservedRoute": len(vals), "mismatchClasses": dict(Counter(k.rsplit("-r", 1)[0] for k in mismatched))}
        if arm in ("routerOnly", "joint"):
            mismatches.append(mismatched)
    control = next(o for o in p["requests"] if len(o["prompt"]) == 256 and tuple(o["prompt"]) not in classes)
    vectors.append(("stable-long-control", control["prompt"]))
    fixture.mkdir()
    # Eight output positions preserve the original generation shape; an output limit of one may end at prefill.
    for label, prompt in vectors:
        body = {"model": p["model"], "prompt": prompt, "temperature": 0, "ignore_eos": True, "max_tokens": 8,
                "stream": True, "stream_options": {"include_usage": True}, "logprobs": 5, "return_tokens_as_token_ids": True,
                "nvext": {"extra_fields": ["completion_token_ids", "worker_id"]}}
        (fixture / f"{label}.json").write_bytes(json_bytes(body))
    return {"schemaVersion": 1, "kind": "conditional-topology-output-diagnostic", "slurmJobId": "4083517",
            "sourceReceiptSha256": {p.name: sha256(p.read_bytes()) for p in (current_file, original_loaded, original_isolated)},
            "historicalCaptureSha256": {"4081927": i_digests, "4082335": h_digests}, "isolatedConcurrency": i["concurrency"],
            "sensitiveClasses": groups, "comparisonArms": arms, "loadMismatchedIdIntersection": len(set.intersection(*mismatches)),
            "loadMismatchedIdUnion": len(set.union(*mismatches)), "diagnosticPayloadSha256": {f.name: sha256(f.read_bytes()) for f in sorted(fixture.glob("*.json"))}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("held", "loaded", "isolated", "fixture"):
        parser.add_argument(key, type=Path)
    a = parser.parse_args()
    print(json.dumps(diagnose(a.held, a.loaded, a.isolated, a.fixture), indent=2, sort_keys=True))
