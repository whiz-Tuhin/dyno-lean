"""Audit fixed-budget GB300 conditional routing against sealed per-offer traces and worker counters."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from dynosim.capture import json_bytes, sha256
from .check_handoff_isolation import frontend_trace
from .gb300_handoff_metrics import CONDITIONAL_POLICY, SHORT_LOAD_POLICY, STATIC_SHORT_POLICY, checked_conditional_config, counter_delta, read_worker, registered_split_budgets
from .live_engine_codesign import load_plan, offer_fields


ANSI = re.compile(r"\x1b\[[0-9;]*m")
BYPASS = "Conditional disagg routing to decode worker"


FIELD_PATTERN = re.compile(r' (?P<key>[\w.]+)=(?:"(?P<quoted>[^"]*)"|(?P<value>[^\s,]+))')

def event_fields(line: str, event: str) -> dict:
    fields = {}
    for match in FIELD_PATTERN.finditer(ANSI.sub("", line).split(event, 1)[1]):
        key = match["key"]
        value = match["quoted"] if match["quoted"] is not None else match["value"]
        if key in fields and fields[key] != value:
            raise ValueError(f"conflicting {key} in frontend span")
        fields[key] = value
    return fields


def guarded_branch(tokens: int, branch: str, load: bool, fields: dict | None) -> None:
    """Check physical invariants; compare selected-worker inputs only when the native event exists."""
    local = branch == "bypass"
    if local and tokens >= 128:
        raise ValueError("guarded policy sent a long prompt to local prefill")
    if fields is None:
        return
    prefill, decode = fields["prefill_chosen_worker_busy"], fields["decode_chosen_worker_busy"]
    options = {"None", "Some(true)", "Some(false)"}
    if prefill not in options or decode not in options or int(fields["prompt_tokens"]) != tokens:
        raise ValueError("invalid selected-worker occupancy or prompt length in native decision")
    policy_allows = tokens < 128 and (not load or prefill == "Some(true)")
    expected = policy_allows and decode == "Some(false)"
    if local != expected or fields["bypass"] != str(expected).lower():
        raise ValueError("actual dispatch disagrees with observed prefill/decode veto")
    if fields["decode_busy_threshold"] != "Some(0.25)":
        raise ValueError("native decode guard threshold changed")


def frontend_dispatches(path: Path) -> tuple[dict, dict]:
    """Use the default INFO KV dispatch-completion spans, excluding preview selections."""
    decisions, dispatches = {}, defaultdict(list)
    for line in path.read_text().splitlines():
        terminal = next((event for event in ("route request completed", "route request failed", "route request cancelled")
                         if event in line), None)
        if not terminal and BYPASS not in line:
            continue
        line = ANSI.sub("", line)
        # The subscriber appends parent span fields after the event fields. Require
        # agreement if the same ID appears in the event and in its enclosing span.
        fields = event_fields(line, terminal or BYPASS)
        request = fields["request_id"]
        target = (int(fields["worker_id"]), int(fields["dp_rank"]))
        if terminal:
            dispatches[request].append((fields.get("phase"), target, fields.get("request.outcome"),
                                        fields.get("request.attempt"), fields.get("migration.is_retry"),
                                        fields.get("x_request_id")))
        elif request in decisions:
            raise ValueError(f"multiple bypass attempts for {request}")
        else:
            decisions[request] = target
    return decisions, dispatches


def attribution(worker: dict, roles: dict, decision: tuple | None) -> str:
    prefill = (worker.get("prefill_worker_id"), worker.get("prefill_dp_rank"))
    decode = (worker.get("decode_worker_id"), worker.get("decode_dp_rank"))
    if decode != (roles["decode"], 0):
        raise ValueError("request_end does not identify the registered decoder")
    if prefill == (roles["prefill"], 0) and decision is None:
        return "remote"
    if prefill == (None, None) and decision == decode:
        return "bypass"
    raise ValueError("request_end prefill/decode attribution disagrees with the bypass decision")


def verify_meter(directory: Path, roles: dict, route_counts: Counter, prompt_tokens: Counter) -> dict:
    measured = {}
    for idx in range(2):
        before, after = (directory / f"worker-{idx}-{when}.prom" for when in ("before", "after"))
        owners = [role for role, worker in roles.items() if read_worker(before, worker) or read_worker(after, worker)]
        if len(owners) != 1 or owners[0] in measured:
            raise ValueError("worker scrape cannot be uniquely assigned to a registered role")
        role = owners[0]
        measured[role] = counter_delta(before, after, roles[role])
    expected = {"prefill": {"computedPromptTokens": prompt_tokens["remote"]},
                "decode": {"computedPromptTokens": prompt_tokens["bypass"],
                           "externalPromptTokens": prompt_tokens["remote"], "transfers": route_counts["remote"],
                           "failedTransfers": 0}}
    for role, fields in expected.items():
        for field, count in fields.items():
            if measured[role].get(field) != count:
                raise ValueError(f"{role} {field} disagrees with this workload's route census: "
                                 f"observed {measured[role].get(field)}, expected {count}")
    return {role: {k: measured[role][k] for k in fields} for role, fields in expected.items()}


def audit(phase: Path, arm: str, mode: str, *, arms_root: Path | None = None,
          confirmed_idle: set[str] | None = None) -> dict:
    plan, plan_sha = load_plan(phase / "plan.json")
    root = arms_root or phase / "arms"
    launch_raw = (root / "launch-receipt.json").read_bytes()
    launch = json.loads(launch_raw)
    allocation_raw = (root / "allocation.json").read_bytes()
    allocation = json.loads(allocation_raw)
    if (launch["planSha256"] != plan_sha or allocation["planSha256"] != plan_sha
            or sha256(allocation_raw) != launch["allocationSha256"]
            or allocation["coreSha256"] != plan["nativeCoreSha256"]):
        raise ValueError("plan, allocation or native runtime identity mismatch")
    directory = root / arm
    files = launch["arms"][arm]["files"]
    names = ["capture.json", "runtime.json", "frontend-request",
             *(f"worker-{idx}-{when}.prom" for idx in range(2) for when in ("before", "after"))]
    if mode != "archived-control":
        names += ["frontend.log", "frontend-config.json"]
    for name in names:
        if sha256((directory / name).read_bytes()) != files.get(name):
            raise ValueError(f"missing or changed launch receipt for {name}")
    runtime = json.loads((directory / "runtime.json").read_bytes())
    cards = runtime["modelDeploymentCards"]
    if (registered_split_budgets(cards) != dict.fromkeys(("decode", "prefill"), 512)
            or runtime.get("readinessProbeEnabled") is not False
            or any("--no-enable-prefix-caching" not in argv for argv in runtime["workerArgvByRole"].values())):
        raise ValueError("expected probe-off P512/D512 stock workers with prefix caching disabled")
    roles = {c["card_json"]["worker_type"]: c["instance_id"] for c in cards}
    if len(set(roles.values())) != 2:
        raise ValueError("prefill and decode registrations must be distinct")
    guarded = plan.get("conditionalRouteTrial") == SHORT_LOAD_POLICY
    if (mode == "short-load") != (guarded and arm in ("routerOnly", "joint")):
        raise ValueError("requested audit mode differs from sealed short-load arm")
    enabled = mode in ("conditional", "static", "short-load")
    policy = STATIC_SHORT_POLICY if mode == "static" else plan.get("conditionalRouteTrial", CONDITIONAL_POLICY)
    argv = runtime["frontendArgv"]
    if ("--router-conditional-disagg" in argv) != enabled or ("--router-conditional-disagg-config" in argv) != enabled:
        raise ValueError("unexpected policy in frontend launch arguments")
    if enabled and json.loads(argv[argv.index("--router-conditional-disagg-config") + 1]) != policy:
        raise ValueError("unexpected conditional policy or thresholds")
    decisions, dispatches = frontend_dispatches(directory / "frontend.log")
    if mode != "archived-control":
        config = json.loads((directory / "frontend-config.json").read_bytes())["config"]
        checked_conditional_config(config, enabled, policy)
    capture = json.loads((directory / "capture.json").read_bytes())
    offers = {r["id"]: r for r in plan["requests"]}
    outcomes = {r["id"]: r for r in capture["outcomes"]}
    traces, _ = frontend_trace(directory / "frontend-request", offers)
    if (capture["arm"] != arm or capture["planSha256"] != plan_sha or len(capture["outcomes"]) != len(outcomes)
            or offers.keys() != outcomes.keys() or offers.keys() != traces.keys()):
        raise ValueError("expected a complete offer, outcome and frontend trace join")
    counts, tokens = Counter(), Counter()
    joined, native_ids = [], set()
    quality = Counter()
    copied = Counter()
    decision_events = {}
    if guarded:
        for line in (directory / "frontend.log").read_text().splitlines():
            if "Conditional disagg decision " in line:
                fields = event_fields(line, "Conditional disagg decision")
                native = fields["request_id"]
                if native in decision_events:
                    raise ValueError("multiple conditional decision snapshots for one request")
                decision_events[native] = fields
    for name, offer in offers.items():
        result, trace = outcomes[name], traces[name]
        native = trace["request_id"]
        if (not native or native in native_ids or result["status"] != "completed"
                or any(result[k] != v for k, v in offer_fields(offer).items())
                or len(result["tokenIds"]) != offer["outputTokens"]
                or sha256(json_bytes(result["tokenIds"])) != result["tokenSha256"]):
            raise ValueError(f"invalid completed offer or duplicate native ID for {name}")
        native_ids.add(native)
        branch = attribution(trace["worker"], roles, decisions.get(native))
        phases = ["Prefill", "Decode"] if branch == "remote" else ["Decode"]
        expected = [(p, (roles[p.lower()], 0), "success", "0", "false", name) for p in phases]
        if dispatches.get(native) != expected:
            raise ValueError(f"missing, retried or misattributed completed dispatch for {name}")
        if not enabled and branch != "remote":
            raise ValueError("unexpected bypass in the fixed split control")
        if guarded:
            snapshot = decision_events.get(native)
            if snapshot and (int(snapshot["worker_id"]) != roles["decode"] or snapshot["dp_rank"] != "0"
                             or snapshot.get("x_request_id", name) != name):
                raise ValueError("native decision worker or offer differs from physical dispatch")
            length = len(offer["prompt"])
            guarded_branch(length, branch, mode == "short-load", snapshot)
            copied["longRemote" if length >= 128 else "shortLocal" if branch == "bypass" else "shortRemote"] += 1
            if snapshot is not None:
                copied["decisionSnapshots"] += 1
                if mode == "short-load" and snapshot["prefill_chosen_worker_busy"] == "None":
                    copied["explicitlyUnknownPrefill"] += 1
                if (confirmed_idle is not None and mode == "short-load" and length < 128
                        and branch == "remote" and snapshot["prefill_chosen_worker_busy"] == "Some(false)"):
                    confirmed_idle.add(name)
        elif mode == "static" and (branch == "bypass") != (len(offer["prompt"]) < 128):
            raise ValueError(f"static route disagrees with raw length for {name}; guard-denial attribution required")
        counts[branch] += 1
        tokens[branch] += len(offer["prompt"])
        quality[branch] += offer["expectedTokenSha256"] == result["tokenSha256"]
        joined.append([name, native, branch, result["tokenSha256"]])
    all_native = set()
    if decisions:
        for line in (directory / "frontend-request").read_bytes().splitlines():
            event = json.loads(line)["event"]
            if event["event_type"] == "request_end":
                all_native.add(event["request"]["request_id"])
        if decisions.keys() - all_native:
            raise ValueError("bypass decisions lack final frontend request records")
    census = verify_meter(directory, roles, counts, tokens)
    return {"schemaVersion": 1, "kind": "conditional-route-census", "mode": mode, "arm": arm,
            "slurmJobId": allocation["slurmJobId"], "planSha256": plan_sha, "launchSha256": sha256(launch_raw),
            "nativeCoreSha256": allocation["coreSha256"], "joinedOfferSha256": sha256(json_bytes(joined)),
            **({"guardedRoutes": {k: copied[k] for k in ("longRemote", "shortLocal", "shortRemote",
                                                         "decisionSnapshots", "explicitlyUnknownPrefill")},
                "missingDecisionSnapshots": len(offers) - copied["decisionSnapshots"]} if guarded else {}),
            "offers": len(offers), "registeredWorkers": roles, "roleCounters": census,
            "routes": {r: {"offers": counts[r], "inputTokens": tokens[r], "exactReferenceMatches": quality[r]}
                       for r in ("remote", "bypass")},
            "frontendLogSha256": sha256((directory / "frontend.log").read_bytes()),
            "frontendLogLaunchSealed": "frontend.log" in names,
            "scoredBypassDecisions": len(decisions.keys() & native_ids),
            "observedBothBranches": counts["remote"] > 0 and counts["bypass"] > 0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", type=Path, help="phase containing plan.json and arms/")
    parser.add_argument("arm")
    parser.add_argument("mode", choices=("archived-control", "control", "conditional", "static", "short-load"))
    args = parser.parse_args()
    print(json.dumps(audit(args.phase, args.arm, args.mode), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
