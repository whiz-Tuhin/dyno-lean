"""Check the GB300 AgentX prefill observer on the pinned vLLM scheduler."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes
from . import vllm_prefill_reuse_shadow as shadow
from .check_glm_pair_witness import LEAN
from .check_prefill_reuse_shadow import check
from .qualify_kimi_prefill_stage_timing import exercise, scheduler_parts
from .stage_kimi_prefill_reuse import AGENTX_REVISION, SCHEDULER, stage


KIND = "kimi-agentx-stock-prefill-fixture"
CASES = (("hit-burst", 0, 1200), ("cold-burst", 1_000_000, 1000),
         ("hit-holdout", 20_000_000, 3812), ("cold-holdout", 21_000_000, 1500))


def qualify(source, checker):
    with TemporaryDirectory(prefix="kimi-agentx-stock-") as folder:
        root = Path(folder)
        overlay = root / "observed"
        manifest = stage(source, overlay, agentx_stock=True)
        stock, instrumented = (scheduler_parts(path / SCHEDULER, prefill_window=True)
                               for path in (source, overlay))
        engine_log, frontend_log = [], []
        for offer, _, end in CASES:
            _, baseline = exercise(stock, offer, False, completed_ns=end)
            off_logs, off = exercise(instrumented, offer, False, completed_ns=end)
            records, on = exercise(instrumented, offer, True, completed_ns=end)
            if (on != baseline or off != baseline or len(records) != 2
                    or any(row.startswith(shadow.PREFILL_RESULT_MARKER) for row in off_logs)):
                raise ValueError(f"stock native output changed or the capture was incomplete for {offer}")
            engine_log.extend(records)
            frontend_log.append(json.dumps({"event_type": "request_end", "request": {
                "request_id": offer, "x_request_id": offer, "input_tokens": 32, "output_tokens": 2,
                "worker": {"prefill_worker_id": 101, "prefill_dp_rank": 0},
            }}))
        offer, _, end = CASES[-1]
        _, baseline = exercise(stock, offer, False, completed_ns=end, stale=True)
        stale_logs, stale = exercise(instrumented, offer, True, completed_ns=end, stale=True)
        if stale != baseline or any(row.startswith(shadow.PREFILL_RESULT_MARKER) for row in stale_logs):
            raise ValueError("a stale output supplied a completion or changed the native result")

        def put(name, content):
            path = root / name
            path.write_bytes(("\n".join(content) + "\n").encode() if isinstance(content, list) else json_bytes(content))
            return path

        plan = put("plan.json", {"schemaVersion": 1, "kind": "codesign-http-plan",
            "gpuCount": 1, "windowUs": 120_000_000, "prefillScreenBurstStartUs": 0, "ttftUs": 10,
            "meanItlUs": 10, "responseUs": 100, "concurrency": 1, "model": "scripted-kimi",
            "routerBaseline": "stock", "routerCandidate": "stock", "engineBaseline": AGENTX_REVISION,
            "engineCandidate": AGENTX_REVISION,
            "requests": [{"id": offer, "arrivalUs": arrival, "prompt": [1] * 32, "outputTokens": 2}
                         for offer, arrival, _ in CASES]})
        frontend = put("frontend.jsonl", frontend_log)
        topology = put("topology.json", {"schemaVersion": 1, "kind": "prefill-reuse-shadow-topology",
            "ranks": [{"scope": "fixture-prefill", "engineDpRank": 0, "workerId": 101, "dpRank": 0}]})

        def collect(name, records):
            return check(plan, frontend, None, [put(name, records)], topology, len(CASES), checker,
                         require_stage_timing=True, screen_stock_prefill=True)

        receipt = collect("engine.log", engine_log)
        verdict = receipt["leanVerdict"]
        if verdict["reason"] != "prefill_stock_screen_checked" or receipt["matchedRouterRows"] != 0:
            raise ValueError(f"stock frontend join yielded {verdict['reason']} instead of a checked screen")
        windows = verdict["details"]["stockPrefillScreen"]
        for label, observed, optimistic, decision in (
            ("discovery", 1088, 888, "headroom_unresolved"),
            ("heldOut", 3700, 3400, "even_optimistic_ceiling_misses_target"),
        ):
            window = windows[label]
            pending = window["wholePendingInterval"]
            if (window["completeOffers"] != 2 or window["qualifiedReadOffers"] != 0
                    or window["observedP90Ns"] != observed or pending["optimisticP90Ns"] != optimistic
                    or pending["decision"] != decision or window["readService"] != pending):
                raise ValueError(f"{label} did not use the whole observed pending interval as a ceiling")
        incomplete = collect("stale.log", engine_log[:-2] + stale_logs)["leanVerdict"]
        if (incomplete["status"] != "inconclusive"
                or incomplete["details"]["stockPrefillScreen"]["heldOut"]["completeOffers"] != 1):
            raise ValueError("a missing native completion escaped the full-cohort gate")
        wrong = root / "wrong-source"
        for name in manifest["sourceSha256"]:
            path = wrong / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((source / name).read_bytes() + (b"\n" if name == SCHEDULER else b""))
        try:
            stage(wrong, root / "wrong-overlay", agentx_stock=True)
        except ValueError as error:
            if AGENTX_REVISION not in str(error) or (root / "wrong-overlay").exists():
                raise
        else:
            raise ValueError("a different installed scheduler was accepted")
    return {"schemaVersion": 1, "kind": KIND, "manifest": manifest, "receipt": receipt,
            "scope": "Pinned vLLM scheduler excerpts and scripted stock arrivals and clocks",
            "matchedNativeOutcomes": True, "sourceDriftRejected": True, "staleResultWithheld": True,
            "missingEndpointInconclusive": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))


if __name__ == "__main__":
    main()
