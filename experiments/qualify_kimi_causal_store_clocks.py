"""Check causal clock bounds using the pinned rank-output path."""

import argparse
import ast
from copy import deepcopy
from itertools import chain
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest.mock import patch

from dynosim.capture import json_bytes
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .check_prefill_reuse_shadow import ROUTER_MARKER, join
from .kimi_store_load_join import capture_join, worker_registry
from .qualify_kimi_store_load_timing import CLOCK_A, CLOCK_B, SCOPE, LEAN_COMMAND
from .stage_kimi_prefill_reuse import CONNECTOR_OUTPUT, stage
from .vllm_prefill_reuse_shadow import MARKER, STORE_LOAD_MARKER
from . import vllm_prefill_reuse_shadow as shadow


CLOCK_C = "c" * 64
KIND = "kimi-causal-store-clocks-fixture"


def aggregator_class(path):
    tree = ast.parse(path.read_bytes())
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "KVOutputAggregator")
    body = [node for node in original.body if isinstance(node, ast.FunctionDef)
            and node.name in {"__init__", "aggregate"}]
    cls = ast.ClassDef(name=original.name, bases=[], keywords=[], body=body, decorator_list=[])
    env = {"prefill_shadow": shadow, "chain": chain, "logger": logging.getLogger(__name__),
           "KVConnectorOutput": Record}
    future = ast.parse("from __future__ import annotations").body
    exec(compile(ast.fix_missing_locations(ast.Module(body=future + [cls], type_ignores=[])),
                 str(path), "exec"), env)
    return env["KVOutputAggregator"]


def output(attempt=None, failed=False):
    return Record(kv_connector_output=Record(finished_sending=None, finished_recving={attempt} if attempt else None,
        expected_finished_count=2, kv_connector_stats=None, kv_cache_events=None, kv_connector_worker_meta=None,
        invalid_block_ids=set(), failed_recving={attempt} if failed else set()))


def aggregation_reports(aggregator, case, times, observe):
    logs = []
    instance = aggregator(expected_finished_count=2)
    # Salvaged results are not regular worker observations with known rank identity.
    instance._salvaged_outputs.append(output("salvaged").kv_connector_output)
    aggregated = []
    with (patch.object(shadow, "CAPTURE_STORE_LOADS", observe), patch.object(shadow, "SCOPE", SCOPE),
          patch.object(shadow, "clock_domain", return_value=CLOCK_A),
          patch.object(shadow, "monotonic_ns", side_effect=times),
          patch.object(shadow.LOGGER, "info", side_effect=lambda _, marker, body: logs.append(marker + body))):
        for messages in ([output(case), output()], [output(), output(case, failed=(case == "failed_ack"))]):
            result = instance.aggregate(messages).kv_connector_output
            aggregated.append((result.finished_recving, result.failed_recving))
    return aggregated, logs


def worker_records(name, clock, opens, returns, rank):
    meta = {"schemaVersion": 1, "scope": SCOPE, "attemptId": name, "dpRank": 0, "ppRank": rank,
            "pcpRank": 0, "tpRank": 0, "pid": rank + 1, "clock": clock,
            "sameStep": False, "submittedNs": opens}
    return [STORE_LOAD_MARKER + json.dumps({**meta, "phase": "submitted"}),
            STORE_LOAD_MARKER + json.dumps({**meta, "phase": "returned", "startedNs": opens + 1,
                                          "returnedNs": returns, "keys": 1})]


def qualify(source, checker):
    # The second offer is submitted later and observed earlier on the coordinator.
    cases = {"target": (10, 120, 65, CLOCK_B, 1010, 1070, 100, 115),
             "anchor": (67, 96, 75, CLOCK_B, 1068, 1080, 85, 90),
             "other_clock": (45, 108, 64, CLOCK_C, 3047, 3075, 80, 97),
             "failed_ack": (50, 100, 70, CLOCK_C, 3051, 3055, 90, 93)}
    frontend, routes, native, workers, reports = {}, [], [], [], []
    with TemporaryDirectory(prefix="kimi-native-report-") as temp:
        overlay = Path(temp) / "overlay"
        manifest = stage(source, overlay, causal_store_clocks=True)
        stock, observed = (aggregator_class(root / CONNECTOR_OUTPUT) for root in (source, overlay))
        for name, (opened, notified, local_return, remote_clock, remote_start, remote_return, first, last) in cases.items():
            baseline, _ = aggregation_reports(stock, name, [first, last], False)
            disabled, off = aggregation_reports(observed, name, [first, last], False)
            enabled, on = aggregation_reports(observed, name, [first, last], True)
            if baseline != disabled or baseline != enabled or off or len(on) != 2:
                raise ValueError("rank observation changed the native aggregate result")
            reports.extend(on)
            frontend[name] = {"request_id": name, "input_tokens": 32,
                              "worker": {"prefill_worker_id": 1, "prefill_dp_rank": 0}}
            routes.append(ROUTER_MARKER + json.dumps({"schemaVersion": 1, "requestId": name, "workerId": 1,
                "dpRank": 0, "promptTokens": 32, "evidence": {"stage": "route", "routerSelectedTokens": 0,
                                                            "routerBestTokens": 0}}))
            native.append(MARKER + json.dumps({"schemaVersion": 1, "scope": SCOPE, "engineDpRank": 0,
                "requestId": name, "attemptId": name, "promptTokens": 32, "localCachedTokens": 0,
                "externalCachedTokens": 16, "timing": {"createdNs": 0, "enqueuedNs": 1, "consideredNs": 2,
                    "scheduledNs": 150, "schedulerClock": CLOCK_A,
                    "spans": [{"kind": "remotePending", "startNs": opened, "endNs": notified}]}}))
            workers.extend(worker_records(name, CLOCK_A, opened + 1, local_return, 0))
            workers.extend(worker_records(name, remote_clock, remote_start, remote_return, 1))

    topology = worker_registry({"schemaVersion": 1, "kind": "kimi-store-load-topology", "groups": [{
        "scope": SCOPE, "engineDpRank": 0, "receiveConnector": "MooncakeStoreConnector",
        "workers": [{"ppRank": rank, "pcpRank": 0, "tpRank": 0, "outputIndex": rank} for rank in (0, 1)]}]})
    def to_log(lines):
        return "\n".join(lines).encode()
    captures = capture_join(topology, [to_log(workers)], [to_log(reports)])
    rows, matched = join(frontend, to_log(routes), [to_log(native)], {(SCOPE, 0): (1, 0)}, captures)
    data = {"schemaVersion": 1, "kind": "prefill-reuse-shadow", "requireStageTiming": True, "offers": rows}
    verdict = check(checker, data, "accepted", command=LEAN_COMMAND)
    target_load = rows[0]["native"]["storeTransfers"]["loads"][1]
    summary = dict(verdict["details"]["causalStoreDelivery"])
    bounds = {x["offerId"]: x for x in summary.pop("offerBounds")}
    expected = {"offers": 3, "lowerP90Ns": 30, "upperP90Ns": 53}
    if (matched != len(cases) or summary != expected or set(bounds) != {"target", "anchor", "other_clock"}
            or (bounds["target"]["lastReturnEarliestNs"], bounds["target"]["lastReturnLatestNs"]) != (67, 90)
            or target_load["causalWitness"] != dict.fromkeys(("lower", "upper"), {"offerId": "anchor", "workerIndex": 1})
            or "reportedNs" in rows[-1]["native"]["storeTransfers"]["loads"][1]):
        raise ValueError("the cross-host envelope used an invalid, missing or weaker causal reference")
    shifted_log = []
    for line in workers:
        event = json.loads(line.removeprefix(STORE_LOAD_MARKER))
        if event["clock"] != CLOCK_A:
            scale, offset = (11, 4000) if event["clock"] == CLOCK_B else (3, 987)
            for field in ("submittedNs", "startedNs", "returnedNs"):
                if field in event:
                    event[field] = scale * event[field] + offset
        shifted_log.append(STORE_LOAD_MARKER + json.dumps(event))
    shifted_capture = capture_join(topology, [to_log(shifted_log)], [to_log(reports)])
    shifted, _ = join(frontend, to_log(routes), [to_log(native)], {(SCOPE, 0): (1, 0)}, shifted_capture)
    shifted_result = check(checker, {**data, "offers": shifted}, "accepted", command=LEAN_COMMAND)
    if shifted_result["details"]["causalStoreDelivery"] != verdict["details"]["causalStoreDelivery"]:
        raise ValueError("a worker clock's origin or rate changed the coordinator bounds")
    controls = {}
    for name, index, path, change in (
        ("wrong_clock", 0, ("causalWitness", "lower", "offerId"), "other_clock"),
        ("tied_worker_timestamp", 1, ("submittedNs",), 1070),
        ("ack_after_scheduler", 0, ("reportedNs",), 121),
    ):
        altered = deepcopy(data)
        field = altered["offers"][index]["native"]["storeTransfers"]["loads"][1]
        for step in path[:-1]:
            field = field[step]
        field[path[-1]] = change
        controls[name] = check(checker, altered, "rejected", command=LEAN_COMMAND)["reason"]
    return {"schemaVersion": 1, "kind": KIND, "manifest": manifest, "matchedNativeOutcomes": True,
            "scope": "Pinned output aggregation with scripted workers, clocks and requests",
            "fixture": data, "leanVerdict": verdict, "workerClockTransformPreservedBounds": True,
            "negativeControls": controls}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.source, args.lean)))


if __name__ == "__main__":
    main()
