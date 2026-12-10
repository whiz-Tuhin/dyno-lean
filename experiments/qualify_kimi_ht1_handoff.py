"""Run the pinned SOLIS router and NIXL handoff branches over loopback on CPU."""

import argparse
import ast
import asyncio
from contextlib import redirect_stdout
from copy import deepcopy
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

from aiohttp import ClientSession, web
from dynosim.capture import json_bytes, sha256
from . import kimi_ht1_handoff_trace as trace
from .audit_glm_c640 import check
from .check_glm_pair_witness import LEAN
from .live_http_ab import free_port, process
from .stage_kimi_ht1_handoff import HT1_REVISION, PULL, ROUTER, SOLIS_REVISION, capture, stage


SCOPE = "ht1-handoff-cpu-fixture"
OFFERS = ("fixture-pull", "fixture-local-hit")
COMMAND = "check-kimi-ht1-handoff-identity"
STATUS = NS(FINISHED_LENGTH_CAPPED=1, FINISHED_STOPPED=2)
HT1_CENSUS = 14_174 + 86_941


def methods(source: bytes) -> dict:
    tree = ast.parse(source)
    cls, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NixlPullConnectorScheduler")
    functions = [node for node in cls.body if getattr(node, "name", "") in ("request_finished", "update_state_after_alloc")]
    finish, = [node for node in functions if node.name == "request_finished"]
    finish.body = [node for node in finish.body if not (isinstance(node, ast.ImportFrom) and node.module == "vllm.v1.request")]
    namespace = {"logger": logging.getLogger(__name__), "time": time, "RequestStatus": STATUS, "handoff_trace": trace}
    program = ast.parse("from __future__ import annotations\n")
    program.body.extend(functions)
    exec(compile(ast.fix_missing_locations(program), PULL, "exec"), namespace)
    return namespace


async def endpoint(handler):
    app = web.Application()
    app.add_routes([web.post("/v1/chat/completions", handler)])
    runner = web.AppRunner(app)
    await runner.setup()
    port = free_port()
    site = web.TCPSite(runner, "127.0.0.1", port)
    await site.start()
    return runner, f"http://127.0.0.1:{port}"


async def exercise(directory, router: Path, pull: bytes, enabled: bool):
    directory.mkdir()
    native = methods(pull)
    messages, linked, replies = [], [], []
    num_prefill = 0
    num_decode = 0
    engine_log = directory / "engine.log"
    router_log = directory / "router.log"
    shell_env = {**os.environ, "K31P_PD_SHARED_RID": "0", "K31P_ROUTER_TEND": "0",
                 "DYNO_LEAN_HT1_HANDOFF_SCOPE": SCOPE if enabled else ""}

    async def prefill(request):
        nonlocal num_prefill
        raw = await request.read()
        messages.append(("prefill", request.headers.get("X-Request-Id"), raw))
        headers = json.loads(raw)
        p = NS(engine_id="fixture-prefill-engine", side_channel_host="127.0.0.1", side_channel_port=9001,
               transfer_tp_size=1, _registration_generation=4, vllm_config=NS(parallel_config=NS(
                   decode_context_parallel_size=1, pipeline_parallel_size=1)), _kv_lease_duration=8,
               _reqs_need_send={}, _stop_heartbeat=lambda _: None, _TRANSFER_MODE="pull",
               get_exchange_clipped_blocks=lambda blocks: blocks)
        req = NS(request_id=f"fixture-native-p-{num_prefill}", kv_transfer_params=headers["kv_transfer_params"],
                 status=STATUS.FINISHED_LENGTH_CAPPED, num_computed_tokens=16)
        num_prefill += 1
        with engine_log.open("a") as stream, redirect_stdout(stream):
            kept, kv = native["request_finished"](p, req, ([1],))
        if not kept or kv["remote_request_id"] != req.request_id:
            raise ValueError("native prefill did not export its own attempt")
        return web.json_response({"kv_transfer_params": kv})

    async def decode(request):
        nonlocal num_decode
        raw = await request.read()
        messages.append(("decode", request.headers.get("X-Request-Id"), raw))
        body = json.loads(raw)
        d = NS(use_host_buffer=False, is_bidirectional_kv_xfer_enabled=False, _reqs_in_batch=set(),
               _reqs_need_recv={}, get_exchange_clipped_blocks=lambda blocks: blocks)
        req = NS(request_id=f"fixture-native-d-{num_decode}", kv_transfer_params=body["kv_transfer_params"])
        blocks = NS(blocks=((),), get_unhashed_block_ids_all_groups=lambda: ([2],))
        num_decode += 1
        p_attempt = req.kv_transfer_params["remote_request_id"]
        with engine_log.open("a") as stream, redirect_stdout(stream):
            native["update_state_after_alloc"](d, req, blocks, 16 if num_decode == 1 else 0)
        registered, local_blocks, _, transfers = d._reqs_need_recv[req.request_id]
        if registered is not req or transfers != (num_decode == 1) or bool(local_blocks) != transfers:
            raise ValueError("native decode did not register the expected pull or full local hit")
        linked.append((p_attempt, req.request_id, transfers))
        return web.Response(body=b'data: {"choices":[{"text":"x","finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
                            content_type="text/event-stream")

    p_runner, p_url = await endpoint(prefill)
    d_runner, d_url = await endpoint(decode)
    port = free_port()
    command = [sys.executable, "-B", str(router), "--host", "127.0.0.1", "--port", str(port), "--prefill", p_url,
               "--decode", d_url, "--log", str(directory / "stats.log")]
    try:
        with process(command, shell_env, router_log) as child, patch.object(trace, "SCOPE", SCOPE if enabled else ""):
            async with ClientSession() as client:
                base = f"http://127.0.0.1:{port}"
                for _ in range(100):
                    if child.poll() is not None:
                        raise RuntimeError(router_log.read_text())
                    try:
                        async with client.get(base + "/health") as answer:
                            if answer.status == 200:
                                break
                    except OSError:
                        pass
                    await asyncio.sleep(.05)
                else:
                    raise TimeoutError("SOLIS router did not start")
                for offer in OFFERS:
                    async with client.post(base + "/v1/chat/completions", headers={"X-Request-Id": offer},
                                           json={"model": "fixture", "stream": True, "messages": []}) as response:
                        replies.append((response.status, await response.read()))
    finally:
        await d_runner.cleanup()
        await p_runner.cleanup()
    return messages, linked, replies


def qualify(solis, engine, output, lean):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    stock_router = output / "stock-pd-router.py"
    stock_router.write_bytes(subprocess.check_output(["git", "-C", solis, "show", f"{SOLIS_REVISION}:{ROUTER}"]))
    stock_pull = subprocess.check_output(["git", "-C", engine, "show", f"{HT1_REVISION}:{PULL}"])
    manifest = stage(solis, engine, output / "observer")
    staged_router = output / "observer/router/pd_router.py"
    staged_pull = (output / "observer/engine" / PULL).read_bytes()
    stock = asyncio.run(exercise(output / "stock", stock_router, stock_pull, False))
    disabled = asyncio.run(exercise(output / "disabled", staged_router, staged_pull, False))
    observed = asyncio.run(exercise(output / "observed", staged_router, staged_pull, True))
    if stock != disabled or stock != observed or len(observed[0]) != 4 or any(header is not None for _, header, _ in observed[0]):
        raise ValueError("the observer changed a native branch, forwarded body or client response")
    if any(status != 200 for status, _ in observed[2]):
        raise ValueError("the fixture did not complete every offered request")
    ledger = output / "offers.json"
    ledger.write_bytes(json_bytes({"kind": "kimi-ht1-independent-offers", "scope": SCOPE, "offerIds": OFFERS}))
    for mode in ("stock", "disabled"):
        if capture(ledger, [output / mode / "router.log", output / mode / "engine.log"])["observations"]:
            raise ValueError("the inactive observer emitted a row")
    payload = capture(ledger, [output / "observed/router.log", output / "observed/engine.log"])
    verdict = check(lean, payload, "accepted", command=COMMAND)
    details = verdict["details"]
    pairs = {row["offerId"]: (row["prefillAttempt"], row["decodeAttempt"]) for row in details["joins"]}
    expected = {trace.digest(offer): (trace.digest(p), trace.digest(d))
                for offer, (p, d, _) in zip(OFFERS, observed[1], strict=True)}
    if details["joinedCount"] != len(OFFERS) or pairs != expected:
        raise ValueError("Lean joined a different native attempt from the one that was dispatched")
    first_decode = next(i for i, row in enumerate(payload["observations"]) if row["role"] == "decode")
    controls = {}
    for key in ("missingDecode", "wrongGeneration", "otherRun", "duplicateDecode", "unknownOffer"):
        wrong = deepcopy(payload)
        rows = wrong["observations"]
        expected_status = "rejected"
        if key == "missingDecode":
            rows.pop(first_decode)
            expected_status = "inconclusive"
        elif key == "wrongGeneration":
            rows[first_decode]["handoff"] = trace.digest(json.dumps(
                ["fixture-prefill-engine", observed[1][0][0], 5], separators=(",", ":")))
            expected_status = "inconclusive"
        elif key == "otherRun":
            rows[first_decode]["scope"] = "some-other-run"
        elif key == "duplicateDecode":
            rows.append(rows[first_decode].copy())
        elif key == "unknownOffer":
            next(row for row in rows if row["role"] == "router")["identity"] = trace.digest("unoffered")
        checked = check(lean, wrong, expected_status, command=COMMAND)
        controls[key] = {"status": checked["status"], "reason": checked["reason"]}

    result = {"kind": "kimi-ht1-handoff-identity-qualification", "schemaVersion": 1,
              "measurementScope": "Local original SOLIS HTTP router and exact NIXL producer and recipient methods with scripted blocks",
              "manifest": manifest, "httpRequestsAndResponsesUnchanged": True, "stockRequestIdForwardingPreserved": True,
              "fullLocalHitLinked": observed[1][1][2] is False, "controls": controls, "leanInput": payload, "leanVerdict": verdict,
              "sourceSha256": sha256(Path(__file__).read_bytes()), "fullCensusFixture": qualify_census(lean)}
    (output / "result.json").write_bytes(json_bytes(result))
    return result


def qualify_census(lean):
    scope = "ht1-synthetic-census"
    offers = [trace.digest(f"offer-{i}") for i in range(HT1_CENSUS)]
    observations = []
    for i, offer in enumerate(offers):
        key = trace.digest(f"handoff-{i}")
        for role, identity in (("router", offer), ("prefill", trace.digest(f"prefill-{i}")),
                               ("decode", trace.digest(f"decode-{i}"))):
            observations.append({"scope": scope, "role": role, "handoff": key, "identity": identity})
    payload = {"kind": "kimi-ht1-handoff-identity", "schemaVersion": 1, "scope": scope,
               "offers": offers, "observations": observations}
    trials = []
    for name, status, joined in (("complete", "accepted", HT1_CENSUS),
                                 ("missingFinalDecode", "inconclusive", HT1_CENSUS - 1)):
        if status == "inconclusive":
            observations.pop()
        verdict = check(lean, payload, status, command=COMMAND)
        details = verdict["details"]
        if details["offered"] != HT1_CENSUS or details["joinedCount"] != joined or len(details["joins"]) != joined:
            raise ValueError("the HT1-sized census lost offers or returned the wrong joins")
        trials.append({"case": name, "offers": HT1_CENSUS, "joined": joined, "status": status})
    return trials


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("solis", "engine", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    result = qualify(args.solis, args.engine, args.output, args.lean)
    print(json.dumps({"joined": result["leanVerdict"]["details"]["joinedCount"], "controls": result["controls"]}, indent=2))
