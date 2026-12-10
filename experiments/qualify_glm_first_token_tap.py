"""Exercise the pinned OpenEngine formatter and its first-token observation hooks."""

import ast
import base64
from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any, Optional
from unittest.mock import patch

from google.protobuf import struct_pb2

from .check_glm_first_token_tap import summarize
from .stage_glm_prefill_trace import FIRST_TOKEN_DEPENDENCIES, GRPC, PROBE


class Message(NS):
    def HasField(self, name):
        return getattr(self, name, None) is not None


class Session(Message):
    def __init__(self, **fields):
        super().__init__(attributes_struct=struct_pb2.Struct(), endpoints=[], **fields)


def source_members(path, names, namespace):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FIRST_TOKEN_DEPENDENCIES[path.name]:
        raise ValueError(f"the formatter fixture needs pinned {path.name}")
    tree = ast.parse(raw)
    members = [node for node in tree.body if getattr(node, "name", None) in names]
    if len(members) != len(names):
        raise ValueError(f"missing fixture source in {path.name}")
    exec(compile(ast.Module(body=members, type_ignores=[]), path, "exec"), namespace)


def tap_fixture(packet, source):
    records = []
    logger = NS(info=lambda line: records.append(json.loads(line.removeprefix("DYNO_LEAN_GLM_PREFILL "))))
    spec = importlib.util.spec_from_file_location("first_token_fixture_tap", packet / "overlay" / PROBE)
    tap = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"tensorrt_llm.logger": NS(logger=logger)}), patch.dict("os.environ", {
        "DYNO_LEAN_GLM_PREFILL_TRACE": "0", "DYNO_LEAN_GLM_FIRST_TOKEN": "1", "DYNO_LEAN_GLM_TRACE_SCOPE": "fixture",
    }):
        spec.loader.exec_module(tap)
    if not tap.FIRST_TOKEN or tap.ENABLED or not tap.FIRST_TOKEN_CLOCK:
        raise ValueError("first-token capture must work on decode without the prefill collector")

    directory = (source / GRPC).parent
    generated = NS(GenerateResponse=Message, TokenOutput=Message, TokenInfo=Message, PrefillReady=Message)
    python = dict(Any=Any, Optional=Optional, Sequence=Sequence, dataclass=dataclass, field=field,
                  SamplingParams=NS, generation_pb2=generated, kv_pb2=NS(KvSessionRef=Session), struct_pb2=struct_pb2,
                  base64=base64)
    source_members(directory / "formatting.py", {"_token_holdback", "_prefix_table", "_StopPrefixTracker", "_token_infos",
                                                  "_logprob_shortfall", "_delta_logprobs"}, python)
    source_members(directory / "streaming.py", {"_OpenEngineFormatState", "_format_result"}, python)
    source_members(directory / "disagg.py", {"prefill_ready_response"}, python)
    tap.monotonic_ns = iter(range(20, 40)).__next__
    headers = {"traceparent": "00-0123456789abcdef0123456789abcdef-0123456789abcdef-01"}
    client_id = next(identifier for identifier in range(100) if tap._in_sample(identifier))
    unsampled = next(identifier for identifier in range(100) if not tap._in_sample(identifier))
    decode = NS(request_type="generation_only", first_gen_tokens=[9329], ctx_request_id=27)
    if tap.first_token_rpc("dec", unsampled, headers, decode, received_at=17) is not None:
        raise ValueError("unsampled decode request installed an observer")

    prefill = tap.first_token_rpc("ctx", 2, headers, NS(request_type="context_only"), received_at=16)
    params = NS(ctx_request_id=27, ctx_dp_rank=0, ctx_info_endpoint=None, opaque_state=b"opaque", first_gen_tokens=[9329],
                draft_tokens=[11, 12], disagg_request_id=None, schedule_style=None, ctx_usage=None, first_gen_log_probs=None)
    marker = python["prefill_ready_response"]("ctx", params, "fixture")
    before = marker.prefill_ready.kv_session.attributes_struct.SerializeToString(deterministic=True)
    prefill.before_yield(marker)
    prefill.before_yield(marker)
    if before != marker.prefill_ready.kv_session.attributes_struct.SerializeToString(deterministic=True):
        raise ValueError("the observation changed the serialized handoff")
    observer = tap.first_token_rpc("dec", client_id, headers, decode, received_at=21)
    tap.first_token_imported(NS(py_client_id=client_id, request_id=77), [9329])

    def run(stop_ids, observe):
        sampling = NS(_stop_word_ids=stop_ids, include_stop_str_in_output=False, prompt_logprobs=None, logprobs=None)
        state = python["_OpenEngineFormatState"](request_id="dec", sampling_params=sampling)
        chunks = []
        for tokens, output in [([9329], "A"), ([9329, 18], "AB")]:
            result = NS(error=None, outputs=[NS(index=0, token_ids=tokens, text=output, finish_reason=None, logprobs=[])])
            if observe:
                observer.result(result)
            responses = python["_format_result"](result, state)
            for response in responses:
                if observe:
                    observer.before_yield(response, state.token_holdback)
            chunks.append([(tuple(token.token_id for token in response.token.tokens), response.token.text)
                           for response in responses])
        return chunks

    no_stop = run([], observe=False)
    stock = run([[45, 46]], observe=False)
    recorded = run([[45, 46]], observe=True)
    if no_stop != [[((9329,), "A")], [((18,), "B")]] or stock != [[], [((9329,), "A")]] or recorded != stock:
        raise ValueError("the pinned formatter holdback or recorded response differs from stock")
    names = [row["event"] for row in records]
    if names != ["firstTokenHandoff", "firstTokenHandoffReceive", "firstTokenImport", "firstTokenEngineResult",
                 "firstTokenRpcYield", "firstTokenRpcText"] or {row["tokenId"] for row in records[:-1]} != {9329}:
        raise ValueError("the observer did not preserve identity across native boundaries")
    if [row["clientId"] for row in records[1:]] != [client_id] * 5:
        raise ValueError("the decode import and RPC boundaries did not share the selected client id")
    if (records[-2]["holdbackTokens"], records[-2]["laterEngineUpdates"]) != (1, 1):
        raise ValueError("the tap missed the holdback and the additional engine update")
    events = [{**row, "scope": f"glm-c640/48819/{row['hostname']}"} for row in records]
    summary = summarize(events, "48819")
    changed = [{**row, "clock": "unrelated-clock"} if row["event"] == "firstTokenRpcYield" else row for row in events]
    if (summary["coverage"].get("engineToRpc"), summary["coverage"].get("prefillHandoffToRpcTokenMatch"),
            summary["importToEngineResult"]["requests"], summarize(changed, "48819")["status"]) != (1, 1, 1, "inconclusive"):
        raise ValueError("the summarizer failed to join the fixture or reject unrelated clock domains")
    return {"stockChunksPreserved": True, "twoTokenStopHoldsFirstChunk": True, "events": names,
            "sameTokenAcrossWireAndDecode": True, "decodeSamplesUseEngineClientId": True,
            "differentClockRejected": True,
            "scope": "Pinned Python formatter and real protobuf Struct with stand-in RPC messages and engine outputs"}
