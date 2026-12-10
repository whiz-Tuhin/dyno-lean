"""Run the pinned AgentX record parser on controlled SSE frames with and without the observer."""

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS

from dynosim.capture import json_bytes
from .check_glm_first_token_tap import reconcile_client
from .glm_agentx_first_content_capture import SOURCE_HASHES, install, install_output_parity


async def qualify():
    from aiperf.common.enums import ExportLevel
    from aiperf.common.models.dataset_models import Turn
    from aiperf.common.models.record_models import RecordContext, RequestRecord, SSEMessage
    from aiperf.endpoints.openai_chat import ChatEndpoint
    from aiperf.records.inference_result_parser import InferenceResultParser as Parser

    endpoint = ChatEndpoint(model_endpoint=None)
    reader = NS(endpoint=endpoint, disable_tokenization=True, _spec_decode_warned=set(),
                run=NS(cfg=NS(artifacts=NS(export_level=ExportLevel.SUMMARY), endpoint=NS(use_server_token_count=False))),
                trace_or_debug=lambda *_: None, debug=lambda *_: None)
    reader._extract_payload_inputs_for_record = Parser._extract_payload_inputs_for_record.__get__(reader)
    reader.process_valid_record = Parser.process_valid_record.__get__(reader)
    reader._extract_spec_decode_acceptance = Parser._extract_spec_decode_acceptance

    def frame(delta, timestamp, *, token_ids=None, finish=None):
        value = {"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if token_ids is not None:
            value["nvext"] = {"completion_token_ids": token_ids}
        return SSEMessage.parse("data: " + json.dumps(value), timestamp)

    def request(name, *, duplicate=False, payload=True, opt_in=False, hidden_first_token=False):
        body = {"messages": [{"role": "user", "content": "fixture input"}], "stop": ["done"]}
        if opt_in:
            body["nvext"] = {"extra_fields": ["completion_token_ids"]}
        reasoning = frame({"reasoning_content": "fixture reasoning"}, 180, token_ids=[8])
        usage = SSEMessage.parse('data: {"object":"chat.completion.chunk","choices":[],"usage":'
                                 '{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}}', 150)
        frames = [frame({"role": "assistant"}, 145), usage, reasoning]
        if hidden_first_token:
            frames.insert(2, frame({"content": ""}, 172, token_ids=[8]))
        if duplicate:
            frames.append(reasoning)
        frames.append(frame({"content": "fixture output"}, 230))
        return RequestRecord(request_info=RecordContext.model_construct(x_request_id=name, payload_bytes=json_bytes(body) if payload else None),
                             model_name="glm-fixture", start_perf_ns=100, end_perf_ns=260, responses=frames)

    stock = await Parser.parse_request_record(reader, request("stock"))
    config = NS(streaming=True, use_legacy_max_tokens=False, extra={}, per_chunk_usage=False)
    body = {"stop": ["done"], "nvext": {"extra_fields": ["response_metrics"]}}
    turn = Turn(raw_messages=[{"role": "user", "content": "fixture input"}], max_tokens=8, extra_body=body)
    offer = NS(turns=[turn], model_endpoint=NS(endpoint=config, primary_model_name="glm-fixture"),
               system_message=None, user_context_message=None)
    stock_body = endpoint.format_payload(offer)

    def terminal_request(name, *, changed_stop=False, incomplete=False, opt_in=False):
        record = request(name, opt_in=opt_in)
        record.responses = [
            frame({"reasoning_content": "fixture reasoning"}, 180, token_ids=[8]),
            frame({"content": "fixture output"}, 230, token_ids=[21, 34]),
        ]
        if not incomplete:
            record.responses.append(frame({}, 240, finish="length" if changed_stop else "stop"))
        return record

    plain_output = await Parser.parse_request_record(reader, terminal_request("stock-output"))
    output_rows = []
    native_parser, native_format = Parser.parse_request_record, ChatEndpoint.format_payload
    native_frame = ChatEndpoint._parse_json_response
    install_output_parity(output_rows.append)
    try:
        observed_body = deepcopy(endpoint.format_payload(offer))
        observed_body["nvext"]["extra_fields"].remove("completion_token_ids")
        if observed_body != stock_body or turn.extra_body != body:
            raise ValueError("output parity capture changed a stock request field")
        measured_output = await Parser.parse_request_record(reader, terminal_request("output-parity"))
        await Parser.parse_request_record(reader, terminal_request("different-stop", changed_stop=True))
        await Parser.parse_request_record(reader, terminal_request("no-stop", incomplete=True))
    finally:
        Parser.parse_request_record, ChatEndpoint.format_payload = native_parser, native_format
        ChatEndpoint._parse_json_response = native_frame
    exact, changed, incomplete = [row["result"] for row in output_rows]
    if (plain_output.responses != measured_output.responses or exact["completionTokenCount"] != 3
            or exact["completionTokenSha256"] != changed["completionTokenSha256"]
            or (exact["finishReason"], changed["finishReason"]) != ("stop", "length") or incomplete is not None):
        raise ValueError("the pinned parser did not preserve responses, token IDs and terminal reason")

    with TemporaryDirectory(prefix="dyno-agentx-first-content-") as directory:
        install(directory, "48819", annotate_tokens=True)
        diagnostic_body = deepcopy(endpoint.format_payload(offer))
        diagnostic_body["nvext"]["extra_fields"].remove("completion_token_ids")
        if diagnostic_body != stock_body or turn.extra_body != body:
            raise ValueError("token-ID capture changed the stock payload beyond its diagnostic field")
        recorded = await Parser.parse_request_record(reader, request("recorded"))
        await Parser.parse_request_record(reader, request("two-identical-frames", duplicate=True, payload=False))
        await Parser.parse_request_record(reader, request("token-diagnostic", opt_in=True))
        await Parser.parse_request_record(reader, request("hidden-token", opt_in=True, hidden_first_token=True))
        rows = {row["requestId"]: row for path in Path(directory).glob("*.jsonl") for line in path.read_bytes().splitlines()
                if (row := json.loads(line))}
    first = rows["recorded"]
    ambiguous = rows["two-identical-frames"]
    diagnostic = rows["token-diagnostic"]
    hidden = rows["hidden-token"]
    if (stock.has_error or stock.responses != recorded.responses or recorded.request.responses is not None or
            (first["ttftNs"], first["ttfoNs"], first["firstContentKind"]) != (80, 130, "ReasoningResponseData") or
            first["stopSequences"] != 1 or len(first["chatObjectSha256"]) != 64 or ambiguous["matchingFrames"] != 2 or
            "bodySha256" in ambiguous or "chatObjectSha256" in ambiguous or
            "firstContentTokenIds" in first or diagnostic.get("firstContentTokenIds") != [8] or
            diagnostic.get("priorFramesMetadataOnly") is not True or hidden.get("priorFramesMetadataOnly") is not False):
        raise ValueError("first-content observer did not preserve the native TTFT, TTFO, or frame ambiguity")
    offers = {request: {"clientTtftNs": 80, "clientTtfoNs": 130} for request in rows}
    sends = {"recorded": (120, first["bodySha256"]), "token-diagnostic": (120, diagnostic["bodySha256"]),
             "hidden-token": (120, hidden["bodySha256"])}
    bound_tokens = {}
    result = reconcile_client(rows.values(), offers, sends, "48819", bound_tokens=bound_tokens)
    if (result["matchedProfile"], result["boundStopShape"], result["withStopSequence"], result["oneMatchingFrame"],
            result["matchedDiagnosticTokens"], bound_tokens) != (4, 3, 3, 3, 2, {"token-diagnostic": 8}):
        raise ValueError("the first-content journal did not bind its stop shape to the HTTP body")
    try:
        reconcile_client(rows.values(), offers, {"recorded": (120, "0" * 64)}, "48819")
    except ValueError as error:
        if "body differs" not in str(error):
            raise
    else:
        raise ValueError("the journal accepted a stop shape from different HTTP bytes")
    with TemporaryDirectory(prefix="dyno-agentx-joint-content-") as directory:
        Parser.parse_request_record, ChatEndpoint.format_payload = native_parser, native_format
        install(directory, "48819", annotate_tokens=False)
        joint_outputs = []
        install_output_parity(joint_outputs.append)
        try:
            joint_body = deepcopy(endpoint.format_payload(offer))
            joint_body["nvext"]["extra_fields"].remove("completion_token_ids")
            joint_result = await Parser.parse_request_record(reader, terminal_request("joint", opt_in=True))
            joint_rows = [json.loads(line) for path in Path(directory).glob("*.jsonl") for line in path.read_bytes().splitlines()]
            if (joint_body != stock_body or joint_result.responses != plain_output.responses
                    or [row["result"] for row in joint_outputs] != [exact] or len(joint_rows) != 1
                    or joint_rows[0].get("firstContentTokenIds") != [8]
                    or not joint_rows[0].get("priorFramesMetadataOnly")):
                raise ValueError("joint content and output recorders changed an observed request or response")
        finally:
            Parser.parse_request_record, ChatEndpoint.format_payload = native_parser, native_format
            ChatEndpoint._parse_json_response = native_frame
    return {"schemaVersion": 1, "kind": "glm-agentx-first-content-qualification", "nativeSourceSha256": SOURCE_HASHES,
            "nativeParsedResponsesPreserved": True, "usageAndRoleOnlyFramesSkipped": True,
            "reasoningFirstContentNs": first["ttftNs"], "firstNonReasoningOutputNs": first["ttfoNs"],
            "wireStopShapeObserved": True, "mismatchedHttpBodyRejected": True,
            "optedInTokenIdsBoundToFirstContent": True,
            "diagnosticRequestPreservedStockFields": True,
            "earlierTokenOnlyFrameExcludedFromFirstPosition": True,
            "ambiguousFrameDigestWithheld": True, "missingPayloadDistinguished": True,
            "jointFirstContentAndCompletionDigestPreserved": True,
            "outputParityQualification": {"tokenCount": exact["completionTokenCount"],
                "orderedTokenDigest": exact["completionTokenSha256"], "terminalReason": exact["finishReason"],
                "changedStopDetected": True, "missingStopWithheld": True, "nativeParsedResponsesPreserved": True,
                "stockFieldsPreservedApartFromTokenAnnotation": True},
            "measurementScope": "Pinned AgentX parser and metric code on CPU with controlled SSE input"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(asyncio.run(qualify())))


if __name__ == "__main__":
    main()
