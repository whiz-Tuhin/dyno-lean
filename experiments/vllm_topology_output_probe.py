"""Prepare one opt-in, untimed RequestOutput tap for both GB300 vLLM worker roles."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


ASYNC_SHA = "bd4368ed97b9b1b10b9cf32bd043089f788b078e047233f186811c6ed0355601"
HANDLER_SHA = "98533ad85dce9d45255e4b8d38c823d4e2820355668d9891fa179678dfb2d04f"
ANCHOR = "                if out is not STREAM_FINISHED:\n                    yield out\n"
HOOK = """                if out is not STREAM_FINISHED:
                    if _dyno_output_trace:
                        _dyno_observe(_dyno_output_trace, request_id, sampling_params, out)
                    yield out
"""
IMPORT = """import os as _dyno_os
_dyno_output_trace = _dyno_os.environ.get("DYNO_LEAN_TOPOLOGY_OUTPUT_FILE")
if _dyno_output_trace:
    from vllm_topology_output_probe import observe as _dyno_observe

"""


def observe(path, request_id, params, result):
    """Copy every raw output chunk, including empty chunks and missing distributions."""
    choices = []
    for choice in result.outputs:
        positions = None
        if choice.logprobs is not None:
            positions = []
            for position in choice.logprobs:
                if position is None:
                    positions.append(None)
                    continue
                values = {}
                for token, candidate in position.items():
                    value = float(candidate.logprob)
                    # Represent nonfinite scores explicitly so JSON stays portable.
                    values[str(token)] = {"logprob": value if math.isfinite(value) else str(value),
                                          "rank": candidate.rank}
                positions.append(values)
        choices.append({"index": choice.index, "tokenIds": list(choice.token_ids), "logprobs": positions})
    row = {
        "requestId": request_id, "outputRequestId": result.request_id,
        "pid": os.getpid(), "cudaVisibleDevices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "maxTokens": params.max_tokens, "requestedLogprobs": params.logprobs,
        "outputKind": params.output_kind.name, "finished": result.finished, "choices": choices,
    }
    raw = json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(raw)


def prepare(source: Path, output: Path) -> dict:
    raw = (source / "async_llm.py").read_bytes()
    handler = (source / "dynamo-handlers.py").read_bytes()
    if digest(raw) != ASYNC_SHA or digest(handler) != HANDLER_SHA:
        raise ValueError("unexpected vLLM or Dynamo worker source")
    code = raw.decode()
    at_import = "from vllm.outputs import STREAM_FINISHED, PoolingRequestOutput, RequestOutput\n"
    if code.count(ANCHOR) != 1 or code.count(at_import) != 1:
        raise ValueError("expected exactly one shared AsyncLLM.generate output boundary")
    patched = code.replace(at_import, IMPORT + at_import).replace(ANCHOR, HOOK)
    compile(patched, "async_llm.py", "exec")
    output.mkdir()
    module = Path(__file__).read_bytes()
    (output / "async_llm.py").write_text(patched)
    (output / "vllm_topology_output_probe.py").write_bytes(module)
    receipt = {"schemaVersion": 1, "scope": "prepared-source-only", "sourceSha256": ASYNC_SHA,
               "handlerSha256": HANDLER_SHA, "instrumentedSha256": digest(patched.encode()),
               "probeSha256": digest(module), "observation": "AsyncLLM.generate RequestOutput before yield"}
    (output / "source-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.output), sort_keys=True))
