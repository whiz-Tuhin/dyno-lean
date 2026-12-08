"""Keep the emitted EngineCore token deltas for the bounded Rubin requests."""

from functools import cache
from hashlib import sha256
import json
import os
from pathlib import Path


_vectors = {}


@cache
def source_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def observe(request, token_ids, finish, scheduler_file):
    if request.num_prompt_tokens != 983040:
        return
    vector = _vectors.setdefault(request.request_id, [])
    vector.extend(token_ids)
    if len(vector) > 8 or len(_vectors) > 4:
        raise RuntimeError("unexpected output from the bounded Rubin diagnostic")
    if finish is None:
        return
    params = request.sampling_params
    row = {
        "engineRequestId": request.request_id,
        "enginePid": os.getpid(),
        "schedulerSha256": source_digest(scheduler_file),
        "promptTokens": request.num_prompt_tokens,
        "seed": params.seed,
        "temperature": params.temperature,
        "maxTokens": params.max_tokens,
        "tokenIds": _vectors.pop(request.request_id),
        "finish": str(finish).lower(),
    }
    path = Path(os.environ["OUTPUT_DIR"]) / "native.jsonl"
    with path.open("a") as stream:
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")
