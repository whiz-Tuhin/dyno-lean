"""Stage a prefill-only diagnostic overlay for the pinned Kimi int-96c engine."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from .stage_kimi_first_decode import REQUEST, REVISION, SCHEDULER, SOURCE
from . import stage_kimi_mooncake_provenance as mooncake
from .vllm_nixl_receive_probe import patch_source


PROBE = "vllm/v1/dyno_lean_prefill_reuse_shadow.py"


def stage(source, output):
    probe = Path(__file__).with_name("vllm_prefill_reuse_shadow.py").read_bytes()
    files = {PROBE: probe}
    request_begin = "        return cls(\n            request_id=request.request_id,"
    request_end = "            block_hashes=block_hashes,\n        )\n\n    def append_output_token_ids("
    scheduler_end = "        return scheduler_output\n\n    def _build_kv_connector_meta("
    imports = "from vllm.logger import init_logger\n"
    edits = {
        REQUEST: (
            ("from vllm.v1.engine import (",
             "from vllm.v1 import dyno_lean_prefill_reuse_shadow\nfrom vllm.v1.engine import ("),
            (request_begin, request_begin.replace("return cls(", "native = cls(")),
            (request_end, request_end.replace("\n\n    def", "\n        if dyno_lean_prefill_reuse_shadow.SCOPE:\n"
                                              "            dyno_lean_prefill_reuse_shadow.remember(native, request)\n"
                                              "        return native\n\n    def")),
        ),
        SCHEDULER: (
            (imports, imports + "from vllm.v1 import dyno_lean_prefill_reuse_shadow\n"),
            (scheduler_end, "        if dyno_lean_prefill_reuse_shadow.SCOPE:\n"
             "            dyno_lean_prefill_reuse_shadow.record(self, scheduler_output)\n" + scheduler_end),
        ),
    }
    edits.update({f"{mooncake.STORE_PATH}/{name}": replacements for name, replacements in mooncake.EDITS.items()})
    sources = {name: SOURCE[name] for name in (REQUEST, SCHEDULER)}
    sources.update({f"{mooncake.STORE_PATH}/{name}": digest for name, digest in mooncake.SOURCE.items()})
    for name, digest in sources.items():
        raw = (source / name).read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name} differs from Kimi vLLM {REVISION}")
        if name in edits:
            files[name] = patch_source(raw.decode(), edits[name], name)
    for name, raw in files.items():
        compile(raw, name, "exec")
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    manifest = {"engineRevision": REVISION, "sourceSha256": sources,
                "overlaySha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    (output / "prefill-reuse-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.source, args.output)


if __name__ == "__main__":
    main()
