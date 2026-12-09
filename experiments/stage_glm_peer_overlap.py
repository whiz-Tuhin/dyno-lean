"""Stage a source-sealed TensorRT-LLM peer-overlap candidate."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
from textwrap import indent

from dynosim.capture import json_bytes
from .qualify_glm_nixl_descriptor_drain import ADAPTER_SHA256, MOVER_SHA256, pinned_sources
from .vllm_nixl_receive_probe import patch_source


MOVER = "kv_pool/mover/nixl.py"
ADAPTER = "tensorrt_llm/_torch/pyexecutor/kv_pool_adapter.py"
ENABLE = "DYNO_LEAN_GLM_PEER_OVERLAP"


def implementation(file):
    path = Path(__file__).with_name(file)
    source = path.read_text()
    function, = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
    return indent(ast.get_source_segment(source, function), "    ") + "\n\n"


def stage(mover_path, adapter_path, output):
    _, pool, fixed = pinned_sources(mover_path, adapter_path)
    candidate_mover = patch_source(fixed.decode(), ((
        "    def close(self):\n        for d in self._registered:",
        implementation("trtllm_glm_peer_pair.py") + "    def close(self):\n        for d in self._registered:",
    ),), MOVER)
    read_method = "    def _read(self, grant, dst) -> int:\n"
    load_stat = "        self.load_recomputed = 0\n"
    log_stat = '            + " | executor thread, calls/total ms/longest ms: "'
    candidate_pool = patch_source(pool.decode(), (
        (read_method, read_method + f'        if os.environ.get("{ENABLE}") == "1":\n'
                                    "            return self._read_with_peer_overlap(grant, dst)\n"),
        ("    def _drain_loads(self) -> None:", implementation("trtllm_glm_read_overlap.py")
                                               + "    def _drain_loads(self) -> None:"),
        (load_stat, load_stat + "        self.overlapped_peer_pairs = 0\n"),
        (log_stat, '            + f" | overlapped_peer_pairs={s.overlapped_peer_pairs}"\n' + log_stat),
    ), ADAPTER)
    files = {MOVER: candidate_mover, ADAPTER: candidate_pool}
    for name, contents in files.items():
        compile(contents, name, "exec")
    output.mkdir(parents=True, exist_ok=False)
    for name, contents in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    manifest = {"schemaVersion": 1, "enableEnvironment": ENABLE, "sourceSha256": {MOVER: MOVER_SHA256,
                ADAPTER: ADAPTER_SHA256}, "overlaySha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    (output / "manifest.json").write_bytes(json_bytes(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mover", "adapter", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    stage(args.mover, args.adapter, args.output)


if __name__ == "__main__":
    main()
