"""Stage a source-sealed TensorRT-LLM peer-overlap candidate."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
from textwrap import indent

from dynosim.capture import json_bytes
from .qualify_glm_nixl_descriptor_drain import pinned_sources
from .vllm_nixl_receive_probe import patch_source


MOVER = "kv_pool/mover/nixl.py"
ADAPTER = "tensorrt_llm/_torch/pyexecutor/kv_pool_adapter.py"
ENABLE = "DYNO_LEAN_GLM_PEER_OVERLAP"
WITNESS_EVERY = "DYNO_LEAN_GLM_PAIR_WITNESS_EVERY"
WITNESS_MARKER = "DYNO_LEAN_GLM_PAIR_WITNESS "


def implementation(file, edits=()):
    path = Path(__file__).with_name(file)
    source = path.read_text()
    function, = [node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)]
    method = ast.get_source_segment(source, function)
    if edits:
        method = patch_source(method, edits, file).decode()
    return indent(method, "    ") + "\n\n"


def stage(mover_path, adapter_path, output, *, rubin=False, rubin_witness=False):
    if rubin_witness and not rubin:
        raise ValueError("the Rubin witness option requires the Rubin source pin")
    mover, pool, fixed = pinned_sources(mover_path, adapter_path, rubin=rubin)
    pair_method = implementation("trtllm_glm_peer_pair.py", (
            ("def read_peer_pair(self, local, groups, info=None):",
             "def read_peer_pair(self, local, groups, info=None, *, pair_witness=None):"),
            ('witness = info.get("pairWitness") if info is not None else None', "witness = pair_witness"),
        ) if rubin_witness else ())
    candidate_mover = patch_source(fixed.decode(), ((
        "    def close(self):\n        for d in self._registered:",
        pair_method + "    def close(self):\n        for d in self._registered:",
    ),), MOVER)
    read_method = "    def _read(self, grant, dst) -> int:\n"
    witness_enabled = not rubin or rubin_witness
    paired_call = "self._read_with_peer_overlap(grant, dst, pair_witness)" if witness_enabled else "self._read_with_peer_overlap(grant, dst)"
    read_signature = "    def _read(self, grant, dst, pair_witness=None) -> int:\n" if witness_enabled else read_method
    load_stat = ("        self.park_wait_s = self.park_wait_max = self.park_s = self.park_max = 0.0\n" if rubin else
                 "        self.load_recomputed = 0\n")
    overlap_method = implementation("trtllm_glm_rubin_read_overlap.py" if rubin else "trtllm_glm_read_overlap.py", (
            ("def _read_with_peer_overlap(self, grant, dst):", "def _read_with_peer_overlap(self, grant, dst, pair_witness=None):"),
            ("self.mover.read_peer_pair(self.gpu, prepared)", "self.mover.read_peer_pair(self.gpu, prepared, pair_witness=pair_witness)"),
        ) if rubin_witness else ())
    log_stat = '            + " | executor thread, calls/total ms/longest ms: "'
    edits = (
        (read_method, read_signature + f'        if os.environ.get("{ENABLE}") == "1":\n'
                                       f"            return {paired_call}\n"),
        ("    def _drain_loads(self) -> None:", overlap_method + "    def _drain_loads(self) -> None:"),
        (load_stat, load_stat + "        self.overlapped_peer_pairs = 0\n"),
        (log_stat, '            + f" | overlapped_peer_pairs={s.overlapped_peer_pairs}"\n' + log_stat),
    )
    if witness_enabled:
        edits += (
            ("import os\n", "import json as _dyno_pair_json\nimport os\n"),
            ("    def _drain_loads(self) -> None:\n        torch.cuda.set_device(self._device)",
             "    def _drain_loads(self) -> None:\n        torch.cuda.set_device(self._device)\n"
             f'        witness_every = int(os.environ.get("{WITNESS_EVERY}", "0"))'),
            ("            rid, grant, dst, ready, queued_at = job\n",
             "            rid, grant, dst, ready, queued_at = job\n"
             "            witness = [] if witness_every > 0 and int(rid) % witness_every == 0 else None\n"),
            ("                nbytes = self._read(grant, dst)\n",
             "                nbytes = self._read(grant, dst, witness)\n"
             "                if witness is not None:\n                    read_returned_ns = time.monotonic_ns()\n"),
            ("                    self._load_done[rid] = failed\n                    s = self._stats",
             "                    self._load_done[rid] = failed\n"
             "                    if witness is not None and not failed and nbytes:\n"
             "                        published_ns = time.monotonic_ns()\n"
             "                    s = self._stats"),
            ("                    s.read_max = max(s.read_max, t1 - t0)\n",
             "                    s.read_max = max(s.read_max, t1 - t0)\n"
             "                if witness is not None and not failed and nbytes:\n"
             "                    logger.info(\n"
             f"                        {WITNESS_MARKER!r} + _dyno_pair_json.dumps(dict(\n"
             '                            schemaVersion=1, jobId=os.environ.get("SLURM_JOB_ID"),\n'
             "                            hostname=os.uname().nodename, pid=os.getpid(), rank=mpi_rank(),\n"
             "                            nativeId=int(rid), bytes=int(nbytes),\n"
             "                            readReturnedNs=read_returned_ns, publishedNs=published_ns,\n"
             "                            exportedUnixNs=time.time_ns(), pairs=witness)))\n"),
        )
    candidate_pool = patch_source(pool.decode(), edits, ADAPTER)
    files = {MOVER: candidate_mover, ADAPTER: candidate_pool}
    for name, contents in files.items():
        compile(contents, name, "exec")
    output.mkdir(parents=True, exist_ok=False)
    for name, contents in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
    manifest = {"schemaVersion": 1, "enableEnvironment": ENABLE,
                "sourceSha256": {MOVER: sha256(mover).hexdigest(), ADAPTER: sha256(pool).hexdigest()},
                "overlaySha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}
    (output / "manifest.json").write_bytes(json_bytes(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mover", "adapter", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rubin", action="store_true", help="target the pinned Rubin AgentX runtime")
    args = parser.parse_args()
    stage(args.mover, args.adapter, args.output, rubin=args.rubin)


if __name__ == "__main__":
    main()
