"""Stage the exact HT1 SOLIS/NIXL observer or check a captured handoff ledger."""

import argparse
import json
from pathlib import Path
import subprocess

from dynosim.capture import json_bytes, sha256
from .audit_kimi_decode_wait import ROUTER
from .check_glm_pair_witness import LEAN
from .kimi_ht1_handoff_trace import MARKER, digest
from .stage_kimi_prefill_reuse import HT1_REVISION
from .vllm_nixl_receive_probe import patch_source


SOLIS_REVISION = "5f368e82a9600bfa29a691a27179e85ac1896902"
PULL = "vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py"
HELPER = Path(__file__).with_name("kimi_ht1_handoff_trace.py")
PULL_SHA256 = "c976a71ddc8ba1d423622d2e32e954f0dd91154920e12f27d48d7c86f32c3ceb"


def stage(solis: Path, engine: Path, output: Path) -> dict:
    router = subprocess.check_output(["git", "-C", solis, "show", f"{SOLIS_REVISION}:{ROUTER}"], timeout=15)
    pull = subprocess.check_output(["git", "-C", engine, "show", f"{HT1_REVISION}:{PULL}"], timeout=15)
    if sha256(pull) != PULL_SHA256:
        raise ValueError("expected the exact HT1 pull connector source")
    router_anchor = "        kv = loads(rb).get(\"kv_transfer_params\")\n"
    router_source = patch_source(router.decode(), (
        ("from aiohttp import ClientConnectionError", "import kimi_ht1_handoff_trace as handoff_trace\n\n"
         "from aiohttp import ClientConnectionError"),
        (router_anchor, router_anchor + "        if handoff_trace.SCOPE:\n"
         "            handoff_trace.route(request.headers.get(\"X-Request-Id\"), kv)\n"),
    ), ROUTER)
    release = "        return delay_free_blocks, dict(\n"
    receive = "                    )\n\n                else:\n                    logger.warning(\n"
    pull_source = patch_source(pull.decode(), (
        ("from vllm.logger import init_logger\n", "from vllm.logger import init_logger\n"
         "from vllm.v1 import dyno_lean_ht1_handoff_trace as handoff_trace\n"),
        (release, "        if handoff_trace.SCOPE and is_p_node and delay_free_blocks:\n"
         "            handoff_trace.prefill(self.engine_id, request.request_id, self._registration_generation)\n"
         + release),
        (receive, "                    )\n                    if handoff_trace.SCOPE and params.get(\"do_remote_prefill\"):\n"
         "                        handoff_trace.decode(request.request_id, params)\n\n"
         "                else:\n                    logger.warning(\n"),
    ), PULL)
    helper = HELPER.read_bytes()
    files = {"router/pd_router.py": router_source, "router/kimi_ht1_handoff_trace.py": helper,
             f"engine/{PULL}": pull_source, "engine/vllm/v1/dyno_lean_ht1_handoff_trace.py": helper}
    for name, data in files.items():
        compile(data, name, "exec")
    output.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    result = {"solisRevision": SOLIS_REVISION, "engineRevision": HT1_REVISION,
              "stockSha256": {ROUTER: sha256(router), PULL: sha256(pull)},
              "observerSha256": {name: sha256(data) for name, data in files.items()}}
    (output / "handoff-manifest.json").write_bytes(json_bytes(result))
    return result


def capture(ledger: Path, logs: list[Path]) -> dict:
    workload = json.loads(ledger.read_bytes())
    offers = workload["offerIds"]
    scope = workload["scope"]
    if (workload["kind"] != "kimi-ht1-independent-offers" or not isinstance(scope, str) or not scope
            or not isinstance(offers, list) or not offers or any(not isinstance(offer, str) or not offer for offer in offers)):
        raise ValueError("expected a run scope and independent offer IDs")
    observations = []
    for path in logs:
        with path.open() as stream:
            observations.extend(json.loads(line[len(MARKER):]) for line in stream if line.startswith(MARKER))
    return {"kind": "kimi-ht1-handoff-identity", "schemaVersion": 1, "scope": scope,
            "offers": [digest(offer) for offer in offers], "observations": observations}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    stage_parser = commands.add_parser("stage")
    for name in ("solis", "engine", "output"):
        stage_parser.add_argument(name, type=Path)
    check_parser = commands.add_parser("check")
    check_parser.add_argument("ledger", type=Path)
    check_parser.add_argument("output", type=Path)
    check_parser.add_argument("logs", nargs="+", type=Path)
    check_parser.add_argument("--lean", type=Path, default=LEAN)
    args = parser.parse_args()
    if args.command == "stage":
        print(json.dumps(stage(args.solis, args.engine, args.output), indent=2))
        return
    capture_path = args.output
    capture_path.write_bytes(json_bytes(capture(args.ledger, args.logs)))
    result = subprocess.run([args.lean, "check-kimi-ht1-handoff-identity", capture_path], check=False)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
