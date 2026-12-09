"""Seal comparable GLM AgentX c640 control, host-trace and CUDA-profile recipes."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from shlex import join

import yaml

from dynosim.capture import json_bytes
from .glm_c640_profile_window import check_profile_window
from .glm_nsys_prefill import attested_symbols
from .glm_phase_profile_control import PHASE_LOG
from .stage_glm_prefill_trace import REVISION, TRANSFER_ENV, stage


BASELINE_SHA = "55fc37ce89f815f6b8d43fc89a3fe14e0069ca1a445a998244ab4b20b216fc99"
IMAGE_DIGEST = "sha256:fb77e228e154560a4d4c6b524585a00c9cb34c055f9bd357e483675ec4706ca4"
MODEL_REVISION = "e3b8f9f2fad29727dfa95e766c5cac18ea1414bf"
FRAMEWORKS = {"dynamo": "1.7.0.dev20261030", "tensorrt_llm": "1.4.0rc5.dev202612011737"}
PROFILE_ROOT = "/dyno-glm-c640"
PHASES = ("stock-before", "host-trace", "gpu-profile", "stock-after")


def read_baseline(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != BASELINE_SHA:
        raise ValueError("use the unchanged realized config YAML from AgentX job 48819")
    common = yaml.safe_load(raw)
    prefill, decode = (common["roles"][role] for role in ("prefill", "decode"))
    if (not common["model"]["container"].endswith("@" + IMAGE_DIGEST)
            or [(role["nodes"], role["workers"], role["gpus"]) for role in (prefill, decode)] != [(4, 4, 4), (8, 1, 32)]
            or common["benchmark"]["concurrencies"] != [640]
            or any(role["env"]["TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS"] != "2.7" for role in (prefill, decode))):
        raise ValueError("recipe does not describe the measured c640 allocation and draft setting")
    # Both the archived prefill and decode runtime fingerprints recorded these values.
    common["identity"] = {"model": {"repo": "nvidia/GLM-5.3-NVFP4", "revision": MODEL_REVISION},
                          "container": {"image": common["model"]["container"]}, "frameworks": FRAMEWORKS}
    return common


def profile_settings(delay, duration, *, observe_reader_events=False):
    profile = {"type": "nsys-time", "delay_secs": delay, "duration_secs": duration, "benchmark_duration_secs": 3600}
    if observe_reader_events:
        profile["extra_nsys_args"] = ["--cuda-event-trace=true"]
    return profile


def recipes(common, mounted_packet, delay, duration, pythonpath_tail, *, observe_transfers=False,
            observe_reader_events=False, phase_relative=False, graph_launch_streams=False):
    by_phase = {phase: deepcopy(common) for phase in PHASES}
    for phase in ("host-trace", "gpu-profile"):
        config = by_phase[phase]
        config.setdefault("container_mounts", {})[str(mounted_packet)] = PROFILE_ROOT
        env = config["roles"]["prefill"]["env"]
        env.update(PYTHONPATH=f"{PROFILE_ROOT}/bootstrap" + (f":{pythonpath_tail}" if pythonpath_tail else ""),
                   DYNO_LEAN_GLM_PREFILL_TRACE="1", DYNO_LEAN_GLM_TRACE_SCOPE="glm-c640",
                   DYNO_LEAN_GLM_PREFILL_NVTX="1" if phase == "gpu-profile" else "0")
        if observe_transfers:
            env[TRANSFER_ENV] = "1"
    gpu = by_phase["gpu-profile"]
    if phase_relative:
        if gpu["benchmark"]["command"] != "bash /infmax-workspace/benchmarks/srt_agentic.sh":
            raise ValueError("the phase-relative wrapper expects the pinned native AgentX benchmark command")
        gpu["profiling"] = {"type": "none"}
        gpu.setdefault("observability", {}).update(enabled=True, nsys={"enabled": True,
            "capture_window": "measured_workload", "cpu_sampling": "none"})
        gpu["benchmark"]["command"] = join(["python3", "-B", "-S", f"{PROFILE_ROOT}/glm_phase_profile_control.py",
                                           "--offset-secs", str(delay), "--duration-secs", str(duration),
                                           "--", "bash", "/infmax-workspace/benchmarks/srt_agentic.sh"])
        env = gpu["benchmark"]["env"]
        previous = env.get("PYTHONPATH")
        env["PYTHONPATH"] = f"{PROFILE_ROOT}/phase-client-bootstrap" + (f":{previous}" if previous else "")
        env["DYNO_LEAN_GLM_PHASE_LOG"] = PHASE_LOG
        gpu["roles"]["prefill"]["env"]["DYNO_LEAN_GLM_PHASE_EVENT_TRACE"] = str(int(observe_reader_events))
        if graph_launch_streams:
            gpu["roles"]["prefill"]["env"]["DYNO_LEAN_GLM_GRAPH_LAUNCH_STREAMS"] = "1"
    else:
        gpu["profiling"] = profile_settings(delay, duration, observe_reader_events=observe_reader_events)
    return by_phase


def check_mount(mounted_packet):
    if (not mounted_packet.is_absolute() or ".." in mounted_packet.parts
            or mounted_packet == PurePosixPath("/") or any(c in str(mounted_packet) for c in ":,\r\n")):
        raise ValueError("the runtime packet must be a dedicated absolute shared-filesystem path")


def seal(output, configs, record):
    manifest_hash = sha256((output / "overlay/manifest.json").read_bytes()).hexdigest()
    bootstrap = output / "bootstrap"
    bootstrap.mkdir()
    module = Path(__file__).with_name("glm_prefill_bootstrap.py").read_text()
    module = module.replace("__DYNO_LEAN_MANIFEST_SHA256__", manifest_hash)
    compile(module, "sitecustomize.py", "exec")
    (bootstrap / "sitecustomize.py").write_text(module)
    for phase, config in configs.items():
        (output / f"{phase}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    hashes = {path.relative_to(output).as_posix(): sha256(path.read_bytes()).hexdigest()
              for path in sorted(output.rglob("*")) if path.is_file()}
    result = {**record, "fileSha256": hashes}
    (output / "packet.json").write_bytes(json_bytes(result))
    (output / "inputs.sha256").write_text("".join(f"{digest}  {path}\n" for path, digest in hashes.items()))
    return result


def prepare(args):
    check_mount(args.mounted_packet)
    if args.delay_secs < 0 or args.duration_secs <= 0:
        raise ValueError("the launch-relative profile window must have nonnegative delay and positive duration")
    mover = getattr(args, "mover", None)
    window_path = getattr(args, "profile_window_plan", None)
    phase_relative = getattr(args, "from_benchmark_phase", False)
    graph_launch_streams = getattr(args, "graph_launch_streams", False)
    if phase_relative and (window_path is not None or args.duration_secs > 240 or args.delay_secs + args.duration_secs + 5 > 3600):
        raise ValueError("phase-relative capture must fit inside measured traffic without a worker-launch window plan")
    if graph_launch_streams and (not phase_relative or mover is None):
        raise ValueError("graph launch-stream markers require the phase-relative profile with native transfer observations")
    window = json.loads(window_path.read_bytes()) if window_path else None
    if window is not None:
        check_profile_window(window, args.delay_secs, args.duration_secs)
    baseline = read_baseline(args.baseline)
    catalog_path = getattr(args, "kv_reader_symbols", None)
    catalog = json.loads(catalog_path.read_bytes()) if catalog_path else None
    if catalog is not None:
        if mover is None:
            raise ValueError("KV-reader attribution requires stock transfer observations")
        attested_symbols(catalog, REVISION, baseline["identity"]["container"]["image"])
    configs = recipes(baseline, args.mounted_packet, args.delay_secs, args.duration_secs, args.pythonpath_tail,
                      observe_transfers=mover is not None,
                      observe_reader_events=catalog is not None or graph_launch_streams,
                      phase_relative=phase_relative, graph_launch_streams=graph_launch_streams)
    args.output.mkdir(parents=True, exist_ok=False)
    stage(args.source, args.output / "overlay", mover=mover, graph_launch_streams=graph_launch_streams)
    if window is not None:
        (args.output / "profile-window.json").write_bytes(json_bytes(window))
    if catalog is not None:
        (args.output / "kv-reader-symbols.json").write_bytes(json_bytes(catalog))
    if phase_relative:
        parent = Path(__file__).resolve().parent
        phase_bootstrap = args.output / "phase-client-bootstrap"
        phase_bootstrap.mkdir()
        recorder = parent / "glm_agentx_send_capture.py"
        (phase_bootstrap / recorder.name).write_bytes(recorder.read_bytes())
        (phase_bootstrap / "sitecustomize.py").write_text("""import os

if destination := os.environ.get('DYNO_LEAN_GLM_PHASE_LOG'):
    try:
        from glm_agentx_send_capture import install
        install(destination, os.environ['SLURM_JOB_ID'], capture_http=False)
    except Exception as error:
        raise SystemExit(f'Could not record the sealed AgentX phase origin: {error}') from error
""")
        controller = parent / "glm_phase_profile_control.py"
        (args.output / controller.name).write_bytes(controller.read_bytes())
        wrapper = args.output / "nsys-phase"
        wrapper.write_bytes((parent / "ops/glm-c640-phase-nsys.sh").read_bytes())
        wrapper.chmod(0o755)
    record = {"schemaVersion": 1, "kind": "glm-c640-capture-packet", "sourceRevision": REVISION,
              "archivedConfigSha256": BASELINE_SHA, "identity": configs["stock-before"]["identity"],
              "phases": list(PHASES), "mountedPacket": str(args.mounted_packet),
              "profileDelaySecs": args.delay_secs, "profileDurationSecs": args.duration_secs,
              **({"profileWindowBasis": "agentx-profiling-phase", "nsysBinary": f"{PROFILE_ROOT}/nsys-phase"}
                 if phase_relative else {}),
              "nativeTransferObservations": mover is not None,
              **({"graphLaunchStreamMarkers": True} if graph_launch_streams else {}),
              "allocation": {"nodes": 12, "gpus": 48, "concurrency": 640}}
    return seal(args.output, configs, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "source", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--mounted-packet", type=PurePosixPath, required=True)
    parser.add_argument("--delay-secs", type=int, required=True)
    parser.add_argument("--duration-secs", type=int, required=True)
    parser.add_argument("--pythonpath-tail", default="", help="original in-image PYTHONPATH if it is nonempty")
    parser.add_argument("--mover", type=Path, help="pinned stock NIXL mover for transfer timing")
    parser.add_argument("--profile-window-plan", type=Path, help="checked worker-relative delay evidence")
    parser.add_argument("--kv-reader-symbols", type=Path, help="exact CUDA kernel symbols with pinned source attestations")
    parser.add_argument("--from-benchmark-phase", action="store_true", help="start the GPU capture relative to native AgentX profiling")
    parser.add_argument("--graph-launch-streams", action="store_true", help="mark host graph launches and collect CUDA event completion")
    args = parser.parse_args()
    print(json.dumps(prepare(args), sort_keys=True))


if __name__ == "__main__":
    main()
