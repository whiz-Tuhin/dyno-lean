"""Seal comparable GLM AgentX c640 control, host-trace and CUDA-profile recipes."""

import argparse
from copy import deepcopy
from decimal import Decimal
from hashlib import file_digest, sha256
import json
from pathlib import Path, PurePosixPath
import re
from shlex import join
import shutil

import yaml

from dynosim.capture import json_bytes
from .glm_agentx_first_content_capture import (
    DIRECTORY as FIRST_CONTENT_DIR, ENV as FIRST_CONTENT_ENV, TOKEN_IDS_ENV,
    OUTPUT_DIRECTORY, OUTPUT_ENV,
)
from .glm_agentx_send_capture import SENDS_DIR, SENDS_ENV
from .glm_c640_profile_window import check_profile_window
from .glm_nsys_prefill import attested_symbols
from .glm_phase_profile_control import NS, PHASE_LOG, seconds_ns
from .pin_glm_rubin_dataset import WORKLOAD
from .stage_glm_prefill_trace import (FIRST_TOKEN_ENV, RANK_TIMING_DIRECTORY, RANK_TIMING_ENV,
                                     RESPONSE_GATHER_ENV, REVISION, TRANSFER_ENV, stage)


BASELINE_SHA = "55fc37ce89f815f6b8d43fc89a3fe14e0069ca1a445a998244ab4b20b216fc99"
IMAGE_DIGEST = "sha256:fb77e228e154560a4d4c6b524585a00c9cb34c055f9bd357e483675ec4706ca4"
MODEL_REVISION = "e3b8f9f2fad29727dfa95e766c5cac18ea1414bf"
FRAMEWORKS = {"dynamo": "1.7.0.dev20261030", "tensorrt_llm": "1.4.0rc5.dev202612011737"}
PROFILE_ROOT = "/dyno-glm-c640"
PHASES = ("stock-before", "host-trace", "gpu-profile", "stock-after")
HOST_PHASES = ("stock-before", "host-trace", "stock-after")
CLIENT_BOOTSTRAP = "phase-client-bootstrap"
PHASE_ENV = "DYNO_LEAN_GLM_PHASE_LOG"
NATIVE_COMMAND = "bash /infmax-workspace/benchmarks/srt_agentic.sh"
FIRST_TOKEN_CHAIN_EVENT_LIMIT = 600_000
FIRST_TOKEN_GATHER_EVENT_LIMIT = 750_000
PREFILL_HOST_EVENT_LIMIT = 800_000
JOINT_PREFILL_HOST_EVENT_LIMIT = 1_000_000
ARM_TIME_LIMIT = "02:15:00"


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
            observe_reader_events=False, phase_relative=False, graph_launch_streams=False, capture_sends=False,
            capture_first_token=False, capture_first_content=False, capture_first_token_chain=False,
            matched_sidecars=False, full_prefill_host_capture=False, arm_time_limit=ARM_TIME_LIMIT,
            capture_output_parity=False, response_gather=False, rank_timing=False):
    by_phase = {phase: deepcopy(common) for phase in PHASES}
    if arm_time_limit is not None:
        for config in by_phase.values():
            config.setdefault("slurm", {})["time_limit"] = arm_time_limit
    for phase in ("host-trace", "gpu-profile"):
        config = by_phase[phase]
        config.setdefault("container_mounts", {})[str(mounted_packet)] = PROFILE_ROOT
        env = config["roles"]["prefill"]["env"]
        env.update(PYTHONPATH=f"{PROFILE_ROOT}/bootstrap" + (f":{pythonpath_tail}" if pythonpath_tail else ""),
                   DYNO_LEAN_GLM_PREFILL_TRACE="1", DYNO_LEAN_GLM_TRACE_SCOPE="glm-c640",
                   DYNO_LEAN_GLM_PREFILL_NVTX="1" if phase == "gpu-profile" else "0")
        if observe_transfers:
            env[TRANSFER_ENV] = "1"
        if full_prefill_host_capture and phase == "host-trace":
            env.update(DYNO_LEAN_GLM_PREFILL_STRIDE="1", DYNO_LEAN_GLM_PREFILL_EVENT_LIMIT=str(PREFILL_HOST_EVENT_LIMIT))
        if capture_first_token and phase == "host-trace":
            env[FIRST_TOKEN_ENV] = "1"
            decode_env = config["roles"]["decode"]["env"]
            previous = decode_env.get("PYTHONPATH", pythonpath_tail)
            decode_env.update(PYTHONPATH=f"{PROFILE_ROOT}/bootstrap" + (f":{previous}" if previous else ""),
                              DYNO_LEAN_GLM_TRACE_SCOPE="glm-c640", **{FIRST_TOKEN_ENV: "1"})
            if capture_first_token_chain:
                for role_env in (env, decode_env):
                    role_env.update(DYNO_LEAN_GLM_FIRST_TOKEN_STRIDE="1",
                                    DYNO_LEAN_GLM_FIRST_TOKEN_EVENT_LIMIT=str(FIRST_TOKEN_CHAIN_EVENT_LIMIT))
                if full_prefill_host_capture:
                    env["DYNO_LEAN_GLM_FIRST_TOKEN_EVENT_LIMIT"] = str(JOINT_PREFILL_HOST_EVENT_LIMIT)
                else:
                    env["DYNO_LEAN_GLM_PREFILL_TRACE"] = "0"
                if response_gather:
                    decode_env.update({RESPONSE_GATHER_ENV: "1",
                                       "DYNO_LEAN_GLM_FIRST_TOKEN_EVENT_LIMIT": str(FIRST_TOKEN_GATHER_EVENT_LIMIT)})
                if rank_timing:
                    decode_env[RANK_TIMING_ENV] = RANK_TIMING_DIRECTORY
    for phase, config in by_phase.items():
        if matched_sidecars:
            config.setdefault("container_mounts", {})[str(mounted_packet)] = PROFILE_ROOT
            arm = "candidate" if phase == "host-trace" else "stock"
            config["dynamo"]["sidecar_binary"] = f"{PROFILE_ROOT}/sidecars/{arm}"
        phase_clock = phase == "gpu-profile" and phase_relative
        first_content = capture_first_content and phase == "host-trace"
        trace_token_ids = capture_first_token_chain and phase == "host-trace"
        if capture_sends or phase_clock or first_content:
            config.setdefault("container_mounts", {})[str(mounted_packet)] = PROFILE_ROOT
            env = config["benchmark"]["env"]
            previous = env.get("PYTHONPATH")
            env["PYTHONPATH"] = f"{PROFILE_ROOT}/{CLIENT_BOOTSTRAP}" + (f":{previous}" if previous else "")
            if capture_sends or trace_token_ids:
                env[SENDS_ENV] = SENDS_DIR
            if first_content:
                env[FIRST_CONTENT_ENV] = FIRST_CONTENT_DIR
            if trace_token_ids:
                env[TOKEN_IDS_ENV] = "1"
            if phase_clock:
                env[PHASE_ENV] = PHASE_LOG
            if capture_output_parity:
                env[OUTPUT_ENV] = OUTPUT_DIRECTORY
    gpu = by_phase["gpu-profile"]
    if phase_relative:
        if gpu["benchmark"]["command"] != NATIVE_COMMAND:
            raise ValueError("the phase-relative wrapper expects the pinned native AgentX benchmark command")
        gpu["profiling"] = {"type": "none"}
        gpu.setdefault("observability", {}).update(enabled=True, nsys={"enabled": True,
            "capture_window": "measured_workload", "cpu_sampling": "none"})
        gpu["benchmark"]["command"] = join(["python3", "-B", "-S", f"{PROFILE_ROOT}/glm_phase_profile_control.py",
                                           "--offset-secs", str(delay), "--duration-secs", str(duration),
                                           "--", "bash", "/infmax-workspace/benchmarks/srt_agentic.sh"])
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


def checked_sidecar_pair(directory):
    receipt = (directory / "result.json").read_bytes()
    record = json.loads(receipt)
    binaries = record.get("binariesSha256", {})
    identifier = record.get("slurmJobId", "")
    if (record.get("kind") != "glm-openengine-arm64" or record.get("status") != "arm64_build_checked"
            or not re.fullmatch(r"[0-9]+", identifier) or set(binaries) != {"stock", "candidate"}
            or len(set(binaries.values())) != 2):
        raise ValueError("the capture needs a verified stock and candidate ARM64 sidecar build")
    for arm, digest in binaries.items():
        with (directory / arm).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"the {arm} sidecar differs from its build receipt")
    return {"buildJobId": identifier, "buildReceiptSha256": sha256(receipt).hexdigest(), "binariesSha256": binaries}


def seal_overlay_bootstrap(output):
    manifest_hash = sha256((output / "overlay/manifest.json").read_bytes()).hexdigest()
    bootstrap = output / "bootstrap"
    bootstrap.mkdir()
    module = Path(__file__).with_name("glm_prefill_bootstrap.py").read_text()
    module = module.replace("__DYNO_LEAN_MANIFEST_SHA256__", manifest_hash)
    compile(module, "sitecustomize.py", "exec")
    (bootstrap / "sitecustomize.py").write_text(module)


def seal(output, configs, record):
    seal_overlay_bootstrap(output)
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
    delay_ns = seconds_ns(args.delay_secs)
    if delay_ns < 0 or args.duration_secs <= 0:
        raise ValueError("the launch-relative profile window must have nonnegative delay and positive duration")
    mover = getattr(args, "mover", None)
    window_path = getattr(args, "profile_window_plan", None)
    phase_relative = getattr(args, "from_benchmark_phase", False)
    graph_launch_streams = getattr(args, "graph_launch_streams", False)
    capture_sends = getattr(args, "capture_sends", False)
    capture_output_parity = getattr(args, "capture_output_parity", False)
    capture_first_token_chain = getattr(args, "capture_first_token_chain", False)
    capture_first_token = getattr(args, "capture_first_token", False) or capture_first_token_chain
    full_prefill_host_capture = getattr(args, "full_prefill_host_capture", False)
    joint = full_prefill_host_capture and capture_first_token
    response_gather = joint and capture_first_token_chain
    if full_prefill_host_capture and mover is None:
        raise ValueError("full prefill host capture requires native transfer observations")
    if capture_output_parity and not (full_prefill_host_capture and capture_sends and phase_relative):
        raise ValueError("output parity requires a phase-relative full prefill packet with HTTP send capture")
    sidecar_directory = getattr(args, "first_token_sidecars", None)
    if sidecar_directory and not capture_first_token_chain:
        raise ValueError("the matched sidecar pair requires first-token chain capture")
    if joint and not (capture_first_token_chain and capture_output_parity and sidecar_directory):
        raise ValueError("joint host capture requires full token identity, exact-output controls and matched ARM64 sidecars")
    sidecar_pair = checked_sidecar_pair(sidecar_directory) if sidecar_directory else None
    if not phase_relative and delay_ns % NS:
        raise ValueError("fractional offsets require the benchmark phase clock")
    delay = format(Decimal(delay_ns) / NS, "f") if delay_ns % NS else delay_ns // NS
    if phase_relative and (window_path is not None or args.duration_secs > 240 or delay_ns + (args.duration_secs + 5) * NS > 3600 * NS):
        raise ValueError("phase-relative capture must fit inside measured traffic without a worker-launch window plan")
    if graph_launch_streams and (not phase_relative or mover is None):
        raise ValueError("graph launch-stream markers require the phase-relative profile with native transfer observations")
    window = json.loads(window_path.read_bytes()) if window_path else None
    if window is not None:
        check_profile_window(window, delay, args.duration_secs)
    baseline = read_baseline(args.baseline)
    catalog_path = getattr(args, "kv_reader_symbols", None)
    catalog = json.loads(catalog_path.read_bytes()) if catalog_path else None
    if catalog is not None:
        if mover is None:
            raise ValueError("KV-reader attribution requires stock transfer observations")
        attested_symbols(catalog, REVISION, baseline["identity"]["container"]["image"])
    configs = recipes(baseline, args.mounted_packet, delay, args.duration_secs, args.pythonpath_tail,
                      observe_transfers=mover is not None,
                      observe_reader_events=catalog is not None or graph_launch_streams,
                      phase_relative=phase_relative, graph_launch_streams=graph_launch_streams, capture_sends=capture_sends,
                      capture_first_token=capture_first_token, capture_first_content=capture_first_token,
                      capture_first_token_chain=capture_first_token_chain, matched_sidecars=sidecar_pair is not None,
                      full_prefill_host_capture=full_prefill_host_capture, capture_output_parity=capture_output_parity,
                      response_gather=response_gather, rank_timing=response_gather)
    args.output.mkdir(parents=True, exist_ok=False)
    if sidecar_pair:
        sidecars = args.output / "sidecars"
        sidecars.mkdir()
        for arm in sidecar_pair["binariesSha256"]:
            executable = sidecars / arm
            shutil.copyfile(sidecar_directory / arm, executable)
            executable.chmod(0o700)
        (sidecars / "result.json").write_bytes((sidecar_directory / "result.json").read_bytes())
        if checked_sidecar_pair(sidecars) != sidecar_pair:
            raise ValueError("the ARM64 build receipt or binaries changed during staging")
    stage(args.source, args.output / "overlay", mover=mover, graph_launch_streams=graph_launch_streams,
          first_token=capture_first_token)
    if window is not None:
        (args.output / "profile-window.json").write_bytes(json_bytes(window))
    if catalog is not None:
        (args.output / "kv-reader-symbols.json").write_bytes(json_bytes(catalog))
    if phase_relative or capture_sends or capture_first_token:
        parent = Path(__file__).resolve().parent
        phase_bootstrap = args.output / CLIENT_BOOTSTRAP
        phase_bootstrap.mkdir()
        recorder = parent / "glm_agentx_send_capture.py"
        (phase_bootstrap / recorder.name).write_bytes(recorder.read_bytes())
        if capture_first_token or capture_output_parity:
            observer = parent / "glm_agentx_first_content_capture.py"
            (phase_bootstrap / observer.name).write_bytes(observer.read_bytes())
        if capture_output_parity:
            workload_pin = parent / "pin_glm_rubin_dataset.py"
            (phase_bootstrap / workload_pin.name).write_bytes(workload_pin.read_bytes())
        (phase_bootstrap / "sitecustomize.py").write_text(f"""import os

http = os.environ.get({SENDS_ENV!r})
phase = os.environ.get({PHASE_ENV!r})
if destination := http or phase:
    try:
        from glm_agentx_send_capture import install
        install(destination, os.environ['SLURM_JOB_ID'], capture_http=bool(http), phase_mirror=phase if http else None)
    except Exception as error:
        raise SystemExit(f'Could not initialize sealed AgentX capture: {{error}}') from error
if first_content := os.environ.get({FIRST_CONTENT_ENV!r}):
    try:
        from glm_agentx_first_content_capture import install as install_first_content
        install_first_content(first_content, os.environ['SLURM_JOB_ID'],
                              annotate_tokens=os.environ.get({TOKEN_IDS_ENV!r}) == '1' and not os.environ.get({OUTPUT_ENV!r}))
    except Exception as error:
        raise SystemExit(f'Could not initialize sealed AgentX first-content capture: {{error}}') from error
if output_parity := os.environ.get({OUTPUT_ENV!r}):
    try:
        from pathlib import Path
        from glm_agentx_send_capture import append_journals
        from glm_agentx_first_content_capture import OUTPUT_KIND, install_output_parity
        from pin_glm_rubin_dataset import install_native
        install_native()
        directory = Path(output_parity)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        emit, _ = append_journals(os.environ['SLURM_JOB_ID'], directory, kind=OUTPUT_KIND)
        install_output_parity(emit)
    except Exception as error:
        raise SystemExit(f'Could not initialize sealed AgentX output parity capture: {{error}}') from error
""")
    if phase_relative:
        controller = parent / "glm_phase_profile_control.py"
        (args.output / controller.name).write_bytes(controller.read_bytes())
        wrapper = args.output / "nsys-phase"
        wrapper.write_bytes((parent / "ops/glm-c640-phase-nsys.sh").read_bytes())
        wrapper.chmod(0o755)
    record = {"schemaVersion": 1, "kind": "glm-c640-capture-packet", "sourceRevision": REVISION,
              "archivedConfigSha256": BASELINE_SHA, "identity": configs["stock-before"]["identity"],
              "phases": list(PHASES), "mountedPacket": str(args.mounted_packet),
              "armTimeLimit": ARM_TIME_LIMIT,
              "profileDelaySecs": delay, "profileDurationSecs": args.duration_secs,
              **({"profileWindowBasis": "agentx-profiling-phase", "nsysBinary": f"{PROFILE_ROOT}/nsys-phase"}
                 if phase_relative else {}),
              "nativeTransferObservations": mover is not None,
              **({"peerPairEligibilityObservations": True} if mover is not None else {}),
              **({"httpSendJournal": SENDS_DIR} if capture_sends else {}),
              **({"outputParityJournal": OUTPUT_DIRECTORY, "workload": WORKLOAD, "verifyOfferTiming": True}
                 if capture_output_parity else {}),
              **({"graphLaunchStreamMarkers": True} if graph_launch_streams else {}),
              **({"firstTokenTracePhase": "host-trace", "firstContentJournal": FIRST_CONTENT_DIR,
                  "firstTokenFormatterBoundary": True}
                 if capture_first_token else {}),
              **({"firstTokenChainCapture": {"httpSendJournal": SENDS_DIR, "completionTokenIds": True, "decodeSamplingStride": 1,
                                            "eventsPerProcess": (FIRST_TOKEN_GATHER_EVENT_LIMIT if response_gather else
                                                                 FIRST_TOKEN_CHAIN_EVENT_LIMIT)}}
                 if capture_first_token_chain else {}),
              **({"firstTokenResponseGather": True, "firstTokenTransferQueue": True, "firstTokenSelectiveFlush": True,
                  "firstTokenGatherOwnership": True, "firstTokenRankTiming": RANK_TIMING_DIRECTORY}
                 if response_gather else {}),
              **({"firstTokenSidecarPair": sidecar_pair} if sidecar_pair else {}),
              **({"fullPrefillHostCapture": {"stride": 1, "eventsPerProcess":
                                            JOINT_PREFILL_HOST_EVENT_LIMIT if joint else PREFILL_HOST_EVENT_LIMIT}}
                 if full_prefill_host_capture else {}),
              "allocation": {"nodes": 12, "gpus": 48, "concurrency": 640}}
    return seal(args.output, configs, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("baseline", "source", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--mounted-packet", type=PurePosixPath, required=True)
    parser.add_argument("--delay-secs", type=Decimal, required=True)
    parser.add_argument("--duration-secs", type=int, required=True)
    parser.add_argument("--pythonpath-tail", default="", help="original in-image PYTHONPATH if it is nonempty")
    parser.add_argument("--mover", type=Path, help="pinned stock NIXL mover for transfer timing")
    parser.add_argument("--profile-window-plan", type=Path, help="checked worker-relative delay evidence")
    parser.add_argument("--kv-reader-symbols", type=Path, help="exact CUDA kernel symbols with pinned source attestations")
    parser.add_argument("--from-benchmark-phase", action="store_true", help="start the GPU capture relative to native AgentX profiling")
    parser.add_argument("--graph-launch-streams", action="store_true", help="mark host graph launches and collect CUDA event completion")
    parser.add_argument("--capture-sends", action="store_true", help="record native HTTP sends in every benchmark stage")
    parser.add_argument("--capture-output-parity", action="store_true",
                        help="journal ordered completion token digests and terminal reasons in every arm")
    parser.add_argument("--capture-first-token", action="store_true", help="record first-token OpenEngine boundaries in the host trace")
    parser.add_argument("--capture-first-token-chain", action="store_true",
                        help="capture unsampled worker tokens, diagnostic client IDs and HTTP body digests in the host trace")
    parser.add_argument("--first-token-sidecars", type=Path,
                        help="verified ARM64 build receipt and both binaries for the trace and its stock controls")
    parser.add_argument("--full-prefill-host-capture", action="store_true",
                        help="record unsampled host prefill and native transfer events in the host-trace arm")
    args = parser.parse_args()
    print(json.dumps(prepare(args), sort_keys=True))


if __name__ == "__main__":
    main()
