"""Stage observation-only probe on/off crossover copies of the checked shuffled plan."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .vllm_cohort_readiness import ENV, VISITS_ENV, instrument_core, instrument_scheduler
from .vllm_nixl_receive_probe import patch_source


HERE = Path(__file__).resolve().parent
SOURCE_STAGES = {
    "abba": "38caca4e92ade67d0c88d76fbf038fa0243496b3b6530232adb91bc59265912e",
    "baab": "8e0756e9076eb9dabcdf3d0c3bae2de48d0848ce5510bf33ee77f6bc67e1e955",
}


def copy_source(source, destination, expected):
    raw = (source / "inputs.sha256").read_bytes()
    if sha256(raw) != expected:
        raise ValueError("expected the original checked shuffled-stage manifest")
    for line in raw.decode().splitlines():
        digest, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("the source manifest names a file outside the packet")
        payload = (source / relative).read_bytes()
        if sha256(payload) != digest:
            raise ValueError(f"the source file {relative} differs from the checked packet")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def prepare_one(source, out, expected, visits):
    copy_source(source, out, expected)
    runner = out / "runner" / "experiments"
    plan_path = out / "plan.json"
    plan_raw = plan_path.read_bytes()
    plan = json.loads(plan_raw)
    if (plan["decodeGraphReadyLengthBatches"] is not True or plan["decodeGraphWithoutEarlyReceive"] is not True
            or len(plan["requests"]) != 240 or plan["earlyReceiveLoadRps"] != 24):
        raise ValueError("source is outside the checked mixed-context ready crossover")
    selected = [row["id"] for row in plan["requests"][8:]]
    plan["cohortReadinessDiagnostic"] = {
        "kind": "fixed-mixed-context-readiness-observation", "sourceManifestSha256": expected,
        "sourcePlanSha256": sha256(plan_raw), "sourceRequestsSha256": sha256(json_bytes(plan["requests"])),
        "selectedOffers": selected, "eligibleVisits": visits,
    }
    plan["engineBaseline"] = plan["engineCandidate"]

    core = instrument_core(out / "core.py")
    (out / "core.py").write_bytes(core)
    plan["earlyReceiveCoreSha256"] = sha256(core)
    scheduler = instrument_scheduler(out / "graph_scheduler.py")
    (out / "graph_scheduler.py").write_bytes(scheduler)
    plan["decodeGraphCohortSchedulerSha256"] = sha256(scheduler)
    for name in ("vllm_cohort_readiness.py", "vllm_length_batch.py"):
        shutil.copyfile(HERE / name, runner / name)

    live = runner / "live_engine_codesign.py"
    factor = '        return "ready" if arm in PROBE_ON_ARMS else "strict"\n'
    recorded = '            "tokenSha256": sha256(json_bytes(output)) if output else None,\n'
    stream_metadata = '**({"requestBodySha256": sha256(body), "tokenChunks": chunks, "streamUsage": final_usage}'
    live.write_bytes(patch_source(live.read_text(), (
        (factor, '        return "ready"\n'),
        (recorded, recorded + '            "requestBodySha256": sha256(body),\n'),
        (stream_metadata, '**({"tokenChunks": chunks, "streamUsage": final_usage}'),
    ), live.name))
    launch = runner / "gb300_engine_codesign.py"
    env = '                engine_env.pop("DYNO_LEAN_TOKEN_PRODUCTION_FILE", None)\n'
    decode = '                    if early_receive and role == "decode":\n'
    launch.write_bytes(patch_source(launch.read_text(), (
        (env, env + f'                engine_env.pop("{ENV}", None)\n'
                    f'                engine_env.pop("{VISITS_ENV}", None)\n'),
        (decode, decode + '                        if ("cohortReadinessDiagnostic" in plan\n'
                          '                                and arm in PROBE_ON_ARMS and args.output.name != "calibration"):\n'
                          f'                            engine_env["{ENV}"] = "1"\n'
                          '                            if plan["cohortReadinessDiagnostic"]["eligibleVisits"]:\n'
                          f'                                engine_env["{VISITS_ENV}"] = "1"\n'),
    ), launch.name))
    plan_path.write_bytes(json_bytes(plan))
    subprocess.run([sys.executable, "-B", "-c", "from pathlib import Path; import sys; "
                    "from experiments.live_engine_codesign import load_plan; load_plan(Path(sys.argv[1]))",
                    str(plan_path.resolve())], cwd=runner.parent, check=True)
    files = sorted(path for path in out.rglob("*") if path.is_file())
    (out / "inputs.sha256").write_text("".join(f"{sha256(path.read_bytes())}  {path.relative_to(out)}\n" for path in files))
    return plan["cohortReadinessDiagnostic"]["sourceRequestsSha256"]


def prepare(source, out, visits=False):
    if out.exists():
        raise ValueError("expected an unused private output directory")
    with TemporaryDirectory(dir=out.parent) as temporary:
        packet = Path(temporary) / "packet"
        results = [prepare_one(source / order, packet / order, digest, visits) for order, digest in SOURCE_STAGES.items()]
        if len(set(results)) != 1:
            raise ValueError("source orders do not share the same sealed offer identities, bodies, references and arrivals")
        packet.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--visits", action="store_true")
    args = parser.parse_args()
    prepare(args.source, args.out, args.visits)
