"""Seal the lite observer in fresh copies of the measured GB300 readiness packet."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes, sha256
from .prepare_cohort_readiness import SOURCE_STAGES, copy_source
from .vllm_cohort_readiness import EARLY_CORE_SHA256, READY_SCHEDULER_OVERLAY_SHA256
from .vllm_cohort_readiness_lite import FORMAT
from .vllm_nixl_receive_probe import patch_source


HERE = Path(__file__).resolve().parent
MEASURED_STAGES = {
    "abba": "21ff02a60ef46f15949df6fc4d1b235441c1f62595473c99eb0fd8f2f4e74724",
    "baab": "f8fc202ca8e2e6316d61810cb4d39a4bbecedd49eedbef081403dc27d5ec420c",
}


def instrument_core(path):
    raw = path.read_bytes()
    if sha256(raw) != EARLY_CORE_SHA256:
        raise ValueError("EngineCore differs from the measured shuffled packet")
    imports = "import vllm.envs as envs"
    converted = "        if req.use_structured_output:\n"
    return patch_source(raw.decode(), (
        (imports, "from experiments import vllm_cohort_readiness_lite as _lite_cohort_trace\n" + imports),
        (converted, "        if _lite_cohort_trace.enabled:\n"
                    "            _lite_cohort_trace.trace.register(req, request.external_req_id)\n" + converted),
    ), path.name)


def instrument_scheduler(path):
    raw = path.read_bytes()
    if sha256(raw) != READY_SCHEDULER_OVERLAY_SHA256:
        raise ValueError("ready scheduler differs from the measured shuffled packet")
    imports = "from experiments import vllm_length_batch as _dyno_length_batch"
    received = "                self.finished_recving_kv_req_ids.add(req_id)\n"
    waiting = "                if not load_kv_async and not _dyno_length_batch.allows_admission(request, self):\n"
    final = "        _dyno_length_batch.record(self, num_scheduled_tokens)\n"
    return patch_source(raw.decode(), (
        (imports, "from experiments import vllm_cohort_readiness_lite as _lite_cohort_trace\n" + imports),
        (received, received + "                if _lite_cohort_trace.enabled:\n"
                   "                    _lite_cohort_trace.trace.receive(req, self.current_step,\n"
                   "                        req_id not in self.failed_recving_kv_req_ids\n"
                   "                        and req_id not in (kv_connector_output.failed_recving or ()))\n"),
        (waiting, "                if _lite_cohort_trace.enabled and not load_kv_async:\n"
                  "                    _lite_cohort_trace.trace.waiting_eligible(request, self.current_step)\n" + waiting),
        (final, "        if _lite_cohort_trace.enabled and scheduled_new_reqs:\n"
                "            _lite_cohort_trace.trace.commit_new(self, scheduled_new_reqs, num_scheduled_tokens)\n" + final),
    ), path.name)


def prepare_one(original, measured, output, order):
    if sha256((original / "inputs.sha256").read_bytes()) != SOURCE_STAGES[order]:
        raise ValueError("original stage is outside the sealed shuffled workload")
    copy_source(measured, output, MEASURED_STAGES[order])
    plan_path = output / "plan.json"
    plan = json.loads(plan_path.read_bytes())
    diagnostic = plan["cohortReadinessDiagnostic"]
    if (diagnostic["sourceManifestSha256"] != SOURCE_STAGES[order] or diagnostic["eligibleVisits"] is not False
            or diagnostic["sourceRequestsSha256"] != sha256(json_bytes(plan["requests"]))):
        raise ValueError("measured stage differs from the sealed ready-policy observation")
    diagnostic.update(traceFormat=FORMAT, previousObservationManifestSha256=MEASURED_STAGES[order])
    core = instrument_core(original / "core.py")
    scheduler = instrument_scheduler(original / "graph_scheduler.py")
    (output / "core.py").write_bytes(core)
    (output / "graph_scheduler.py").write_bytes(scheduler)
    plan["earlyReceiveCoreSha256"] = sha256(core)
    plan["decodeGraphCohortSchedulerSha256"] = sha256(scheduler)

    runner = output / "runner" / "experiments"
    shutil.copyfile(HERE / "vllm_cohort_readiness_lite.py", runner / "vllm_cohort_readiness_lite.py")
    (runner / "vllm_cohort_readiness.py").unlink()
    length_batch = runner / "vllm_length_batch.py"
    length_batch.write_bytes(patch_source(length_batch.read_text(), (
        ("        from .vllm_cohort_readiness import trace\n", "        from .vllm_cohort_readiness_lite import trace\n"),
    ), length_batch.name))
    plan_path.write_bytes(json_bytes(plan))
    subprocess.run([sys.executable, "-B", "-c", "from pathlib import Path; import sys; "
                    "from experiments.live_engine_codesign import load_plan; load_plan(Path(sys.argv[1]))",
                    str(plan_path.resolve())], cwd=runner.parent, check=True)
    files = sorted(path for path in output.rglob("*") if path.is_file())
    (output / "inputs.sha256").write_text("".join(f"{sha256(path.read_bytes())}  {path.relative_to(output)}\n"
                                               for path in files))
    return diagnostic["sourceRequestsSha256"]


def prepare(original, measured, out):
    if out.exists():
        raise ValueError("expected a fresh private output directory")
    with TemporaryDirectory(dir=out.parent) as temporary:
        packet = Path(temporary) / "packet"
        hashes = [prepare_one(original / order, measured / order, packet / order, order) for order in MEASURED_STAGES]
        if len(set(hashes)) != 1:
            raise ValueError("lite orders do not share the same sealed offer ledger")
        packet.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "measured", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(args.original, args.measured, args.out)
