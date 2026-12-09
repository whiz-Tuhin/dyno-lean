"""Rehearse the phase-relative profiler against SRT's pinned control protocol."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from subprocess import Popen, check_output
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time

from dynosim.capture import json_bytes
from .glm_phase_profile_control import SRT_CONTROL_SHA256, acknowledged_sessions, checked_window, control_capture


ROOT = Path(__file__).resolve().parents[1]
WRAPPER = ROOT / "experiments/ops/glm-c640-phase-nsys.sh"


def wrap_fixture(directory):
    fixture = directory / "nsys"
    fixture.write_text("#!/usr/bin/env python3\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    fixture.chmod(0o755)
    env = {**os.environ, "PATH": str(directory) + os.pathsep + os.environ["PATH"], "SLURM_JOB_ID": "501"}
    launch = ["launch", "--session-new=srtctl-fixture", "--trace=nvtx", "--show-output=true", "python3", "-m", "app"]

    def read(args, prefill):
        return json.loads(check_output(["bash", str(WRAPPER), *args], env={**env,
            "DYNO_LEAN_GLM_PREFILL_NVTX": str(int(prefill)), "DYNO_LEAN_GLM_PHASE_EVENT_TRACE": "1"}))

    cuda = read(launch, True)
    if not {"--trace=cuda,nvtx", "--cuda-graph-trace=node", "--cuda-event-trace=true"} <= set(cuda):
        raise ValueError("prefill did not enable CUDA, graph-node and event tracing")
    if read(launch, False) != launch or read(["stop", "--session=srtctl-fixture"], True) != ["stop", "--session=srtctl-fixture"]:
        raise ValueError("the wrapper changed a non-prefill launch or an interactive control command")
    return cuda[2:-4]


def qualify(path):
    if sha256(path.read_bytes()).hexdigest() != SRT_CONTROL_SHA256:
        raise ValueError("use the pinned SRT interactive controller")
    spec = spec_from_file_location("srt_window", path)
    srt = module_from_spec(spec)
    spec.loader.exec_module(srt)
    with TemporaryDirectory(prefix="glm-phase-profile-") as sandbox:
        directory = Path(sandbox)
        control, journals = directory / "control", directory / "journals"
        journals.mkdir()
        srt.write_json(control / "steps" / "prefill.json", {"ranks": 4})
        stopped = Event()

        def worker(rank):
            participant = f"prefill-{rank}"
            srt.write_json(control / "ready" / f"{participant}.json", {"ok": True, "session": f"srtctl-{participant}"})
            observed = {}
            for sequence, action in (("000001", "start"), ("000002", "stop")):
                request_path = control / "requests" / f"{sequence}.json"
                while not request_path.is_file():
                    if stopped.wait(0.01):
                        return observed
                if srt.read_json(request_path)["action"] != action:
                    raise ValueError("SRT published a different start/stop sequence")
                time.sleep(0.01 * (rank + 1))
                observed[action] = time.time_ns()
                srt.write_json(control / "acks" / sequence / f"{participant}.json", {"ok": True})
            return observed

        child_script = """from pathlib import Path
import json, sys, time
with Path(sys.argv[1]).open('w') as out:
    for phase in ('warmup', 'profiling'):
        out.write(json.dumps({'kind': 'agentx-phase-start', 'jobId': '501', 'phase': phase, 'originUnixNs': time.time_ns()}) + '\\n')
        out.flush()
        time.sleep(0.025)
time.sleep(5)
"""
        with ThreadPoolExecutor(max_workers=4) as workers, Popen([sys.executable, "-B", "-c", child_script,
                                                               str(journals / "bench.jsonl")]) as proc:
            futures = [workers.submit(worker, rank) for rank in range(4)]
            try:
                record = control_capture(proc, lambda action: srt.request(control, action, timeout=3), journals,
                                         "501", 250_000_000, 200_000_000)
                records = [future.result(timeout=3) for future in futures]
            finally:
                stopped.set()
                proc.terminate()
        record.update(participants=len(records), acknowledgedSessions=acknowledged_sessions(control))
        checked_window(record, "501", 250_000_000, 200_000_000)
        latest_start = max(row["start"] for row in records)
        earliest_stop = min(row["stop"] for row in records)
        if not latest_start <= record["startAcknowledgedUnixNs"] < record["stopRequestedUnixNs"] <= earliest_stop:
            raise ValueError("the reported common capture extends outside the simulated workers' actual interval")
        srt.finish(control, timeout=3)
        return {"scope": "pinned SRT start/stop acknowledgments with staggered CPU fixture workers and recorded phase timestamps",
                "participants": len(records), "offsetNs": 250_000_000, "durationNs": 200_000_000,
                "receipt": record, "measuredFixtureCommonCaptureNs": earliest_stop - latest_start,
                "cudaLaunchOptions": wrap_fixture(directory), "srtControllerSha256": SRT_CONTROL_SHA256}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--srt-controller", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.srt_controller)))
