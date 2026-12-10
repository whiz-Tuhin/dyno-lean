from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from dynosim.capture import json_bytes, sha256
from experiments.audit_glm_c640 import PROFILE, PROFILE_WINDOW
from experiments.check_glm_pair_witness import LEAN
from experiments.check_glm_prefill_observer_envelope import PHASES, qualify
from experiments.glm_agentx_send_capture import JOURNAL_DIR, KIND, PHASE_KIND, SENDS_DIR
from experiments.prepare_glm_c640_capture import BASELINE_SHA
from experiments.prepare_glm_c640_overlap import REFERENCE_STACK


def fixture(root, packet=None):
    model = "nvidia/GLM-5.3-NVFP4"
    image = "pinned-image"
    if packet is None:
        packet = root / "packet"
        packet.mkdir()
        files = {}
        for phase in PHASES:
            source = phase.encode()
            name = phase + ".yaml"
            (packet / name).write_bytes(source)
            files[name] = sha256(source)
        (packet / "packet.json").write_bytes(json_bytes({"kind": "glm-c640-capture-packet",
            "archivedConfigSha256": BASELINE_SHA, "fullPrefillHostCapture": {"stride": 1}, "httpSendJournal": SENDS_DIR,
            "fileSha256": files, "identity": {"model": {"repo": model}, "container": {"image": image}},
            "allocation": {"nodes": 12, "gpus": 48, "concurrency": 640}}))
    else:
        runtime = json.loads((packet / "packet.json").read_bytes())["identity"]
        model, image = runtime["model"]["repo"], runtime["container"]["image"]

    def arm(phase, ttft, *, changed_body=False, nodes="fixture-nodes"):
        index = PHASES.index(phase)
        directory = root / phase
        journals = directory / JOURNAL_DIR
        journals.mkdir(parents=True, exist_ok=True)
        job = str(500 + index)
        start = 1_700_000_000 + index * 20
        native = {"versions": dict(zip(("inferencex_sha", "srt_slurm_sha", "agentx_harness"), REFERENCE_STACK.values())),
                  "slurm_job_id": job, "outcome": "success", "conc": 640, "topology": {"node_count": 12},
                  "image": image, "model": model, "nodes": nodes, "cluster": "gb300-nv", "recipe_fingerprint": phase,
                  "slurm_started_at": datetime.fromtimestamp(start, timezone.utc).isoformat(),
                  "slurm_ended_at": datetime.fromtimestamp(start + 15, timezone.utc).isoformat()}
        benchmark = {"conc": 640, "num_gpus": 48, "recipe_fingerprint": phase, "dataset": "fixture",
                     "request_accounting": {"records_warmup_dropped": 1, "records_profiled": 2, "records_total": 3,
                                            "records_error_dropped": 0}}
        for name, value in (("job", native), ("benchmark", benchmark)):
            (directory / (name + ".json")).write_bytes(json_bytes(value))
        ns = 10**9
        origins = {"warmup": (start + 1) * ns, "profiling": (start + 3) * ns}
        sends = [{"kind": PHASE_KIND, "jobId": job, "phase": key, "originUnixNs": value} for key, value in origins.items()]
        rows = []
        for i, section in enumerate(("warmup", "profiling", "profiling")):
            request = f"{job}/{i}"
            begins = origins[section] + i + 10
            # Two measured offers deliberately reuse the same conversation and turn with different bodies.
            body = "changed" if changed_body and i == 2 else str(i)
            sends.append({"kind": KIND, "jobId": job, "requestId": request, "sentUnixNs": begins + 1,
                          "bodySha256": sha256(body.encode())})
            rows.append({"metadata": {"x_request_id": request, "benchmark_phase": section, "conversation_id": "fixture",
                                      "turn_index": 0, "request_start_ns": begins, "was_cancelled": False,
                                      "context_overflow_skip": False}, "metrics": {
                             "time_to_first_token": {"value": ttft, "unit": "ms"},
                             "output_token_count": {"value": 3, "unit": "tokens"},
                             "decode_duration": {"value": 20, "unit": "ms"}}})
        if phase == "host-trace":
            sends.reverse()
            rows.reverse()
        (journals / "sends.jsonl").write_text("\n".join(json.dumps(row) for row in sends))
        with ZipFile(directory / "client.zip", "w") as archive:
            archive.writestr(PROFILE, "\n".join(json.dumps(row) for row in rows))
            archive.writestr(PROFILE_WINDOW, json_bytes({"benchmark_start_time_unix": start + 3,
                "benchmark_end_time_unix": start + 10, "completed": 2, "max_concurrency": 640}))

    arm("stock-before", 500)
    arm("stock-after", 510)
    return packet, arm


@unittest.skipUnless(LEAN.is_file(), "build the Lean CLI first")
class PrefillObserverEnvelopeTest(unittest.TestCase):
    def test_matched_repeats_report_overhead_and_detect_changed_bodies_and_nodes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            packet, arm = fixture(root)
            arm("host-trace", 505)
            stable = qualify(packet, root)["leanVerdict"]
            self.assertEqual(stable["details"]["classification"], "within_stock_repeat_range")
            arm("host-trace", 550)
            overhead = qualify(packet, root)["leanVerdict"]["details"]
            self.assertEqual(overhead["classification"], "outside_stock_repeat_range")
            self.assertEqual(overhead["metricsOutsideStockRange"], ["TTFT"])
            arm("host-trace", 550, changed_body=True)
            changed = qualify(packet, root)["leanVerdict"]["details"]
            self.assertEqual(changed["classification"], "workload_changed")
            self.assertEqual(changed["metricsOutsideStockRange"], [])
            arm("host-trace", 505, nodes="other-nodes")
            self.assertEqual(qualify(packet, root)["leanVerdict"]["reason"], "invalid_prefill_observer_controls")
