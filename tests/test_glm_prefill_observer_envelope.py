from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from dynosim.capture import json_bytes, sha256
from experiments.audit_glm_c640 import PROFILE, PROFILE_WINDOW, check
from experiments.check_glm_pair_witness import LEAN
from experiments.check_glm_c640_prefill_attribution import match_profile_observer
from experiments.check_glm_prefill_observer_envelope import CLIENT_LOG, COMMAND, PHASES, PROFILE_PHASES, qualify
from experiments.glm_agentx_first_content_capture import OUTPUT_DIRECTORY, OUTPUT_JOURNAL, OUTPUT_KIND, CompletionDigest
from experiments.glm_agentx_send_capture import JOURNAL_DIR, KIND, PHASE_KIND, SENDS_DIR
from experiments.glm_c640_observer_launch import DIRECTIVES, advance_host_bracket, launch_plan, phase_name, submit_once
from experiments.pin_glm_rubin_dataset import MARKER, WORKLOAD
from experiments.prepare_glm_c640_capture import ARM_TIME_LIMIT, BASELINE_SHA, seal_overlay_bootstrap
from experiments.prepare_glm_c640_overlap import REFERENCE_STACK


def fixture(root, packet=None, *, output_parity=False):
    model = "nvidia/GLM-5.3-NVFP4"
    image = "pinned-image"
    if packet is None:
        packet = root / "packet"
        packet.mkdir()
        files = {}
        for phase in PROFILE_PHASES if output_parity else PHASES:
            source = phase.encode()
            name = phase + ".yaml"
            (packet / name).write_bytes(source)
            files[name] = sha256(source)
        (packet / "packet.json").write_bytes(json_bytes({"kind": "glm-c640-capture-packet",
            "archivedConfigSha256": BASELINE_SHA, "fullPrefillHostCapture": {"stride": 1}, "httpSendJournal": SENDS_DIR,
            **({"outputParityJournal": OUTPUT_DIRECTORY, "workload": WORKLOAD} if output_parity else {}),
            "fileSha256": files, "identity": {"model": {"repo": model}, "container": {"image": image}},
            "allocation": {"nodes": 12, "gpus": 48, "concurrency": 640}}))
    else:
        runtime = json.loads((packet / "packet.json").read_bytes())["identity"]
        model, image = runtime["model"]["repo"], runtime["container"]["image"]
        output_parity = json.loads((packet / "packet.json").read_bytes()).get("outputParityJournal") == OUTPUT_DIRECTORY
    phases = PROFILE_PHASES if output_parity else PHASES

    def arm(phase, ttft, *, changed_body=False, nodes="fixture-nodes", changed_token=False, changed_stop=False,
            workload_marker=None, omit_workload_marker=False, arrival_shift_ns=0):
        index = phases.index(phase)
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
        dataset = {"hf_dataset_name": WORKLOAD["dataset"], "hf_split": "train"} if output_parity else "fixture"
        benchmark = {"conc": 640, "num_gpus": 48, "recipe_fingerprint": phase, "dataset": dataset,
                     "request_accounting": {"records_warmup_dropped": 1, "records_profiled": 2, "records_total": 3,
                                            "records_error_dropped": 0}}
        for name, value in (("job", native), ("benchmark", benchmark)):
            (directory / (name + ".json")).write_bytes(json_bytes(value))
        ns = 10**9
        origins = {"warmup": (start + 1) * ns, "profiling": (start + 3) * ns}
        sends = [{"kind": PHASE_KIND, "jobId": job, "phase": key, "originUnixNs": value} for key, value in origins.items()]
        rows = []
        completions = []
        for i, section in enumerate(("warmup", "profiling", "profiling")):
            request = f"{job}/{i}"
            begins = origins[section] + i + 10 + (arrival_shift_ns if i == 2 else 0)
            # Two measured offers deliberately reuse the same conversation and turn with different bodies.
            body = "changed" if changed_body and i == 2 else str(i)
            sends.append({"kind": KIND, "jobId": job, "requestId": request, "sentUnixNs": begins + 1,
                          "bodySha256": sha256(body.encode())})
            rows.append({"metadata": {"x_request_id": request, "benchmark_phase": section, "conversation_id": "fixture",
                                      "turn_index": 0, "request_start_ns": begins, "was_cancelled": False,
                                      "context_overflow_skip": False}, "metrics": {
                             "time_to_first_token": {"value": ttft, "unit": "ms"},
                             "output_token_count": {"value": 3, "unit": "tokens"},
                             "usage_completion_tokens": {"value": 3, "unit": "tokens"},
                             "decode_duration": {"value": 20, "unit": "ms"}}})
            completions.append({"kind": OUTPUT_KIND, "jobId": job, "requestId": request, "result": {
                "completionTokenCount": 3,
                "completionTokenSha256": sha256(("changed-output" if changed_token and i == 2 else str(i)).encode()),
                "finishReason": "length" if changed_stop and i == 2 else "stop",
            }})
        if phase == "host-trace":
            sends.reverse()
            rows.reverse()
        (journals / "sends.jsonl").write_text("\n".join(json.dumps(row) for row in sends))
        if output_parity:
            outputs = directory / OUTPUT_JOURNAL
            outputs.mkdir(exist_ok=True)
            (outputs / "outputs.jsonl").write_text("\n".join(json.dumps(row) for row in completions))
        with ZipFile(directory / "client.zip", "w") as archive:
            archive.writestr(PROFILE, "\n".join(json.dumps(row) for row in rows))
            archive.writestr(PROFILE_WINDOW, json_bytes({"benchmark_start_time_unix": start + 3,
                "benchmark_end_time_unix": start + 10, "completed": 2, "max_concurrency": 640}))
            if output_parity and not omit_workload_marker:
                observed = {"slurmJobId": job, **WORKLOAD, **(workload_marker or {})}
                archive.writestr(CLIENT_LOG, "client ready\n" + MARKER + json.dumps(observed) + "\n")

    arm("stock-before", 500)
    arm("stock-after", 510)
    return packet, arm


@unittest.skipUnless(LEAN.is_file(), "build the Lean CLI first")
class PrefillObserverEnvelopeTest(unittest.TestCase):
    def test_equal_bodies_and_metrics_cannot_hide_changed_offer_timing(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            packet, arm = fixture(root, output_parity=True)
            manifest = packet / "packet.json"
            manifest.write_bytes(json_bytes({**json.loads(manifest.read_bytes()), "verifyOfferTiming": True}))
            arm("stock-after", 510, arrival_shift_ns=20_000_000)
            arm("host-trace", 505, arrival_shift_ns=10_000_000)
            arm("gpu-profile", 506, arrival_shift_ns=15_000_000)
            stable = qualify(packet, root)
            self.assertEqual(stable["leanVerdict"]["status"], "accepted")
            self.assertTrue(all("arrivalOffsetsSha256" in row and "arrivalOffsets" not in row for row in stable["arms"]))
            profiled = stable["leanVerdict"]["details"]["offerTiming"]["profiling"]
            self.assertEqual(profiled["stockRepeatDifference"]["p99Ns"], 20_000_000)
            self.assertEqual(profiled["comparisons"][1]["stockAfterDifference"]["p99Ns"], 5_000_000)

            arm("gpu-profile", 506, arrival_shift_ns=50_000_000)
            changed = qualify(packet, root)
            verdict = changed["leanVerdict"]
            self.assertEqual(verdict["status"], "inconclusive")
            self.assertEqual(verdict["details"]["classification"], "offer_timing_outside_stock_repeat")
            self.assertTrue(verdict["details"]["workloadBodiesMatched"])
            self.assertEqual(verdict["details"]["gpuProfileMetricsOutsideStockRange"], [])

    def test_bootstrap_is_sealed_to_the_prepared_overlay(self):
        with TemporaryDirectory() as scratch:
            packet = Path(scratch)
            helper = packet / "overlay/tensorrt_llm/dyno_lean_glm_prefill.py"
            helper.parent.mkdir(parents=True)
            helper.write_text("qualified = True\n")
            manifest = packet / "overlay/manifest.json"
            manifest.write_bytes(json_bytes({"overlaySha256": {
                helper.relative_to(packet / "overlay").as_posix(): sha256(helper.read_bytes())}}))
            seal_overlay_bootstrap(packet)
            env = {**os.environ, "PYTHONPATH": str(packet / "bootstrap"), "DYNO_LEAN_GLM_FIRST_TOKEN": "1"}
            command = [sys.executable, "-B", "-c", "import sitecustomize as s; s.Overlay().find_spec(s.MARKERS)"]
            self.assertEqual(subprocess.run(command, env=env, capture_output=True, timeout=10).returncode, 0)
            manifest.write_bytes(manifest.read_bytes() + b"\n")
            rejected = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("the overlay manifest differs from the capture packet", rejected.stderr)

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

    def test_gpu_profile_requires_matching_outputs_and_stays_inside_both_stock_controls(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            packet, arm = fixture(root, output_parity=True)
            arm("host-trace", 505)
            arm("gpu-profile", 506)
            receipt = qualify(packet, root)
            verdict = receipt["leanVerdict"]
            self.assertEqual(verdict["status"], "accepted")
            self.assertTrue(verdict["details"]["exactOutputsMatched"])
            self.assertTrue(verdict["details"]["workloadSourceMatched"])
            profile = receipt["arms"][2]
            self.assertEqual(match_profile_observer(receipt, profile["jobId"], profile["inputSha256"],
                                                    profile["sendReceiptSha256"])["status"], "accepted")
            for evidence in (receipt["arms"][0], {**profile, "sendReceiptSha256": "different"}):
                self.assertEqual(match_profile_observer(
                    receipt, evidence["jobId"], evidence["inputSha256"], evidence["sendReceiptSha256"]
                )["reason"], "observer_evidence_for_a_different_profile")

            cases = ((540, {}, "outside_stock_repeat_range"),
                     (506, {"changed_body": True}, "workload_changed"),
                     (506, {"changed_token": True}, "outputs_changed_or_missing"),
                     (506, {"changed_stop": True}, "outputs_changed_or_missing"))
            for ttft, edits, classification in cases:
                with self.subTest(classification=classification, edits=edits):
                    arm("gpu-profile", ttft, **edits)
                    result = qualify(packet, root)["leanVerdict"]
                    self.assertEqual(result["status"], "inconclusive")
                    self.assertEqual(result["details"]["classification"], classification)
            arm("gpu-profile", 506)
            (root / "gpu-profile" / OUTPUT_JOURNAL / "outputs.jsonl").unlink()
            self.assertEqual(qualify(packet, root)["leanVerdict"]["details"]["classification"],
                             "outputs_changed_or_missing")

    def test_four_arm_verdict_requires_native_workload_pin_from_each_job(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            packet, arm = fixture(root, output_parity=True)
            arm("host-trace", 505)
            arm("gpu-profile", 506)
            receipt = qualify(packet, root)
            receipt["arms"][2].pop("workloadSourceSha256")
            verdict = check(LEAN, receipt, ("inconclusive",), command=COMMAND)
            self.assertEqual(verdict["details"]["classification"], "workload_source_changed_or_missing")
            for marker in ({"traceSha256": "a" * 64}, {"slurmJobId": "500"}):
                with self.subTest(marker=marker):
                    arm("gpu-profile", 506, workload_marker=marker)
                    with self.assertRaisesRegex(ValueError, "different AgentX workload or job"):
                        qualify(packet, root)
            arm("gpu-profile", 506, omit_workload_marker=True)
            with self.assertRaisesRegex(ValueError, "missing its pinned dataset or native AgentX client log"):
                qualify(packet, root)

    def test_host_ceiling_requires_exact_outputs_and_its_own_controls_without_a_gpu_run(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            packet, arm = fixture(root, output_parity=True)
            arm("host-trace", 505)
            receipt = qualify(packet, root, host_only=True)
            self.assertTrue(receipt["requireExactOutputs"])
            self.assertEqual(receipt["leanVerdict"]["status"], "accepted")
            self.assertTrue(receipt["leanVerdict"]["details"]["exactOutputsMatched"])
            host = receipt["arms"][1]
            self.assertEqual(match_profile_observer(receipt, host["jobId"], host["inputSha256"],
                                                    host["sendReceiptSha256"], phase="host-trace")["status"], "accepted")
            self.assertEqual(match_profile_observer(receipt, host["jobId"], host["inputSha256"],
                                                    "different", phase="host-trace")["status"], "inconclusive")

            for ttft, edits, expected in ((505, {"changed_token": True}, "outputs_changed_or_missing"),
                                          (530, {}, "outside_stock_repeat_range")):
                with self.subTest(expected=expected):
                    arm("host-trace", ttft, **edits)
                    verdict = qualify(packet, root, host_only=True)["leanVerdict"]
                    self.assertEqual(verdict["status"], "inconclusive")
                    self.assertEqual(verdict["details"]["classification"], expected)

    def test_output_fingerprint_is_chunk_independent_and_requires_terminal_reason(self):
        def frame(ids=None, finish=None):
            data = {"object": "chat.completion.chunk", "choices": [{"index": 0, "finish_reason": finish}]}
            if ids is not None:
                data["nvext"] = {"completion_token_ids": ids}
            return data

        def completion_digest(frames):
            digest = CompletionDigest()
            for chunk in frames:
                digest.add(chunk)
            return digest.result()

        split = completion_digest([frame([10]), frame([20, 30]), frame(finish="stop")])
        packed = completion_digest([frame([10, 20, 30], finish="stop")])
        self.assertEqual(split, packed)
        self.assertEqual(split["completionTokenCount"], 3)
        self.assertNotEqual(split, completion_digest([frame([10, 30, 20], finish="stop")]))
        self.assertNotEqual(split, completion_digest([frame([10, 20, 30], finish="length")]))
        self.assertIsNone(completion_digest([frame([10, 20, 30])]))


class ObserverLaunchTest(unittest.TestCase):
    def make_renders(self, root):
        packet, _ = fixture(root, output_parity=True)
        raw = packet / "packet.json"
        manifest = json.loads(raw.read_bytes())
        raw.write_bytes(json_bytes({**manifest, "phases": list(PROFILE_PHASES), "armTimeLimit": ARM_TIME_LIMIT}))
        rendered = root / "rendered"
        for phase in PROFILE_PHASES:
            stage = rendered / phase
            stage.mkdir(parents=True)
            script = stage / "sbatch_script.sh"
            script.write_text("\n".join(f"#SBATCH --{flag}={value}" for flag, value in DIRECTIVES.items()))
            (stage / "config.yaml").write_bytes((packet / f"{phase}.yaml").read_bytes())
            (stage / "render.json").write_bytes(json_bytes({"total_nodes": 12, "heterogeneous": False,
                                                          "script": str(script)}))
        return packet, rendered

    def test_continuation_pins_completed_hosts_and_reuses_submission_receipt(self):
        with TemporaryDirectory() as directory:
            packet, rendered = self.make_renders(Path(directory))

            stock = launch_plan(packet, rendered, "stock-before", "fixture_account")
            self.assertIsNone(stock["hosts"])
            name = phase_name(stock["packetSha256"], "stock-before")
            hosts = [f"fixture-{index:02}" for index in range(12)]
            completed = f"900|{name}|COMPLETED|0:0|fixture-[00-11]|12\n"

            def read_allocation(command):
                if command[0] == "sacct":
                    return completed
                self.assertEqual(command, ["scontrol", "show", "hostnames", "fixture-[00-11]"])
                return "\n".join(reversed(hosts))

            trace = launch_plan(packet, rendered, "host-trace", "fixture_account", "900", run=read_allocation)
            for command in (trace["preflight"], trace["submit"]):
                self.assertIn("--nodelist=" + ",".join(hosts), command)
            self.assertEqual(trace["hosts"], hosts)
            host_completed = completed.replace(name, phase_name(stock["packetSha256"], "host-trace"))
            def read_host(command):
                return host_completed if command[0] == "sacct" else read_allocation(command)

            host_after = launch_plan(packet, rendered, "stock-after", "fixture_account", "900", run=read_host,
                                     host_only=True)
            self.assertEqual(host_after["hosts"], hosts)
            with self.assertRaisesRegex(ValueError, "completed matching Slurm job"):
                launch_plan(packet, rendered, "stock-after", "fixture_account", "900", run=read_host)
            with self.assertRaisesRegex(ValueError, "completed matching Slurm job"):
                launch_plan(packet, rendered, "gpu-profile", "fixture_account", "900", run=read_allocation)
            for bad in (completed.replace("COMPLETED|0:0", "FAILED|1:0"), completed.replace("|12", "|10")):
                with self.assertRaisesRegex(ValueError, "completed matching Slurm job"):
                    launch_plan(packet, rendered, "host-trace", "fixture_account", "900", run=lambda _: bad)

            calls = []

            def scheduler(command):
                calls.append(command)
                return "901;fixture-cluster\n" if "--parsable" in command else "preflight passed"

            receipt = rendered / "host-trace/submission.json"
            self.assertEqual(submit_once(trace, receipt, run=scheduler)["acceptedJob"], "901")
            self.assertEqual(submit_once(trace, receipt, run=scheduler)["acceptedJob"], "901")
            self.assertEqual(calls, [trace["preflight"], trace["submit"]])
            conflict = rendered / "stock-before/submission.json"
            with self.assertRaisesRegex(ValueError, "no numeric ID"):
                submit_once(stock, conflict, run=lambda _: "")
            with self.assertRaisesRegex(ValueError, "outcome is uncertain"):
                submit_once(stock, conflict, run=lambda _: self.fail("the arm must not be submitted twice"))

            (rendered / "host-trace/config.yaml").write_text("changed recipe")
            with self.assertRaisesRegex(ValueError, "differs from the sealed capture arm"):
                launch_plan(packet, rendered, "host-trace", "fixture_account", "900", run=read_allocation)

    def test_host_bracket_resumes_pinned_arms_without_duplicate_submissions(self):
        with TemporaryDirectory() as directory:
            packet, rendered = self.make_renders(Path(directory))
            jobs = {}
            submissions = []
            hosts = [f"fixture-{index:02}" for index in range(12)]

            def schedule(command):
                if command[0] == "scontrol":
                    group = hosts if command[-1] == "baseline-hosts" else [*hosts[:11], "unexpected-host"]
                    return "\n".join(group)
                if command[0] == "sacct":
                    job = command[command.index("--jobs") + 1]
                    record = jobs[job]
                    return "|".join([job, *record]) if record[1] else ""
                if "--test-only" in command:
                    return "preflight passed"
                self.assertIn("--parsable", command)
                job = str(900 + len(submissions))
                submissions.append(command)
                name = next(flag.split("=", 1)[1] for flag in command if flag.startswith("--job-name="))
                jobs[job] = [name, "", "0:0", "baseline-hosts", "12"]
                return job

            def advance(action="submit"):
                return advance_host_bracket(packet, rendered, "fixture_account", run=schedule, action=action)

            self.assertEqual((advance("show")["state"], submissions), ("ready", []))
            self.assertEqual((advance()["jobId"], advance()["state"]), ("900", "awaiting_accounting"))
            jobs["900"][1] = "RUNNING"
            self.assertEqual((advance()["state"], len(submissions)), ("waiting", 1))
            jobs["900"][1] = "COMPLETED"
            self.assertEqual(advance()["jobId"], "901")
            jobs["901"][1] = "TIMEOUT"
            self.assertEqual((advance()["state"], len(submissions)), ("failed", 2))
            jobs["901"][1:4] = ["COMPLETED", "0:0", "unexpected-hosts"]
            with self.assertRaisesRegex(ValueError, "different from the stock-before allocation"):
                advance()
            jobs["901"][3] = "baseline-hosts"
            self.assertEqual(advance()["jobId"], "902")
            jobs["902"][1] = "COMPLETED"
            self.assertEqual(advance()["state"], "completed")
            self.assertEqual(len(submissions), 3)
            self.assertNotIn("--nodelist=" + ",".join(hosts), submissions[0])
            self.assertTrue(all("--nodelist=" + ",".join(hosts) in command for command in submissions[1:]))

            receipt = rendered / "stock-before" / "submission.json"
            recorded = json.loads(receipt.read_bytes())
            receipt.unlink()
            with self.assertRaisesRegex(ValueError, "a later arm already has one"):
                advance()
            recorded.pop("acceptedJob")
            receipt.write_bytes(json_bytes(recorded))
            self.assertEqual((advance()["state"], len(submissions)), ("needs_reconciliation", 3))
