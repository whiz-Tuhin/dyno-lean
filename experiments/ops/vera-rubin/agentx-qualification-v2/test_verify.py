import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from verify import EOS_LOG, eos_policy, record_population


class NativeEvidenceTest(TestCase):
    def test_eos_field_requires_matching_validator_attestation_if_omitted(self):
        with TemporaryDirectory() as root:
            log = Path(root) / "aiperf.log"
            log.write_text("unrelated log\n")
            with self.assertRaisesRegex(ValueError, "no validator attestation"):
                eos_policy({}, log)
            log.write_text(f"2026-12-08 00:52:02.011{EOS_LOG}\n")
            self.assertEqual(eos_policy({}, log), "agentx_1_0_14_validator_log")
            self.assertEqual(eos_policy({"extra": {"ignore_eos": True}}, log), "native_profile")
            with self.assertRaisesRegex(ValueError, "unexpected EOS policy"):
                eos_policy({"extra": {"ignore_eos": False}}, log)

    def test_request_population_tracks_unique_measured_requests_separately(self):
        def row(request, trace, phase):
            return {"metadata": {"x_request_id": request, "source_trace_id": trace,
                                 "phase_kind": phase, "benchmark_phase": phase,
                                 "request_start_ns": 1, "request_end_ns": 2,
                                 "was_cancelled": False, "context_overflow_skip": False},
                    "metrics": {metric: {"value": 1} for metric in
                                ("usage_prompt_tokens", "usage_completion_tokens", "time_to_first_token")}}

        with TemporaryDirectory() as root:
            path = Path(root) / "native.jsonl"
            rows = [row("a", "first", "warmup"), row("b", "second", "warmup"),
                    row("c", "first", "profiling"), row("d", "first", "profiling")]
            path.write_text("\n".join(json.dumps(item) for item in rows) + "\n")
            self.assertEqual(record_population(path), ({"warmup": 2, "profiling": 2},
                                                       {"warmup": 2, "profiling": 1}))
            with path.open("a") as stream:
                stream.write(json.dumps(rows[-1]) + "\n")
            with self.assertRaisesRegex(ValueError, "invalid timing, identity, or export phase"):
                record_population(path)
