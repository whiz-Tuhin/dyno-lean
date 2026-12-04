"""Evaluate schedule candidates against an operator-selected, frozen challenge."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ValueError("non-JSON number")


def strict_json_object(data: bytes) -> dict:
    value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("expected a single JSON object")
    return value


class FixedScheduleVerifier:
    def __init__(self, manifest_path: str | Path, checker: str | Path, *,
                 timeout: float = 10.0, max_candidate_bytes: int = 65536):
        if not math.isfinite(timeout) or timeout <= 0 or max_candidate_bytes < 1:
            raise ValueError("timeout and max_candidate_bytes must be positive")
        manifest_path = Path(manifest_path)
        manifest_bytes = manifest_path.read_bytes()
        manifest = strict_json_object(manifest_bytes)
        if (
            type(manifest.get("schemaVersion")) is not int
            or manifest["schemaVersion"] != 1
            or manifest.get("kind") != "dyno-lean-fixed-schedule"
        ):
            raise ValueError("expected a dyno-lean-fixed-schedule schemaVersion 1 manifest")
        challenge_id = manifest.get("challengeId")
        if not isinstance(challenge_id, str) or not challenge_id.strip():
            raise ValueError("manifest requires a nonempty challengeId")
        self.challenge_id = challenge_id
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        self.workload = self._read_pinned(manifest, "workload", manifest_path.parent)
        self.challenge_sha256 = hashlib.sha256(self.workload).hexdigest()
        witness = self._read_pinned(manifest, "witness", manifest_path.parent)
        self.checker = Path(checker).resolve(strict=True)
        self.checker_stamp = self._checker_stamp()
        with self.checker.open("rb") as executable:
            self.checker_sha256 = hashlib.file_digest(executable, "sha256").hexdigest()
        self.timeout = timeout
        self.max_candidate_bytes = max_candidate_bytes
        calibration = self.score(witness)
        if calibration["reward"] != 1:
            raise ValueError(f"trusted witness failed calibration ({calibration['reason']})")

    @staticmethod
    def _read_pinned(manifest, name, base):
        artifact = manifest.get(name)
        if not isinstance(artifact, dict) or not isinstance(artifact.get("path"), str):
            raise ValueError(f"manifest {name} requires a path and sha256")
        data = (base / artifact["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != artifact.get("sha256"):
            raise ValueError(f"manifest {name} sha256 mismatch")
        return data

    def _checker_stamp(self):
        stamp = self.checker.stat()
        return stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns

    def _verdict(self, status, reason, reward=None, details=None):
        return {
            "schemaVersion": 1,
            "challengeId": self.challenge_id,
            "challengeSha256": self.challenge_sha256,
            "manifestSha256": self.manifest_sha256,
            "checkerSha256": self.checker_sha256,
            "status": status,
            "reason": reason,
            "reward": reward,
            "details": details if details is not None else {},
        }

    def score(self, candidate: bytes):
        """Return reward 0 or 1. Verifier failures carry a null reward."""
        if len(candidate) > self.max_candidate_bytes:
            return self._verdict("rejected", "candidate_too_large", 0)
        candidate_error = None
        try:
            strict_json_object(candidate)
        except (ValueError, RecursionError) as error:
            candidate_error = str(error)
            # Exercise the same checker for infrastructure failures without
            # passing ambiguous JSON to Lean's more permissive parser.
            candidate = b"{}"
        try:
            if self._checker_stamp() != self.checker_stamp:
                return self._verdict("unavailable", "checker_changed")
            with tempfile.TemporaryDirectory(prefix="dyno-lean-") as directory:
                directory = Path(directory)
                workload_path = directory / "workload.json"
                candidate_path = directory / "candidate.json"
                workload_path.write_bytes(self.workload)
                candidate_path.write_bytes(candidate)
                result = subprocess.run(
                    [self.checker, "check-schedule", workload_path, candidate_path],
                    capture_output=True,
                    timeout=self.timeout,
                    check=False,
                )
            if self._checker_stamp() != self.checker_stamp:
                return self._verdict("unavailable", "checker_changed")
        except subprocess.TimeoutExpired:
            return self._verdict("unavailable", "checker_timeout")
        except OSError:
            return self._verdict("unavailable", "checker_io_error")

        try:
            payload = json.loads(result.stdout)
        except ValueError:
            return self._verdict("unavailable", "bad_checker_response")
        if (
            not isinstance(payload, dict)
            or type(payload.get("schemaVersion")) is not int
            or payload["schemaVersion"] != 1
        ):
            return self._verdict("unavailable", "bad_checker_response")
        status, reason, reward, details = (payload.get(key) for key in ("status", "reason", "reward", "details"))
        if not isinstance(details, dict):
            return self._verdict("unavailable", "bad_checker_response")
        if candidate_error is None and type(reward) is int and (result.returncode, status, reason, reward) == (
            0, "accepted", "schedule_qualifies", 1
        ):
            return self._verdict(status, reason, reward, details)
        if type(reward) is int and (result.returncode, status, reward) == (1, "rejected", 0) and reason in (
            "invalid_candidate", "below_target", "schedule_infeasible"
        ):
            if candidate_error is not None:
                return self._verdict("rejected", "invalid_candidate", 0, {"message": candidate_error})
            return self._verdict(status, reason, reward, details)
        return self._verdict("unavailable", "bad_checker_response")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checker", default=".lake/build/bin/dyno-lean")
    args = parser.parse_args()
    try:
        verifier = FixedScheduleVerifier(args.manifest, args.checker)
    except (OSError, ValueError, RecursionError) as error:
        print(json.dumps({"schemaVersion": 1, "status": "unavailable", "reason": "invalid_configuration",
                          "reward": None, "details": {"message": str(error)}}))
        return 2
    result = verifier.score(sys.stdin.buffer.read(verifier.max_candidate_bytes + 1))
    print(json.dumps(result))
    return {"accepted": 0, "rejected": 1, "unavailable": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
