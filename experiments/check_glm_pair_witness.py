"""Check recorded GLM pair observations with the Lean verifier."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile

from dynosim.capture import json_bytes


LEAN = Path(__file__).resolve().parents[1] / ".lake/build/bin/dyno-lean"


def check_witness(rows, mode, lean=LEAN):
    payload = json_bytes({"schemaVersion": 1, "kind": "glm-pair-witness", "overlapMode": mode, "rows": rows})
    with tempfile.TemporaryDirectory(prefix="dyno-glm-pair-witness-") as directory:
        path = Path(directory) / "witness.json"
        path.write_bytes(payload)
        result = subprocess.run([str(lean), "check-glm-pair-witness", str(path)], capture_output=True, text=True, timeout=45)
    verdict = json.loads(result.stdout)
    if result.returncode or verdict["status"] != "accepted":
        raise ValueError(f"the GLM pair evidence did not qualify: {verdict['reason']}")
    return {"traceSha256": sha256(payload).hexdigest(), **verdict["details"]}
