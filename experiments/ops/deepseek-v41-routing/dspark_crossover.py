"""Join the paired quality ledgers to effective engine modes and physical GPU slots."""

import hashlib
import json
from pathlib import Path
import re
import sys


ENGINE_START = re.compile(r"Initializing a V1 LLM engine .* with config: .*?speculative_config=(None|SpeculativeConfig\(method='dspark', model='/model', num_spec_tokens=6\)), tokenizer=")


def effective_draft(log):
    modes = [match[1] for row in log.splitlines() if (match := ENGINE_START.search(row))]
    if len(modes) != 1:
        return "unknown"
    return "off" if modes[0] == "None" else "dspark6"


def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def phase(directory, off_slot):
    quality = json.loads((directory / "checked.json").read_text())
    reported_ports = {worker: [] for worker in quality["workerIds"]}
    for witness in quality["engineWorkerPortWitnesses"]:
        reported_ports[witness["targetWorkerId"]].append(witness["port"])
    workers = []
    for slot, worker in enumerate(quality["workerIds"]):
        if reported_ports[worker] != [8081 + slot] * 2:
            raise ValueError(f"worker {worker} does not have both physical-slot witnesses")
        uuids = (directory / f"worker-{slot}-gpus.txt").read_text().splitlines()
        workers.append({"workerId": worker, "slot": slot,
                        "gpuHashes": [hash_text(uuid.strip()) for uuid in uuids],
                        "effectiveDraft": effective_draft((directory / f"worker-{slot}.log").read_text())})
    return {"offSlot": off_slot, "workers": workers, "quality": quality}


def main():
    directory = Path(sys.argv[1])
    receipt = {"schemaVersion": 1, "kind": "deepseek-dspark-crossover",
               "phases": [phase(directory / f"off-{slot}", slot) for slot in (1, 0)]}
    (directory / "checked.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
