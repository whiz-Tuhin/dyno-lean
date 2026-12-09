"""Compare a pinned SGLang window validator with the Lean shadow routing checker."""

import argparse
import ast
from collections.abc import Callable
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace


SGLANG_REVISION = "4a70f3760be5f55ae18ecc12fa49aef63b91de01"
SOURCE = "python/sglang/srt/mem_cache/unified_cache/components/swa.py"
WINDOW_TOKENS = 512
HOME = {"workerId": 17, "rank": 0}
PEER = {"workerId": 18, "rank": 0}
DEVICE, HOST, MISSING = ({"device": True, "host": False}, {"device": False, "host": True},
                         {"device": False, "host": False})


def load_validator(checkout):
    source = subprocess.check_output(["git", "show", f"{SGLANG_REVISION}:{SOURCE}"], cwd=checkout)
    return validator_from_source(source)


def validator_from_source(source):
    module = ast.parse(source, filename=SOURCE)
    component, = [node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "SWAComponent"]
    method, = [node for node in component.body
               if isinstance(node, ast.FunctionDef) and node.name == "create_match_validator"]
    scope = {"Callable": Callable, "UnifiedTreeNode": SimpleNamespace}
    exec(compile(ast.Module(body=[method], type_ignores=[]), SOURCE, "exec"), scope)
    return scope[method.name], sha256(source).hexdigest()


def measure(validator, pages, page_tokens):
    component = SimpleNamespace(sliding_window_size=WINDOW_TOKENS, component_type="window", gates_prefix_match=True)
    nodes = [SimpleNamespace(key=range(page_tokens), evicted=False, backuped=page["host"], component_data={
        "window": SimpleNamespace(value=1 if page["device"] else None, host_value=1 if page["host"] else None),
    }) for page in pages]
    result = {}
    for name, device_only in (("deviceTokens", True), ("includingHostTokens", False)):
        check = validator(component, match_device_only=device_only)
        result[name] = max((index * page_tokens for index, node in enumerate(nodes, 1) if check(node)), default=0)
    return result


def offer(validator, page_tokens, label, home_pages, peer_pages):
    # The two probes describe the same frozen prefix. Timings and generations are fixture inputs.
    digest = sha256(f"window-fixture:{page_tokens}:{label}".encode()).hexdigest()

    def probe(worker, pages):
        measured = measure(validator, pages, page_tokens)
        observation = {"worker": worker, "offerId": label, "prefixDigest": digest, "cacheGeneration": "generation-7",
                       "probeStartedNs": 20, "replyReceivedNs": 30, "pages": pages, "reported": measured}
        return {"worker": worker, "cacheGeneration": "generation-7", "indexedFullTokens": len(pages) * page_tokens,
                "observation": observation}

    home, peer = probe(HOME, home_pages), probe(PEER, peer_pages)
    home_reuse, peer_reuse = home["observation"]["reported"], peer["observation"]["reported"]
    prefer_peer = (len(home_pages) == len(peer_pages)
                   and home_reuse["deviceTokens"] == home_reuse["includingHostTokens"]
                   and peer_reuse["deviceTokens"] == peer_reuse["includingHostTokens"]
                   and home_reuse["deviceTokens"] < peer_reuse["deviceTokens"])
    return {"offerId": label, "prefixDigest": digest, "promptTokens": max(len(home_pages), len(peer_pages)) * page_tokens + 1,
            "decisionNs": 40, "home": home, "peer": peer, "shadowWorker": PEER if prefer_peer else HOME}


def config(page_tokens, offers):
    return {"schemaVersion": 1, "kind": "hybrid-window-reuse", "pageTokens": page_tokens,
            "windowTokens": WINDOW_TOKENS, "maxAgeNs": 25, "offers": offers}


def check(checker, receipt, expected="accepted"):
    with TemporaryDirectory(prefix="dyno-swa-") as directory:
        path = Path(directory) / "receipt.json"
        raw = json.dumps(receipt, separators=(",", ":")).encode()
        path.write_bytes(raw)
        response = subprocess.run([checker, "check-hybrid-window-reuse", path], capture_output=True,
                                  text=True, timeout=30)
    result = json.loads(response.stdout)
    status_code = {"accepted": 0, "rejected": 1}[expected]
    reason = {"accepted": "hybrid_window_reuse_checked", "rejected": "invalid_hybrid_window_reuse"}[expected]
    if (response.returncode, result.get("status"), result.get("reason")) != (status_code, expected, reason):
        raise ValueError(f"expected {expected} with {reason}: {result}")
    return {"inputSha256": sha256(raw).hexdigest(), "verdict": result}


def qualify(validator, checker):
    cases = {"intactDeviceWindow": (DEVICE, DEVICE, DEVICE, DEVICE),
             "evictedInsideWindow": (DEVICE, DEVICE, MISSING, DEVICE),
             "evictedOutsideWindow": (MISSING, DEVICE, DEVICE, DEVICE),
             "hostCopyInsideWindow": (DEVICE, DEVICE, HOST, DEVICE)}
    controls = [offer(validator, 256, label, pages, (DEVICE,) * 4) for label, pages in cases.items()]
    named_cases = [{"case": row["offerId"], "home": row["home"]["observation"]["reported"],
                    "peer": row["peer"]["observation"]["reported"], "prefersPeer": row["shadowWorker"] == PEER}
                   for row in controls]
    native_check = check(checker, config(256, controls))

    before = controls[1]
    if before["shadowWorker"] != PEER:
        raise ValueError("native control no longer exposes the routing opportunity")
    untrusted = {
        "missingObservation": None,
        "staleGeneration": {"cacheGeneration": "generation-6"},
        "wrongRank": {"worker": {**PEER, "rank": 1}},
        "wrongOffer": {"offerId": "another-turn"},
        "wrongPrefix": {"prefixDigest": "another-prefix"},
        "probeTooOld": {"probeStartedNs": 14},
        "futureReply": {"replyReceivedNs": 41},
        "replyPrecedesProbe": {"replyReceivedNs": 19},
    }
    rejected = {}
    for label, update in untrusted.items():
        row = deepcopy(before)
        row["peer"]["observation"] = None if update is None else {**row["peer"]["observation"], **update}
        rejected[label] = check(checker, config(256, [row]), "rejected")["verdict"]["status"]
        row["shadowWorker"] = HOME
        check(checker, config(256, [row]))

    inflated = deepcopy(before)
    inflated["home"]["observation"]["reported"]["deviceTokens"] = 1024
    rejected["inflatedDeviceBoundary"] = check(checker, config(256, [inflated]), "rejected")["verdict"]["status"]
    for label, row in [("unpricedHostCopy", deepcopy(controls[3])), ("unequalFullPrefix",
                        offer(validator, 256, "unequalFullPrefix", (MISSING,) * 3, (DEVICE,) * 4))]:
        row["shadowWorker"] = PEER
        rejected[label] = check(checker, config(256, [row]), "rejected")["verdict"]["status"]
        row["shadowWorker"] = HOME
        check(checker, config(256, [row]))

    sweeps = []
    for page_tokens, count in ((128, 6), (256, 4)):
        offers = [offer(validator, page_tokens, f"layout-{index}", pages, (DEVICE,) * count)
                  for index, pages in enumerate(product((DEVICE, HOST, MISSING), repeat=count))]
        sweeps.append({"pageTokens": page_tokens, "pagesPerPrefix": count,
                       **check(checker, config(page_tokens, offers))})
    return {"namedCases": named_cases, "controls": native_check, "rejectedOverrides": rejected, "sweeps": sweeps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sglang", required=True, type=Path)
    parser.add_argument("--checker", default=Path(".lake/build/bin/dyno-lean"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    validator, source_sha = load_validator(args.sglang)
    results = qualify(validator, args.checker.resolve())
    args.output.write_text(json.dumps({"schemaVersion": 1, "kind": "sglang-hybrid-window-reuse-qualification",
                                      "scope": "Pinned SGLang window validator with stubbed nodes, no serving.",
                                      "revision": SGLANG_REVISION, "sourcePath": SOURCE, "sourceSha256": source_sha,
                                      "windowTokens": WINDOW_TOKENS, **results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
