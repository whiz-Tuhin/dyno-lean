"""Check the decode-local intervals in two archived Kimi GB300 timing exports."""

import argparse
import csv
from decimal import Decimal
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


DECODE_COLUMNS = {
    "beforeCopyNs": "dq", "copyNs": "dload", "readyToScheduleNs": "dsched", "scheduleToTokenNs": "dfirst",
}
OTHER_COLUMNS = {
    "ingressNs": "fe", "prefillQueueLookupNs": "pq", "storeCopyNs": "pload", "prefillWaitNs": "pwait2",
    "prefillWorkNs": "pcomp", "handoffNs": "p2d", "egressNs": "tail",
}
HT1_RUN = "1129-0657-ht1-dep32-dep32-c1280-k00"
HT1_EXPORT = "notes/serving/data/srv3/ttft_rows_official_partial.csv"
HT1_SPEC = "campaign/cluster/e2e_specs/ht1_dep32_dep32_int5.json"
HT1_NOTE = "notes/serving/e2e_ht1.md"
HT1_FULL_WINDOW = "notes/modelling/model_v7.md"
HT1_IMAGE_SOURCE = "REPRODUCE.md"
HT1_OVERLAY_INDEX = "notes/integration/jitseed_deleted_0505.txt"
HT1_OVERLAY_BUNDLE = "code/vllm/k31p-int-88.bundle"
HT1_BUNDLE_HEAD = "bba25cb0e889f7e40dcf549f2abaccac1e0cc4fc"
ROUTER = "campaign/cluster/bin/e2e/pd_router.py"
NODE = "campaign/cluster/bin/e2e/e2e_node.py"


def nanoseconds(value):
    return int((Decimal(value) * 1_000_000_000).to_integral_value())


def stages(row, columns):
    if any(not row[column] for column in columns.values()):
        return None
    return {label: nanoseconds(row[column]) for label, column in columns.items()}


def audit(path, concurrency, checker):
    raw = path.read_bytes()
    source = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""))
    required = {"ttft", *DECODE_COLUMNS.values(), *OTHER_COLUMNS.values()}
    if not required <= set(source.fieldnames or []):
        raise ValueError(f"{path.name} does not have the required timing columns")
    measurements = [{"ttftNs": nanoseconds(row["ttft"]), "decode": stages(row, DECODE_COLUMNS),
                     "other": stages(row, OTHER_COLUMNS)} for row in source]
    digest = sha256(raw).hexdigest()
    receipt = {"kind": "decode-wait-audit", "schemaVersion": 1, "joinMethod": "prompt-length-and-time",
               "sourceSha256": digest, "rows": measurements}
    with TemporaryDirectory(prefix="kimi-decode-wait-") as directory:
        inputs = Path(directory) / "observations.json"
        inputs.write_text(json.dumps(receipt))
        result = subprocess.run([str(checker), "check-decode-wait-audit", str(inputs)], capture_output=True, text=True)
        if result.returncode:
            raise ValueError(result.stdout or result.stderr)
        verdict = json.loads(result.stdout)
    return {"concurrency": concurrency, "sourceFile": path.name, "sourceSha256": digest, "leanVerdict": verdict}


def original_ht1(checkout, revision, csv_sha, engine_checkout=None):
    files = {}
    for name in (HT1_EXPORT, HT1_SPEC, HT1_NOTE, HT1_FULL_WINDOW, HT1_IMAGE_SOURCE, HT1_OVERLAY_INDEX,
                 HT1_OVERLAY_BUNDLE, ROUTER, NODE):
        files[name] = subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=checkout, timeout=15)
    if sha256(files[HT1_EXPORT]).hexdigest() != csv_sha:
        raise ValueError("the CSV differs from the pinned HT1 archive")
    note = files[HT1_NOTE].decode()
    full_window = files[HT1_FULL_WINDOW].decode()
    full_p90 = re.search(r"official `summary\.json`[^\n]*TTFT p90 (\d+\.\d+) s", full_window)
    spec = json.loads(files[HT1_SPEC])
    overlay, = set(re.findall(r"^jitseed-vllm-k31p-int-5-(1bf96013d[0-9a-f]{31})-\d+_\.tar$",
                               files[HT1_OVERLAY_INDEX].decode(), re.MULTILINE))
    image, = set(re.findall(r"vllm/vllm-openai:kimi-k31-mc-f4c9618@sha256:[0-9a-f]{64}\b",
                             files[HT1_IMAGE_SOURCE].decode()))
    roles = {pool["role"]: {"nodes": pool["nodes"], "expertParallelSize": pool["parallel"]["ep"]}
             for pool in spec["pools"]}
    if (not full_p90 or f"**Run**: `{HT1_RUN}`" not in full_window or "86,941 profiling requests" not in full_window
            or HT1_RUN not in note or "vLLM Rust-FE API servers" not in note or "k31p-int 1bf96013d" not in note
            or "14,174 req" not in note or "86,941" not in note or (spec["conc"], spec["duration"]) != (1280, 3600)
            or spec["ovl"] != "vllm-k31p-int-5"
            or spec["router"]["type"] != "proxy" or b'if rt.get("capture") and k == 0' not in files[NODE]
            or b"len(raw) >= a.capture_min_bytes" not in files[ROUTER]
            or b'os.environ.get("K31P_PD_SHARED_RID", "0")' not in files[ROUTER]
            or b"rh = None\n        if shared_rid:" not in files[ROUTER]
            or b'"X-Request-Id": request.headers.get("X-Request-Id")' not in files[ROUTER]):
        raise ValueError("the recipe or source no longer describes the pinned HT1 diagnostic")
    build = {"overlayRevision": overlay, "baseImageAsDocumented": image,
             "bundleHead": HT1_BUNDLE_HEAD, "runtimeManifestAvailable": False}
    if engine_checkout is not None:
        subprocess.run(["git", "merge-base", "--is-ancestor", overlay, HT1_BUNDLE_HEAD], cwd=engine_checkout,
                       check=True, timeout=15)
        build["verifiedOverlaySourceTree"] = subprocess.check_output(
            ["git", "rev-parse", f"{overlay}^{{tree}}"], cwd=engine_checkout, text=True, timeout=15).strip()
    return {"run": HT1_RUN, "sourceRevision": revision, "frontendAsReported": "SOLIS pd_router over vLLM Rust frontend",
            "engineOverlay": spec["ovl"], "overlayRevisionAsReported": "1bf96013d", "roles": roles,
            "documentedBuild": build,
            "concurrency": spec["conc"], "profileSeconds": spec["duration"], "warmupOffersAsReported": 14174,
            "profilingOffersAsReported": 86941, "fullProfileTtftP90NsAsReported": nanoseconds(full_p90[1]),
            "recipeBodyCapture": {"maxBodies": spec["router"]["capture"], "routerProcesses": spec["router"]["procs"],
                                  "capturingRouterProcess": 0, "appliesMinimumBodySize": True},
            "clientRequestIdForwarding": {"requiresSharedIdOption": True,
                                          "sharedIdEnabledInPackagedRecipe": bool(spec["router"].get("shared_rid"))
                                          or spec["env"].get("K31P_PD_SHARED_RID") == "1"},
            "packagedCsvHasExactOfferLedger": False, "sourceSha256": {name: sha256(raw).hexdigest() for name, raw in files.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("half_rung_csv", type=Path)
    parser.add_argument("official_partial_csv", type=Path)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--solis-checkout", type=Path, help="bind the partial CSV to its pinned original HT1 recipe and source")
    parser.add_argument("--engine-checkout", type=Path, help="verify the HT1 source in the recovered vLLM Git bundle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checker", type=Path, default=Path(".lake/build/bin/dyno-lean"))
    args = parser.parse_args()
    checker = args.checker.resolve()
    result = {"kind": "kimi-k31-gb300-decode-wait-audit", "schemaVersion": 1, "benchmark": "AgentX",
              "joinMethod": "prompt-length-and-time", "sourceRevision": args.source_revision,
              "cohorts": [audit(args.half_rung_csv, 512, checker), audit(args.official_partial_csv, 1280, checker)]}
    if args.solis_checkout:
        result["originalHt1"] = original_ht1(args.solis_checkout, args.source_revision,
                                              result["cohorts"][1]["sourceSha256"], args.engine_checkout)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
