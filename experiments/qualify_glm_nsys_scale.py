"""Measure the GLM profiler collector on a sparse selection from a large SQLite trace."""

import argparse
from contextlib import closing
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import resource
import sqlite3
import subprocess
import sys
from time import monotonic_ns

from dynosim.capture import json_bytes
from .audit_glm_c640 import sha256
from .check_glm_prefill_trace import verify
from .glm_nsys_prefill import PREFIX
from .qualify_glm_nsys_prefill import write_fixture


ROOT = Path(__file__).resolve().parents[1]
COLLECTOR = "experiments/glm_nsys_prefill.py"
HOST = "prefill-fixture"
EXPECTED = {PREFIX + "valid-eager": (HOST, 71, 13), PREFIX + "ambiguous-alias": (HOST, 71, 13)}


def stage(database, count):
    write_fixture(database, EXPECTED, graph_first=False)
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (900,980,71<<24,9,0,1,7)")
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1805,1820,(71<<24)|14,2,11,0)")
        sequence = "WITH RECURSIVE rows(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM rows WHERE i<?)"
        db.execute(sequence + """ INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME
                    SELECT 9000+40*i, 9002+40*i, ((71+(i%2))<<24)|13, i+1000, 11, 0 FROM rows""", (count,))
        db.execute(sequence + """ INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL
                    SELECT 9010+40*i, 9020+40*i, (71+(i%2))<<24, i+1000, 0, 1, 7 FROM rows""", (count,))


def measure(database, file):
    spec = spec_from_file_location("collector_under_test", file)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    began = monotonic_ns()
    rows, coverage = module.collect_by_marker([(HOST, database)], EXPECTED)
    return {"rows": rows, "coverage": coverage, "wallNs": monotonic_ns() - began,
            "peakRssKiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def qualify(directory, baseline, count):
    before = directory / "baseline.py"
    before.write_bytes(subprocess.check_output(["git", "-C", str(ROOT), "show", f"{baseline}:{COLLECTOR}"]))
    database = directory / "synthetic-trace.sqlite"
    stage(database, count)
    digest = sha256(database)
    variants = {"baseline": before, "selected": ROOT / COLLECTOR}
    output, comparison = [], None
    for pair, modes in enumerate((("baseline", "selected"), ("selected", "baseline"), ("baseline", "selected")), 1):
        for mode in modes:
            result = json.loads(subprocess.check_output([sys.executable, "-B", "-m", "experiments.qualify_glm_nsys_scale",
                "--measure", str(database), "--collector", str(variants[mode])], cwd=ROOT, timeout=90))
            outcome = result.pop("rows"), result.pop("coverage")
            if comparison is None:
                comparison = outcome
            elif outcome != comparison:
                raise ValueError("the selected-stream collector changed profiler-joins or rejection reasons")
            output.append({"pair": pair, "mode": mode, **result})
    rows, coverage = comparison
    if (coverage != {"joined": 1, "ambiguous_launch_correlation": 1, "missing_nvtx_marker": 0}
            or rows[PREFIX + "valid-eager"]["sameStreamPredecessor"] != {"startNs": 900, "endNs": 980}
            or sha256(database) != digest):
        raise ValueError("the synthetic controls or original SQLite inputs changed")
    return {"scope": "synthetic SQLite trace with sparse markers and two GPU streams",
            "unrelatedKernelRows": count, "unrelatedApiLaunchRows": count, "baselineRevision": baseline,
            "selectedCollectorSourceSha256": sha256(variants["selected"]), "sqliteSha256": digest,
            "sqliteBytes": database.stat().st_size, "coverage": coverage, "measurements": output,
            "leanVerdict": verify(ROOT / ".lake/build/bin/dyno-lean", list(rows.values()), kind="prefill-gpu-timing"),
            "unmarkedSameStreamPredecessorPreserved": True, "sourceSqliteUnchanged": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--baseline")
    parser.add_argument("--unrelated-rows", type=int, default=600_000)
    parser.add_argument("--measure", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--collector", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure is not None:
        print(json.dumps(measure(args.measure, args.collector)))
    else:
        if args.directory is None or args.baseline is None or args.unrelated_rows < 1:
            parser.error("provide a scratch directory, baseline revision and positive unrelated row count")
        args.directory.mkdir(parents=True, exist_ok=False)
        result = qualify(args.directory.resolve(), args.baseline, args.unrelated_rows)
        (args.directory / "result.json").write_bytes(json_bytes(result))
