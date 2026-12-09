"""Rehearse KV-reader identity and event-wait readback on a graph with two children."""

import argparse
from contextlib import closing
from copy import deepcopy
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from dynosim.capture import json_bytes
from .check_glm_prefill_trace import ROOT, verify
from .glm_nsys_prefill import PREFIX, collect_by_marker
from .qualify_glm_nsys_prefill import write_fixture


SYMBOL = "fixture_prefix_cache_reader"
MARKER = PREFIX + "glm-kv-reader-fixture"
MARKERS = {MARKER: ("prefill-node", 71, 13)}


def write_reader_fixture(path):
    write_fixture(path, MARKERS)
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN demangledName INTEGER;
            ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN graphId INTEGER;
            ALTER TABLE CUPTI_ACTIVITY_KIND_KERNEL ADD COLUMN graphNodeId INTEGER;
            CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE (globalPid INTEGER, correlationId INTEGER,
                deviceId INTEGER, contextId INTEGER, graphId INTEGER, streamId INTEGER, start INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (globalPid INTEGER, correlationId INTEGER,
                deviceId INTEGER, contextId INTEGER, streamId INTEGER, eventSyncId INTEGER, eventId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_CUDA_EVENT (globalPid INTEGER, deviceId INTEGER, contextId INTEGER,
                streamId INTEGER, eventSyncId INTEGER, eventId INTEGER, timestamp INTEGER);
            INSERT INTO StringIds VALUES (20, 'fixture_setup'), (22, 'cudaStreamWaitEvent_v3020');
            UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=1050,end=1058,demangledName=20,graphId=23,graphNodeId=101;
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1060,1090,71<<24,1,0,1,8,21,23,102);
            INSERT INTO CUPTI_ACTIVITY_KIND_GRAPH_TRACE VALUES (71<<24,1,0,1,23,7,1030);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (997,1003,(71<<24)|13,91,22,0);
            INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (71<<24,91,0,1,7,43,73);
            INSERT INTO CUPTI_ACTIVITY_KIND_CUDA_EVENT VALUES (71<<24,0,1,3,43,73,1027);
        """)
        db.execute("INSERT INTO StringIds VALUES (21, ?)", (SYMBOL,))
        db.commit()


def qualify(lean):
    with TemporaryDirectory(prefix="glm-kv-reader-") as directory:
        path = Path(directory) / "capture.sqlite"
        write_reader_fixture(path)
        profiles = [(MARKERS[MARKER][0], path)]

        def read(*, targeted=True):
            results, coverage = collect_by_marker(profiles, MARKERS, consumer_symbols={SYMBOL} if targeted else ())
            return results.get(MARKER), coverage

        def execute(sql):
            with closing(sqlite3.connect(path)) as db, db:
                db.execute(sql)

        generic_before, _ = read(targeted=False)
        reader_before, _ = read()
        inventory = {}
        collect_by_marker(profiles, MARKERS, symbol_inventory=inventory)
        if (inventory["observedMarkerOutcomes"].get("complete_named_launches") != 1
                or inventory["symbols"] != [{"symbol": name, "markers": 1, "graphNodes": 1}
                                            for name in sorted((SYMBOL, "fixture_setup"))]):
            raise ValueError("symbol discovery missed a correlated graph child")
        execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=1035,end=1043 WHERE graphNodeId=101")
        generic_after, _ = read(targeted=False)
        reader_after, _ = read()
        earliest_shift = generic_before["kernelStartNs"] - generic_after["kernelStartNs"]
        if earliest_shift != 15 or reader_before != reader_after or reader_after["kernelStartNs"] != 1060:
            raise ValueError("a change to the setup child affected the attested reader")
        semantic = reader_after["kvReader"]
        event = semantic["externalEvent"]
        if (semantic["graphId"], semantic["graphNodeId"], event["launchStream"], event["sourceStream"],
                event["eventSyncId"], event["readyNs"]) != (23, 102, 7, 3, 43, 1027):
            raise ValueError("the reader lost the graph identity or the linked cross-stream event")
        verdict = verify(lean, [reader_after], kind="prefill-gpu-timing")
        malformed = deepcopy(reader_after)
        malformed["kvReader"]["externalEvent"]["readyNs"] = 1061
        wait_rejected = verify(lean, [malformed], "rejected", kind="prefill-gpu-timing")["reason"]

        execute("UPDATE CUPTI_ACTIVITY_KIND_CUDA_EVENT SET eventSyncId=44")
        unlinked, _ = read()
        if unlinked["kvReader"]["externalEvent"] is not None:
            raise ValueError("a different event generation was credited to the launch")
        execute("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET graphNodeId=NULL WHERE demangledName=21")
        unidentified, coverage = read()
        if unidentified is not None or coverage.get("missing_kv_reader_graph_identity") != 1:
            raise ValueError("a graph reader with missing node identity was accepted")
        execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (1007, 1008, (71<<24)|13, 100, 10, 0)")
        incomplete = {}
        collect_by_marker(profiles, MARKERS, symbol_inventory=incomplete)
        if incomplete["symbols"] or incomplete["observedMarkerOutcomes"].get("incomplete_launch_set") != 1:
            raise ValueError("symbol discovery credited a marker with an unresolved submission")
    return {"scope": "simulated SQLite CUPTI rows for two graph children and an externally enqueued cross-stream wait",
            "earliestGraphChildAdvanceNs": earliest_shift, "attestedKvReaderAdvanceNs": 0,
            "readerGraphId": semantic["graphId"], "readerGraphNodeId": semantic["graphNodeId"],
            "externalEvent": event, "readerLeanVerdict": verdict, "forwardSymbolInventory": inventory,
            "controls": {"missingGraphNode": "rejected", "unlinkedEventGeneration": "omitted",
                         "eventCompletionAfterReader": wait_rejected, "incompleteLaunchDiscovery": "omitted"},
            "checkedNativeGlmGpuCaptures": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", type=Path, default=ROOT / ".lake/build/bin/dyno-lean")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_bytes(json_bytes(qualify(args.lean)))
