"""Correlate GLM prefill NVTX marks with CUDA launches and device kernels in Nsight exports."""

from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import re
import sqlite3


PREFIX = "dyno_lean.glm_prefill/"
PUSH_POP_RANGE = 59
LOCAL_ID_MASK = (1 << 24) - 1
LAUNCH = re.compile(r"(?:cuda|cu)(?:(?:Launch(?:Cooperative)?Kernel)|(?:GraphLaunch))")
API_TABLES = ("CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER")


@dataclass(frozen=True, slots=True)
class Range:
    text: str
    start: int
    end: int
    thread: int
    end_thread: int | None


@dataclass(frozen=True, slots=True)
class Api:
    start: int
    end: int
    thread: int
    correlation: int
    graph: bool
    table: str


@dataclass(frozen=True, slots=True)
class Kernel:
    start: int
    end: int
    device: int
    context: int


def ranges(db, prefix=PREFIX):
    query = """SELECT coalesce(n.text,s.value),n.start,n.end,n.globalTid,n.endGlobalTid
                 FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id=n.textId
                WHERE n.eventType=? AND substr(coalesce(n.text,s.value),1,?)=?
                  AND n.end IS NOT NULL AND n.globalTid IS NOT NULL"""
    return [Range(*row) for row in db.execute(query, (PUSH_POP_RANGE, len(prefix), prefix))]


def api_key(row):
    # Keep the hardware/VM bits and PID. Nsight clears the low 24 thread bits in globalPid.
    return row.thread >> 24, row.correlation


class Timeline:
    def __init__(self, db):
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"StringIds", "CUPTI_ACTIVITY_KIND_KERNEL"} <= tables or not set(API_TABLES) & tables:
            raise ValueError("Nsight export lacks CUDA API or kernel events")
        self.by_thread = defaultdict(list)
        self.by_correlation = defaultdict(list)
        for table in API_TABLES:
            if table not in tables:
                continue
            query = f"""SELECT r.start,r.end,r.globalTid,r.correlationId,s.value
                         FROM {table} r JOIN StringIds s ON s.id=r.nameId
                        WHERE r.returnValue=0 AND r.correlationId>0 AND r.globalTid IS NOT NULL
                          AND (s.value LIKE '%Launch%Kernel%' OR s.value LIKE '%GraphLaunch%')"""
            for start, end, thread, correlation, name in db.execute(query):
                if LAUNCH.match(name):
                    row = Api(start, end, thread, correlation, "GraphLaunch" in name, table)
                    self.by_thread[thread].append(row)
                    self.by_correlation[api_key(row)].append(row)
        self.api_starts = {}
        for thread, calls in self.by_thread.items():
            calls.sort(key=lambda row: row.start)
            self.api_starts[thread] = [row.start for row in calls]
        self.kernels = defaultdict(list)
        for pid, correlation, start, end, device, context in db.execute(
                """SELECT globalPid,correlationId,start,end,deviceId,contextId FROM CUPTI_ACTIVITY_KIND_KERNEL
                   WHERE globalPid IS NOT NULL AND correlationId>0"""):
            key = pid >> 24, correlation
            if key in self.by_correlation:
                self.kernels[key].append(Kernel(start, end, device, context))

    def first_kernel(self, marker):
        if (marker.start >= marker.end or marker.end_thread not in (None, 0, marker.thread)):
            return None, "invalid_marker_range"
        starts = self.api_starts.get(marker.thread, ())
        candidates = self.by_thread[marker.thread][bisect_left(starts, marker.start):bisect_left(starts, marker.end)]
        keys = {api_key(call) for call in candidates}
        if not keys:
            return None, "no_in_range_launch"
        matches, unavailable = [], []
        devices = set()
        for key in keys:
            aliases = self.by_correlation[key]
            outer = min(aliases, key=lambda row: (row.start, -row.end))
            # A single submission may have both a runtime wrapper and a nested driver call.
            if (len({call.table for call in aliases}) != len(aliases)
                    or not marker.start <= outer.start < outer.end <= marker.end
                    or any(call.thread != marker.thread or call.graph != outer.graph or
                           not outer.start <= call.start < call.end <= outer.end for call in aliases)):
                unavailable.append((outer.start, "ambiguous_launch_correlation"))
                continue
            kernels = self.kernels.get(key, ())
            if not kernels or any(not outer.start <= kernel.start < kernel.end for kernel in kernels):
                unavailable.append((outer.start, "launch_without_valid_kernel"))
                continue
            devices.update((kernel.device, kernel.context) for kernel in kernels)
            matches.extend((kernel, outer) for kernel in kernels)
        if len(devices) > 1:
            return None, "multiple_device_contexts"
        if not matches:
            return None, min(unavailable)[1]
        kernel, call = min(matches, key=lambda pair: (pair[0].start, pair[1].start, pair[0].end))
        if any(start <= kernel.start for start, _ in unavailable):
            return None, "possible_earlier_unresolved_launch"
        return {"markerStartNs": marker.start, "markerEndNs": marker.end,
                "apiStartNs": call.start, "apiEndNs": call.end,
                "kernelStartNs": kernel.start, "kernelEndNs": kernel.end, "graphLaunch": call.graph}, "joined"


def collect_by_marker(profiles, expected):
    results, reasons = {}, {}
    for host, path in profiles:
        uri = path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            matches = [mark for mark in ranges(db) if mark.text in expected and expected[mark.text][0] == host]
            if not matches:
                continue
            timeline = Timeline(db)
            for mark in matches:
                if mark.text in reasons:
                    raise ValueError("duplicate NVTX marker across profiler exports")
                _, pid, tid = expected[mark.text]
                if ((mark.thread >> 24) & LOCAL_ID_MASK, mark.thread & LOCAL_ID_MASK) != (pid, tid):
                    reasons[mark.text] = "profiler_identity_mismatch"
                    continue
                row, reason = timeline.first_kernel(mark)
                reasons[mark.text] = reason
                if row is not None:
                    results[mark.text] = row
    coverage = Counter(reasons.values())
    coverage["missing_nvtx_marker"] = len(expected) - len(reasons)
    return results, dict(coverage)


def collect(profiles, expected):
    results, coverage = collect_by_marker(profiles, expected)
    return list(results.values()), coverage
