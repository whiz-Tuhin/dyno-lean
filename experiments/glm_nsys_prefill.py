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


def attested_symbols(catalog, source_revision, image):
    if (catalog["schemaVersion"], catalog["kind"], catalog["sourceRevision"], catalog["image"]) != (
            1, "glm-c640-kv-reader-symbols", source_revision, image):
        raise ValueError("the KV-reader symbol catalog does not identify the pinned serving stack")
    entries = catalog["kernels"]
    symbols = {entry["symbol"] for entry in entries}
    if not symbols or len(symbols) != len(entries) or any(
            not entry["symbol"].strip() or not entry["sourceFile"].strip() or not entry["sourceLocation"].strip()
            or not re.fullmatch(r"[a-f0-9]{64}", entry["sourceSha256"]) for entry in entries):
        raise ValueError("each exact KV-reader symbol needs a unique source attestation")
    return symbols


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
    process: int
    stream: int | None
    symbol: str | None
    graph: int | None
    graph_node: int | None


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
    def __init__(self, db, *, consumer_symbols=()):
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
        self.by_stream = defaultdict(list)
        self.stream_order = {}
        columns = {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        stream, graph, node = (f"k.{column}" if column in columns else "NULL"
                               for column in ("streamId", "graphId", "graphNodeId"))
        names = "LEFT JOIN StringIds s ON s.id=k.demangledName" if "demangledName" in columns and consumer_symbols else ""
        symbol = "s.value" if names else "NULL"
        for pid, correlation, start, end, device, context, stream_id, name, graph_id, graph_node in db.execute(
                f"""SELECT k.globalPid,k.correlationId,k.start,k.end,k.deviceId,k.contextId,{stream},{symbol},{graph},{node}
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k {names} WHERE k.globalPid IS NOT NULL"""):
            kernel = Kernel(start, end, device, context, pid >> 24, stream_id, name, graph_id, graph_node)
            key = pid >> 24, correlation
            if key in self.by_correlation:
                self.kernels[key].append(kernel)
            if device is not None and context is not None and stream_id is not None:
                self.by_stream[self.stream_key(kernel)].append(kernel)
        self.consumer_symbols = frozenset(consumer_symbols)
        self.graph_launches, self.event_waits = {}, {}
        if self.consumer_symbols:
            self.graph_launches = self.read_graph_launches(db, tables)
            self.event_waits = self.read_event_waits(db, tables)

    @staticmethod
    def read_graph_launches(db, tables):
        if ("CUPTI_ACTIVITY_KIND_GRAPH_TRACE" not in tables or not
                {"globalPid", "correlationId", "deviceId", "contextId", "graphId", "streamId", "start"} <=
                {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_GRAPH_TRACE)")}):
            return {}
        launches = defaultdict(list)
        for pid, correlation, device, context, graph, stream, start in db.execute(
                """SELECT globalPid,correlationId,deviceId,contextId,graphId,streamId,start
                     FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE globalPid IS NOT NULL"""):
            launches[(pid >> 24, correlation)].append((device, context, graph, stream, start))
        return launches

    @staticmethod
    def read_event_waits(db, tables):
        required = {"CUPTI_ACTIVITY_KIND_SYNCHRONIZATION", "CUPTI_ACTIVITY_KIND_CUDA_EVENT", API_TABLES[0]}
        if not required <= tables or any("eventSyncId" not in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                                         for table in required - {API_TABLES[0]}):
            return {}
        waits = defaultdict(list)
        rows = db.execute("""SELECT r.globalTid,r.start,r.end,s.deviceId,s.contextId,s.streamId,s.eventSyncId,
                                    e.timestamp,e.streamId,e.eventId
                               FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION s
                               JOIN CUPTI_ACTIVITY_KIND_CUDA_EVENT e ON e.globalPid=s.globalPid
                                AND e.deviceId=s.deviceId AND e.contextId=s.contextId AND e.eventId=s.eventId
                                AND e.eventSyncId=s.eventSyncId
                               JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON (r.globalTid >> 24)=(s.globalPid >> 24)
                                AND r.correlationId=s.correlationId
                               JOIN StringIds n ON n.id=r.nameId
                              WHERE r.returnValue=0 AND n.value LIKE 'cudaStreamWaitEvent%'
                                AND s.eventSyncId>0 AND e.timestamp>0 AND e.streamId<>s.streamId""")
        by_record = defaultdict(set)
        for thread, start, end, device, context, stream, sync, ready, source_stream, event in rows:
            by_record[(thread, start, end, device, context, stream, sync)].add((ready, source_stream, event))
        for (thread, start, end, device, context, stream, sync), records in by_record.items():
            if len(records) == 1 and 0 <= start < end:
                ready, source_stream, event = next(iter(records))
                waits[(thread, device, context, stream)].append((end, ready, source_stream, event, sync))
        return waits

    def external_event_wait(self, kernel, call):
        if call.graph:
            candidates = self.graph_launches.get(api_key(call), ())
            if len(candidates) != 1:
                return None
            device, context, graph, stream, start = candidates[0]
            if (device, context, graph) != (kernel.device, kernel.context, kernel.graph) or not call.start <= start <= kernel.start:
                return None
        else:
            stream, start = kernel.stream, kernel.start
        waits = self.event_waits.get((call.thread, kernel.device, kernel.context, stream), ())
        valid = [row for row in waits if row[0] <= call.start and row[1] <= start]
        if valid:
            wait_end, ready, source_stream, event, sync = max(valid, key=lambda row: row[1])
            return {"enqueueEndNs": wait_end, "readyNs": ready, "sourceStream": source_stream,
                    "launchStream": stream, "eventId": event, "eventSyncId": sync}

    @staticmethod
    def stream_key(kernel):
        return kernel.process, kernel.device, kernel.context, kernel.stream

    def stream_predecessor(self, kernel):
        if kernel.device is None or kernel.context is None or kernel.stream is None:
            return None
        key = self.stream_key(kernel)
        if key not in self.stream_order:
            ordered = sorted(self.by_stream[key], key=lambda row: row.start)
            if (any(row.start >= row.end for row in ordered)
                    or any(left.end > right.start for left, right in zip(ordered, ordered[1:]))):
                self.stream_order[key] = ([], [])
            else:
                self.stream_order[key] = ([row.start for row in ordered], ordered)
        starts, ordered = self.stream_order[key]
        index = bisect_left(starts, kernel.start)
        if index and index < len(ordered) and ordered[index] == kernel:
            previous = ordered[index - 1]
            return {"startNs": previous.start, "endNs": previous.end}
        return None

    def first_kernel(self, marker, *, consumer=False):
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
        if consumer:
            matches = [(kernel, call) for kernel, call in matches if kernel.symbol in self.consumer_symbols]
            if not matches:
                return None, "no_attested_kv_reader"
        kernel, call = min(matches, key=lambda pair: (pair[0].start, pair[1].start, pair[0].end))
        if any(start <= kernel.start for start, _ in unavailable):
            return None, "possible_earlier_unresolved_launch"
        result = {"markerStartNs": marker.start, "markerEndNs": marker.end,
                  "apiStartNs": call.start, "apiEndNs": call.end,
                  "kernelStartNs": kernel.start, "kernelEndNs": kernel.end, "graphLaunch": call.graph}
        if not call.graph and (previous := self.stream_predecessor(kernel)) is not None:
            result["sameStreamPredecessor"] = previous
        if consumer:
            if sum(row.start == kernel.start for row, _ in matches) != 1:
                return None, "ambiguous_kv_reader"
            if call.graph and not (kernel.graph and kernel.graph_node and kernel.graph > 0 and kernel.graph_node > 0):
                return None, "missing_kv_reader_graph_identity"
            result["kvReader"] = {"symbol": kernel.symbol, "graphId": kernel.graph if call.graph else None,
                                  "graphNodeId": kernel.graph_node if call.graph else None,
                                  "externalEvent": self.external_event_wait(kernel, call)}
        return result, "joined"


def collect_by_marker(profiles, expected, *, consumer_symbols=()):
    results, reasons = {}, {}
    for host, path in profiles:
        uri = path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            matches = [mark for mark in ranges(db) if mark.text in expected and expected[mark.text][0] == host]
            if not matches:
                continue
            timeline = Timeline(db, consumer_symbols=consumer_symbols)
            for mark in matches:
                if mark.text in reasons:
                    raise ValueError("duplicate NVTX marker across profiler exports")
                _, pid, tid = expected[mark.text]
                if ((mark.thread >> 24) & LOCAL_ID_MASK, mark.thread & LOCAL_ID_MASK) != (pid, tid):
                    reasons[mark.text] = "profiler_identity_mismatch"
                    continue
                row, reason = timeline.first_kernel(mark, consumer=bool(consumer_symbols))
                reasons[mark.text] = reason
                if row is not None:
                    results[mark.text] = row
    coverage = Counter(reasons.values())
    coverage["missing_nvtx_marker"] = len(expected) - len(reasons)
    return results, dict(coverage)


def collect(profiles, expected):
    results, coverage = collect_by_marker(profiles, expected)
    return list(results.values()), coverage
