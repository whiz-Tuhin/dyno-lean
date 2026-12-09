"""Correlate GLM prefill NVTX marks with CUDA launches and device kernels in Nsight exports."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
import re
import sqlite3

from .glm_graph_launch_marker import GRAPH_STREAM_PREFIX, ORDERING_WAIT_PREFIX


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


def read_launches(db, tables):
    for table in API_TABLES:
        if table not in tables:
            continue
        query = f"""SELECT r.start,r.end,r.globalTid,r.correlationId,s.value
                     FROM {table} r JOIN StringIds s ON s.id=r.nameId
                    WHERE r.returnValue=0 AND r.correlationId>0 AND r.globalTid IS NOT NULL
                      AND (s.value LIKE '%Launch%Kernel%' OR s.value LIKE '%GraphLaunch%')"""
        for start, end, thread, correlation, name in db.execute(query):
            if LAUNCH.match(name):
                yield Api(start, end, thread, correlation, "GraphLaunch" in name, table)


def in_marker_launch_keys(db, tables, markers):
    intervals = defaultdict(list)
    for marker in markers:
        intervals[marker.thread].append((marker.start, marker.end))
    windows_by_thread = {}
    for thread, intervals_on_thread in intervals.items():
        starts, latest_ends = [], []
        for start, end in sorted(intervals_on_thread):
            starts.append(start)
            latest_ends.append(max(end, latest_ends[-1] if latest_ends else end))
        windows_by_thread[thread] = starts, latest_ends

    result = set()
    for call in read_launches(db, tables):
        starts, ends = windows_by_thread.get(call.thread, ((), ()))
        last = bisect_right(starts, call.start) - 1
        if last >= 0 and call.start < ends[last]:
            result.add(api_key(call))
    return result


class Timeline:
    def __init__(self, db, *, consumer_symbols=(), discover_symbols=False, markers=None,
                 graph_launch_stream_markers=False):
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not {"StringIds", "CUPTI_ACTIVITY_KIND_KERNEL"} <= tables or not set(API_TABLES) & tables:
            raise ValueError("Nsight export lacks CUDA API or kernel events")
        self.by_thread = defaultdict(list)
        self.by_correlation = defaultdict(list)
        needed = None if markers is None else in_marker_launch_keys(db, tables, markers)
        # Read every alias of a selected correlation, including aliases outside the range.
        for call in read_launches(db, tables):
            key = api_key(call)
            if needed is not None and key not in needed:
                continue
            self.by_thread[call.thread].append(call)
            self.by_correlation[key].append(call)
        self.api_starts = {}
        self.graph_launch_stream_markers = graph_launch_stream_markers
        for thread, calls in self.by_thread.items():
            calls.sort(key=lambda row: row.start)
            self.api_starts[thread] = [row.start for row in calls]
        self.kernels = defaultdict(list)
        columns = {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        stream, graph, node = (f"k.{column}" if column in columns else "NULL"
                               for column in ("streamId", "graphId", "graphNodeId"))
        names = ("LEFT JOIN StringIds s ON s.id=k.demangledName"
                 if "demangledName" in columns and (consumer_symbols or discover_symbols) else "")
        symbol = "s.value" if names else "NULL"
        wanted = ""
        if needed is not None:
            db.execute("CREATE TEMP TABLE IF NOT EXISTS dyno_launch_keys(pid, corr, PRIMARY KEY(pid,corr)) WITHOUT ROWID")
            db.execute("DELETE FROM temp.dyno_launch_keys")
            db.executemany("INSERT INTO temp.dyno_launch_keys VALUES (?, ?)", needed)
            wanted = "JOIN temp.dyno_launch_keys p ON p.pid=(k.globalPid >> 24) AND p.corr=k.correlationId"
        for pid, correlation, start, end, device, context, stream_id, name, graph_id, graph_node in db.execute(
                f"""SELECT k.globalPid,k.correlationId,k.start,k.end,k.deviceId,k.contextId,{stream},{symbol},{graph},{node}
                    FROM CUPTI_ACTIVITY_KIND_KERNEL k {wanted} {names} WHERE k.globalPid IS NOT NULL"""):
            key = pid >> 24, correlation
            if key in self.by_correlation:
                self.kernels[key].append(Kernel(start, end, device, context, pid >> 24, stream_id, name, graph_id, graph_node))
        self.predecessors = self.read_stream_predecessors(db) if "streamId" in columns else {}
        self.consumer_symbols = frozenset(consumer_symbols)
        self.graph_launches, self.event_waits, self.event_wait_starts = {}, {}, {}
        self.stream_marks, self.stream_mark_starts = {}, {}
        self.ordering_marks = defaultdict(list)
        if self.consumer_symbols:
            self.graph_launches = self.read_graph_launches(db, tables, needed)
            self.event_waits = self.read_event_waits(db, tables, self.by_thread)
            for key, waits in self.event_waits.items():
                waits.sort(key=lambda row: row[0])
                self.event_wait_starts[key] = [row[0] for row in waits]
            if graph_launch_stream_markers:
                self.read_graph_stream_markers(db)
                for mark in ranges(db, ORDERING_WAIT_PREFIX):
                    if mark.thread in self.by_thread:
                        self.ordering_marks[mark.text.removeprefix(ORDERING_WAIT_PREFIX)].append(mark)

    @staticmethod
    def read_graph_launches(db, tables, needed):
        if ("CUPTI_ACTIVITY_KIND_GRAPH_TRACE" not in tables or not
                {"globalPid", "correlationId", "deviceId", "contextId", "graphId", "streamId", "start"} <=
                {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_GRAPH_TRACE)")}):
            return {}
        launches = defaultdict(list)
        for pid, correlation, device, context, graph, stream, start in db.execute(
                """SELECT globalPid,correlationId,deviceId,contextId,graphId,streamId,start
                     FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE WHERE globalPid IS NOT NULL"""):
            key = (pid >> 24, correlation)
            if needed is None or key in needed:
                launches[key].append((device, context, graph, stream, start))
        return launches

    @staticmethod
    def read_event_waits(db, tables, threads):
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
            if thread in threads:
                by_record[(thread, start, end, device, context, stream, sync)].add((ready, source_stream, event))
        for (thread, start, end, device, context, stream, sync), records in by_record.items():
            if len(records) == 1 and 0 <= start < end:
                ready, source_stream, event = next(iter(records))
                waits[(thread, device, context, stream)].append((start, end, ready, source_stream, event, sync))
        return waits

    def read_graph_stream_markers(self, db):
        by_thread = defaultdict(list)
        for mark in ranges(db, GRAPH_STREAM_PREFIX):
            if mark.thread in self.by_thread:
                by_thread[mark.thread].append(mark)
        for thread, marks in by_thread.items():
            self.stream_marks[thread] = sorted(marks, key=lambda mark: mark.start)
            self.stream_mark_starts[thread] = [mark.start for mark in self.stream_marks[thread]]

    def graph_stream_marker(self, forward, kernel, call):
        starts = self.stream_mark_starts.get(call.thread, ())
        candidates = self.stream_marks.get(call.thread, ())[bisect_left(starts, forward.start):
                                                            bisect_right(starts, call.start)]
        stamped = [mark for mark in candidates if call.end <= mark.end <= forward.end]
        if len(stamped) != 1:
            return None
        mark = stamped[0]
        if mark.end_thread not in (None, 0, call.thread):
            return None
        ids = re.fullmatch(r"([0-9]+)/([0-9]+)", mark.text.removeprefix(GRAPH_STREAM_PREFIX))
        if not ids:
            return None
        context, stream = map(int, ids.groups())
        launches = self.by_thread[call.thread]
        starts = self.api_starts[call.thread]
        in_mark = launches[bisect_left(starts, mark.start):bisect_left(starts, mark.end)]
        if context != kernel.context or stream == 0 or {api_key(row) for row in in_mark} != {api_key(call)}:
            return None
        native = self.graph_launches.get(api_key(call), ())
        if native and (len(native) != 1 or native[0][:4] != (kernel.device, context, kernel.graph, stream)):
            return None
        return {"startNs": mark.start, "endNs": mark.end, "contextId": context,
                "nodeContextId": kernel.context, "streamId": stream}

    def external_event_wait(self, kernel, call, *, forward, stream_marker):
        earliest_wait = forward.start if call.graph and self.graph_launch_stream_markers else 0
        if call.graph:
            candidates = self.graph_launches.get(api_key(call), ())
            if not candidates and stream_marker is not None:
                stream, start = stream_marker["streamId"], kernel.start
            elif len(candidates) == 1:
                device, context, graph, stream, start = candidates[0]
                if ((device, context, graph) != (kernel.device, kernel.context, kernel.graph)
                        or not call.start <= start <= kernel.start):
                    return None
            else:
                return None
        else:
            stream, start = kernel.stream, kernel.start
        key = call.thread, kernel.device, kernel.context, stream
        waits, starts = self.event_waits.get(key, ()), self.event_wait_starts.get(key, ())
        within_forward = waits[bisect_left(starts, earliest_wait):bisect_left(starts, call.start)]
        valid = [(row, None) for row in within_forward if row[1] <= call.start and row[2] <= start]
        if stream_marker is not None:
            marks = self.ordering_marks.get(forward.text, ())
            if len(marks) == 1:
                mark = marks[0]
                if (mark.thread == call.thread and mark.end_thread in (None, 0, call.thread)
                        and 0 <= mark.start < mark.end <= forward.start):
                    inside = waits[bisect_left(starts, mark.start):bisect_left(starts, mark.end)]
                    marked = [row for row in inside if row[1] <= mark.end]
                    if len(marked) == 1 and marked[0][2] <= start:
                        valid.append((marked[0], mark))
        if valid:
            wait, ordering_mark = max(valid, key=lambda pair: pair[0][2])
            wait_start, wait_end, ready, source_stream, event, sync = wait
            return {"enqueueEndNs": wait_end, "readyNs": ready, "sourceStream": source_stream,
                    "launchStream": stream, "eventId": event, "eventSyncId": sync,
                    **({"enqueueStartNs": wait_start} if stream_marker is not None else {}),
                    **({"orderingWaitMarker": {"startNs": ordering_mark.start, "endNs": ordering_mark.end,
                                               "threadId": ordering_mark.thread,
                                               "forwardMarkerId": ordering_mark.text.removeprefix(ORDERING_WAIT_PREFIX)}}
                       if ordering_mark is not None else {})}

    @staticmethod
    def stream_key(kernel):
        return kernel.process, kernel.device, kernel.context, kernel.stream

    def read_stream_predecessors(self, db):
        targets = defaultdict(set)
        for correlation, kernels in self.kernels.items():
            if not any(not call.graph for call in self.by_correlation[correlation]):
                continue
            for kernel in kernels:
                key = self.stream_key(kernel)
                if None not in key:
                    targets[key].add((kernel.start, kernel.end))
        if not targets:
            return {}

        db.execute("""CREATE TEMP TABLE IF NOT EXISTS dyno_stream_keys(pid, device, context, stream,
                    PRIMARY KEY(pid,device,context,stream)) WITHOUT ROWID""")
        db.execute("DELETE FROM temp.dyno_stream_keys")
        db.executemany("INSERT INTO temp.dyno_stream_keys VALUES (?, ?, ?, ?)", targets)
        rows = db.execute("""SELECT s.pid,s.device,s.context,s.stream,k.start,k.end
                              FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN temp.dyno_stream_keys s
                                ON s.pid=(k.globalPid >> 24) AND s.device=k.deviceId
                               AND s.context=k.contextId AND s.stream=k.streamId
                             ORDER BY s.pid,s.device,s.context,s.stream,k.start""")
        predecessors, invalid = {}, set()
        prior_key, previous = None, None
        for pid, device, context, stream, start, end in rows:
            key = pid, device, context, stream
            if key != prior_key:
                prior_key, previous = key, None
            if start >= end or (previous is not None and previous[1] > start):
                invalid.add(key)
            if previous is not None and (start, end) in targets[key]:
                predecessors[(key, start, end)] = {"startNs": previous[0], "endNs": previous[1]}
            previous = start, end
        return {identity: value for identity, value in predecessors.items() if identity[0] not in invalid}

    def matched_kernels(self, marker):
        if (marker.start >= marker.end or marker.end_thread not in (None, 0, marker.thread)):
            return [], [], "invalid_marker_range"
        starts = self.api_starts.get(marker.thread, ())
        candidates = self.by_thread[marker.thread][bisect_left(starts, marker.start):bisect_left(starts, marker.end)]
        keys = {api_key(call) for call in candidates}
        if not keys:
            return [], [], "no_in_range_launch"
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
            return [], [], "multiple_device_contexts"
        if not matches:
            return [], unavailable, min(unavailable)[1]
        return matches, unavailable, None

    def first_kernel(self, marker, *, consumer=False):
        matches, unavailable, reason = self.matched_kernels(marker)
        if reason is not None:
            return None, reason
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
        predecessor_key = (self.stream_key(kernel), kernel.start, kernel.end)
        if not call.graph and (previous := self.predecessors.get(predecessor_key)) is not None:
            result["sameStreamPredecessor"] = previous
        if consumer:
            if sum(row.start == kernel.start for row, _ in matches) != 1:
                return None, "ambiguous_kv_reader"
            if call.graph and not (kernel.graph and kernel.graph_node and kernel.graph > 0 and kernel.graph_node > 0):
                return None, "missing_kv_reader_graph_identity"
            stream_marker = self.graph_stream_marker(marker, kernel, call) if call.graph else None
            event = self.external_event_wait(kernel, call, forward=marker, stream_marker=stream_marker)
            result["kvReader"] = {"symbol": kernel.symbol, "graphId": kernel.graph if call.graph else None,
                                  "graphNodeId": kernel.graph_node if call.graph else None,
                                  "externalEvent": event}
            if event and "orderingWaitMarker" in event:
                result.update(forwardMarkerId=marker.text, profilerThreadId=marker.thread)
            if stream_marker is not None:
                result["kvReader"]["launchStreamMarker"] = stream_marker
        return result, "joined"


def collect_by_marker(profiles, expected, *, consumer_symbols=(), symbol_inventory=None, graph_launch_stream_markers=False):
    results, reasons = {}, {}
    discovery = Counter()
    symbols = defaultdict(Counter)
    for host, path in profiles:
        uri = path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            matches = [mark for mark in ranges(db) if mark.text in expected and expected[mark.text][0] == host]
            if not matches:
                continue
            timeline = Timeline(db, consumer_symbols=consumer_symbols, discover_symbols=symbol_inventory is not None,
                                markers=matches, graph_launch_stream_markers=graph_launch_stream_markers)
            for mark in matches:
                if mark.text in reasons:
                    raise ValueError("duplicate NVTX marker across profiler exports")
                _, pid, tid = expected[mark.text]
                if ((mark.thread >> 24) & LOCAL_ID_MASK, mark.thread & LOCAL_ID_MASK) != (pid, tid):
                    reasons[mark.text] = "profiler_identity_mismatch"
                    if symbol_inventory is not None:
                        discovery["profiler_identity_mismatch"] += 1
                    continue
                row, reason = timeline.first_kernel(mark, consumer=bool(consumer_symbols))
                reasons[mark.text] = reason
                if row is not None:
                    results[mark.text] = row
                if symbol_inventory is not None:
                    calls, unresolved, reason = timeline.matched_kernels(mark)
                    if reason is not None or unresolved:
                        discovery[reason or "incomplete_launch_set"] += 1
                        continue
                    if any(not (kernel.symbol or "").strip() for kernel, _ in calls):
                        discovery["missing_demangled_symbol"] += 1
                        continue
                    discovery["complete_named_launches"] += 1
                    for symbol in {kernel.symbol for kernel, _ in calls}:
                        symbols[symbol]["markers"] += 1
                    for kernel, call in calls:
                        if call.graph:
                            has_node = (kernel.graph or 0) > 0 and (kernel.graph_node or 0) > 0
                            category = "graphNodes" if has_node else "graphKernelsWithoutNodeId"
                        else:
                            category = "eagerKernels"
                        symbols[kernel.symbol][category] += 1
    coverage = Counter(reasons.values())
    coverage["missing_nvtx_marker"] = len(expected) - len(reasons)
    if symbol_inventory is not None:
        discovery["missing_nvtx_marker"] = coverage["missing_nvtx_marker"]
        symbol_inventory.update(scope="exact symbols from complete, independently joined forward markers",
                                observedMarkerOutcomes=dict(discovery),
                                symbols=[{"symbol": name, **symbols[name]} for name in
                                         sorted(symbols, key=lambda key: (-symbols[key]["markers"], key))])
    return results, dict(coverage)


def collect(profiles, expected):
    results, coverage = collect_by_marker(profiles, expected)
    return list(results.values()), coverage
