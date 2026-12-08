"""Locate the last observed KV event stage for an isolated seed."""

from collections import Counter
import re


HANDSHAKE_SUCCEEDED = 4096
DISCONNECTED = 512
PREFIX = "dynamo_component_kv_publisher_"
BASELINE = "engines_dropped_events_total"


def relay_counters(rows):
    """Read counters from one worker endpoint, including its identity gauge."""
    values = {}
    workers = set()
    for line in rows.get("series", []):
        match = re.fullmatch(r"(\w+)\{(.*)\}\s+(\d+)", line)
        if not match:
            continue
        metric, labels, value = match.groups()
        if not metric.startswith(PREFIX):
            continue
        tagged = dict(re.findall(r'(\w+)="([^"]*)"', labels))
        if worker := tagged.get("worker_id"):
            workers.add(int(worker, 16))
        key = (metric.removeprefix(PREFIX), tagged.get("event_type"), tagged.get("stage"), tagged.get("reason"))
        if key in values:
            return None, {}
        values[key] = int(value)
    if len(workers) != 1 or (BASELINE, None, None, None) not in values:
        return None, {}
    return workers.pop(), values


def publisher_address(capture):
    if "endpoint" in capture:
        return capture["endpoint"]
    return capture["port"]


def classify_seed(case, source_pairs, connected_publishers):
    seeded = case["seedWorkerId"]
    observations = {}
    for stamp in ("wireBefore", "wireSeed"):
        observations[stamp] = {row["port"]: relay_counters(row) for row in case[stamp]["bridgeMetrics"]}
    before, after = (observations[stamp] for stamp in ("wireBefore", "wireSeed"))
    for port, (worker, now) in after.items():
        if (prior := before.get(port)) and worker == seeded == prior[0]:
            original = prior[1]
            break
    else:
        return {"stage": "unknown_worker_relay_counters", "workerId": seeded}

    publisher = source_pairs.get(port)
    capture = next((row for row in case["wireSeed"]["publisherCaptures"] if publisher_address(row) == publisher), None)
    prior_capture = next((row for row in case["wireBefore"]["publisherCaptures"] if publisher_address(row) == publisher), None)
    if (capture is None or prior_capture is None or capture["captureTruncated"] or prior_capture["captureTruncated"] or
            case["seedTargetWorkerId"] != seeded or
            not case["wireBefore"]["seenNs"] <= case["seedIssuedNs"] <= case["after"]["seenNs"] <= case["wireSeed"]["seenNs"]):
        return {"stage": "incomplete_wire_capture", "workerId": seeded}
    if publisher not in connected_publishers:
        missing = all(row.get("socketPresent") is False and not row["frames"] and not row["monitorEvents"]
                      for row in (prior_capture, capture))
        return {"stage": "publisher_socket_not_present" if missing else "incomplete_wire_capture", "workerId": seeded}
    if any(key not in now or now[key] < value for key, value in original.items()):
        return {"stage": "relay_counter_reset", "workerId": seeded}

    deltas = {key: value - original.get(key, 0) for key, value in now.items()}
    relay_received = deltas.get(("zmq_events_total", "stored", "received", None), 0)
    relay_accepted = deltas.get(("zmq_events_total", "stored", "accepted", None), 0)
    filtered = {reason: value for (metric, event, _, reason), value in deltas.items()
                if metric == "zmq_filtered_events_total" and event == "stored" and value}
    failed = {reason: value for (metric, event, _, reason), value in deltas.items()
              if metric == "zmq_conversion_issues_total" and event == "stored" and value}
    raw_stores = sum(len(frame.get("stores", [])) for frame in capture["frames"])
    index_blocks = next((row["deviceBlocks"] for row in case["after"]["workers"] if row["workerId"] == seeded), None)
    reused = next((row["cachedPromptTokens"] for row in case["replays"] if row["workerId"] == seeded), None)
    if raw_stores == 0:
        stage = "no_raw_store_observed"
    elif relay_received == 0:
        stage = "store_seen_on_wire_without_relay_count"
    elif relay_received != raw_stores or relay_accepted > relay_received:
        stage = "wire_and_relay_counts_do_not_reconcile"
    elif relay_accepted == 0 and sum(filtered.values()) == relay_received:
        stage = "relay_filtered_all_stores"
    elif relay_accepted > 0 and sum(failed.values()) == relay_accepted:
        stage = "relay_could_not_convert_accepted_stores"
    elif relay_accepted > 0 and index_blocks == 0 and reused:
        stage = "relay_accepted_stores_but_index_stayed_empty"
    elif index_blocks and reused == index_blocks * case["after"]["blockSize"]:
        stage = "index_matches_engine_reuse"
    else:
        stage = "partial_evidence"
    endpoint_key = "publicationPort" if isinstance(publisher, int) else "publicationEndpoint"
    return {"stage": stage, "workerId": seeded, endpoint_key: publisher, "rawStores": raw_stores,
            "relayReceivedStores": relay_received, "relayAcceptedStores": relay_accepted,
            "relayFilterReasons": filtered, "relayConversionIssues": failed, "indexedDeviceBlocks": index_blocks,
            "engineCachedTokens": reused, "indexSeenNs": case["after"]["seenNs"],
            "relaySeenNs": next(row["seenNs"] for row in case["wireSeed"]["bridgeMetrics"] if row["port"] == port)}


def update_connections(capture, connected_publishers):
    for source in capture["publisherCaptures"]:
        for event in source["monitorEvents"]:
            if event == HANDSHAKE_SUCCEEDED:
                connected_publishers.add(publisher_address(source))
            elif event == DISCONNECTED:
                connected_publishers.discard(publisher_address(source))


def analyze(receipt):
    startup = receipt["wireStartup"]
    source_pairs = {metrics["port"]: publisher_address(publisher) for metrics, publisher in
                    zip(startup["bridgeMetrics"], startup["publisherCaptures"], strict=True)}
    connected = set()
    update_connections(startup, connected)
    findings = []
    for case in receipt["cases"]:
        update_connections(case["wireBefore"], connected)
        # A connecting or disconnecting subscriber cannot support a negative observation in this interval.
        stable = connected - {publisher_address(row) for row in case["wireSeed"]["publisherCaptures"] if row["monitorEvents"]}
        findings.append(classify_seed(case, source_pairs, stable))
        update_connections(case["wireSeed"], connected)
    return {"stages": dict(Counter(row["stage"] for row in findings)), "cases": findings}
