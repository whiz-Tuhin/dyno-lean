import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "wire_attribution", ROOT / "experiments/ops/deepseek-v41-routing/wire_attribution.py")
wire = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wire)


def snapshot(when, *, stores=0, received=0, accepted=0, filtered=0, events=(), worker_hex="beef"):
    labels = f'worker_id="{worker_hex}"'

    def counter(name, count, extra=""):
        return f"{wire.PREFIX}{name}{{{labels}{extra}}} {count}"

    series = [counter(wire.BASELINE, 0)]
    for stage, count in (("received", received), ("accepted", accepted)):
        if count:
            series.append(counter("zmq_events_total", count, f',event_type="stored",stage="{stage}"'))
    if filtered:
        series.append(counter("zmq_filtered_events_total", filtered, ',event_type="stored",reason="non_main_attention"'))
    return {"seenNs": when, "publisherCaptures": [{"port": 20080, "monitorEvents": list(events),
             "captureTruncated": False, "frames": [{"stores": [{}] * stores}] if stores else []}],
            "bridgeMetrics": [{"port": 8081, "seenNs": when, "series": series}]}


def receipt(after, *, blocks=0, before=None):
    worker = 0xBEEF
    return {"wireStartup": snapshot(1, events=[wire.HANDSHAKE_SUCCEEDED]), "cases": [
        {"seedWorkerId": worker, "seedTargetWorkerId": worker, "seedIssuedNs": 6,
         "wireBefore": before or snapshot(5), "wireSeed": after,
         "after": {"seenNs": 7, "blockSize": 128, "workers": [{"workerId": worker, "deviceBlocks": blocks}]},
         "replays": [{"workerId": worker, "cachedPromptTokens": 384}]}]}


class WireAttributionTests(unittest.TestCase):
    def test_private_endpoint_reports_missing_socket_only_without_a_connection(self):
        endpoint = "ipc:///tmp/worker.sock"
        data = receipt(snapshot(9))
        captures = [data["wireStartup"], data["cases"][0]["wireBefore"], data["cases"][0]["wireSeed"]]
        for stamp in captures:
            row = stamp["publisherCaptures"][0]
            row.pop("port")
            row.update(endpoint=endpoint, socketPresent=False, monitorEvents=[])
        self.assertEqual(wire.analyze(data)["stages"], {"publisher_socket_not_present": 1})

        captures[0]["publisherCaptures"][0]["monitorEvents"] = [wire.HANDSHAKE_SUCCEEDED]
        self.assertEqual(wire.analyze(data)["stages"], {"no_raw_store_observed": 1})
        captures[-1]["publisherCaptures"][0]["monitorEvents"] = [wire.DISCONNECTED]
        self.assertEqual(wire.analyze(data)["stages"], {"incomplete_wire_capture": 1})

    def test_separates_raw_store_loss_from_explicit_bridge_filtering(self):
        filtered = wire.analyze(receipt(snapshot(9, stores=3, received=3, filtered=3)))["cases"][0]
        self.assertEqual(filtered["stage"], "relay_filtered_all_stores")
        self.assertEqual(filtered["relayFilterReasons"], {"non_main_attention": 3})

        uncounted = wire.analyze(receipt(snapshot(9, stores=3)))["cases"][0]
        self.assertEqual(uncounted["stage"], "store_seen_on_wire_without_relay_count")

    def test_reconciles_relay_acceptance_with_index_and_engine(self):
        after = snapshot(9, stores=3, received=3, accepted=3)
        self.assertEqual(wire.analyze(receipt(after))["stages"],
                         {"relay_accepted_stores_but_index_stayed_empty": 1})
        self.assertEqual(wire.analyze(receipt(after, blocks=3))["stages"], {"index_matches_engine_reuse": 1})

    def test_rejects_changed_worker_disconnection_and_counter_reset(self):
        changed = snapshot(9, stores=3, received=3, worker_hex="ace")
        self.assertEqual(wire.analyze(receipt(changed))["stages"], {"unknown_worker_relay_counters": 1})
        dropped = snapshot(9, stores=3, received=3, events=[wire.DISCONNECTED])
        self.assertEqual(wire.analyze(receipt(dropped))["stages"], {"incomplete_wire_capture": 1})
        before = snapshot(5, received=5, accepted=5)
        self.assertEqual(wire.analyze(receipt(snapshot(9, stores=3), before=before))["stages"],
                         {"relay_counter_reset": 1})
