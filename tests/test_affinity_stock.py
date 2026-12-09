import json
import unittest

from experiments.check_affinity_stock import STOCK_MARKER, marked_rows


class StockObserverLogTest(unittest.TestCase):
    def test_reads_dynamo_flat_json_and_readable_log_messages(self):
        row = {"requestId": "test", "status": "home_idle"}
        message = STOCK_MARKER + json.dumps(row)
        flat = json.dumps({"target": "dyno_lean::affinity_stock", "message": message})
        readable = "\x1b[34mDEBUG\x1b[0m dyno_lean::affinity_stock: " + message
        unrelated = json.dumps({"message": {"example": message}})
        log = "\n".join((flat, readable, unrelated)).encode()
        self.assertEqual(list(marked_rows(log, STOCK_MARKER)), [row, row])
