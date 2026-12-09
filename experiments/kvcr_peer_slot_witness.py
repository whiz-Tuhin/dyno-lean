"""Exercise an actual peer start-write and prepared descriptor for one named piece."""

import ctypes

import msgspec
from _kvcr_test_utils import (
    FakeBytesControl,
    FakeNixlAgent,
    FakePrimaryPinning,
    _decode_notif,
    _new_kvcr,
    _poll_until,
    _recovered_record,
    _start_write_message,
    _wait_until,
)

from kvcr.config import LocalDramOptions
from kvcr.runtime.progress import _TransferRef
from kvcr.service.recovery_journal import install_recovery_records
from kvcr.types import BlockKey, RegionDescriptor


class ByteNixlAgent(FakeNixlAgent):
    def __init__(self):
        super().__init__()
        self.copied = []

    def transfer(self, handle):
        state = super().transfer(handle)
        operation, source, _, target, peer, _ = self.xfers[handle - 1]
        if operation == "WRITE" and peer != self.name:
            for (address, length, _), (destination, destination_length, _) in zip(source, target, strict=True):
                assert destination_length == length
                ctypes.memmove(destination, address, length)
            self.copied.append(handle)
        return state


def test_named_piece_with_missing_peer_key_reaches_exact_target_slot():
    local = ctypes.create_string_buffer(b"A" * 16 + b"B" * 16, 32)
    target = ctypes.create_string_buffer(b"." * 32, 32)
    agent, pinning, control = ByteNixlAgent(), FakePrimaryPinning(), FakeBytesControl()
    pinning.request_pin = pinning.poll_pin_results = pinning.release_pin = pinning.cancel_pin_request = None
    source = _new_kvcr(agent, pinning, control, name="source",
                       local_dram=LocalDramOptions([("", ctypes.addressof(local), len(local))]))
    key = BlockKey(b"resident")
    missing = BlockKey(b"missing")
    try:
        install_recovery_records(source._core, {key: _recovered_record(g2=[(":a", 0), (":b", 1)])})
        payload = msgspec.msgpack.decode(_start_write_message(12, key, target_agent="target"))
        region = RegionDescriptor(addr=ctypes.addressof(target), size=16, count=2, label=":*")
        payload.update(keys=[missing, key], target_regions=({":*": region}, {}),
                       dst_descriptors=[[_TransferRef("target", 0, ":a")], [_TransferRef("target", 1, ":b")]])
        residency = source._core._block_record_map[key].local_dram
        assert residency.indices_by_label == {":a": 0, ":b": 1}
        with source._core._state_lock:
            control.incoming.append(msgspec.msgpack.encode(payload))
            _wait_until(lambda: agent.copied or source._core._progress._failure)
            source._core._progress.raise_if_failed()
            assert residency.source_readers == 1
            assert len(agent.xfers) == 1
            assert agent.xfers[0][1] == [(ctypes.addressof(local) + 16, 16, 0)]
            assert agent.xfers[0][3] == [(ctypes.addressof(target) + 16, 16, 0)]
            assert bytes(target) == b"." * 16 + b"B" * 16
            notification = _decode_notif(agent.xfers[0][5])
            assert notification["success"] is True
            assert notification["completed_indices"] == [1]
            assert notification["unserved"] == {"not_resident": [0]}
        agent.state = "DONE"
        _poll_until(source, lambda _: residency.source_readers == 0)
        assert len(agent.released_xfers) == 1
    finally:
        agent.state = "DONE"
        source.close()
