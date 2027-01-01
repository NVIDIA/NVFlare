# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import pickle
import threading
import tracemalloc
from unittest.mock import Mock

import msgpack
import pytest

from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.cellnet.utils import decode_payload, encode_payload, make_reply, new_cell_message
from nvflare.fuel.f3.comm_error import CommError
from nvflare.fuel.f3.connection import Connection
from nvflare.fuel.f3.drivers import aio_conn as aio_conn_module
from nvflare.fuel.f3.drivers.aio_conn import _PREALLOC_LIMIT, AioConnection
from nvflare.fuel.f3.drivers.connector_info import ConnectorInfo, Mode
from nvflare.fuel.f3.drivers.socket_conn import SocketConnection
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.message import MessageReceiver
from nvflare.fuel.f3.sfm.conn_manager import ConnManager
from nvflare.fuel.f3.sfm.constants import Types
from nvflare.fuel.f3.sfm.prefix import PREFIX_LEN, Prefix
from nvflare.fuel.f3.sfm.sfm_conn import SfmConnection
from nvflare.fuel.f3.sfm.sfm_endpoint import SfmEndpoint
from nvflare.fuel.f3.streaming.byte_streamer import TxTask
from nvflare.fuel.f3.streaming.download_service import _PropKey
from nvflare.fuel.f3.streaming.stream_const import StreamHeaderKey
from nvflare.fuel.f3.streaming.stream_types import Stream
from tests.unit_test.fuel.f3.streaming.download_test_utils import MockDownloadable, make_service_no_monitor


def _connector():
    return ConnectorInfo("zc", Mock(is_stopping=lambda: False), {}, Mode.ACTIVE, 0, 0, False, threading.Event())


class _CaptureConn(Connection):
    def __init__(self, override_parts: bool):
        super().__init__(_connector())
        self.frames = []
        self.parts = []
        self._override_parts = override_parts

    def get_conn_properties(self) -> dict:
        return {}

    def close(self):
        pass

    def send_frame(self, frame):
        self.frames.append(frame)

    def send_frame_parts(self, parts):
        if self._override_parts:
            self.parts.append(list(parts))
        else:
            super().send_frame_parts(parts)


class _DefaultPartsConn(Connection):
    def __init__(self):
        super().__init__(_connector())
        self.frames = []

    def get_conn_properties(self) -> dict:
        return {}

    def close(self):
        pass

    def send_frame(self, frame):
        self.frames.append(frame)


class _CaptureReceiver(MessageReceiver):
    def __init__(self):
        self.messages = []

    def process_message(self, endpoint, connection, app_id, message):
        self.messages.append(message)


class _ZeroCopyCaptureReceiver(_CaptureReceiver):
    accepts_memoryview = True


def test_process_frame_task_slices_payload_as_memoryview():
    cm = ConnManager(Endpoint("local"))
    try:
        default_receiver = _CaptureReceiver()
        opt_in_receiver = _ZeroCopyCaptureReceiver()
        cm.register_message_receiver(1, default_receiver)
        cm.register_message_receiver(2, opt_in_receiver)
        conn = _DefaultPartsConn()
        sfm_conn = SfmConnection(conn, Endpoint("local"))
        sfm_conn.sfm_endpoint = SfmEndpoint(Endpoint("peer"))

        headers = {"k": "v", "n": 42}
        header_bytes = msgpack.packb(headers)
        payload_bytes = b"A" * 4096

        frame_default = bytes(bytearray(PREFIX_LEN) + header_bytes + payload_bytes)
        buf_default = bytearray(frame_default)
        Prefix(length=len(buf_default), header_len=len(header_bytes), type=Types.DATA, app_id=1).to_buffer(
            buf_default, 0
        )
        cm.process_frame_task(sfm_conn, buf_default)

        assert len(default_receiver.messages) == 1
        tcp_msg = default_receiver.messages[0]
        assert tcp_msg.headers == headers
        assert isinstance(tcp_msg.payload, bytearray)
        assert tcp_msg.payload == payload_bytes
        tcp_msg.payload.extend(b"!")

        conn.prefers_bytes_payload = True
        cm.process_frame_task(sfm_conn, buf_default)

        assert len(default_receiver.messages) == 2
        default_msg = default_receiver.messages[1]
        assert default_msg.headers == headers
        assert isinstance(default_msg.payload, bytes)
        assert default_msg.payload == payload_bytes
        assert sorted([default_msg.payload, b"B"]) == [payload_bytes, b"B"]
        assert hash(default_msg.payload) == hash(payload_bytes)
        assert pickle.loads(pickle.dumps(default_msg.payload)) == payload_bytes

        frame_opt_in = bytearray(PREFIX_LEN + len(header_bytes) + len(payload_bytes))
        Prefix(length=len(frame_opt_in), header_len=len(header_bytes), type=Types.DATA, app_id=2).to_buffer(
            frame_opt_in, 0
        )
        frame_opt_in[PREFIX_LEN : PREFIX_LEN + len(header_bytes)] = header_bytes
        frame_opt_in[PREFIX_LEN + len(header_bytes) :] = payload_bytes

        cm.process_frame_task(sfm_conn, frame_opt_in)

        assert len(opt_in_receiver.messages) == 1
        msg = opt_in_receiver.messages[0]
        assert msg.headers == headers
        assert isinstance(msg.payload, memoryview)
        assert msg.payload.obj is frame_opt_in
        assert msg.payload.tobytes() == payload_bytes
    finally:
        cm.stop()


def test_sfm_send_frame_uses_send_frame_parts_for_large_payload():
    conn = _CaptureConn(override_parts=True)
    sfm_conn = SfmConnection(conn, Endpoint("local"))
    payload = b"P" * (10 * 1024 * 1024)

    tracemalloc.start()
    try:
        sfm_conn.send_frame(Prefix(type=Types.DATA, app_id=1), {"h": 1}, payload)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert len(conn.frames) == 0
    assert len(conn.parts) == 1
    assert conn.parts[0][1] is payload
    prefix = Prefix.from_bytes(conn.parts[0][0])
    assert prefix.length == len(conn.parts[0][0]) + len(payload)
    assert peak < 1024 * 1024


def test_sfm_send_frame_falls_back_for_small_or_default_conn():
    parts_conn = _CaptureConn(override_parts=True)
    SfmConnection(parts_conn, Endpoint("local")).send_frame(Prefix(type=Types.DATA, app_id=1), {"h": 1}, b"tiny")
    assert len(parts_conn.frames) == 1
    assert len(parts_conn.parts) == 0

    default_conn = _DefaultPartsConn()
    SfmConnection(default_conn, Endpoint("local")).send_frame(Prefix(type=Types.DATA, app_id=1), {"h": 1}, b"L" * 2048)
    assert len(default_conn.frames) == 1
    default_conn.send_frame_parts([b"single"])
    default_conn.send_frame_parts([b"ab", b"cd"])
    assert default_conn.frames[-2:] == [b"single", bytearray(b"abcd")]


def test_default_send_frame_parts_handles_typed_multidim_and_non_contiguous_memoryviews():
    conn = _DefaultPartsConn()

    raw = b"0123456789abcdef"
    conn.send_frame_parts([b"HEAD", memoryview(raw).cast("I"), b"TAIL"])
    assert bytes(conn.frames[-1]) == b"HEAD0123456789abcdefTAIL"

    multidim = memoryview(bytearray(raw)).cast("B").cast("I", shape=(2, 2))
    conn.send_frame_parts([b"HEAD", multidim, b"TAIL"])
    assert bytes(conn.frames[-1]) == b"HEAD0123456789abcdefTAIL"

    non_contig = memoryview(b"aXbYcZdW")[::2]
    conn.send_frame_parts([b"HEAD", non_contig, b"TAIL"])
    assert bytes(conn.frames[-1]) == b"HEADabcdTAIL"

    single_view = memoryview(raw).cast("I")
    conn.send_frame_parts([single_view])
    assert conn.frames[-1] is single_view


@pytest.mark.parametrize("secure", [False, True])
def test_socket_conn_send_frame_parts_handles_partial_writes(monkeypatch, secure):
    class _PartialSock:
        def __init__(self):
            self.sent = bytearray()

        def sendmsg(self, buffers, ancdata=(), flags=0):
            chunk = b"".join(bytes(b) for b in buffers)[:3]
            self.sent.extend(chunk)
            return len(chunk)

        def send(self, view, flags=0):
            chunk = bytes(view)[:3]
            self.sent.extend(chunk)
            return len(chunk)

    sock = _PartialSock()
    conn = SocketConnection.__new__(SocketConnection)
    conn.name = "test"
    conn.sock = sock
    conn.secure = secure
    conn.closing = False
    conn.send_timeout = 5.0
    monkeypatch.setattr("nvflare.fuel.f3.drivers.socket_conn.select.select", lambda _r, _w, _x, _t: ([], [sock], []))

    conn.send_frame_parts([b"header-", b"payload-1234"])
    assert bytes(sock.sent) == b"header-payload-1234"


def test_aio_conn_send_frame_parts_snapshots_mutable_buffers_only():
    captured_coros = []

    class _Ctx:
        def run_coro(self, coro):
            captured_coros.append(coro)

    class _Writer:
        def __init__(self):
            self.parts = None

        def writelines(self, parts):
            self.parts = list(parts)

        async def drain(self):
            pass

    conn = AioConnection.__new__(AioConnection)
    conn.aio_ctx = _Ctx()
    conn.writer = _Writer()
    conn.closing = False

    immutable = b"immutable-payload"
    immutable_view = memoryview(immutable)
    immutable_slice = immutable_view[2:9]
    mutable = bytearray(b"original-bytes")
    mutable_ro_source = bytearray(b"readonly-view!")
    mutable_ro_view = memoryview(mutable_ro_source).toreadonly()
    conn.send_frame_parts([mutable, mutable_ro_view, immutable_view, immutable_slice, immutable])
    mutable[:] = b"MUTATED!!bytes"
    mutable_ro_source[:] = b"CORRUPTED!!!!!"
    immutable_slice.release()
    immutable_view.release()

    asyncio.run(captured_coros[0])
    assert conn.writer.parts[0] == b"original-bytes"
    assert conn.writer.parts[1] == b"readonly-view!"
    assert isinstance(conn.writer.parts[2], memoryview)
    assert conn.writer.parts[2].obj is immutable
    assert bytes(conn.writer.parts[2]) == immutable
    assert isinstance(conn.writer.parts[3], memoryview)
    assert conn.writer.parts[3].obj is immutable
    assert bytes(conn.writer.parts[3]) == immutable[2:9]
    assert conn.writer.parts[4] is immutable


@pytest.mark.parametrize(
    "make_view",
    [
        lambda b: memoryview(b).cast("I"),
        lambda b: memoryview(b).cast("B", (4, 4)),
    ],
    ids=["cast_I", "2d"],
)
def test_aio_conn_send_frame_parts_normalizes_typed_and_multidim_views(make_view):
    captured_coros = []

    class _Ctx:
        def run_coro(self, coro):
            captured_coros.append(coro)

    class _Writer:
        def __init__(self):
            self.parts = None

        def writelines(self, parts):
            self.parts = list(parts)

        async def drain(self):
            pass

    conn = AioConnection.__new__(AioConnection)
    conn.aio_ctx = _Ctx()
    conn.writer = _Writer()
    conn.closing = False

    raw = b"0123456789abcdef"
    view = make_view(raw)
    conn.send_frame_parts([view])
    view.release()

    asyncio.run(captured_coros[0])
    part = conn.writer.parts[0]
    assert isinstance(part, memoryview)
    assert part.format == "B"
    assert part.ndim == 1
    assert len(part) == len(raw)
    assert part.obj is raw
    assert bytes(part) == raw


def test_non_contiguous_memoryview_avoids_scatter_gather_buffer_error():
    non_contig = memoryview(b"0" * 4096)[::2]
    assert not non_contig.c_contiguous
    assert len(non_contig) >= 1024

    parts_conn = _CaptureConn(override_parts=True)
    SfmConnection(parts_conn, Endpoint("local")).send_frame(Prefix(type=Types.DATA, app_id=1), {"h": 1}, non_contig)
    assert len(parts_conn.parts) == 1
    assert isinstance(parts_conn.parts[0][1], bytes)
    prefix = Prefix.from_bytes(parts_conn.parts[0][0])
    assert prefix.length == len(parts_conn.parts[0][0]) + len(non_contig.tobytes())
    assert parts_conn.parts[0][1] == non_contig.tobytes()

    captured_coros = []

    class _Ctx:
        def run_coro(self, coro):
            captured_coros.append(coro)

    class _Writer:
        def __init__(self):
            self.parts = None

        def writelines(self, parts):
            self.parts = list(parts)

        async def drain(self):
            pass

    aio_conn = AioConnection.__new__(AioConnection)
    aio_conn.aio_ctx = _Ctx()
    aio_conn.writer = _Writer()
    aio_conn.closing = False

    aio_conn.send_frame_parts([b"hdr", non_contig])
    asyncio.run(captured_coros[0])
    assert isinstance(aio_conn.writer.parts[1], bytes)
    assert aio_conn.writer.parts[1] == non_contig.tobytes()


def test_aio_conn_read_frame_above_prealloc_limit_completes():
    frame_size = _PREALLOC_LIMIT + 1
    expected = bytearray(frame_size)
    Prefix(length=frame_size, type=Types.DATA).to_buffer(expected, 0)
    expected[PREFIX_LEN:] = b"G" * (frame_size - PREFIX_LEN)
    view = memoryview(expected)

    class _ChunkReader:
        def __init__(self, data: memoryview, chunk_size: int):
            self._data = data
            self._pos = 0
            self._chunk_size = chunk_size

        async def read(self, n: int) -> bytes:
            take = min(n, self._chunk_size, len(self._data) - self._pos)
            out = bytes(self._data[self._pos : self._pos + take])
            self._pos += take
            return out

    conn = AioConnection.__new__(AioConnection)
    conn.handshake_complete = True
    conn.reader = _ChunkReader(view, chunk_size=256 * 1024)
    conn.frame_receiver = None

    frame = asyncio.run(conn._async_read_frame())
    assert isinstance(frame, bytearray)
    assert frame == expected


def test_aio_conn_crafted_large_prefix_eof_does_not_preallocate():
    prefix_buf = bytearray(PREFIX_LEN)
    Prefix(length=100 * 1024 * 1024, type=Types.DATA).to_buffer(prefix_buf, 0)

    async def read_crafted():
        reader = asyncio.StreamReader()
        reader.feed_data(bytes(prefix_buf))
        reader.feed_eof()
        conn = AioConnection.__new__(AioConnection)
        conn.reader = reader
        conn.frame_receiver = None
        await conn._async_read_frame()

    tracemalloc.start()
    try:
        with pytest.raises(asyncio.IncompleteReadError) as exc_info:
            asyncio.run(read_crafted())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert exc_info.value.expected == 100 * 1024 * 1024
    assert peak < 1024 * 1024


def test_aio_conn_read_frame_preallocates_bytearray():
    class _ChunkReader:
        def __init__(self, data: bytes, chunk_size: int):
            self._data = data
            self._pos = 0
            self._chunk_size = chunk_size

        async def read(self, n: int) -> bytes:
            take = min(n, self._chunk_size, len(self._data) - self._pos)
            out = self._data[self._pos : self._pos + take]
            self._pos += take
            return out

    payload = b"Q" * 100
    expected = bytearray(PREFIX_LEN + len(payload))
    Prefix(length=len(expected), type=Types.DATA).to_buffer(expected, 0)
    expected[PREFIX_LEN:] = payload

    conn = AioConnection.__new__(AioConnection)
    conn.handshake_complete = True
    conn.reader = _ChunkReader(bytes(expected), chunk_size=7)
    conn.frame_receiver = None

    frame = asyncio.run(conn._async_read_frame())
    assert isinstance(frame, bytearray)
    assert frame == expected


def test_aio_conn_read_frame_4mib_peak_under_6mib():
    frame_size = 4 * 1024 * 1024
    raw = bytearray(frame_size)
    Prefix(length=frame_size, type=Types.DATA).to_buffer(raw, 0)
    data = memoryview(raw)

    class _BoundedReader:
        def __init__(self, view: memoryview, chunk_size: int):
            self._view = view
            self._pos = 0
            self._chunk_size = chunk_size

        async def read(self, n: int) -> bytes:
            take = min(n, self._chunk_size, len(self._view) - self._pos)
            out = self._view[self._pos : self._pos + take]
            self._pos += take
            return out

    conn = AioConnection.__new__(AioConnection)
    conn.handshake_complete = True
    conn.reader = _BoundedReader(data, chunk_size=64 * 1024)
    conn.frame_receiver = None

    tracemalloc.start()
    try:
        frame = asyncio.run(conn._async_read_frame())
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert isinstance(frame, bytearray)
    assert len(frame) == frame_size
    assert peak < 6 * 1024 * 1024


def test_download_service_reply_externalizes_large_chunks_and_round_trips():
    service = make_service_no_monitor()
    chunk = b"D" * (2 * 1024 * 1024)
    obj = MockDownloadable([[chunk]])
    tx_id = service.new_transaction(cell=Mock(), timeout=60.0, num_receivers=1)
    ref_id = service.add_object(tx_id, obj)
    try:
        req = new_cell_message({MessageHeaderKey.ORIGIN: "receiver-1"}, {_PropKey.REF_ID: ref_id})
        reply = service._handle_download(req)
        assert reply.payload[_PropKey.DATA] == [chunk]

        encode_payload(reply, StreamHeaderKey.PAYLOAD_ENCODING, fobs_ctx={})
        assert isinstance(reply.payload, list)
        assert any(part is chunk for part in reply.payload)

        decode_payload(reply, StreamHeaderKey.PAYLOAD_ENCODING, fobs_ctx={})
        assert reply.payload[_PropKey.DATA] == [chunk]
    finally:
        service.delete_transaction(tx_id)


def test_download_service_reply_inline_chunk_backward_compatible():
    reply = make_reply("ok", body={_PropKey.STATUS: 0, _PropKey.STATE: {"chunk_idx": 1}, _PropKey.DATA: [b"inline"]})
    encode_payload(reply, StreamHeaderKey.PAYLOAD_ENCODING, fobs_ctx={})
    decode_payload(reply, StreamHeaderKey.PAYLOAD_ENCODING, fobs_ctx={})
    assert reply.payload[_PropKey.DATA] == [b"inline"]


class _ListStream(Stream):
    def __init__(self, chunks):
        super().__init__(sum(len(c) for c in chunks))
        self._chunks = list(chunks)

    def read(self, chunk_size: int) -> bytes:
        return self._chunks.pop(0) if self._chunks else b""


@pytest.mark.parametrize("chunks", [[b"small-rpc"], [b"X" * (1024 * 1024)]])
def test_tx_task_skips_buffer_allocation_for_single_or_direct_chunk(chunks):
    sent = []
    cell = Mock()
    cell.fire_and_forget.side_effect = lambda _ch, _tp, _tgt, msg, **_kw: sent.append(msg.payload) or {}
    stream = _ListStream(chunks)

    tracemalloc.start()
    try:
        task = TxTask(cell, 1024 * 1024, "ch", "tp", "peer", {}, stream, False, False, False)
        task.send_loop()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert task._buffer is None
    assert sent == chunks
    assert peak < 256 * 1024


def test_tx_task_lazily_allocates_buffer_when_coalescing_small_chunks():
    sent = []
    cell = Mock()
    cell.fire_and_forget.side_effect = lambda _ch, _tp, _tgt, msg, **_kw: sent.append(bytes(msg.payload)) or {}
    task = TxTask(cell, 16, "ch", "tp", "peer", {}, _ListStream([b"abc", b"def"]), False, False, False)
    assert task._buffer is None

    task.send_loop()

    assert task._buffer is not None
    assert sent == [b"abcdef"]


@pytest.mark.parametrize("return_view", [False, True], ids=["bytearray", "memoryview"])
def test_tx_task_snapshots_reusable_mutable_short_reads(return_view):
    class _ReusableBufferStream(Stream):
        def __init__(self, chunks):
            super().__init__(sum(len(c) for c in chunks))
            self._chunks = list(chunks)
            self._buf = bytearray(max(len(c) for c in chunks))

        def read(self, _chunk_size: int):
            if not self._chunks:
                return b""
            data = self._chunks.pop(0)
            self._buf[: len(data)] = data
            return memoryview(self._buf) if return_view else self._buf

    sent = []
    cell = Mock()
    cell.fire_and_forget.side_effect = lambda _ch, _tp, _tgt, msg, **_kw: sent.append(bytes(msg.payload)) or {}
    task = TxTask(cell, 16, "ch", "tp", "peer", {}, _ReusableBufferStream([b"abc", b"def"]), False, False, False)

    task.send_loop()

    assert sent == [b"abcdef"]


def test_aio_conn_pre_handshake_stalled_frame_at_prealloc_limit_does_not_preallocate():
    prefix_buf = bytearray(PREFIX_LEN)
    Prefix(length=_PREALLOC_LIMIT, type=Types.DATA).to_buffer(prefix_buf, 0)

    async def read_stalled():
        reader = asyncio.StreamReader()
        reader.feed_data(bytes(prefix_buf))
        conn = AioConnection.__new__(AioConnection)
        conn.reader = reader
        conn.frame_receiver = None
        task = asyncio.create_task(conn._async_read_frame())
        await asyncio.sleep(0.05)
        assert not task.done()
        current, peak = tracemalloc.get_traced_memory()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return current, peak

    tracemalloc.start()
    try:
        current, peak = asyncio.run(read_stalled())
    finally:
        tracemalloc.stop()

    assert current < 256 * 1024
    assert peak < 256 * 1024
    assert aio_conn_module._pending_bytes == 0


def test_aio_conn_pre_handshake_pending_bytes_cap_rejects_and_releases(monkeypatch):
    monkeypatch.setattr(aio_conn_module, "_PENDING_BYTES_LIMIT", 1024)
    payload = b"X" * 2048
    frame = bytearray(PREFIX_LEN + len(payload))
    Prefix(length=len(frame), type=Types.DATA).to_buffer(frame, 0)
    frame[PREFIX_LEN:] = payload

    async def read_over_limit():
        reader = asyncio.StreamReader()
        reader.feed_data(bytes(frame))
        reader.feed_eof()
        conn = AioConnection.__new__(AioConnection)
        conn.reader = reader
        conn.frame_receiver = None
        await conn._async_read_frame()

    with pytest.raises(CommError) as exc_info:
        asyncio.run(read_over_limit())
    assert exc_info.value.code == CommError.BAD_DATA
    assert aio_conn_module._pending_bytes == 0


def test_aio_conn_pre_handshake_per_conn_cap_rejects_and_releases(monkeypatch):
    monkeypatch.setattr(aio_conn_module, "_PREALLOC_LIMIT", 1024)
    monkeypatch.setattr(aio_conn_module, "_PENDING_BYTES_LIMIT", 64 * 1024)
    payload = b"Z" * 2048
    frame = bytearray(PREFIX_LEN + len(payload))
    Prefix(length=len(frame), type=Types.DATA).to_buffer(frame, 0)
    frame[PREFIX_LEN:] = payload

    async def read_over_limit():
        reader = asyncio.StreamReader()
        reader.feed_data(bytes(frame))
        reader.feed_eof()
        conn = AioConnection.__new__(AioConnection)
        conn.reader = reader
        conn.frame_receiver = None
        await conn._async_read_frame()

    with pytest.raises(CommError) as exc_info:
        asyncio.run(read_over_limit())
    assert exc_info.value.code == CommError.BAD_DATA
    assert "Pre-handshake frame pending bytes limit exceeded" in str(exc_info.value)
    assert aio_conn_module._pending_bytes == 0


def test_aio_conn_releases_pending_bytes_when_handshake_completes_mid_frame(monkeypatch):
    monkeypatch.setattr(aio_conn_module, "_PENDING_BYTES_LIMIT", 1024)
    payload = b"Y" * 2048
    frame = bytearray(PREFIX_LEN + len(payload))
    Prefix(length=len(frame), type=Types.DATA).to_buffer(frame, 0)
    frame[PREFIX_LEN:] = payload

    class _FlipReader:
        def __init__(self, conn):
            self._conn = conn
            self._chunks = [bytes(frame[:PREFIX_LEN]), b"Y" * 512, b"Y" * 1536]

        async def read(self, _n: int) -> bytes:
            if len(self._chunks) == 1:
                self._conn.handshake_complete = True
            return self._chunks.pop(0) if self._chunks else b""

    async def read_frame():
        conn = AioConnection.__new__(AioConnection)
        conn.reader = _FlipReader(conn)
        conn.frame_receiver = None
        return await conn._async_read_frame()

    received = asyncio.run(read_frame())
    assert received == frame
    assert aio_conn_module._pending_bytes == 0


def _make_pre_handshake_data_frame(size: int) -> bytes:
    buf = bytearray(size)
    Prefix(length=size, type=Types.DATA, app_id=1).to_buffer(buf, 0)
    return bytes(buf)


def _make_paused_conn_manager():
    from concurrent.futures import ThreadPoolExecutor

    cm = ConnManager(Endpoint("local"))
    cm.frame_mgr_executor.shutdown(wait=True)
    cm.frame_mgr_executor = ThreadPoolExecutor(max_workers=1)
    started = threading.Event()
    release = threading.Event()

    def _block():
        started.set()
        release.wait(timeout=5)

    blocker = cm.frame_mgr_executor.submit(_block)
    assert started.wait(timeout=5)
    return cm, release, blocker


def _run_read_loop(data: bytes, cm: ConnManager):
    from nvflare.fuel.f3.connection import ConnState
    from nvflare.fuel.f3.sfm.conn_manager import SfmFrameReceiver

    async def _run():
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        conn = AioConnection.__new__(AioConnection)
        conn.reader = reader
        conn.closing = False
        conn.name = "test-aio"
        conn.state = ConnState.IDLE
        sfm_conn = SfmConnection(conn, Endpoint("local"))
        conn.register_frame_receiver(SfmFrameReceiver(cm, sfm_conn))
        await conn.read_loop()

    asyncio.run(_run())


def test_aio_conn_pre_handshake_queued_frames_stay_within_pending_budget(monkeypatch):
    monkeypatch.setattr(aio_conn_module, "_PENDING_BYTES_LIMIT", 1024)
    frame = _make_pre_handshake_data_frame(512)
    cm, release_worker, blocker = _make_paused_conn_manager()
    submitted = []
    real_submit = cm.frame_mgr_executor.submit

    def _record_submit(*args, **kwargs):
        fut = real_submit(*args, **kwargs)
        submitted.append(fut)
        return fut

    monkeypatch.setattr(cm.frame_mgr_executor, "submit", _record_submit)
    try:
        _run_read_loop(frame * 8, cm)

        assert len(submitted) == 2
        assert aio_conn_module._pending_bytes == 1024

        release_worker.set()
        blocker.result(timeout=5)
        for fut in submitted:
            fut.result(timeout=5)

        assert aio_conn_module._pending_bytes == 0
    finally:
        release_worker.set()
        cm.stop()


def test_aio_conn_pre_handshake_cancelled_and_failed_submit_release_pending_bytes(monkeypatch):
    monkeypatch.setattr(aio_conn_module, "_PENDING_BYTES_LIMIT", 1024)
    frame = _make_pre_handshake_data_frame(512)

    cm, release_worker, blocker = _make_paused_conn_manager()
    submitted = []
    real_submit = cm.frame_mgr_executor.submit

    def _record_submit(*args, **kwargs):
        fut = real_submit(*args, **kwargs)
        submitted.append(fut)
        return fut

    monkeypatch.setattr(cm.frame_mgr_executor, "submit", _record_submit)
    try:
        _run_read_loop(frame, cm)
        assert len(submitted) == 1
        assert aio_conn_module._pending_bytes == 512
        assert submitted[0].cancel()
        assert aio_conn_module._pending_bytes == 0

        release_worker.set()
        blocker.result(timeout=5)
    finally:
        release_worker.set()
        cm.stop()

    for exc in (RuntimeError("executor down"), OSError("submit boom")):
        cm = ConnManager(Endpoint("local"))
        try:
            monkeypatch.setattr(cm.frame_mgr_executor, "submit", Mock(side_effect=exc))
            _run_read_loop(frame, cm)
            assert aio_conn_module._pending_bytes == 0
        finally:
            cm.stop()

    cm = ConnManager(Endpoint("local"))
    try:
        from nvflare.fuel.f3.connection import ConnState
        from nvflare.fuel.f3.sfm.conn_manager import SfmFrameReceiver

        conn = AioConnection.__new__(AioConnection)
        conn.name = "test-aio"
        conn.state = ConnState.IDLE
        sfm_conn = SfmConnection(conn, Endpoint("local"))
        reservation = aio_conn_module._PendingReservation()
        reservation.reserve(512)
        assert aio_conn_module._pending_bytes == 512
        monkeypatch.setattr(sfm_conn, "record_receive_activity", Mock(side_effect=RuntimeError("activity boom")))
        SfmFrameReceiver(cm, sfm_conn).process_frame_with_release(frame, reservation.release)
        assert aio_conn_module._pending_bytes == 0
    finally:
        cm.stop()

    async def cancel_stalled_read_loop():
        stalled = asyncio.Event()
        chunks = [frame[:PREFIX_LEN], frame[PREFIX_LEN : PREFIX_LEN + 100]]

        class _StallReader:
            async def read(self, _n: int) -> bytes:
                if chunks:
                    return chunks.pop(0)
                stalled.set()
                await asyncio.Event().wait()

        conn = AioConnection.__new__(AioConnection)
        conn.reader = _StallReader()
        conn.closing = False
        conn.name = "test-aio"
        conn.state = ConnState.IDLE
        conn.frame_receiver = None
        task = asyncio.create_task(conn.read_loop())
        await stalled.wait()
        assert aio_conn_module._pending_bytes == PREFIX_LEN + 100
        task.cancel()
        await task

    asyncio.run(cancel_stalled_read_loop())
    assert aio_conn_module._pending_bytes == 0


@pytest.mark.parametrize("use_parts", [False, True])
def test_socket_conn_send_frame_parts_backpressure_timeout(monkeypatch, use_parts):
    class _WouldBlockSock:
        def __init__(self):
            self.closed = False

        def sendmsg(self, buffers, ancdata=(), flags=0):
            raise BlockingIOError(11, "Resource temporarily unavailable")

        def send(self, view, flags=0):
            raise BlockingIOError(11, "Resource temporarily unavailable")

        def shutdown(self, _how):
            pass

        def close(self):
            self.closed = True

    sock = _WouldBlockSock()
    conn = SocketConnection.__new__(SocketConnection)
    conn.name = "test-bp"
    conn.sock = sock
    conn.secure = False
    conn.closing = False
    conn.send_timeout = 0.05
    monkeypatch.setattr("nvflare.fuel.f3.drivers.socket_conn.select.select", lambda _r, _w, _x, _t: ([], [sock], []))

    parts = [b"header", b"payload"] if use_parts else [b"single"]
    with pytest.raises(CommError) as exc_info:
        conn.send_frame_parts(parts)
    assert exc_info.value.code == CommError.TIMEOUT
    assert conn.closing is True
    assert sock.closed is True


def test_sfm_send_frame_normalizes_typed_and_multidim_views():
    raw = bytes(i % 256 for i in range(4096))
    typed_view = memoryview(raw).cast("I")
    two_d_view = memoryview(raw).cast("B", shape=(64, 64))
    non_contig = memoryview(raw)[::2]

    for view, expected_len in [(typed_view, 4096), (two_d_view, 4096), (non_contig, 2048)]:
        conn = _CaptureConn(override_parts=True)
        sfm_conn = SfmConnection(conn, Endpoint("local"))
        sfm_conn.send_frame(Prefix(type=Types.DATA, app_id=1), None, view)
        assert len(conn.parts) == 1
        header_buf, sent_payload = conn.parts[0]
        prefix = Prefix.from_bytes(header_buf)
        assert prefix.length == PREFIX_LEN + expected_len
        assert len(sent_payload) == expected_len
        assert bytes(sent_payload) == view.tobytes()


def test_socket_conn_send_frame_parts_short_write_inside_typed_element_two_frames(monkeypatch):
    raw = bytes(i % 256 for i in range(4096))
    typed_payload = memoryview(raw).cast("I")
    header = bytearray(PREFIX_LEN)
    Prefix(length=PREFIX_LEN + len(raw), type=Types.DATA, app_id=1).to_buffer(header, 0)

    class _ScriptedSock:
        def __init__(self):
            self.sent = bytearray()
            self.first_write = True

        def sendmsg(self, buffers, ancdata=(), flags=0):
            flat = b"".join(bytes(b) for b in buffers)
            n = 21 if self.first_write else len(flat)
            self.first_write = False
            self.sent.extend(flat[:n])
            return n

        def send(self, view, flags=0):
            data = bytes(view)
            self.sent.extend(data)
            return len(data)

    sock = _ScriptedSock()
    conn = SocketConnection.__new__(SocketConnection)
    conn.name = "test-typed"
    conn.sock = sock
    conn.secure = False
    conn.closing = False
    conn.send_timeout = 5.0
    monkeypatch.setattr("nvflare.fuel.f3.drivers.socket_conn.select.select", lambda _r, _w, _x, _t: ([], [sock], []))

    conn.send_frame_parts([header, typed_payload])
    conn.send_frame_parts([header, typed_payload])

    expected_frame = bytes(header) + raw
    assert len(sock.sent) == len(expected_frame) * 2
    assert bytes(sock.sent) == expected_frame + expected_frame


def test_core_cell_wants_memoryview_narrows_to_fobs_and_stream_data():
    from nvflare.fuel.f3.cellnet.core_cell import CoreCell
    from nvflare.fuel.f3.cellnet.defs import Encoding, MessageHeaderKey
    from nvflare.fuel.f3.streaming.stream_const import STREAM_CHANNEL, STREAM_DATA_TOPIC

    cell = CoreCell.__new__(CoreCell)

    assert cell.wants_memoryview({MessageHeaderKey.PAYLOAD_ENCODING: Encoding.FOBS})
    assert cell.wants_memoryview(
        {
            MessageHeaderKey.PAYLOAD_ENCODING: Encoding.BYTES,
            MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
            MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
        }
    )
    assert not cell.wants_memoryview(
        {
            MessageHeaderKey.PAYLOAD_ENCODING: Encoding.BYTES,
            MessageHeaderKey.CHANNEL: "app",
            MessageHeaderKey.TOPIC: "raw",
        }
    )
    assert not cell.wants_memoryview(None)
    assert not cell.wants_memoryview({})


def test_process_frame_task_preserves_raw_bytes_payload_type_for_core_cell():
    from nvflare.fuel.f3.cellnet.core_cell import CoreCell
    from nvflare.fuel.f3.cellnet.defs import Encoding, MessageHeaderKey
    from nvflare.fuel.f3.streaming.stream_const import STREAM_CHANNEL, STREAM_DATA_TOPIC

    class _CoreCellLikeReceiver(_CaptureReceiver):
        accepts_memoryview = True

        def wants_memoryview(self, headers):
            return CoreCell.wants_memoryview(self, headers)

    class _LegacyOptInReceiver:
        accepts_memoryview = True

        def __init__(self):
            self.messages = []

        def process_message(self, endpoint, connection, app_id, message):
            self.messages.append(message)

    cm = ConnManager(Endpoint("local"))
    try:
        core_receiver = _CoreCellLikeReceiver()
        legacy_receiver = _LegacyOptInReceiver()
        cm.register_message_receiver(1, core_receiver)
        cm.register_message_receiver(2, legacy_receiver)
        conn = _DefaultPartsConn()
        sfm_conn = SfmConnection(conn, Endpoint("local"))
        sfm_conn.sfm_endpoint = SfmEndpoint(Endpoint("peer"))

        def _send(app_id, headers, payload_bytes):
            header_bytes = msgpack.packb(headers)
            buf = bytearray(PREFIX_LEN) + header_bytes + payload_bytes
            Prefix(length=len(buf), header_len=len(header_bytes), type=Types.DATA, app_id=app_id).to_buffer(buf, 0)
            cm.process_frame_task(sfm_conn, buf)

        raw_headers = {
            MessageHeaderKey.PAYLOAD_ENCODING: Encoding.BYTES,
            MessageHeaderKey.CHANNEL: "app",
            MessageHeaderKey.TOPIC: "echo",
        }
        fobs_headers = {MessageHeaderKey.PAYLOAD_ENCODING: Encoding.FOBS}
        stream_headers = {
            MessageHeaderKey.PAYLOAD_ENCODING: Encoding.BYTES,
            MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
            MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
        }

        _send(1, raw_headers, b"hello")
        assert isinstance(core_receiver.messages[-1].payload, bytearray)
        assert core_receiver.messages[-1].payload.decode("utf-8") == "hello"

        conn.prefers_bytes_payload = True
        _send(1, raw_headers, b"hello")
        assert isinstance(core_receiver.messages[-1].payload, bytes)
        assert core_receiver.messages[-1].payload.decode("utf-8") == "hello"

        _send(1, fobs_headers, b"fobs-bytes")
        assert isinstance(core_receiver.messages[-1].payload, memoryview)
        assert bytes(core_receiver.messages[-1].payload) == b"fobs-bytes"

        _send(1, stream_headers, b"chunk-bytes")
        assert isinstance(core_receiver.messages[-1].payload, memoryview)
        assert bytes(core_receiver.messages[-1].payload) == b"chunk-bytes"

        _send(2, raw_headers, b"legacy")
        assert isinstance(legacy_receiver.messages[-1].payload, memoryview)
        assert bytes(legacy_receiver.messages[-1].payload) == b"legacy"
    finally:
        cm.stop()
