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

import copy
import os
import tempfile
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from nvflare.apis.fl_constant import ProcessType, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import ReturnCode, Shareable, make_reply
from nvflare.apis.streaming import StreamableEngine, StreamContextKey
from nvflare.app_common.logging.constants import LIVE_LOG_TOPIC, Channels
from nvflare.app_common.streamers import log_streamer
from nvflare.app_common.streamers.log_streamer import (
    KEY_DATA,
    KEY_DATA_SIZE,
    KEY_EOF,
    KEY_FILE_NAME,
    KEY_HEARTBEAT,
    LogChunkConsumerFactory,
    LogStreamer,
    _LogTailProducer,
    dispatch_stream_done,
)
from nvflare.private.stream_runner import TOPIC_STREAM_ABORT, TOPIC_STREAM_REQUEST, HeaderKey, ObjectStreamer
from tests.timing_utils import ManualClock, isolate_time


def _make_heartbeat():
    heartbeat = Shareable()
    heartbeat[KEY_HEARTBEAT] = True
    heartbeat[KEY_DATA] = None
    heartbeat[KEY_DATA_SIZE] = 0
    heartbeat[KEY_EOF] = False
    return heartbeat


def test_stream_done_callback_is_scoped_per_stream():
    calls = []

    def stream_done_cb(stream_ctx, fl_ctx, **kwargs):
        calls.append(stream_ctx[KEY_FILE_NAME])

    factory = LogChunkConsumerFactory(
        chunk_received_cb=None,
        idle_timeout=0.0,
        stream_done_cb=stream_done_cb,
        cb_kwargs={},
    )

    stream_ctx_1 = {KEY_FILE_NAME: "one.log"}
    stream_ctx_2 = {KEY_FILE_NAME: "two.log"}

    factory.get_consumer(stream_ctx_1, None)
    factory.get_consumer(stream_ctx_2, None)

    dispatch_stream_done(stream_ctx_1, None)
    dispatch_stream_done(stream_ctx_1, None)
    dispatch_stream_done(stream_ctx_2, None)

    assert calls == ["one.log", "two.log"]


def test_stream_started_callback_is_called_once_per_accepted_stream():
    calls = []

    def stream_started_cb(stream_ctx, fl_ctx, **kwargs):
        calls.append(stream_ctx[KEY_FILE_NAME])

    factory = LogChunkConsumerFactory(
        chunk_received_cb=None,
        idle_timeout=0.0,
        stream_done_cb=None,
        cb_kwargs={},
        stream_started_cb=stream_started_cb,
    )

    factory.get_consumer({KEY_FILE_NAME: "one.log"}, None)
    factory.get_consumer({KEY_FILE_NAME: "two.log"}, None)

    assert calls == ["one.log", "two.log"]


def test_consumer_start_error_survives_failed_rollback():
    rollback = Mock(side_effect=ValueError("rollback failed"))
    done = Mock()
    factory = LogChunkConsumerFactory(None, 0.0, done, {}, stream_started_cb=Mock(return_value=rollback))
    stream_ctx = {KEY_FILE_NAME: "log.json"}
    with patch.object(log_streamer, "_LogChunkConsumer", side_effect=RuntimeError("startup failed")):
        with pytest.raises(RuntimeError, match="startup failed"):
            factory.get_consumer(stream_ctx, None)

    rollback.assert_called_once_with()
    dispatch_stream_done(stream_ctx, None)
    done.assert_not_called()


def test_rejected_stream_does_not_start_a_consumer_or_watchdog():
    started = Mock(return_value=False)
    done = Mock()
    factory = LogChunkConsumerFactory(
        chunk_received_cb=None,
        idle_timeout=30.0,
        stream_done_cb=done,
        cb_kwargs={},
        stream_started_cb=started,
    )
    stream_ctx = {KEY_FILE_NAME: "late.log"}

    with patch("nvflare.app_common.streamers.log_streamer._LogChunkConsumer") as consumer:
        assert factory.get_consumer(stream_ctx, None) is None

    consumer.assert_not_called()
    started.assert_called_once_with(stream_ctx, None)
    dispatch_stream_done(stream_ctx, None)
    done.assert_not_called()


def test_idle_timeout_ends_each_stream_independently(monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(log_streamer, "time", clock)
    # Drive the real watchdog body one pass at a time, without starting workers.
    monkeypatch.setattr(
        log_streamer, "threading", SimpleNamespace(Thread=Mock(), Event=threading.Event, Lock=threading.Lock)
    )
    ended = []
    fl_ctx = Mock(spec=FLContext)
    fl_ctx.get_run_abort_signal.return_value = None

    def stream_done_cb(stream_ctx, fl_ctx, **kwargs):
        ended.append((stream_ctx[KEY_FILE_NAME], stream_ctx[StreamContextKey.RC]))

    factory = LogChunkConsumerFactory(
        chunk_received_cb=None,
        idle_timeout=30.0,
        stream_done_cb=stream_done_cb,
        cb_kwargs={},
    )

    stream1_event = threading.Event()
    stream2_event = threading.Event()
    stream_ctx_1 = {KEY_FILE_NAME: "one.log"}
    stream_ctx_2 = {KEY_FILE_NAME: "two.log"}

    def end_stream_1(rc, callback_fl_ctx):
        stream_ctx_1[StreamContextKey.RC] = rc
        dispatch_stream_done(stream_ctx_1, callback_fl_ctx)
        stream1_event.set()

    def end_stream_2(rc, callback_fl_ctx):
        stream_ctx_2[StreamContextKey.RC] = rc
        dispatch_stream_done(stream_ctx_2, callback_fl_ctx)
        stream2_event.set()

    stream_ctx_1[StreamContextKey.END_STREAM] = end_stream_1
    stream_ctx_2[StreamContextKey.END_STREAM] = end_stream_2

    consumer_1 = factory.get_consumer(stream_ctx_1, fl_ctx)
    consumer_2 = factory.get_consumer(stream_ctx_2, fl_ctx)

    # Send a heartbeat to consumer_1 only — this resets its idle clock.
    consumer_1.consume(_make_heartbeat(), stream_ctx_1, fl_ctx)

    clock.advance(15.0)
    consumer_2.consume(_make_heartbeat(), stream_ctx_2, fl_ctx)
    clock.advance(15.0)
    with patch.object(consumer_1._done, "wait", side_effect=[False, True]):
        consumer_1._watchdog()
    with patch.object(consumer_2._done, "wait", side_effect=[False, True]):
        consumer_2._watchdog()
    assert stream1_event.is_set()
    assert not stream2_event.is_set()
    clock.advance(15.0)
    with patch.object(consumer_2._done, "wait", side_effect=[False, True]):
        consumer_2._watchdog()
    assert stream2_event.is_set()

    assert ended == [
        ("one.log", "TIMEOUT"),
        ("two.log", "TIMEOUT"),
    ]


def test_idle_timeout_cleans_up_stream_even_without_fl_ctx():
    ended = []

    def stream_done_cb(stream_ctx, fl_ctx, **kwargs):
        ended.append((stream_ctx[KEY_FILE_NAME], stream_ctx[StreamContextKey.RC], fl_ctx))

    factory = LogChunkConsumerFactory(
        chunk_received_cb=None,
        idle_timeout=0.2,
        stream_done_cb=stream_done_cb,
        cb_kwargs={},
    )

    stream_ctx = {KEY_FILE_NAME: "orphaned.log"}
    stream_done_event = threading.Event()

    def end_stream(rc, callback_fl_ctx):
        stream_ctx[StreamContextKey.RC] = rc
        dispatch_stream_done(stream_ctx, callback_fl_ctx)
        stream_done_event.set()

    stream_ctx[StreamContextKey.END_STREAM] = end_stream
    factory.get_consumer(stream_ctx, None)

    assert stream_done_event.wait(timeout=2.0)
    assert ended == [("orphaned.log", "TIMEOUT", None)]


def test_stream_log_rejects_liveness_interval_not_less_than_idle_timeout():
    fl_ctx = Mock(spec=FLContext)
    fl_ctx.get_engine.return_value = Mock()

    with pytest.raises(ValueError, match="liveness_interval"):
        LogStreamer.stream_log(
            channel="channel",
            topic="topic",
            stream_ctx={},
            targets=["server"],
            file_name="/tmp/test.log",
            fl_ctx=fl_ctx,
            stop_event=threading.Event(),
            liveness_interval=10.0,
            idle_timeout=10.0,
        )


@pytest.mark.parametrize("completed", [True, False])
def test_only_live_logs_wait_for_cleanup_writes(tmp_path, monkeypatch, completed):
    path = tmp_path / "error_log.txt"
    path.write_bytes(b"first")
    stop = threading.Event()
    # Even a live stream may be stopped before its worker starts.
    if not completed:
        stop.set()
    producer = _LogTailProducer(str(path), 1024, 5.0, 0.5, stop, 10.0, completed=completed)
    ctx = FLContext()
    sleeps = []

    def drain(interval):
        sleeps.append(interval)
        assert len(sleeps) <= 2
        if len(sleeps) == 1:
            with path.open("ab") as f:
                f.write(b"last")

    isolate_time(monkeypatch, log_streamer).sleep = drain
    try:
        assert producer.produce({}, ctx)[0][KEY_DATA] == b"first"
        if not completed:
            assert producer.produce({}, ctx)[0][KEY_DATA] == b"last"
        assert producer.produce({}, ctx)[0][KEY_EOF]
        assert sleeps == ([] if completed else [0.5, 0.5])
    finally:
        producer.close()


@pytest.mark.parametrize("outcome", ["success", "shutdown", "shutdown_during_bootstrap"])
def test_completed_parent_log_never_queues_a_late_abort(tmp_path, outcome):
    path = tmp_path / "error_log.txt"
    path.write_bytes(b"ab")
    ctx = FLContext()
    ctx.put(ReservedKey.PROCESS_TYPE, ProcessType.CLIENT_PARENT, private=True, sticky=False)
    stop = threading.Event()
    sent = []

    def send(topic, request, timeout, **kwargs):
        sent.append((topic, request.get(KEY_DATA), timeout))
        if outcome != "success":
            stop.set()
        if outcome == "shutdown_during_bootstrap" and topic == TOPIC_STREAM_REQUEST:
            return {"server": make_reply(ReturnCode.EXECUTION_EXCEPTION)}
        return {"server": make_reply(ReturnCode.OK)}

    streamer = ObjectStreamer(Mock(send_aux_request=send))
    engine = Mock(spec=StreamableEngine)
    engine.stream_objects.side_effect = streamer.stream
    ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
    try:
        rc, _ = LogStreamer.stream_log(
            Channels.LOG_STREAMING_CHANNEL,
            LIVE_LOG_TOPIC,
            {},
            ["server"],
            str(path),
            ctx,
            completed=True,
            stop_event=stop,
            chunk_size=1,
        )
    finally:
        streamer.shutdown()
    assert all(timeout > 0 for _, _, timeout in sent)
    frames = [(topic, data) for topic, data, _ in sent]
    expected = [(TOPIC_STREAM_REQUEST, b"a")]
    if outcome == "shutdown_during_bootstrap":
        assert rc == ReturnCode.TASK_ABORTED
    if outcome != "success":
        expected.append((TOPIC_STREAM_ABORT, None))
    else:
        expected.extend([(TOPIC_STREAM_REQUEST, b"b"), (TOPIC_STREAM_REQUEST, None)])
    assert frames == expected


def _make_producer(file_path: str) -> _LogTailProducer:
    return _LogTailProducer(
        file_name=file_path,
        chunk_size=1024,
        chunk_timeout=5.0,
        poll_interval=0.5,
        stop_event=threading.Event(),
        liveness_interval=10.0,
    )


def _produce_data_chunk(producer: _LogTailProducer):
    """Drive produce() once for a data chunk, with abort_signal absent."""
    fl_ctx = Mock(spec=FLContext)
    fl_ctx.get_run_abort_signal.return_value = None
    return producer.produce({}, fl_ctx)


def test_first_chunk_execution_exception_is_transient_and_retries():
    """Bootstrap miss: first reply is EXECUTION_EXCEPTION; producer must roll back
    the file offset and not log an ERROR. The same bytes should be re-emitted on
    the next produce() call."""
    with tempfile.NamedTemporaryFile("wb", suffix=".log", delete=False) as f:
        f.write(b"hello world")
        path = f.name
    try:
        producer = _make_producer(path)
        first_request, _ = _produce_data_chunk(producer)
        assert first_request[KEY_DATA] == b"hello world"

        replies = {"server": make_reply(ReturnCode.EXECUTION_EXCEPTION)}
        result = producer.process_replies(replies, {}, Mock(spec=FLContext))
        assert result is False  # this stream ends; stream_log() starts a new one
        assert producer.restart_stream is True
        assert producer._first_ok_received is False
        assert producer._bootstrap_miss_count == 1

        retry_request, _ = _produce_data_chunk(producer)
        assert retry_request[KEY_DATA] == b"hello world"  # bytes re-emitted, not lost
    finally:
        producer.close()
        os.unlink(path)


def test_first_chunk_execution_exception_on_heartbeat_does_not_seek():
    """Heartbeats don't move the file pointer, so the bootstrap-tolerant path
    must not attempt to seek the (possibly None) file handle."""
    producer = _LogTailProducer(
        file_name="/nonexistent/log/path",  # forces self.file = None
        chunk_size=1024,
        chunk_timeout=5.0,
        poll_interval=0.5,
        stop_event=threading.Event(),
        liveness_interval=10.0,
    )
    producer._last_was_data = False  # simulate heartbeat last-emit
    replies = {"server": make_reply(ReturnCode.EXECUTION_EXCEPTION)}
    result = producer.process_replies(replies, {}, Mock(spec=FLContext))
    assert result is False  # transient miss: stream_log() starts a new stream
    assert producer.restart_stream is True
    assert producer._first_ok_received is False
    assert producer._bootstrap_miss_count == 1


def test_execution_exception_after_first_ok_still_ends_stream():
    """Once the receiver has acked at least one chunk OK, subsequent failures
    must surface as real errors (return False to terminate the stream),
    matching the pre-fix behavior for steady-state failures."""
    with tempfile.NamedTemporaryFile("wb", suffix=".log", delete=False) as f:
        f.write(b"x")
        path = f.name
    try:
        producer = _make_producer(path)
        producer._first_ok_received = True  # simulate prior success
        producer._last_was_data = True
        replies = {"server": make_reply(ReturnCode.EXECUTION_EXCEPTION)}
        result = producer.process_replies(replies, {}, Mock(spec=FLContext))
        assert result is False  # stream should tear down
        assert producer.restart_stream is False
    finally:
        producer.close()
        os.unlink(path)


def test_process_replies_tolerates_falsy_replies_after_first_ok():
    producer = _LogTailProducer(
        file_name="/nonexistent/log/path",
        chunk_size=1024,
        chunk_timeout=5.0,
        poll_interval=0.5,
        stop_event=threading.Event(),
        liveness_interval=10.0,
    )
    try:
        producer._first_ok_received = True

        assert producer.process_replies(None, {}, Mock(spec=FLContext)) is None
        assert producer.process_replies({}, {}, Mock(spec=FLContext)) is None

        producer.eof = True
        assert producer.process_replies(None, {}, Mock(spec=FLContext)) == {}
        assert producer.process_replies({}, {}, Mock(spec=FLContext)) == {}
    finally:
        producer.close()


def test_persistent_bootstrap_execution_exception_is_capped():
    """A receiver that never acks OK should eventually surface as a real
    failure instead of retrying the same first chunk forever."""
    with tempfile.NamedTemporaryFile("wb", suffix=".log", delete=False) as f:
        f.write(b"never acked")
        path = f.name
    try:
        producer = _make_producer(path)
        first_request, _ = _produce_data_chunk(producer)
        assert first_request[KEY_DATA] == b"never acked"

        replies = {"server": make_reply(ReturnCode.EXECUTION_EXCEPTION)}
        for i in range(producer._MAX_BOOTSTRAP_MISSES):
            producer.restart_stream = False
            result = producer.process_replies(replies, {}, Mock(spec=FLContext))
            assert result is False
            assert producer.restart_stream is True
            assert producer._bootstrap_miss_count == i + 1

        producer.restart_stream = False
        result = producer.process_replies(replies, {}, Mock(spec=FLContext))
        assert result is False
        assert producer.restart_stream is False
        assert producer._first_ok_received is False
        assert producer._bootstrap_miss_count == producer._MAX_BOOTSTRAP_MISSES
    finally:
        producer.close()
        os.unlink(path)


def test_first_chunk_ok_flips_strict_mode():
    """A first OK reply must flip the producer into strict mode so the next
    failure is treated as a real error rather than another transient miss."""
    with tempfile.NamedTemporaryFile("wb", suffix=".log", delete=False) as f:
        f.write(b"abc")
        path = f.name
    try:
        producer = _make_producer(path)
        producer._last_was_data = True
        producer._bootstrap_miss_count = 3
        ok_replies = {"server": make_reply(ReturnCode.OK)}
        producer.process_replies(ok_replies, {}, Mock(spec=FLContext))
        assert producer._first_ok_received is True
        assert producer._bootstrap_miss_count == 0

        fail_replies = {"server": make_reply(ReturnCode.EXECUTION_EXCEPTION)}
        result = producer.process_replies(fail_replies, {}, Mock(spec=FLContext))
        assert result is False
        assert producer.restart_stream is False
    finally:
        producer.close()
        os.unlink(path)


class _LoopbackAuxRunner:
    """Hands each request, as the copy a wire would carry, to the handler registered for its topic."""

    def __init__(self):
        self.handlers = {}
        self.stream_requests = []

    def register_aux_message_handler(self, topic, message_handle_func):
        self.handlers[topic] = message_handle_func

    def send_aux_request(self, topic, targets, request, fl_ctx, **kwargs):
        request = copy.deepcopy(request)
        if topic == TOPIC_STREAM_REQUEST:
            self.stream_requests.append(request)
        return {target: self.handlers[topic](topic, request, fl_ctx) for target in targets}


def _stream_log_to_late_receiver(log_path, appended: bytes, chunk_size=None):
    """Stream a stopped log to a receiver that registers, and sees the log grow, only after the first request."""
    aux_runner = _LoopbackAuxRunner()
    streamer = ObjectStreamer(aux_runner)
    received = []
    handle_request = aux_runner.handlers[TOPIC_STREAM_REQUEST]

    def register_after_first_request(aux_topic, request, fl_ctx):
        reply = handle_request(aux_topic, request, fl_ctx)
        if len(aux_runner.stream_requests) == 1:
            streamer.register_stream_processing(
                "channel",
                "topic",
                LogChunkConsumerFactory(
                    chunk_received_cb=lambda data, stream_ctx, fl_ctx: received.append(data),
                    idle_timeout=0.0,
                    stream_done_cb=None,
                    cb_kwargs={},
                ),
            )
            with open(log_path, "ab") as f:
                f.write(appended)
        return reply

    aux_runner.handlers[TOPIC_STREAM_REQUEST] = register_after_first_request
    engine = Mock(spec=StreamableEngine)
    engine.stream_objects.side_effect = streamer.stream
    fl_ctx = Mock(spec=FLContext)
    fl_ctx.get_engine.return_value = engine
    fl_ctx.get_run_abort_signal.return_value = None
    stop_event = threading.Event()
    stop_event.set()

    try:
        rc, _ = LogStreamer.stream_log(
            channel="channel",
            topic="topic",
            stream_ctx={},
            targets=["server"],
            file_name=str(log_path),
            fl_ctx=fl_ctx,
            stop_event=stop_event,
            poll_interval=0.01,
            chunk_size=chunk_size,
        )
    finally:
        streamer.shutdown()
    return rc, b"".join(received), aux_runner.stream_requests


def test_stream_restarts_when_receiver_registers_after_first_chunk(tmp_path):
    """A receiver that rejected the first chunk holds no stream to continue, so
    the retry must open a new stream instead of sending the next sequence number
    of the rejected one. The log must keep being tailed afterwards."""
    log_path = tmp_path / "log.txt"
    log_path.write_bytes(b"first line\n")

    rc, received, requests = _stream_log_to_late_receiver(log_path, appended=b"second line\n")

    assert rc == ReturnCode.OK
    assert received == b"first line\nsecond line\n"
    assert [request.get_header(HeaderKey.SEQ) for request in requests] == [0, 0, 1]
    rejected, accepted, eof = (request.get_header(HeaderKey.TX_ID) for request in requests)
    assert rejected != accepted == eof
    assert requests[1].get_header(HeaderKey.CTX)


def test_stream_restarted_after_rejected_eof_sends_log_written_since(tmp_path):
    """A rejected EOF was never delivered. Lines written before the retry must
    all be sent, followed by a new EOF, rather than ending after one chunk."""
    log_path = tmp_path / "log.txt"
    log_path.write_bytes(b"")
    appended = b"written while the receiver was not ready\n"

    rc, received, requests = _stream_log_to_late_receiver(log_path, appended, chunk_size=8)

    assert rc == ReturnCode.OK
    assert received == appended
    assert requests[0][KEY_EOF] is True
    assert [request[KEY_EOF] for request in requests[1:]] == [False] * 6 + [True]
