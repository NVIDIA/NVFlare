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

import threading
import weakref
from collections import OrderedDict
from unittest.mock import Mock

import pytest

import nvflare.fuel.f3.streaming.byte_streamer as byte_streamer_module
from nvflare.fuel.f3.streaming.blob_streamer import BlobStream
from nvflare.fuel.f3.streaming.stream_types import StreamCancelled, StreamError, StreamFuture, StreamTaskSpec


class _TaskHandle(StreamTaskSpec):
    def __init__(self):
        self.cancel_called = False

    def cancel(self):
        self.cancel_called = True


def test_stream_future_cancel_marks_future_done_and_invokes_callback():
    task_handle = _TaskHandle()
    future = StreamFuture(stream_id=7, task_handle=task_handle)
    callback_calls = []

    future.add_done_callback(lambda: callback_calls.append("done"))

    assert future.cancel() is True
    assert future.done()
    assert future.cancelled() is True
    assert task_handle.cancel_called is True
    assert callback_calls == ["done"]

    error = future.exception(timeout=0.1)
    assert isinstance(error, StreamCancelled)

    with pytest.raises(StreamCancelled):
        future.result(timeout=0.1)


@pytest.mark.timeout(10)
@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
def test_terminal_future_releases_tx_task_and_blob(outcome, monkeypatch):
    monkeypatch.setattr(byte_streamer_module.ByteStreamer, "error_context_map", OrderedDict())
    config = Mock(spec=byte_streamer_module.CommConfigurator)
    for getter in (
        "get_streaming_window_size",
        "get_streaming_ack_interval",
        "get_streaming_ack_wait",
        "get_streaming_ack_progress_timeout",
        "get_streaming_ack_progress_check_interval",
        "get_streaming_retry_wait",
        "get_streaming_retry_timeout",
        "get_streaming_retry_max_pending_bytes",
    ):
        getattr(config, getter).side_effect = lambda default: default
    monkeypatch.setattr(byte_streamer_module, "CommConfigurator", lambda: config)

    cell = Mock()
    blob = BlobStream(bytearray(b"test payload"), headers=None)
    task = byte_streamer_module.TxTask(
        cell=cell,
        chunk_size=4,
        channel="test",
        topic="test",
        target="peer",
        headers={},
        stream=blob,
        reliable=False,
        secure=False,
        optional=False,
    )
    future = task.stream_future
    task_ref = weakref.ref(task)
    blob_ref = weakref.ref(blob)
    del task, blob

    assert task_ref() is not None
    assert blob_ref() is not None
    if outcome == "cancel":
        assert future.cancel()
        assert future.cancelled()
        cell.fire_and_forget.assert_called_once()
    else:
        error = StreamError("send failed") if outcome == "failure" else None
        task_ref().stop(error=error, notify=False)
        assert future.exception(timeout=0) is error

    assert future.done()
    assert task_ref() is None
    assert blob_ref() is None


def test_stream_future_cancel_returns_false_after_completion_with_none_result():
    future = StreamFuture(stream_id=8)
    future.set_result(None)

    assert future.cancel() is False


def test_cancel_task_can_complete_the_same_future_without_deadlocking():
    future = StreamFuture(stream_id=9)
    callback_calls = []

    class CompletingTask(StreamTaskSpec):
        def cancel(self):
            future.set_exception(StreamError("task stopped"))

    future.task_handle = CompletingTask()
    future.add_done_callback(lambda: callback_calls.append("done"))
    cancel_results = []
    thread = threading.Thread(target=lambda: cancel_results.append(future.cancel()), daemon=True)
    thread.start()
    thread.join(timeout=2)

    assert not thread.is_alive(), "task cancellation must not re-enter a held future lock"
    assert cancel_results == [True]
    assert future.cancelled()
    assert callback_calls == ["done"]


def test_cancel_invokes_callbacks_when_task_cancellation_raises(caplog):
    cancel_error = RuntimeError("task cancellation failed")

    class RaisingTask(StreamTaskSpec):
        def cancel(self):
            raise cancel_error

    future = StreamFuture(stream_id=11, task_handle=RaisingTask())
    callback_calls = []

    def raising_callback():
        callback_calls.append("first")
        raise RuntimeError("callback failed")

    future.add_done_callback(raising_callback)
    future.add_done_callback(lambda: callback_calls.append("second"))

    with pytest.raises(RuntimeError) as exc_info:
        future.cancel()

    assert exc_info.value is cancel_error
    assert future.done()
    assert future.cancelled()
    assert isinstance(future.exception(timeout=0), StreamCancelled)
    with pytest.raises(StreamCancelled):
        future.result(timeout=0)
    assert callback_calls == ["first", "second"]
    assert "callback failed" in caplog.text

    assert future.cancel() is False
    assert callback_calls == ["first", "second"]
    future.add_done_callback(lambda: callback_calls.append("late"))
    assert callback_calls == ["first", "second", "late"]


def test_add_done_callback_invoked_immediately_when_future_already_done():
    future = StreamFuture(stream_id=10)
    future.set_result(42)

    calls = []
    future.add_done_callback(lambda: calls.append("late"))

    assert calls == ["late"]


def test_set_result_ignored_after_cancel():
    # cancel() races with _read_stream completing normally; set_result must not raise
    future = StreamFuture(stream_id=14)
    future.cancel()

    future.set_result(42)  # should be silently ignored, not raise
    assert future.cancelled() is True


def test_set_exception_ignores_double_call(caplog):
    import logging

    future = StreamFuture(stream_id=12)
    calls = []
    future.add_done_callback(lambda: calls.append("cb"))

    first_error = StreamError("first")
    future.set_exception(first_error)
    assert calls == ["cb"]

    with caplog.at_level(logging.DEBUG):
        future.set_exception(StreamError("second"))

    # original error preserved, callback not fired a second time
    assert future.exception(timeout=0.1) is first_error
    assert calls == ["cb"]
    assert any("already-done" in r.message for r in caplog.records)
