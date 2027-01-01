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

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    FLContextKey,
    ProcessType,
    ReservedKey,
    ReturnCode,
    StreamCtxKey,
    SystemComponents,
    WorkspaceConstants,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.apis.storage import DataTypes, StorageSpec
from nvflare.apis.streaming import StreamableEngine, StreamContextKey
from nvflare.apis.workspace import Workspace
from nvflare.app_common.logging.constants import LIVE_LOG_TOPIC, Channels, client_log_staging_root
from nvflare.app_common.logging.job_log_receiver import JobLogReceiver
from nvflare.app_common.streamers.log_streamer import (
    KEY_DATA,
    KEY_DATA_SIZE,
    KEY_EOF,
    KEY_FILE_NAME,
    KEY_HEARTBEAT,
    _LogTailProducer,
)
from nvflare.private.defs import InternalFLContextKey
from nvflare.private.event import fire_event
from nvflare.private.fed.tbi import TBI
from nvflare.private.stream_runner import TOPIC_STREAM_REQUEST, HeaderKey, ObjectStreamer


def _allowed_client(name: str = "trusted_client", allow: bool = True):
    client = Mock()
    client.get_site_config.return_value = {"allow_log_streaming": allow} if allow is not None else None
    return client


@pytest.mark.parametrize(
    "file_name,expected_data_type",
    [
        (WorkspaceConstants.ERROR_LOG_FILE_NAME, DataTypes.ERRORLOG.value),
        (WorkspaceConstants.LOG_FILE_NAME, f"{DataTypes.LOG.value}_{WorkspaceConstants.LOG_FILE_NAME}"),
        ("metrics.out", f"{DataTypes.LOG.value}_metrics.out"),
    ],
)
def test_job_log_receiver_uses_trusted_peer_identity_for_storage(tmp_path, file_name, expected_data_type):
    receiver = JobLogReceiver(dest_dir=str(tmp_path))

    peer_ctx = FLContext()
    peer_ctx.put(key=ReservedKey.IDENTITY_NAME, value="trusted_client", private=True, sticky=False)
    peer_ctx.put(key=ReservedKey.RUN_NUM, value="trusted_job", private=True, sticky=False)

    job_manager = Mock()
    engine = Mock()
    engine.get_component.return_value = job_manager
    engine.get_client_from_name.return_value = _allowed_client()

    fl_ctx = FLContext()
    fl_ctx.put(key=ReservedKey.IDENTITY_NAME, value="server", private=True, sticky=False)
    fl_ctx.put(key=ReservedKey.RUN_NUM, value="server_job", private=True, sticky=False)
    fl_ctx.put(key=ReservedKey.ENGINE, value=engine, private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.CLIENT_NAME, "trusted_client", private=True, sticky=False)
    fl_ctx.set_prop(
        InternalFLContextKey.AUX_MESSAGE_ORIGIN,
        f"{peer_ctx.get_identity_name()}.{peer_ctx.get_job_id()}",
        private=True,
        sticky=False,
    )
    fl_ctx.set_peer_context(peer_ctx)

    stream_ctx = {
        StreamCtxKey.CLIENT_NAME: "../../forged_client",
        StreamCtxKey.JOB_ID: "../../forged_job",
        KEY_FILE_NAME: file_name,
    }
    stream_ctx[StreamContextKey.RC] = ReturnCode.OK

    receiver._on_chunk_received(b"log line\n", stream_ctx, fl_ctx)
    with patch.object(receiver, "log_info") as log_info:
        receiver._on_stream_done(stream_ctx, fl_ctx)

    expected_path = tmp_path / "trusted_job" / "trusted_client" / file_name
    assert expected_path.exists()
    assert expected_path.read_bytes() == b"log line\n"
    job_manager.set_client_data.assert_called_once_with(
        "trusted_job",
        str(expected_path),
        "trusted_client",
        expected_data_type,
        fl_ctx,
    )
    assert StorageSpec.is_valid_component(f"{expected_data_type}_trusted_client")
    log_info.assert_called_once_with(
        fl_ctx,
        f"Saved live log '{file_name}' from trusted_client for job trusted_job",
    )


def _make_recv_fl_ctx(client_name="trusted_client", site_allows: bool = True):
    peer_ctx = FLContext()
    peer_ctx.put(key=ReservedKey.IDENTITY_NAME, value=client_name, private=True, sticky=False)
    peer_ctx.put(key=ReservedKey.RUN_NUM, value="trusted_job", private=True, sticky=False)

    engine = Mock()
    engine.get_component.return_value = Mock()
    if site_allows is None:
        engine.get_client_from_name.return_value = None
    else:
        engine.get_client_from_name.return_value = _allowed_client(client_name, allow=site_allows)

    fl_ctx = FLContext()
    fl_ctx.put(key=ReservedKey.IDENTITY_NAME, value="server", private=True, sticky=False)
    fl_ctx.put(key=ReservedKey.ENGINE, value=engine, private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.CLIENT_NAME, client_name, private=True, sticky=False)
    fl_ctx.set_prop(
        InternalFLContextKey.AUX_MESSAGE_ORIGIN,
        f"{peer_ctx.get_identity_name()}.{peer_ctx.get_job_id()}",
        private=True,
        sticky=False,
    )
    fl_ctx.set_peer_context(peer_ctx)
    return fl_ctx


def test_job_log_receiver_logs_error_once_when_site_does_not_allow(tmp_path):
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    fl_ctx = _make_recv_fl_ctx(site_allows=False)
    stream_ctx = {
        StreamCtxKey.CLIENT_NAME: "trusted_client",
        StreamCtxKey.JOB_ID: "trusted_job",
        KEY_FILE_NAME: WorkspaceConstants.LOG_FILE_NAME,
        StreamContextKey.RC: ReturnCode.OK,
    }

    with patch.object(receiver, "log_error") as log_error:
        receiver._on_chunk_received(b"a\n", stream_ctx, fl_ctx)
        receiver._on_chunk_received(b"b\n", stream_ctx, fl_ctx)

    assert log_error.call_count == 1
    assert "allow_log_streaming" in log_error.call_args.args[1]


def test_job_log_receiver_does_not_warn_when_client_not_registered(tmp_path):
    # Default-allow: an unknown client does not produce a security error;
    # only an explicit allow_log_streaming=False in site_config does.
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    fl_ctx = _make_recv_fl_ctx(site_allows=None)
    stream_ctx = {
        StreamCtxKey.CLIENT_NAME: "trusted_client",
        StreamCtxKey.JOB_ID: "trusted_job",
        KEY_FILE_NAME: WorkspaceConstants.LOG_FILE_NAME,
        StreamContextKey.RC: ReturnCode.OK,
    }

    with patch.object(receiver, "log_error") as log_error:
        receiver._on_chunk_received(b"a\n", stream_ctx, fl_ctx)

    log_error.assert_not_called()


def test_job_log_receiver_does_not_warn_when_site_allows(tmp_path):
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    fl_ctx = _make_recv_fl_ctx(site_allows=True)
    stream_ctx = {
        StreamCtxKey.CLIENT_NAME: "trusted_client",
        StreamCtxKey.JOB_ID: "trusted_job",
        KEY_FILE_NAME: WorkspaceConstants.LOG_FILE_NAME,
        StreamContextKey.RC: ReturnCode.OK,
    }

    with patch.object(receiver, "log_error") as log_error:
        receiver._on_chunk_received(b"a\n", stream_ctx, fl_ctx)

    log_error.assert_not_called()


def test_job_log_receiver_does_not_warn_for_empty_error_log_stream(tmp_path):
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    fl_ctx = _make_recv_fl_ctx()
    stream_ctx = {
        KEY_FILE_NAME: WorkspaceConstants.ERROR_LOG_FILE_NAME,
        StreamContextKey.RC: ReturnCode.OK,
    }

    with patch.object(receiver, "log_warning") as log_warning:
        receiver._on_stream_done(stream_ctx, fl_ctx)

    log_warning.assert_not_called()


def test_job_log_receiver_warns_for_empty_regular_log_stream(tmp_path):
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    fl_ctx = _make_recv_fl_ctx()
    stream_ctx = {
        KEY_FILE_NAME: WorkspaceConstants.LOG_FILE_NAME,
        StreamContextKey.RC: ReturnCode.OK,
    }

    with patch.object(receiver, "log_warning") as log_warning:
        receiver._on_stream_done(stream_ctx, fl_ctx)

    log_warning.assert_called_once()
    assert "No log data received from trusted_client for job trusted_job" in log_warning.call_args.args[1]


def test_job_log_receiver_does_not_log_saved_when_storage_fails(tmp_path):
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    fl_ctx = _make_recv_fl_ctx()
    job_manager = fl_ctx.get_engine().get_component(SystemComponents.JOB_MANAGER)
    job_manager.set_client_data.side_effect = RuntimeError("storage failed")
    stream_ctx = {
        KEY_FILE_NAME: WorkspaceConstants.ERROR_LOG_FILE_NAME,
        StreamContextKey.RC: ReturnCode.OK,
    }

    receiver._on_chunk_received(b"error\n", stream_ctx, fl_ctx)
    with patch.object(receiver, "log_info") as log_info:
        with pytest.raises(RuntimeError, match="storage failed"):
            receiver._on_stream_done(stream_ctx, fl_ctx)

    log_info.assert_not_called()


def test_job_log_receiver_delays_end_run_until_all_active_streams_finish(receiver_clock):
    receiver = JobLogReceiver()
    stream_ctx_1 = {
        KEY_FILE_NAME: WorkspaceConstants.ERROR_LOG_FILE_NAME,
        StreamContextKey.RC: ReturnCode.OK,
    }
    stream_ctx_2 = {
        KEY_FILE_NAME: WorkspaceConstants.ERROR_LOG_FILE_NAME,
        StreamContextKey.RC: ReturnCode.OK,
    }

    receiver._on_stream_started(stream_ctx_1, FLContext())
    receiver._on_stream_started(stream_ctx_2, FLContext())

    waiting_ctx = FLContext()
    receiver._check_end_run_readiness(EventType.CHECK_END_RUN_READINESS, waiting_ctx)
    assert waiting_ctx.get_prop(FLContextKey.NOT_READY_TO_END_RUN) is True

    receiver._on_stream_done(stream_ctx_1, _make_recv_fl_ctx())

    still_waiting_ctx = FLContext()
    receiver._check_end_run_readiness(EventType.CHECK_END_RUN_READINESS, still_waiting_ctx)
    assert still_waiting_ctx.get_prop(FLContextKey.NOT_READY_TO_END_RUN) is True

    receiver._on_stream_done(stream_ctx_2, _make_recv_fl_ctx())

    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    ready_ctx = FLContext()
    receiver._check_end_run_readiness(EventType.CHECK_END_RUN_READINESS, ready_ctx)
    assert ready_ctx.get_prop(FLContextKey.NOT_READY_TO_END_RUN, False) is False


def test_job_log_receiver_releases_readiness_when_stream_finalization_fails(tmp_path, receiver_clock):
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    fl_ctx = _make_recv_fl_ctx()
    job_manager = fl_ctx.get_engine().get_component(SystemComponents.JOB_MANAGER)
    job_manager.set_client_data.side_effect = RuntimeError("storage failed")
    stream_ctx = {
        KEY_FILE_NAME: WorkspaceConstants.LOG_FILE_NAME,
        StreamContextKey.RC: ReturnCode.OK,
    }

    receiver._on_stream_started(stream_ctx, fl_ctx)
    receiver._on_chunk_received(b"log line\n", stream_ctx, fl_ctx)
    with pytest.raises(RuntimeError, match="storage failed"):
        receiver._on_stream_done(stream_ctx, fl_ctx)

    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    ready_ctx = FLContext()
    receiver._check_end_run_readiness(EventType.CHECK_END_RUN_READINESS, ready_ctx)
    assert ready_ctx.get_prop(FLContextKey.NOT_READY_TO_END_RUN, False) is False


@pytest.fixture
def receiver_clock():
    # Replace only the receiver's module reference, not Python logging's clock.
    with patch("nvflare.app_common.logging.job_log_receiver.time") as clock:
        clock.monotonic.return_value = 0.0
        yield clock.monotonic


@pytest.fixture
def log_transports(tmp_path, receiver_clock):
    """Use the real receiving protocol with separate parent/job receiver instances."""
    transports = []

    def create(process_type=ProcessType.SERVER_JOB, receiver=None):
        if receiver is None:
            receiver = JobLogReceiver(dest_dir=str(tmp_path / str(len(transports))), idle_timeout=0)
        streamer = ObjectStreamer(Mock())
        transports.append(streamer)
        fl_ctx = _make_recv_fl_ctx()
        engine = Mock(spec=StreamableEngine)
        engine.get_component = Mock(return_value=Mock())
        engine.get_client_from_name = Mock(return_value=_allowed_client())
        engine.fire_event = lambda event, ctx: fire_event(event, [receiver], ctx)
        engine.register_stream_processing.side_effect = streamer.register_stream_processing
        fl_ctx.put(key=ReservedKey.ENGINE, value=engine, private=True, sticky=False)
        fl_ctx.put(key=ReservedKey.PROCESS_TYPE, value=process_type, private=True, sticky=False)
        event = EventType.SYSTEM_START if process_type == ProcessType.SERVER_PARENT else EventType.START_RUN
        fire_event(event, [receiver], fl_ctx)
        return receiver, streamer, fl_ctx

    yield create

    for streamer in transports:
        for tx_id in list(streamer.tx_table):
            streamer._end_tx(tx_id, ReturnCode.TASK_ABORTED, streamer.tx_table[tx_id].consumer._fl_ctx)
        streamer.shutdown()


def _log_request(tx_id, seq=0, data=b"", eof=False, heartbeat=False, stream_ctx=None, chunk=None):
    request = chunk
    if request is None:
        request = Shareable()
        request[KEY_DATA] = data
        request[KEY_DATA_SIZE] = len(data)
        request[KEY_EOF] = eof
        request[KEY_HEARTBEAT] = heartbeat
    request.set_header(HeaderKey.TX_ID, tx_id)
    request.set_header(HeaderKey.SEQ, seq)
    request.set_header(HeaderKey.CHANNEL, Channels.LOG_STREAMING_CHANNEL)
    request.set_header(HeaderKey.TOPIC, LIVE_LOG_TOPIC)
    if seq == 0:
        request.set_header(HeaderKey.CTX, stream_ctx or {KEY_FILE_NAME: "log.json"})
    return request


def _ready_to_end(receiver):
    fl_ctx = FLContext()
    fire_event(EventType.CHECK_END_RUN_READINESS, [receiver], fl_ctx)
    return not fl_ctx.get_prop(FLContextKey.NOT_READY_TO_END_RUN, False)


@pytest.mark.parametrize("process_type", [ProcessType.SERVER_JOB, ProcessType.SERVER_PARENT])
def test_watchdog_start_failure_releases_log_stream(log_transports, receiver_clock, process_type):
    receiver, streamer, ctx = log_transports(process_type, receiver=JobLogReceiver())
    thread = Mock()
    thread.return_value.start.side_effect = RuntimeError("cannot start watchdog")
    threads = SimpleNamespace(Thread=thread, Event=threading.Event, Lock=threading.Lock)
    with (
        patch("nvflare.app_common.streamers.log_streamer.threading", threads),
        patch.object(receiver, "_finalize_stream") as finalize,
    ):
        for index in range(3):
            request = _log_request(f"failed-{index}", data=b"hello")
            reply = streamer._handle_request(TOPIC_STREAM_REQUEST, request, ctx)
            assert reply.get_return_code() == ReturnCode.EXECUTION_EXCEPTION

    # Finalizing under the transport lock could deadlock concurrent log replacement.
    finalize.assert_not_called()
    assert thread.return_value.start.call_count == 3
    assert not streamer.tx_table
    assert not receiver._active_streams
    ctx.get_engine().get_component.return_value.set_client_data.assert_not_called()
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    assert _ready_to_end(receiver)


def test_sender_marker_cannot_hide_another_active_stream(log_transports, receiver_clock):
    receiver, streamer, fl_ctx = log_transports()
    forged_ctx = {KEY_FILE_NAME: "log.json", "JobLogReceiver.stream_active": True}
    reply = streamer._handle_request(
        TOPIC_STREAM_REQUEST, _log_request("forged", heartbeat=True, stream_ctx=forged_ctx), fl_ctx
    )
    assert reply.get_return_code() == ReturnCode.OK
    reply = streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("normal", heartbeat=True), fl_ctx)
    assert reply.get_return_code() == ReturnCode.OK

    streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("forged", seq=1, eof=True), fl_ctx)
    assert not _ready_to_end(receiver)

    streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("normal", seq=1, eof=True), fl_ctx)
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    assert _ready_to_end(receiver)


@pytest.fixture
def leased_log_transport(log_transports, tmp_path):
    """Real receiving protocol over workspace staging, where open logs hold file leases."""
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    workspace = Workspace(str(tmp_path), site_name="server")
    receiver, streamer, fl_ctx = log_transports(receiver=JobLogReceiver(idle_timeout=0))
    fl_ctx.get_engine().get_workspace = Mock(return_value=workspace)
    path = Path(client_log_staging_root(workspace)) / "trusted_job/trusted_client/log.txt"

    def send(tx_id, sender_ctx=fl_ctx, **kwargs):
        request = _log_request(tx_id, stream_ctx={KEY_FILE_NAME: "log.txt"}, **kwargs)
        return streamer._handle_request(TOPIC_STREAM_REQUEST, request, sender_ctx).get_return_code()

    return receiver, streamer, fl_ctx, path, send


def test_replacement_stream_takes_over_the_log_of_an_unfinished_stream(leased_log_transport):
    receiver, streamer, fl_ctx, path, send = leased_log_transport
    assert send("crashed", data=b"run 1\n") == ReturnCode.OK

    assert send("replacement", data=b"run 1\nrun 2\n") == ReturnCode.OK
    assert list(streamer.tx_table) == ["replacement"]
    assert path.read_bytes() == b"run 1\nrun 2\n"

    assert send("replacement", seq=1, eof=True) == ReturnCode.OK
    fl_ctx.get_engine().get_component.return_value.set_client_data.assert_called_once_with(
        "trusted_job", str(path), "trusted_client", f"{DataTypes.LOG.value}_log.txt", fl_ctx
    )


def test_rejected_replacement_leaves_the_active_stream_usable(leased_log_transport):
    receiver, streamer, fl_ctx, path, send = leased_log_transport
    job_manager = fl_ctx.get_engine().get_component.return_value
    assert send("active", data=b"line 1\n") == ReturnCode.OK

    # Missing job metadata can be a temporary storage failure.
    with patch.object(job_manager, "get_job", return_value=None):
        assert send("replacement", data=b"line 1\nline 2\n") == ReturnCode.EXECUTION_EXCEPTION

    assert list(streamer.tx_table) == ["active"]
    assert send("active", seq=1, data=b"line 2\n") == ReturnCode.OK
    assert path.read_bytes() == b"line 1\nline 2\n"


@pytest.fixture
def client_log(tmp_path):
    """A rotating client log and the chunks real senders tailing it would send next."""
    (tmp_path / "client").mkdir()
    handler = RotatingFileHandler(tmp_path / "client" / "log.txt", backupCount=1)
    producers = []

    def write(line):
        handler.emit(logging.makeLogRecord({"msg": line}))

    def tail():
        producers.append(_LogTailProducer(handler.baseFilename, 1024, 1.0, 0.01, threading.Event(), 60.0))
        produce = partial(producers[-1].produce, {}, FLContext())
        return lambda: produce()[0]

    yield write, handler.doRollover, tail

    for producer in producers:
        producer.close()
    handler.close()


@pytest.mark.parametrize("first_stream", ["unfinished", "idle_timeout"])
def test_replacement_keeps_lines_rotated_out_of_the_client_log(leased_log_transport, client_log, first_stream):
    receiver, streamer, fl_ctx, path, send = leased_log_transport
    write, rotate, tail = client_log
    crashed = tail()
    write("rotated away")
    assert send("crashed", chunk=crashed()) == ReturnCode.OK
    rotate()
    write("run 1")
    assert send("crashed", seq=1, chunk=crashed()) == ReturnCode.OK
    if first_stream == "idle_timeout":
        streamer.tx_table["crashed"].stream_ctx[StreamContextKey.END_STREAM](ReturnCode.TIMEOUT, fl_ctx)

    # A restarted job process tails only the current client file.
    write("run 2")
    assert send("replacement", chunk=tail()()) == ReturnCode.OK

    assert path.read_bytes() == b"rotated away\nrun 1\nrun 2\n"


def test_replacement_starting_with_a_newer_client_file_keeps_everything_received(leased_log_transport, client_log):
    receiver, streamer, fl_ctx, path, send = leased_log_transport
    write, rotate, tail = client_log
    crashed = tail()
    write("run 1")
    assert send("crashed", chunk=crashed()) == ReturnCode.OK

    rotate()
    write("run 2")
    assert send("replacement", chunk=tail()()) == ReturnCode.OK

    assert path.read_bytes() == b"run 1\nrun 2\n"


def test_replacement_waits_for_a_log_that_is_being_released(leased_log_transport):
    receiver, streamer, fl_ctx, path, send = leased_log_transport
    job_manager = fl_ctx.get_engine().get_component.return_value
    assert send("idle", data=b"run 1\n") == ReturnCode.OK
    # The idle watchdog has taken the transaction but has yet to run the receiver's callback.
    idle = streamer.tx_table.pop("idle")
    replacement_arrived = threading.Event()
    job = job_manager.get_job.return_value
    job_manager.get_job.side_effect = lambda *args: replacement_arrived.set() or job

    def release():
        assert replacement_arrived.wait(timeout=5)
        idle.stream_done(ReturnCode.TIMEOUT, fl_ctx)

    releasing = threading.Thread(target=release, daemon=True)
    releasing.start()
    try:
        assert send("replacement", data=b"run 1\nrun 2\n") == ReturnCode.OK
    finally:
        releasing.join(timeout=5)

    assert list(streamer.tx_table) == ["replacement"]
    assert path.read_bytes() == b"run 1\nrun 2\n"


@pytest.mark.parametrize("ended_by", ["replacement", "idle_timeout"])
def test_late_chunk_of_an_ended_stream_cannot_reopen_the_log(leased_log_transport, ended_by):
    receiver, streamer, fl_ctx, path, send = leased_log_transport
    assert send("ended", data=b"run 1\n") == ReturnCode.OK
    ended_ctx = streamer.tx_table["ended"].stream_ctx
    if ended_by == "replacement":
        assert send("replacement", data=b"run 1\nrun 2\n") == ReturnCode.OK
    else:
        ended_ctx[StreamContextKey.END_STREAM](ReturnCode.TIMEOUT, fl_ctx)
    expected = path.read_bytes()

    # The consumer checks for closure before calling the receiver, so a chunk
    # already past that check arrives here after its stream has ended.
    with pytest.raises(ValueError, match="already ended"):
        receiver._on_chunk_received(b"late\n", ended_ctx, fl_ctx)

    assert path.read_bytes() == expected
    assert len(receiver._stream_files) == (1 if ended_by == "replacement" else 0)
    if ended_by == "replacement":
        assert send("replacement", seq=1, data=b"run 2 done\n") == ReturnCode.OK
        assert path.read_bytes() == b"run 1\nrun 2\nrun 2 done\n"


def test_stream_of_another_client_does_not_take_over(leased_log_transport):
    receiver, streamer, fl_ctx, path, send = leased_log_transport
    assert send("site-a", data=b"site a\n") == ReturnCode.OK
    other_ctx = _make_recv_fl_ctx(client_name="other_client")
    other_ctx.put(key=ReservedKey.ENGINE, value=fl_ctx.get_engine(), private=True, sticky=False)

    assert send("site-b", sender_ctx=other_ctx, data=b"site b\n") == ReturnCode.OK

    assert sorted(streamer.tx_table) == ["site-a", "site-b"]
    assert path.read_bytes() == b"site a\n"
    assert (path.parents[1] / "other_client/log.txt").read_bytes() == b"site b\n"


def test_sender_supplied_ended_marker_rejects_only_its_own_stream(leased_log_transport):
    receiver, streamer, fl_ctx, path, send = leased_log_transport
    assert send("normal", data=b"kept\n") == ReturnCode.OK
    forged = _log_request(
        "forged", data=b"overwrite", stream_ctx={KEY_FILE_NAME: "log.txt", "JobLogReceiver.stream_ended": True}
    )

    reply = streamer._handle_request(TOPIC_STREAM_REQUEST, forged, fl_ctx)

    assert reply.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
    assert list(streamer.tx_table) == ["normal"]
    assert path.read_bytes() == b"kept\n"


def test_initial_readiness_accepts_a_delayed_first_message(log_transports, receiver_clock):
    receiver, streamer, fl_ctx = log_transports()
    entered = threading.Event()
    resume = threading.Event()
    on_started = receiver._on_stream_started

    def delayed_start(stream_ctx, callback_fl_ctx, **kwargs):
        entered.set()
        assert resume.wait(timeout=5)
        return on_started(stream_ctx, callback_fl_ctx, **kwargs)

    with patch.object(receiver, "_on_stream_started", side_effect=delayed_start):
        fire_event(EventType.START_RUN, [receiver], fl_ctx)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(
                streamer._handle_request, TOPIC_STREAM_REQUEST, _log_request("late", data=b"late log\n"), fl_ctx
            )
            try:
                assert entered.wait(timeout=5)
                assert not _ready_to_end(receiver)
            finally:
                resume.set()
            assert pending.result(timeout=5).get_return_code() == ReturnCode.OK

    assert not _ready_to_end(receiver)
    reply = streamer._handle_request(
        TOPIC_STREAM_REQUEST, _log_request("late", seq=1, data=b"final bytes\n", eof=True), fl_ctx
    )
    assert reply.get_return_code() == ReturnCode.OK
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    assert _ready_to_end(receiver)

    assert not streamer.tx_table
    job_manager = fl_ctx.get_engine().get_component.return_value
    job_manager.set_client_data.assert_called_once()
    with open(job_manager.set_client_data.call_args.args[1], "rb") as log_file:
        assert log_file.read() == b"late log\nfinal bytes\n"


def test_end_run_drains_a_stream_admitted_after_last_ready_result(log_transports, receiver_clock):
    receiver, streamer, fl_ctx = log_transports()
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    assert _ready_to_end(receiver)

    reply = streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("late", data=b"late log\n"), fl_ctx)
    assert reply.get_return_code() == ReturnCode.OK
    waiting = threading.Event()
    original_wait = receiver._active_stream_lock.wait

    def wait_for_stream(timeout):
        if timeout == 4.5:
            waiting.set()
            return original_wait(timeout=timeout)
        # Once EOF is persisted, advance through the final quiet window.
        receiver_clock.return_value += timeout

    with patch.object(receiver._active_stream_lock, "wait", side_effect=wait_for_stream) as wait:
        with ThreadPoolExecutor(max_workers=1) as executor:
            ending = executor.submit(fire_event, EventType.END_RUN, [receiver], fl_ctx)
            assert waiting.wait(timeout=5)
            assert not ending.done()
            reply = streamer._handle_request(
                TOPIC_STREAM_REQUEST, _log_request("late", seq=1, data=b"final bytes\n", eof=True), fl_ctx
            )
            assert reply.get_return_code() == ReturnCode.OK
            ending.result(timeout=5)

    assert wait.call_args_list == [call(timeout=4.5), call(timeout=0.5)]
    assert not receiver._active_streams
    assert not receiver._accepting_streams
    job_manager = fl_ctx.get_engine().get_component.return_value
    job_manager.set_client_data.assert_called_once()
    with open(job_manager.set_client_data.call_args.args[1], "rb") as log_file:
        assert log_file.read() == b"late log\nfinal bytes\n"


def test_empty_receiver_waits_for_one_configured_quiet_interval(log_transports, receiver_clock):
    receiver, _, _ = log_transports()
    with patch("nvflare.app_common.logging.job_log_receiver.get_positive_float_var", side_effect=[3.0, 1.0]):
        assert not _ready_to_end(receiver)
    assert receiver._end_run_deadline == 3.0
    receiver_clock.return_value = 0.9
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 1.0
    assert _ready_to_end(receiver)
    # Readiness does not close admission; END_RUN owns that transition.
    assert receiver._accepting_streams


def test_end_run_closes_admission_after_successful_draining(log_transports, receiver_clock):
    receiver, streamer, fl_ctx = log_transports()
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    assert _ready_to_end(receiver)
    fire_event(EventType.END_RUN, [receiver], fl_ctx)

    reply = streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("too-late", data=b"late\n"), fl_ctx)
    assert reply.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
    assert not receiver._active_streams
    assert not streamer.tx_table
    fl_ctx.get_engine().get_component.return_value.set_client_data.assert_not_called()


def test_late_stream_completion_restarts_the_quiet_window(log_transports, receiver_clock):
    receiver, streamer, fl_ctx = log_transports()
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.4
    streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("late", heartbeat=True), fl_ctx)
    streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("late", seq=1, eof=True), fl_ctx)
    receiver_clock.return_value = 0.5
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 1.0
    assert _ready_to_end(receiver)


def test_end_run_wait_for_late_stream_uses_only_remaining_budget(log_transports, receiver_clock):
    receiver, streamer, fl_ctx = log_transports()
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    assert _ready_to_end(receiver)
    streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("late-stalled", heartbeat=True), fl_ctx)

    def expire_budget(timeout):
        receiver_clock.return_value += timeout

    with patch.object(receiver._active_stream_lock, "wait", side_effect=expire_budget) as wait:
        fire_event(EventType.END_RUN, [receiver], fl_ctx)

    wait.assert_called_once_with(timeout=4.5)
    assert receiver_clock.return_value == 5.0
    assert not receiver._active_streams
    assert not receiver._accepting_streams


def test_accepted_stream_blocks_readiness_until_eof_is_persisted(log_transports, receiver_clock):
    receiver, streamer, fl_ctx = log_transports()
    job_manager = fl_ctx.get_engine().get_component.return_value
    during_storage = []
    job_manager.set_client_data.side_effect = lambda *args: during_storage.append(_ready_to_end(receiver))

    reply = streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("active", data=b"before stop\n"), fl_ctx)
    assert reply.get_return_code() == ReturnCode.OK
    assert not _ready_to_end(receiver)
    reply = streamer._handle_request(
        TOPIC_STREAM_REQUEST, _log_request("active", seq=1, data=b"final bytes\n", eof=True), fl_ctx
    )

    assert reply.get_return_code() == ReturnCode.OK
    assert during_storage == [False]
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    assert _ready_to_end(receiver)
    job_manager.set_client_data.assert_called_once()
    with open(job_manager.set_client_data.call_args.args[1], "rb") as log_file:
        assert log_file.read() == b"before stop\nfinal bytes\n"


def test_readiness_timeout_still_bounds_a_stalled_stream(log_transports, receiver_clock, caplog):
    caplog.set_level("DEBUG")
    receiver, streamer, fl_ctx = log_transports()
    streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("stalled", data=b"partial\n"), fl_ctx)
    runner = TBI()

    with (
        patch.object(runner, "get_positive_float_var", side_effect=[5.0, 0.5]),
        # Replace TBI's module reference so older Python logging does not
        # consume the clock values through the shared time.time function.
        patch("nvflare.private.fed.tbi.time") as clock,
        patch.object(runner, "log_warning") as warning,
    ):
        times = iter([0.0, 1.0, 6.0])

        def now():
            receiver_clock.return_value = next(times)
            return receiver_clock.return_value

        clock.time.side_effect = now
        runner.check_end_run_readiness(fl_ctx)

    clock.sleep.assert_called_once_with(0.5)
    warning.assert_called_once_with(fl_ctx, "quit waiting for component ready-to-end-run after 5.0 seconds")
    with patch.object(receiver._active_stream_lock, "wait") as wait:
        fire_event(EventType.END_RUN, [receiver], fl_ctx)
    wait.assert_not_called()
    assert not receiver._active_streams
    reply = streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("late", data=b"late\n"), fl_ctx)
    assert reply.get_return_code() == ReturnCode.EXECUTION_EXCEPTION


def test_start_run_reopens_admission_after_previous_run(log_transports, receiver_clock):
    receiver, streamer, fl_ctx = log_transports()
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 0.5
    assert _ready_to_end(receiver)
    fire_event(EventType.END_RUN, [receiver], fl_ctx)
    fire_event(EventType.START_RUN, [receiver], fl_ctx)

    reply = streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("new-run", heartbeat=True), fl_ctx)
    assert reply.get_return_code() == ReturnCode.OK
    assert not _ready_to_end(receiver)


def test_timed_out_stream_does_not_carry_into_next_run(log_transports, receiver_clock):
    receiver, old_streamer, old_ctx = log_transports()
    old_streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("old-run", heartbeat=True), old_ctx)
    old_streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("old-run-2", heartbeat=True), old_ctx)
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 6.0
    fire_event(EventType.END_RUN, [receiver], old_ctx)
    assert not receiver._active_streams

    # A new run manager brings a new ObjectStreamer, but reuses the widget.
    _, new_streamer, new_ctx = log_transports(receiver=receiver)
    reply = old_streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("late-old-run", heartbeat=True), old_ctx)
    assert reply.get_return_code() == ReturnCode.EXECUTION_EXCEPTION
    assert "late-old-run" not in old_streamer.tx_table
    assert not _ready_to_end(receiver)
    receiver_clock.return_value = 6.5
    assert _ready_to_end(receiver)

    new_streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("new-run", heartbeat=True), new_ctx)
    assert not _ready_to_end(receiver)
    # Completion from the old transport cannot untrack the new stream.
    old_streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("old-run", seq=1, eof=True), old_ctx)
    assert len(receiver._active_streams) == 1
    assert not _ready_to_end(receiver)

    new_streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("new-run", seq=1, eof=True), new_ctx)
    assert not _ready_to_end(receiver)
    # Nor can an old completion restart the new run's quiet interval.
    receiver_clock.return_value = 6.9
    old_streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("old-run-2", seq=1, eof=True), old_ctx)
    receiver_clock.return_value = 7.0
    assert _ready_to_end(receiver)


@pytest.mark.parametrize("event", [EventType.ABOUT_TO_START_RUN, EventType.START_RUN])
def test_reregistration_does_not_forget_an_active_stream(log_transports, event):
    receiver, streamer, fl_ctx = log_transports()
    streamer._handle_request(TOPIC_STREAM_REQUEST, _log_request("active", heartbeat=True), fl_ctx)
    fire_event(event, [receiver], fl_ctx)
    assert len(receiver._active_streams) == 1
    assert not _ready_to_end(receiver)


def test_parent_receiver_persists_after_job_receiver_has_shut_down(log_transports, receiver_clock):
    _, parent_streamer, parent_ctx = log_transports(ProcessType.SERVER_PARENT)
    job_receiver, job_streamer, job_ctx = log_transports(ProcessType.SERVER_JOB)
    parent_streamer._handle_request(
        TOPIC_STREAM_REQUEST, _log_request("parent-stream", data=b"before job shutdown\n"), parent_ctx
    )

    assert not _ready_to_end(job_receiver)
    receiver_clock.return_value = 0.5
    assert _ready_to_end(job_receiver)
    fire_event(EventType.END_RUN, [job_receiver], job_ctx)
    job_streamer.shutdown()

    reply = parent_streamer._handle_request(
        TOPIC_STREAM_REQUEST,
        _log_request("parent-stream", seq=1, data=b"after job shutdown\n", eof=True),
        parent_ctx,
    )
    assert reply.get_return_code() == ReturnCode.OK
    job_manager = parent_ctx.get_engine().get_component.return_value
    job_manager.set_client_data.assert_called_once()
    assert job_manager.set_client_data.call_args.args[0] == "trusted_job"
    with open(job_manager.set_client_data.call_args.args[1], "rb") as log_file:
        assert log_file.read() == b"before job shutdown\nafter job shutdown\n"


@pytest.mark.parametrize(
    "event_type",
    [EventType.SYSTEM_START, EventType.ABOUT_TO_START_RUN, EventType.START_RUN],
)
def test_register_fires_on_run_lifecycle_events(event_type):
    # Each trigger event must call register_stream_processing so the receiver
    # gets wired up wherever it happens to live (parent process via
    # SYSTEM_START, in-process job via ABOUT_TO_START_RUN, or per-job
    # subprocess via START_RUN — the only event that fires server-side in
    # ServerRunner.run).
    receiver = JobLogReceiver()
    fl_ctx = FLContext()

    with patch("nvflare.app_common.logging.job_log_receiver.LogStreamer.register_stream_processing") as mock_register:
        receiver._register(event_type, fl_ctx)

    mock_register.assert_called_once()
    kwargs = mock_register.call_args.kwargs
    assert kwargs["channel"] == Channels.LOG_STREAMING_CHANNEL
    assert kwargs["topic"] == LIVE_LOG_TOPIC
    assert kwargs["stream_started_cb"].func == receiver._on_stream_started
    assert kwargs["stream_started_cb"].keywords == {"generation": receiver._stream_generation}
    assert kwargs["stream_done_cb"] == receiver._on_stream_done


def test_register_reregisters_on_each_event():
    # In a per-job server subprocess the active ObjectStreamer is replaced
    # whenever the engine swaps in a new RunManager. The receiver must
    # re-register against the new streamer rather than skip on a "registered
    # once" latch; otherwise the new run_manager's registry is empty and the
    # first incoming chunk fails with "no stream processing info registered
    # for log_streaming:live_log".
    receiver = JobLogReceiver()
    fl_ctx = FLContext()

    with patch("nvflare.app_common.logging.job_log_receiver.LogStreamer.register_stream_processing") as mock_register:
        receiver._register(EventType.SYSTEM_START, fl_ctx)
        receiver._register(EventType.START_RUN, fl_ctx)
        receiver._register(EventType.START_RUN, fl_ctx)

    assert mock_register.call_count == 3


def test_register_event_handlers_cover_server_subprocess_path():
    # Guard against an accidental regression of PR #4558: dropping START_RUN
    # from the handler list left server-job subprocesses (where
    # ABOUT_TO_START_RUN never fires and SYSTEM_START is only fired by the
    # parent's server_deployer) with no event that would call _register.
    receiver = JobLogReceiver()

    registered_events = {
        event_type
        for event_type, entries in receiver.get_event_handlers().items()
        if any(handler == receiver._register for handler, _ in entries)
    }

    assert EventType.START_RUN in registered_events
    assert EventType.SYSTEM_START in registered_events
    assert EventType.ABOUT_TO_START_RUN in registered_events


def test_register_event_handlers_cover_end_run_readiness():
    receiver = JobLogReceiver()

    registered_events = {
        event_type
        for event_type, entries in receiver.get_event_handlers().items()
        if any(handler == receiver._check_end_run_readiness for handler, _ in entries)
    }

    assert EventType.CHECK_END_RUN_READINESS in registered_events
