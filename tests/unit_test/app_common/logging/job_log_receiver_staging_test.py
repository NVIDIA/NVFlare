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

import os
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    FLContextKey,
    ReservedKey,
    ReturnCode,
    StreamCtxKey,
    SystemComponents,
    WorkspaceConstants,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.storage import DataTypes, StorageSpec
from nvflare.apis.streaming import StreamContextKey
from nvflare.apis.workspace import Workspace
from nvflare.app_common.logging.constants import LIVE_LOG_TOPIC, Channels
from nvflare.app_common.logging.job_log_receiver import JobLogReceiver
from nvflare.app_common.streamers.log_streamer import KEY_FILE_NAME
from nvflare.private.defs import InternalFLContextKey
from nvflare.private.fed.server.job_runner import JobRunner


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
    fl_ctx.put(key=FLContextKey.CLIENT_NAME, value="trusted_client", private=True, sticky=False)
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
    fl_ctx.put(key=FLContextKey.CLIENT_NAME, value=client_name, private=True, sticky=False)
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


def test_default_receiver_without_job_manager_moves_to_run_directory(tmp_path):
    receiver = JobLogReceiver()
    fl_ctx = _make_recv_fl_ctx()
    engine = fl_ctx.get_engine()
    engine.get_component.return_value = None
    workspace = engine.get_workspace.return_value
    run_dir = tmp_path / "trusted_job"
    workspace.get_log_root.side_effect = lambda job_id=None: str(tmp_path if job_id is None else run_dir)
    workspace.get_run_dir.return_value = str(run_dir)
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.OK}
    receiver._on_chunk_received(b"simulator progress\n", stream, fl_ctx)
    with patch.object(receiver, "log_exception") as log_exception:
        receiver._on_stream_done(stream, fl_ctx)
    assert (run_dir / "trusted_client/log.txt").read_bytes() == b"simulator progress\n"
    log_exception.assert_not_called()


def test_default_receiver_without_workspace_uses_temporary_storage(tmp_path):
    receiver = JobLogReceiver()
    fl_ctx = _make_recv_fl_ctx()
    fl_ctx.get_engine().get_workspace.return_value = None
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.OK}
    with patch("nvflare.app_common.logging.job_log_receiver.tempfile.mkdtemp", return_value=str(tmp_path)):
        receiver._on_chunk_received(b"progress\n", stream, fl_ctx)
        receiver._on_stream_done(stream, fl_ctx)
    assert (tmp_path / "trusted_job/trusted_client/log.txt").read_bytes() == b"progress\n"


@pytest.mark.parametrize("claimed_client", ["..", ".", "another-client"])
def test_receiver_rejects_forged_peer_identity(tmp_path, claimed_client):
    server_log = tmp_path / "trusted_job/log.txt"
    server_log.parent.mkdir()
    server_log.write_bytes(b"server log\n")
    fl_ctx = _make_recv_fl_ctx()
    fl_ctx.get_peer_context().put(ReservedKey.IDENTITY_NAME, claimed_client, private=True, sticky=False)
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    with pytest.raises(ValueError, match="authenticated sender"):
        receiver._on_chunk_received(b"overwrite\n", {KEY_FILE_NAME: "log.txt"}, fl_ctx)
    assert server_log.read_bytes() == b"server log\n"
    assert list(tmp_path.rglob("log.txt")) == [server_log]


def test_receiver_rejects_missing_authenticated_sender(tmp_path):
    fl_ctx = _make_recv_fl_ctx()
    fl_ctx.put(FLContextKey.CLIENT_NAME, None, private=True, sticky=False)
    with pytest.raises(ValueError, match="authenticated sender"):
        JobLogReceiver(dest_dir=str(tmp_path))._on_chunk_received(b"data", {KEY_FILE_NAME: "log.txt"}, fl_ctx)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("component", ["client", "job", "file"])
@pytest.mark.parametrize("value", [".", "..", "../escape", "/absolute", "a\\b", "nul\x00"])
def test_receiver_rejects_invalid_path_components(tmp_path, component, value):
    fl_ctx = _make_recv_fl_ctx(client_name=value if component == "client" else "trusted_client")
    if component == "job":
        fl_ctx.get_peer_context().put(ReservedKey.RUN_NUM, value, private=True, sticky=False)
    stream = {KEY_FILE_NAME: value if component == "file" else "log.txt"}
    # Invalid job claims fail the trusted-origin check before path handling.
    expected = "Log stream job" if component == "job" else "Invalid client log path component"
    with pytest.raises(ValueError, match=expected):
        JobLogReceiver(dest_dir=str(tmp_path))._on_chunk_received(b"overwrite", stream, fl_ctx)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("symlink_target", ["client_directory", "file"])
def test_receiver_does_not_follow_symlinks(tmp_path, symlink_target):
    root = tmp_path / "staging"
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "log.txt"
    sentinel.write_bytes(b"preserved\n")
    client_dir = root / "trusted_job/trusted_client"
    client_dir.parent.mkdir(parents=True)
    try:
        if symlink_target == "client_directory":
            client_dir.symlink_to(outside, target_is_directory=True)
        else:
            client_dir.mkdir()
            (client_dir / "log.txt").symlink_to(sentinel)
    except OSError:
        pytest.skip("symlink creation not permitted on this host")
    with pytest.raises(ValueError, match="escapes staging|symlink"):
        JobLogReceiver(dest_dir=str(root))._on_chunk_received(
            b"overwrite", {KEY_FILE_NAME: "log.txt"}, _make_recv_fl_ctx()
        )
    assert sentinel.read_bytes() == b"preserved\n"


def test_empty_stream_cannot_publish_a_sender_supplied_path(tmp_path):
    fl_ctx = _make_recv_fl_ctx()
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    stream = {
        KEY_FILE_NAME: "error_log.txt",
        StreamContextKey.RC: ReturnCode.OK,
        "JobLogReceiver.recv_path": str(tmp_path / "server-secret"),
        "JobLogReceiver.recv_file": None,
    }
    receiver._on_stream_done(stream, fl_ctx)
    fl_ctx.get_engine().get_component.return_value.set_client_data.assert_not_called()


def test_stream_owner_cannot_change_and_completion_uses_recorded_owner(tmp_path):
    fl_ctx = _make_recv_fl_ctx()
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: ReturnCode.OK}
    receiver._on_chunk_received(b"original\n", stream, fl_ctx)
    other_ctx = _make_recv_fl_ctx(client_name="other-client")
    with pytest.raises(ValueError, match="owner changed"):
        receiver._on_chunk_received(b"overwrite", stream, other_ctx)
    stream[KEY_FILE_NAME] = "forged.txt"
    receiver._on_stream_done(stream, other_ctx)
    path = tmp_path / "trusted_job/trusted_client/log.txt"
    assert path.read_bytes() == b"original\n"
    other_ctx.get_engine().get_component.return_value.set_client_data.assert_called_once_with(
        "trusted_job", str(path), "trusted_client", f"{DataTypes.LOG.value}_log.txt", other_ctx
    )


@pytest.mark.parametrize("external_log_root", [False, True])
@pytest.mark.parametrize("rc", [ReturnCode.OK, ReturnCode.TIMEOUT])
def test_active_log_survives_job_runner_workspace_cleanup(tmp_path, external_log_root, rc):
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    workspace = Workspace(str(tmp_path), site_name="server")
    workspace.log_root = str(tmp_path / "external-logs") if external_log_root else None
    Path(workspace.get_run_dir("trusted_job")).mkdir()
    job_log_root = Path(workspace.get_log_root("trusted_job"))
    job_log_root.mkdir(parents=True, exist_ok=True)
    (job_log_root / "log.txt").write_bytes(b"server log\n")
    fl_ctx = _make_recv_fl_ctx()
    fl_ctx.put(FLContextKey.WORKSPACE_OBJECT, workspace, private=True, sticky=False)
    fl_ctx.get_engine().get_workspace.return_value = workspace
    receiver = JobLogReceiver()
    stream = {KEY_FILE_NAME: "log.txt", StreamContextKey.RC: rc}
    receiver._on_chunk_received(b"before cleanup\n", stream, fl_ctx)
    JobRunner(str(tmp_path))._save_workspace(fl_ctx, job_id="trusted_job")
    assert not job_log_root.exists()
    receiver._on_chunk_received(b"after cleanup\n", stream, fl_ctx)
    receiver._on_stream_done(stream, fl_ctx)
    path = Path(workspace.get_log_root()) / ".client_log_streams/trusted_job/trusted_client/log.txt"
    assert path.read_bytes() == b"before cleanup\nafter cleanup\n"
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
        assert path.parent.stat().st_mode & 0o777 == 0o700
    manager = fl_ctx.get_engine().get_component.return_value
    if rc == ReturnCode.OK:
        manager.set_client_data.assert_called_once_with(
            "trusted_job", str(path), "trusted_client", f"{DataTypes.LOG.value}_log.txt", fl_ctx
        )
    else:
        manager.set_client_data.assert_not_called()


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
