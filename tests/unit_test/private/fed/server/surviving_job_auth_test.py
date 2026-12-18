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

from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.client import Client
from nvflare.apis.fl_constant import ReservedKey, ReservedTopic, RunProcessKey, ServerCommandKey, ServerCommandNames
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.fuel.f3.cellnet.core_cell import CoreCell, TargetMessage
from nvflare.fuel.f3.cellnet.defs import CellChannelTopic, MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as F3ReturnCode
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.streaming.stream_const import (
    STREAM_ACK_TOPIC,
    STREAM_CHANNEL,
    STREAM_DATA_TOPIC,
    STREAM_ERROR_TOPIC,
    StreamHeaderKey,
)
from nvflare.lighter.utils import Identity, generate_cert, generate_keys, sign_content
from nvflare.private.defs import CellChannel, CellMessageHeaderKeys, ClientType, InternalFLContextKey, new_cell_message
from nvflare.private.fed.server.client_manager import ClientManager
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.stream_runner import TOPIC_STREAM_REQUEST


@pytest.fixture(scope="module")
def signing_identity():
    key, public_key = generate_keys()
    return key, generate_cert(Identity("server"), Identity("server"), key, public_key)


@pytest.fixture(params=["site-1", "relay.site-1"])
def surviving_job(request, signing_identity):
    key, cert = signing_identity
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.cell = SimpleNamespace(get_fqcn=lambda: "server")
    server._get_id_asserter = lambda: SimpleNamespace(cert=cert)
    server.client_manager = manager = ClientManager()
    login = new_cell_message(
        {
            CellMessageHeaderKeys.CLIENT_TYPE: ClientType.REGULAR,
            CellMessageHeaderKeys.CLIENT_NAME: "site-1",
            CellMessageHeaderKeys.CLIENT_IP: "127.0.0.1",
            MessageHeaderKey.ORIGIN: request.param,
        },
        Shareable(),
    )
    original = manager.authenticate(login, FLContext())
    server.engine = SimpleNamespace(
        lock=Lock(), run_processes={"job-a": {RunProcessKey.PARTICIPANTS: {original.token: original}}}
    )
    replacement = manager.authenticate(login, FLContext())
    assert replacement.token != original.token
    assert original.token not in manager.clients

    def message(origin=None, name="site-1", token=None, signature=None, peer=None, **headers):
        token = original.token if token is None else token
        origin = f"{request.param}.job-a" if origin is None else origin
        msg = new_cell_message(
            {
                MessageHeaderKey.ORIGIN: origin,
                MessageHeaderKey.DESTINATION: "server",
                MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                StreamHeaderKey.CHANNEL: CellChannel.AUX_COMMUNICATION,
                StreamHeaderKey.TOPIC: TOPIC_STREAM_REQUEST,
                CellMessageHeaderKeys.CLIENT_NAME: name,
                CellMessageHeaderKeys.TOKEN: token,
                CellMessageHeaderKeys.TOKEN_SIGNATURE: signature or sign_content(name + token, key),
                **headers,
            },
            None,
        )
        msg.set_prop(MessagePropKey.ENDPOINT, Endpoint(peer or origin))
        return msg

    return server, original, replacement, message


def test_surviving_job_streams_and_recovery_query(surviving_job):
    server, original, replacement, message = surviving_job
    assert server._validate_auth_headers(message(peer=original.get_fqcn())) is None
    query = message(
        **{
            MessageHeaderKey.CHANNEL: CellChannel.SERVER_PARENT_LISTENER,
            MessageHeaderKey.TOPIC: ServerCommandNames.GET_CLIENTS,
            CellMessageHeaderKeys.JOB_ID: "job-a",
        }
    )
    assert server._validate_auth_headers(query) is None
    reply = server._listen_command(query)
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload[ServerCommandKey.CLIENTS] == {}
    assert set(server.client_manager.clients) == {replacement.token}
    assert server._validate_auth_headers(message(origin=replacement.get_fqcn(), token=replacement.token)) is None


@pytest.mark.parametrize(
    "case",
    [
        "parent",
        "other-job",
        "descendant",
        "other-site",
        "wrong-name",
        "unknown-token",
        "bad-signature",
        "untrusted-peer",
        "finished",
        "disabled",
        "missing-fqcn",
        "removed-participant",
    ],
)
def test_superseded_token_remains_job_scoped(surviving_job, case):
    server, original, _, message = surviving_job
    kwargs = {}
    if case == "parent":
        kwargs["origin"] = original.get_fqcn()
    elif case == "other-job":
        kwargs["origin"] = f"{original.get_fqcn()}.job-b"
        server.engine.run_processes["job-b"] = {RunProcessKey.PARTICIPANTS: {}}
    elif case == "descendant":
        kwargs["origin"] = f"{original.get_fqcn()}.job-a.child"
    elif case == "other-site":
        kwargs["origin"] = "site-2.job-a"
    elif case == "wrong-name":
        kwargs["name"] = "site-2"
    elif case == "unknown-token":
        kwargs["token"] = "unknown"
    elif case == "bad-signature":
        kwargs["signature"] = b"invalid"
    elif case == "untrusted-peer":
        kwargs["peer"] = "site-2"
    elif case == "finished":
        server.engine.run_processes.clear()
    elif case == "disabled":
        server.client_manager.disable_client("site-1")
    elif case == "missing-fqcn":
        original.set_fqcn(None)
    elif case == "removed-participant":
        server.engine.run_processes["job-a"][RunProcessKey.PARTICIPANTS].clear()
    reply = server._validate_auth_headers(message(**kwargs))
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


def test_surviving_job_cannot_query_another_job(surviving_job):
    server, _, _, message = surviving_job
    server.engine.run_processes["job-b"] = {RunProcessKey.PARTICIPANTS: {}}
    reply = server._listen_command(
        message(
            **{
                MessageHeaderKey.TOPIC: ServerCommandNames.GET_CLIENTS,
                CellMessageHeaderKeys.JOB_ID: "job-b",
            }
        )
    )
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


@pytest.fixture
def heartbeat_site(surviving_job):
    server, _, _, _ = surviving_job
    server.engine.new_context = lambda: nullcontext(FLContext())
    server.engine.fire_event = MagicMock()
    server.server_state = SimpleNamespace(heartbeat=lambda ctx: {})
    server.tokens = {}
    server.task_meta_info = MagicMock(return_value={})
    server.admin_server = None
    server._sync_client_jobs = MagicMock(return_value=[])
    return surviving_job


@pytest.mark.parametrize("remove", ["job", "participant"])
def test_job_heartbeat_cannot_restore_site_registration(heartbeat_site, remove):
    server, original, replacement, message = heartbeat_site
    server.client_manager.remove_client(replacement.token)
    assert not server.client_manager.clients
    assert server._validate_auth_headers(message()) is None
    heartbeat = message(
        **{
            MessageHeaderKey.CHANNEL: CellChannel.SERVER_MAIN,
            MessageHeaderKey.TOPIC: CellChannelTopic.HEART_BEAT,
        }
    )
    heartbeat.payload = Shareable()
    reply = server._validate_auth_headers(heartbeat)
    if reply is None:
        # Mirror dispatch so the regression also detects actual token promotion.
        reply = server.client_heartbeat(heartbeat)
    assert original.token not in server.client_manager.clients
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    server.engine.fire_event.assert_not_called()
    assert server._validate_auth_headers(message()) is None

    if remove == "job":
        server.engine.run_processes.clear()
    else:
        server.engine.run_processes["job-a"][RunProcessKey.PARTICIPANTS].clear()
    for origin in (original.get_fqcn(), f"{original.get_fqcn()}.job-a"):
        reply = server._validate_auth_headers(message(origin=origin))
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


def test_parent_heartbeat_can_still_restore_site_registration(heartbeat_site):
    server, _, replacement, message = heartbeat_site
    server.client_manager.remove_client(replacement.token)
    heartbeat = message(
        origin=replacement.get_fqcn(),
        token=replacement.token,
        **{
            MessageHeaderKey.CHANNEL: CellChannel.SERVER_MAIN,
            MessageHeaderKey.TOPIC: CellChannelTopic.HEART_BEAT,
        },
    )
    heartbeat.payload = Shareable()
    assert server._validate_auth_headers(heartbeat) is None
    reply = server.client_heartbeat(heartbeat)
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert set(server.client_manager.clients) == {replacement.token}
    assert server.client_manager.clients[replacement.token].get_fqcn() == replacement.get_fqcn()


@pytest.mark.parametrize("streamed", [False, True])
def test_job_bulk_heartbeat_cannot_restore_registration(heartbeat_site, streamed):
    server, original, replacement, message = heartbeat_site
    server.client_manager.remove_client(replacement.token)
    inner = TargetMessage(
        "server", CellChannel.SERVER_MAIN, CellChannelTopic.HEART_BEAT, new_cell_message({}, Shareable())
    )
    bulk = message(
        **{
            MessageHeaderKey.CHANNEL: STREAM_CHANNEL if streamed else CellChannel.CELLNET,
            MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC if streamed else "bulk",
            StreamHeaderKey.CHANNEL: CellChannel.CELLNET,
            StreamHeaderKey.TOPIC: "bulk",
        }
    )
    bulk.payload = [inner.to_dict()]
    dispatch = MagicMock(side_effect=lambda origin, message: server.client_heartbeat(message))
    cell = SimpleNamespace(logger=MagicMock(), get_fqcn=lambda: "server", _process_request=dispatch)
    reply = server._validate_auth_headers(bulk)
    if reply is None:
        CoreCell._process_one_bulk(cell, bulk)
    assert original.token not in server.client_manager.clients
    assert reply is not None
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    dispatch.assert_not_called()
    assert server._validate_auth_headers(message()) is None
    server.engine.run_processes.clear()
    reply = server._validate_auth_headers(message())
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


@pytest.mark.parametrize("destination", ["server.job-b", "server.job-b.child", "site-2.job-b"])
@pytest.mark.parametrize("streamed", [False, True])
def test_job_token_cannot_forward_heartbeat_to_other_job(surviving_job, destination, streamed):
    from nvflare.apis.impl.wf_comm_server import WFCommServer
    from nvflare.private.fed.server.server_runner import ServerRunner

    server, original, _, message = surviving_job
    # Use the real job heartbeat handler and watch-list mutation on the target.
    communicator = object.__new__(WFCommServer)
    communicator._dead_clients_lock = Lock()
    status = SimpleNamespace(disconnect_time=None)
    communicator._dead_clients = {original.name: status}
    communicator._failed_simulator_clients = set()
    communicator.log_debug = MagicMock()
    communicator.log_info = MagicMock()
    runner = object.__new__(ServerRunner)
    runner.log_debug = MagicMock()
    runner.wf_lock = Lock()
    runner.current_wf = SimpleNamespace(controller=SimpleNamespace(communicator=communicator))
    context = FLContext()
    peer_context = FLContext()
    peer_context.set_prop(ReservedKey.IDENTITY_NAME, original.name)
    peer_context.set_prop(ReservedKey.RUN_NUM, "job-a")
    context.set_peer_context(peer_context)
    forward = MagicMock(
        side_effect=lambda: runner._handle_job_heartbeat(ReservedTopic.JOB_HEART_BEAT, Shareable(), context)
    )
    request = message(
        **{
            MessageHeaderKey.DESTINATION: destination,
            MessageHeaderKey.CHANNEL: STREAM_CHANNEL if streamed else CellChannel.AUX_COMMUNICATION,
            MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC if streamed else ReservedTopic.JOB_HEART_BEAT,
            StreamHeaderKey.CHANNEL: CellChannel.AUX_COMMUNICATION,
            StreamHeaderKey.TOPIC: ReservedTopic.JOB_HEART_BEAT,
        }
    )
    reply = server._validate_auth_headers(request)
    if reply is None:
        forward()
    assert communicator._dead_clients == {original.name: status}
    forward.assert_not_called()
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


@pytest.mark.parametrize("destination", ["server.job-a", "server.job-a.child"])
def test_job_token_keeps_same_job_destination(surviving_job, destination):
    server, _, _, message = surviving_job
    assert server._validate_auth_headers(message(**{MessageHeaderKey.DESTINATION: destination})) is None


@pytest.mark.parametrize("destination", ["site-2.job-a", "relay.site-2.job-a", "site-2.job-a.child"])
@pytest.mark.parametrize("topic", [STREAM_DATA_TOPIC, STREAM_ACK_TOPIC, STREAM_ERROR_TOPIC])
def test_job_token_keeps_tracked_peer_destinations(surviving_job, destination, topic):
    server, _, _, message = surviving_job
    peer = Client("site-2", "peer-token")
    peer.set_fqcn(destination.split(".job-a")[0])
    participants = server.engine.run_processes["job-a"][RunProcessKey.PARTICIPANTS]
    participants[peer.token] = peer
    assert (
        server._validate_auth_headers(
            message(**{MessageHeaderKey.DESTINATION: destination, MessageHeaderKey.TOPIC: topic})
        )
        is None
    )
    participants.pop(peer.token)
    reply = server._validate_auth_headers(
        message(**{MessageHeaderKey.DESTINATION: destination, MessageHeaderKey.TOPIC: topic})
    )
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


@pytest.mark.parametrize("topic", [STREAM_ACK_TOPIC, STREAM_ERROR_TOPIC])
def test_job_parent_stream_control_frames(surviving_job, topic):
    server, _, _, message = surviving_job
    assert server._validate_auth_headers(message(**{MessageHeaderKey.TOPIC: topic})) is None


@pytest.mark.parametrize("claimed_job", ["job-b", None, "site-1.job-a"])
def test_parent_log_stream_cannot_write_another_job(surviving_job, tmp_path, claimed_job):
    from nvflare.apis.fl_constant import FLContextKey, WorkspaceConstants
    from nvflare.app_common.logging.job_log_receiver import JobLogReceiver
    from nvflare.app_common.streamers.log_streamer import KEY_FILE_NAME

    server, original, _, message = surviving_job
    request = message()
    assert server._validate_auth_headers(request) is None
    receiver = JobLogReceiver(dest_dir=str(tmp_path))
    other_log = tmp_path / "job-b" / original.name / WorkspaceConstants.LOG_FILE_NAME
    other_log.parent.mkdir(parents=True)
    other_log.write_bytes(b"original log\n")
    peer_context = FLContext()
    peer_context.set_prop(ReservedKey.IDENTITY_NAME, original.name)
    peer_context.set_prop(ReservedKey.RUN_NUM, claimed_job)
    context = FLContext()
    context.set_prop(FLContextKey.CLIENT_NAME, original.name)
    context.set_prop(InternalFLContextKey.AUX_MESSAGE_ORIGIN, request.get_header(MessageHeaderKey.ORIGIN))
    context.set_peer_context(peer_context)
    with pytest.raises(ValueError, match="Log stream job"):
        receiver._on_chunk_received(b"forged log\n", {KEY_FILE_NAME: WorkspaceConstants.LOG_FILE_NAME}, context)
    assert other_log.read_bytes() == b"original log\n"
    assert receiver._stream_files == {}


def test_registered_parent_can_upload_completed_job_log(surviving_job, monkeypatch):
    from nvflare.apis.fl_constant import FLContextKey, WorkspaceConstants
    from nvflare.app_common.logging.job_log_receiver import JobLogReceiver
    from nvflare.app_common.logging.site_log_streamer import SiteLogStreamer
    from nvflare.app_common.streamers.log_streamer import LogStreamer

    server, _, replacement, _ = surviving_job
    sender_context = FLContext()
    sender_context.set_prop(ReservedKey.IDENTITY_NAME, replacement.name)
    sender_context.set_prop(ReservedKey.RUN_NUM, "completed-job")
    receiver = JobLogReceiver()
    received = []
    engine = SimpleNamespace(get_client_from_name=lambda name: server.client_manager.name_to_clients.get(name))

    def deliver_completed_log(**kwargs):
        context = FLContext()
        context.set_prop(ReservedKey.ENGINE, engine)
        context.set_prop(FLContextKey.CLIENT_NAME, replacement.name)
        context.set_prop(InternalFLContextKey.AUX_MESSAGE_ORIGIN, replacement.get_fqcn())
        context.set_peer_context(kwargs["fl_ctx"])
        received.append(receiver._get_trusted_stream_identity(context))

    monkeypatch.setattr(LogStreamer, "stream_log", deliver_completed_log)
    uploader = SiteLogStreamer(log_file_name=WorkspaceConstants.ERROR_LOG_FILE_NAME)
    uploader._stream_completed_log(sender_context, "error_log.txt", replacement.name, "completed-job")
    assert received == [(replacement.name, "completed-job")]
    server.client_manager.remove_client(replacement.token)
    uploader._stream_completed_log(sender_context, "error_log.txt", replacement.name, "completed-job")
    assert received == [(replacement.name, "completed-job")]
