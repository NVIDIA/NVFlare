# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

import json
import logging
from contextlib import nullcontext
from threading import Lock
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import pytest
from cryptography.hazmat.primitives import serialization

from nvflare.apis.client import Client, ClientPropKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import (
    ConnPropKey,
    FLContextKey,
    RunProcessKey,
    SecureTrainConst,
    ServerCommandKey,
    ServerCommandNames,
)
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.job_def import JobMetaKey, RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.apis.shareable import Shareable
from nvflare.apis.utils.event import fire_event_to_components
from nvflare.app_opt.confidential_computing.cc_manager import CC_INFO, CC_NAMESPACE, CC_TOKEN, CCManager
from nvflare.fuel.common.excepts import ConfigError
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.core_cell import CoreCell
from nvflare.fuel.f3.cellnet.defs import CellChannelTopic, MessageHeaderKey, MessagePropKey, MessageType
from nvflare.fuel.f3.cellnet.defs import ReturnCode as F3ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FqcnInfo
from nvflare.fuel.f3.cellnet.identity import ADMIN_LISTENER_KEY
from nvflare.fuel.f3.cellnet.registry import Registry
from nvflare.fuel.f3.cellnet.utils import encode_payload
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.endpoint import Endpoint, EndpointState
from nvflare.fuel.f3.streaming.blob_streamer import BlobStream
from nvflare.fuel.f3.streaming.byte_receiver import ByteReceiver, RxTask
from nvflare.fuel.f3.streaming.byte_streamer import ByteStreamer, TxTask
from nvflare.fuel.f3.streaming.stream_const import (
    STREAM_ACK_TOPIC,
    STREAM_CHANNEL,
    STREAM_DATA_TOPIC,
    STREAM_ERROR_TOPIC,
    StreamDataType,
    StreamHeaderKey,
)
from nvflare.fuel.f3.streaming.stream_types import StreamSessionInactive
from nvflare.fuel.hci.proto import ReplyKeyword
from nvflare.fuel.hci.server.hci import AdminServer
from nvflare.fuel.hci.server.sess import SessionManager
from nvflare.fuel.sec.authn import add_authentication_headers
from nvflare.fuel.utils.admin_name_utils import new_admin_client_name
from nvflare.lighter.utils import Identity, generate_cert, generate_keys
from nvflare.private.admin_defs import Message as AdminMessage
from nvflare.private.admin_defs import ok_reply
from nvflare.private.defs import (
    ADMIN_TRANSPORT_TOKEN_PREFIX,
    CellChannel,
    CellMessageHeaderKeys,
    ClientRegMsgKey,
    ClientType,
    JobFailureMsgKey,
    JobOutcomeMsgKey,
    TrainingTopic,
    new_cell_message,
)
from nvflare.private.fed.authenticator import MISSING_CLIENT_FQCN
from nvflare.private.fed.server import fed_server as server_module
from nvflare.private.fed.server import job_runner as runner_module
from nvflare.private.fed.server import server_engine as engine_module
from nvflare.private.fed.server.auth_registry import NonRegularAuthRegistry
from nvflare.private.fed.server.client_manager import ClientManager
from nvflare.private.fed.server.fed_server import BaseServer, FederatedServer
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.message_send import send_requests
from nvflare.private.fed.server.server_command_agent import ServerCommandAgent
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.server.server_state import DEFAULT_SERVICE_SESSION_ID, HotState, ServerState
from nvflare.private.fed.utils.identity_utils import IdentityAsserter
from tests.admin_session_test_utils import register_admin_transport
from tests.resource_stats_report_test_utils import _participant_summary
from tests.timing_utils import ManualClock


@pytest.fixture(scope="module")
def auth_identity():
    private_key, public_key = generate_keys()
    cert = generate_cert(Identity("server"), Identity("server"), private_key, public_key)
    identity = object.__new__(IdentityAsserter)
    identity.cert = cert
    identity.pri_key = private_key
    return identity


@pytest.fixture
def auth_server(auth_identity):
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.cell = SimpleNamespace(
        get_fqcn=lambda: "server",
        core_cell=SimpleNamespace(communicator=SimpleNamespace(local_endpoint=Endpoint("server"))),
    )
    server.client_manager = SimpleNamespace(clients={})
    server._get_id_asserter = lambda: auth_identity
    server.admin_server = None
    return server


def test_auth_token_signature_binds_version_and_fields(auth_server, auth_identity):
    name, token = "site-é", 'token"\n'
    content = b'["nvflare-auth-token",1,"site-\xc3\xa9","token\\"\\n"]'
    signature = auth_server.sign_auth_token(name, token)
    assert isinstance(signature, str)
    assert auth_identity.verify_signature(content, signature)
    assert auth_server.verify_auth_token(name, token, signature)
    assert auth_server.verify_auth_token(name, token, auth_identity.sign(content, return_str=False))
    assert not auth_server.verify_auth_token("other", token, signature)
    assert not auth_server.verify_auth_token(name, "other", signature)


@pytest.mark.parametrize(
    "content", ["site-1token", '["nvflare-auth-token",2,"site-1","token"]', '["other",1,"site-1","token"]']
)
def test_rejects_legacy_or_unsupported_auth_token_formats(auth_server, auth_identity, content):
    signature = auth_identity.sign(content, return_str=True)
    assert not auth_server.verify_auth_token("site-1", "token", signature)


@pytest.mark.parametrize("name,token", [(None, "token"), ("site-1", 1), ("", "token"), ("site-1", "")])
def test_rejects_invalid_auth_token_fields(auth_server, auth_identity, name, token):
    with pytest.raises(ValueError):
        auth_server.sign_auth_token(name, token)
    content = json.dumps(["nvflare-auth-token", 1, name, token], separators=(",", ":"))
    assert not auth_server.verify_auth_token(name, token, auth_identity.sign(content, return_str=True))


@pytest.mark.parametrize("client_name", ["site-1", "site-2"])
def test_registration_event_receives_client_name_from_request(client_name):
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.engine = MagicMock()
    context = FLContext()
    server.engine.new_context.return_value = nullcontext(context)
    server._ready_for_registration = MagicMock(return_value=None)
    server.client_manager = MagicMock()
    server.client_manager.authenticate.return_value = None
    server._generate_reply = MagicMock(return_value="registration reply")

    def check_registration_event(event_type, fl_ctx):
        if event_type == EventType.CLIENT_REGISTER_RECEIVED:
            assert fl_ctx.get_prop_detail(FLContextKey.CLIENT_NAME) == {
                "value": client_name,
                "private": True,
                "sticky": False,
            }

    server.engine.fire_event.side_effect = check_registration_event
    request = new_cell_message(
        {CellMessageHeaderKeys.CLIENT_NAME: client_name, CellMessageHeaderKeys.CLIENT_TYPE: ClientType.REGULAR},
        Shareable(),
    )

    assert server.register_client(request) == "registration reply"
    server.engine.fire_event.assert_any_call(EventType.CLIENT_REGISTER_RECEIVED, fl_ctx=context)


@pytest.mark.parametrize("stage", ["verification", "issuance"])
@pytest.mark.parametrize("failure", [RuntimeError, TimeoutError])
def test_registration_rejects_unexpected_cc_exceptions(stage, failure, caplog):
    site = "cc-client"
    context = FLContext()
    context.set_prop(FLContextKey.SECURE_MODE, True)
    manager = CCManager([], [], cc_enabled_sites=[site])
    verifier = MagicMock()
    verifier.verify_for_site.return_value = True
    manager.cc_verifiers = {"test": verifier}
    issuer = MagicMock()
    manager.cc_issuers = {issuer: 3600}
    if stage == "verification":
        verifier.verify_for_site.side_effect = failure("sensitive-provider-detail")
    else:
        issuer.generate_with_retry.side_effect = failure("sensitive-provider-detail")

    server = object.__new__(FederatedServer)
    server.logger = logging.getLogger(__name__)
    server.engine = MagicMock()
    server.engine.new_context.return_value = nullcontext(context)
    server.engine.fire_event.side_effect = lambda event, fl_ctx: fire_event_to_components(event, [manager], fl_ctx)
    server._ready_for_registration = MagicMock(return_value=None)
    server.reg_lock = Lock()
    server.name_to_reg = {site: object()}
    server.client_manager = MagicMock()
    server.client_manager.authenticate.return_value = Client(site, "registration-token")
    server.sign_auth_token = MagicMock(return_value="signature")
    server.project_name = "test-project"
    server.tokens = {}
    server.admin_server = None
    server.server_state = SimpleNamespace(ssid="test-session")

    peer = FLContext()
    peer.set_prop(CC_INFO, {site: [{CC_NAMESPACE: "test", CC_TOKEN: "test-evidence"}]})
    payload = Shareable()
    payload.set_peer_context(peer)
    request = new_cell_message(
        {
            MessageHeaderKey.ORIGIN: site,
            CellMessageHeaderKeys.CLIENT_NAME: site,
            CellMessageHeaderKeys.CLIENT_TYPE: ClientType.REGULAR,
        },
        payload,
    )

    reply = server.register_client(request)

    verifier.verify_for_site.assert_called_once_with("test-evidence", site)
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    server.client_manager.authenticate.assert_not_called()
    server.sign_auth_token.assert_not_called()
    assert not server.tokens
    if stage == "verification":
        issuer.generate_with_retry.assert_not_called()
        diagnostic = "CC verifier test"
    else:
        issuer.generate_with_retry.assert_called_once()
        diagnostic = "CC token generation"
    assert f"{diagnostic} raised {failure.__name__} for site {site}" in caplog.messages
    for sensitive in ("sensitive-provider-detail", "test-evidence"):
        assert sensitive not in caplog.text
        assert sensitive not in str(reply.headers)
        assert sensitive not in str(reply.payload)


@pytest.fixture
def parent_command_server():
    server = FederatedServer.__new__(FederatedServer)
    server.logger = MagicMock()
    server.lock = Lock()
    client = Client("site-1", "test-token")
    server.client_manager = SimpleNamespace(clients={client.token: client})
    server.engine = MagicMock()
    server.engine.run_processes = {"job-a": {RunProcessKey.PARTICIPANTS: server.client_manager.clients}}
    server.engine.exception_run_processes = {}
    return server


def _outcome_runner(server, fl_ctx):
    """Use real verdict logic while controlling cancellation I/O."""
    engine = server.engine
    engine.lock = Lock()
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: server.client_manager.clients}}
    engine.exception_run_processes = {}
    fl_ctx.get_engine.return_value = engine
    engine.new_context.side_effect = lambda: nullcontext(fl_ctx)
    runner = engine.job_runner = JobRunner("/tmp")
    runner.log_info = MagicMock()
    runner.running_jobs["job-1"] = SimpleNamespace(job_id="job-1", run_aborted=False, meta={})
    runner._pending_client_outcomes["job-1"] = {"site-1"}
    runner._stop_run = MagicMock()
    return runner


def _parent_command(origin, peer, command=ServerCommandNames.GET_CLIENTS, job_id="job-a", execution_error=False):
    request = new_cell_message(
        {
            MessageHeaderKey.ORIGIN: origin,
            MessageHeaderKey.TOPIC: command,
            CellMessageHeaderKeys.JOB_ID: job_id,
            CellMessageHeaderKeys.CLIENT_NAME: "site-1",
            CellMessageHeaderKeys.TOKEN: "test-token",
        },
        {"execution_error": execution_error},
    )
    if peer:
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(peer))
    return request


@pytest.mark.parametrize("active", [True, False])
@pytest.mark.parametrize(
    "site,origin,peer,full_clients",
    [
        ("site-1", "server.job-a", "server.job-a", True),
        ("site-1", "site-1.job-a", "site-1.job-a", False),
        ("site-1", "site-1.job-a", "site-1", False),
        ("relay.site-1", "relay.site-1.job-a", "relay.site-1", False),
        ("relay.site-1", "relay.site-1.job-a", "relay", False),
    ],
)
def test_parent_get_clients_preserves_role_and_job_presence(
    parent_command_server, site, origin, peer, full_clients, active
):
    server = parent_command_server
    server.client_manager.clients["test-token"].set_fqcn(site)
    if not active:
        server.engine.run_processes.clear()

    reply = server._listen_command(_parent_command(origin, peer))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    assert reply.payload[ServerCommandKey.JOB_ID] == "job-a"
    clients = reply.payload[ServerCommandKey.CLIENTS]
    if not active:
        assert clients is None
    elif full_clients:
        assert clients is server.client_manager.clients
    else:
        assert clients == {}


@pytest.mark.parametrize(
    "origin,peer,job_id",
    [
        ("site-1.job-b", "site-1.job-b", "job-a"),
        ("server.job-b", "server.job-b", "job-a"),
        ("site-1", "site-1", "job-a"),
        ("server.job-a", "site-1.job-a", "job-a"),
        ("server.job-a", "server.job-b", "job-a"),
        ("server", "site-1", "job-a"),
        ("site-1.job-b.job-a", "site-1.job-b", "job-a"),
        ("server.job-a", None, "job-a"),  # e.g. a bulk item without transport metadata
        (None, "server.job-a", "job-a"),
        (42, "server.job-a", "job-a"),
        ("server.job-a", "server.job-a", None),
        ("server.job-a", "server.job-a", ["job-a"]),
        ("server.job-a.child", "server.job-a.child", "job-a.child"),
    ],
)
@pytest.mark.parametrize(
    "command", [ServerCommandNames.GET_CLIENTS, ServerCommandNames.UPDATE_RUN_STATUS, ServerCommandNames.HEARTBEAT]
)
def test_parent_commands_reject_wrong_job_or_peer_without_side_effects(
    parent_command_server, origin, peer, job_id, command
):
    server = parent_command_server

    reply = server._listen_command(_parent_command(origin, peer, command, job_id, execution_error=True))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    assert reply.payload is None
    assert set(server.engine.run_processes["job-a"]) == {RunProcessKey.PARTICIPANTS}
    assert server.engine.exception_run_processes == {}
    server.engine.abort_app_on_server.assert_not_called()


@pytest.mark.parametrize("command", [ServerCommandNames.UPDATE_RUN_STATUS, ServerCommandNames.HEARTBEAT])
def test_client_job_cannot_report_server_job_lifecycle(parent_command_server, command):
    reply = parent_command_server._listen_command(_parent_command("site-1.job-a", "site-1.job-a", command))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    assert set(parent_command_server.engine.run_processes["job-a"]) == {RunProcessKey.PARTICIPANTS}
    parent_command_server.engine.abort_app_on_server.assert_not_called()


@pytest.mark.parametrize("header", [CellMessageHeaderKeys.CLIENT_NAME, CellMessageHeaderKeys.TOKEN])
def test_client_job_lookup_requires_registered_identity(parent_command_server, header):
    request = _parent_command("site-1.job-a", "site-1.job-a")
    request.set_header(header, "unknown")

    reply = parent_command_server._listen_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
    assert reply.payload is None


def test_parent_rejects_unknown_command(parent_command_server):
    request = _parent_command("server.job-a", "server.job-a", command="unknown")

    reply = parent_command_server._listen_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.INVALID_REQUEST
    parent_command_server.engine.abort_app_on_server.assert_not_called()


@pytest.mark.parametrize("execution_error", [False, True])
def test_server_job_can_update_its_own_status(parent_command_server, execution_error):
    server = parent_command_server
    request = _parent_command(
        "server.job-a", "server.job-a", ServerCommandNames.UPDATE_RUN_STATUS, execution_error=execution_error
    )

    reply = server._listen_command(request)

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    info = server.engine.run_processes["job-a"]
    assert info[RunProcessKey.PROCESS_FINISHED] is True
    assert info.get(RunProcessKey.PROCESS_EXE_ERROR, False) is execution_error
    assert ("job-a" in server.engine.exception_run_processes) is execution_error


@pytest.mark.parametrize("origin", ["server.job-a", "server"])
@pytest.mark.parametrize("active", [True, False])
def test_parent_accepts_server_job_and_simulator_self_heartbeat(parent_command_server, origin, active):
    server = parent_command_server
    if not active:
        server.engine.run_processes.clear()

    reply = server._listen_command(_parent_command(origin, origin, ServerCommandNames.HEARTBEAT))

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    if active:
        server.engine.abort_app_on_server.assert_not_called()
    else:
        server.engine.abort_app_on_server.assert_called_once_with("job-a")


class _TestServer(BaseServer):
    def remove_client_data(self, token):
        pass


@pytest.mark.parametrize(
    "enable_admin_listener, admin_port, admin_host, expected_root_urls",
    [
        (True, 8003, None, ["tcp://127.0.0.1:8002", f"tcp://127.0.0.1:8003?{ADMIN_LISTENER_KEY}=true"]),
        (True, 8003, "127.0.0.2", ["tcp://127.0.0.1:8002", f"tcp://127.0.0.2:8003?{ADMIN_LISTENER_KEY}=true"]),
        (True, 8003, "::1", ["tcp://127.0.0.1:8002", f"tcp://127.0.0.1:8003?{ADMIN_LISTENER_KEY}=true"]),
        (True, 8003, "admin.example", ["tcp://127.0.0.1:8002", f"tcp://admin.example:8003?{ADMIN_LISTENER_KEY}=true"]),
        (True, 8003, " 192.0.2.1 ", ["tcp://127.0.0.1:8002", f"tcp://192.0.2.1:8003?{ADMIN_LISTENER_KEY}=true"]),
        (
            True,
            8003,
            " admin.example ",
            ["tcp://127.0.0.1:8002", f"tcp://admin.example:8003?{ADMIN_LISTENER_KEY}=true"],
        ),
        (True, None, None, [f"tcp://127.0.0.1:8002?{ADMIN_LISTENER_KEY}=true"]),
        (False, 8003, "admin.example", ["tcp://127.0.0.1:8002"]),
    ],
)
def test_base_server_deploy_admin_listener(enable_admin_listener, admin_port, admin_host, expected_root_urls):
    server = _TestServer()
    server_config = {"service": {"target": "localhost:8002", "scheme": "tcp"}}
    if admin_port is not None:
        server_config["admin_port"] = admin_port
    if admin_host is not None:
        server_config["admin_host"] = admin_host

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args=server_config,
            enable_admin_listener=enable_admin_listener,
        )

    cell_args = cell_cls.call_args.kwargs
    assert cell_args["root_url"] == expected_root_urls
    assert cell_args["internal_listener_host"] == "127.0.0.1"


def test_insecure_non_loopback_admin_listener_emits_warning():
    server = _TestServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell"),
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
        patch.object(server.logger, "warning") as warning,
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_host": "admin.example",
                "admin_port": 8003,
            },
            secure_train=False,
        )

    warning.assert_called_once()


def test_advertised_admin_server_is_not_used_as_bind_host():
    server = _TestServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_server": "admin.example",
                "admin_port": 8003,
            },
            secure_train=False,
        )

    assert cell_cls.call_args.kwargs["root_url"] == [
        "tcp://0:8002",
        f"tcp://0:8003?{ADMIN_LISTENER_KEY}=true",
    ]


def test_non_loopback_ipv6_admin_host_is_rejected():
    server = _TestServer()

    with pytest.raises(ConfigError, match="IPv6 admin_host is not supported: 2001:db8::1"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_host": "2001:db8::1",
                "admin_port": 8003,
            },
            secure_train=False,
        )


def test_whitespace_padded_non_loopback_ipv6_admin_host_is_rejected():
    server = _TestServer()

    with pytest.raises(ConfigError, match="IPv6 admin_host is not supported"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_host": "  [2001:db8::1]  ",
                "admin_port": 8003,
            },
            secure_train=False,
        )


def test_admin_host_requires_distinct_port_when_fl_listener_is_external():
    server = _TestServer()

    with pytest.raises(ConfigError, match="admin_port must differ from the FL service port"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "server.example:8002", "scheme": "tcp"},
                "admin_host": "127.0.0.1",
            },
            secure_train=False,
        )


@pytest.mark.parametrize("admin_host", ["", "   "])
def test_empty_admin_host_is_rejected(admin_host):
    server = _TestServer()

    with pytest.raises(ConfigError, match="admin_host must not be empty"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "localhost:8002", "scheme": "tcp"},
                "admin_host": admin_host,
                "admin_port": 8003,
            },
            secure_train=False,
        )


def test_non_string_admin_host_is_rejected_as_config_error():
    server = _TestServer()

    with pytest.raises(ConfigError, match="admin_host must be a string"):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "localhost:8002", "scheme": "tcp"},
                "admin_host": 8003,
                "admin_port": 8003,
            },
            secure_train=False,
        )


def test_ipv6_loopback_admin_host_coercion_emits_warning():
    server = _TestServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell"),
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
        patch.object(server.logger, "warning") as warning,
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "localhost:8002", "scheme": "tcp"},
                "admin_host": "::1",
                "admin_port": 8003,
            },
            secure_train=False,
        )

    warning.assert_called_once_with(
        "IPv6 loopback admin_host '::1' is bound as '127.0.0.1' "
        "because F3 listeners do not yet support IPv6 end to end"
    )


def test_configured_ipv4_loopback_service_host_is_preserved():
    server = _TestServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={"service": {"target": "127.0.0.2:8002", "scheme": "tcp"}},
            enable_admin_listener=False,
        )

    cell_args = cell_cls.call_args.kwargs
    assert cell_args["root_url"] == ["tcp://127.0.0.2:8002"]
    assert cell_args["internal_listener_host"] == "127.0.0.2"


def test_empty_service_host_preserves_wildcard_binding():
    server = _TestServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={"service": {"target": ":8002", "scheme": "tcp"}},
            enable_admin_listener=False,
        )

    cell_args = cell_cls.call_args.kwargs
    assert cell_args["root_url"] == ["tcp://0:8002"]
    assert cell_args["internal_listener_host"] is None


def test_abbreviated_ipv4_loopback_service_host_is_not_exposed():
    server = _TestServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={"service": {"target": "127.1:8002", "scheme": "tcp"}},
            enable_admin_listener=False,
        )

    cell_args = cell_cls.call_args.kwargs
    assert cell_args["root_url"] == ["tcp://127.0.0.1:8002"]
    assert cell_args["internal_listener_host"] == "127.0.0.1"


def test_ipv4_mapped_ipv6_loopback_admin_host_is_normalized_consistently():
    server = _TestServer()

    with (
        patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
        patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        patch("nvflare.private.fed.server.fed_server.threading.Thread"),
    ):
        server.deploy(
            args=MagicMock(),
            grpc_args={
                "service": {"target": "localhost:8002", "scheme": "tcp"},
                "admin_host": "::ffff:127.0.0.2",
                "admin_port": 8003,
            },
            secure_train=False,
        )

    assert cell_cls.call_args.kwargs["root_url"][-1] == "tcp://127.0.0.2:8003?admin_listener=true"


class TestFederatedServer:
    def test_production_listener_bindings_remain_wildcard_by_default(self):
        server = object.__new__(FederatedServer)
        server.logger = MagicMock()

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
            patch("nvflare.private.fed.server.fed_server.threading.Thread"),
        ):
            BaseServer.deploy(
                server,
                args=MagicMock(),
                grpc_args={
                    "service": {"target": "server.example:8002", "scheme": "tcp"},
                    "admin_port": 8003,
                },
            )

        cell_args = cell_cls.call_args.kwargs
        assert cell_args["root_url"] == ["tcp://0:8002", "tcp://0:8003?admin_listener=true"]
        assert cell_args["internal_listener_host"] is None
        server.logger.warning.assert_not_called()

    @staticmethod
    def _create_job_cell_with_command_agent(server_state):
        server = object.__new__(FederatedServer)
        engine = ServerEngine.__new__(ServerEngine)
        engine.server = server
        engine.run_manager = None
        server.engine = engine
        server.server_state = server_state

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.NetAgent"),
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        ):
            cell = MagicMock()
            cell_cls.return_value = cell
            server.create_job_cell("job-1", "tcp://root", "tcp://parent", False, None)

        engine.set_cell(cell)
        aux_calls = [
            call
            for call in cell.register_request_cb.call_args_list
            if call.kwargs["channel"] == CellChannel.AUX_COMMUNICATION and call.kwargs["topic"] == "*"
        ]
        assert len(aux_calls) == 1
        return server, engine, cell, aux_calls[0].kwargs["cb"]

    def test_resolve_client_fqcn_for_auth_fails_closed_for_registered_client_with_missing_fqcn(self):
        server = object.__new__(FederatedServer)
        client = MagicMock()
        client.name = "site-a"
        client.get_fqcn.return_value = None
        server.client_manager = MagicMock()
        server.client_manager.clients = {"token-a": client}

        assert server._resolve_client_fqcn_for_auth("site-a", "token-a") == MISSING_CLIENT_FQCN

    @pytest.mark.parametrize(
        "origin,accepted",
        [
            ("server.job-a", True),
            ("server.job-a.child", True),
            ("server.ws_transfer_job-a", True),
            ("server", False),
            ("server.job-b", False),
            ("server.ws_transfer_job-b", False),
            ("server.ws_transfer_job-a_suffix", False),
        ],
    )
    def test_server_job_token_only_authenticates_its_own_cells(self, auth_server, origin, accepted):
        server = auth_server
        request = new_cell_message(
            {
                MessageHeaderKey.ORIGIN: origin,
                MessageHeaderKey.DESTINATION: "server",
                CellMessageHeaderKeys.CLIENT_NAME: "server_job",
                CellMessageHeaderKeys.TOKEN: "job-a",
                CellMessageHeaderKeys.TOKEN_SIGNATURE: server.sign_auth_token("server_job", "job-a"),
            },
            None,
        )
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(origin))
        reply = server._validate_auth_headers(request)
        if accepted:
            assert reply is None
        else:
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED

    @pytest.mark.parametrize(
        "name,token,origin,peer,accepted",
        [
            ("server", "server", "server", "local", True),
            ("server", "server", "server", "server", False),
            ("server", "server", "server", "site-a", False),
            ("server", "server", "server", "relay-1", False),
            ("server", "server", "server", None, False),
            ("server", "server", "server.job-a", "local", False),
            ("site-a", "unknown", "server", "relay-1", False),
            ("site-a", "registered", "server", "site-a", False),
        ],
    )
    def test_parent_identity_requires_the_local_server_endpoint(self, auth_server, name, token, origin, peer, accepted):
        server = auth_server
        if token == "registered":
            client = Client(name, token)
            client.set_fqcn("server")
            server.client_manager.clients[token] = client
        request = new_cell_message(
            {
                MessageHeaderKey.ORIGIN: origin,
                MessageHeaderKey.DESTINATION: "server.job-a",
                CellMessageHeaderKeys.CLIENT_NAME: name,
                CellMessageHeaderKeys.TOKEN: token,
                CellMessageHeaderKeys.TOKEN_SIGNATURE: server.sign_auth_token(name, token),
            },
            None,
        )
        if peer:
            endpoint = server.cell.core_cell.communicator.local_endpoint if peer == "local" else Endpoint(peer)
            request.set_prop(MessagePropKey.ENDPOINT, endpoint)
        reply = server._validate_auth_headers(request)
        if accepted:
            assert reply is None
        else:
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED

    @pytest.mark.parametrize(
        "name,origin,peer",
        [
            ("site-a", "site-a", "site-a"),
            ("site-a", "relay-1.site-a", "relay-1"),
        ],
    )
    def test_delegated_tls_authentication_cannot_claim_the_parent(self, auth_server, name, origin, peer):
        server = auth_server
        server.client_manager = ClientManager()
        request = new_cell_message(
            {
                MessageHeaderKey.CHANNEL: CellChannel.SERVER_MAIN,
                MessageHeaderKey.TOPIC: CellChannelTopic.HEART_BEAT,
                MessageHeaderKey.ORIGIN: origin,
                MessageHeaderKey.DESTINATION: "server",
                CellMessageHeaderKeys.CLIENT_NAME: name,
                CellMessageHeaderKeys.TOKEN: "delegated",
                CellMessageHeaderKeys.TOKEN_SIGNATURE: server.sign_auth_token(name, "delegated"),
            },
            None,
        )
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(peer))
        assert request.get_prop(MessagePropKey.COMMON_NAME) is None
        assert server._validate_auth_headers(request) is None
        if name == "site-a":
            assert server.client_manager.heartbeat("delegated", name, origin, FLContext()) is True
            assert server.client_manager.clients["delegated"].get_fqcn() == origin
        request.set_header(MessageHeaderKey.ORIGIN, "server")
        reply = server._validate_auth_headers(request)
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED

    def test_admin_requests_require_a_live_transport_grant(self, auth_server, monkeypatch):
        server = auth_server
        monkeypatch.setattr("nvflare.fuel.hci.server.sess.threading.Thread.start", lambda _: None)
        manager = SessionManager(MagicMock())
        server.admin_server = SimpleNamespace(sess_mgr=manager)
        try:
            request, grant = register_admin_transport(manager, user="lead@test.org")
            request.add_headers(
                {
                    MessageHeaderKey.CHANNEL: CellChannel.HCI,
                    MessageHeaderKey.TOPIC: "command",
                    MessageHeaderKey.DESTINATION: "server",
                }
            )

            def signed_request(token):
                request.set_header(CellMessageHeaderKeys.TOKEN, token)
                request.set_header(
                    CellMessageHeaderKeys.TOKEN_SIGNATURE, server.sign_auth_token(grant.user_name, token)
                )
                return server._validate_auth_headers(request)

            token = request.get_header(CellMessageHeaderKeys.TOKEN)
            assert signed_request(f"{ADMIN_TRANSPORT_TOKEN_PREFIX}unissued") is None
            assert request.get_prop(MessagePropKey.ADMIN_TRANSPORT_GRANT) is None
            hci = object.__new__(AdminServer)
            assert ReplyKeyword.SESSION_INACTIVE in hci._process_admin_request(request).payload
            assert signed_request(token) is None
            assert request.get_prop(MessagePropKey.ADMIN_TRANSPORT_GRANT) is grant
            request.set_header(MessageHeaderKey.CHANNEL, CellChannel.AUX_COMMUNICATION)
            assert signed_request(token).get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
            session, _ = manager.create_session(grant, "org", "lead")
            assert signed_request(token) is None
            manager.end_session_by_id(session.sess_id)
            assert signed_request(token).get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED

            # The admin credential family remains protected on other channels
            # even if the sender moves the boundary in the legacy signature input.
            request.set_header(MessageHeaderKey.ORIGIN, "site-a")
            request.set_prop(MessagePropKey.ENDPOINT, Endpoint("site-a"))
            for split_at in (0, 3, len(token) - 36):
                request.set_header(CellMessageHeaderKeys.CLIENT_NAME, grant.user_name + token[:split_at])
                request.set_header(CellMessageHeaderKeys.TOKEN, token[split_at:])
                reply = server._validate_auth_headers(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED

            request.set_header(CellMessageHeaderKeys.CLIENT_NAME, grant.user_name.encode("utf-8"))
            request.set_header(CellMessageHeaderKeys.TOKEN, token.encode("utf-8"))
            binary_headers = server._validate_auth_headers(request)
            assert binary_headers.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
        finally:
            manager.shutdown()

    @pytest.mark.parametrize(
        "registered,tagged_admin",
        [(True, False), (False, False), (False, True)],
    )
    def test_admin_shaped_name_requires_regular_credentials_for_heartbeat_recovery(
        self, auth_server, registered, tagged_admin
    ):
        server = auth_server
        name = new_admin_client_name()
        token = f"{ADMIN_TRANSPORT_TOKEN_PREFIX}admin-registration" if tagged_admin else "regular-registration"
        if registered:
            client = Client(name, token)
            client.set_fqcn(name)
            server.client_manager.clients[token] = client
        request = new_cell_message(
            {
                MessageHeaderKey.ORIGIN: name,
                MessageHeaderKey.DESTINATION: "server",
                MessageHeaderKey.CHANNEL: CellChannel.SERVER_MAIN,
                MessageHeaderKey.TOPIC: CellChannelTopic.HEART_BEAT,
                CellMessageHeaderKeys.CLIENT_NAME: name,
                CellMessageHeaderKeys.TOKEN: token,
                CellMessageHeaderKeys.TOKEN_SIGNATURE: server.sign_auth_token(name, token),
            },
            None,
        )
        request.set_prop(MessagePropKey.ENDPOINT, Endpoint(name))
        reply = server._validate_auth_headers(request)
        if tagged_admin:
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
        else:
            assert reply is None
        assert request.get_prop(MessagePropKey.ADMIN_TRANSPORT_GRANT) is None

    @pytest.mark.parametrize("case", ["relay", "replacement-peer", "tagged-token", "hci"])
    def test_admin_shaped_relay_can_forward_stream_errors_on_its_registered_transport(self, auth_server, case):
        server = auth_server
        name = new_admin_client_name()
        peer = Endpoint(name)
        token = f"{ADMIN_TRANSPORT_TOKEN_PREFIX}admin-token" if case == "tagged-token" else "relay-token"
        server._non_regular_auth_clients = NonRegularAuthRegistry()
        server._non_regular_auth_clients.register(name, token, name, peer)

        relay_cell = MagicMock()
        relay_cell.fire_and_forget.return_value = {}
        relay = ByteStreamer(relay_cell)
        failed = new_cell_message(
            {
                MessageHeaderKey.ORIGIN: "requester.job",
                MessageHeaderKey.DESTINATION: "destination.job",
                MessageHeaderKey.OPTIONAL: True,
                StreamHeaderKey.STREAM_ID: 11,
                StreamHeaderKey.STREAM_REQ_ID: "request-11",
                StreamHeaderKey.CHANNEL: "application",
                StreamHeaderKey.TOPIC: "topic",
            },
            None,
        )
        relay._forward_error_handler(failed, F3ReturnCode.TARGET_UNREACHABLE)
        channel, topic, destination, error_frame = relay_cell.fire_and_forget.call_args.args
        assert (channel, topic, destination) == (STREAM_CHANNEL, STREAM_ERROR_TOPIC, "requester.job")
        error_frame.add_headers(
            {
                MessageHeaderKey.CHANNEL: channel,
                MessageHeaderKey.TOPIC: topic,
                MessageHeaderKey.ORIGIN: name,
                MessageHeaderKey.DESTINATION: destination,
            }
        )
        if case == "hci":
            error_frame.set_header(MessageHeaderKey.TOPIC, STREAM_DATA_TOPIC)
            error_frame.set_header(StreamHeaderKey.CHANNEL, CellChannel.HCI)
            error_frame.set_header(MessageHeaderKey.DESTINATION, "server")
        error_frame.set_prop(MessagePropKey.ENDPOINT, Endpoint(name) if case == "replacement-peer" else peer)
        add_authentication_headers(error_frame, name, token, server.sign_auth_token(name, token))

        reply = server._validate_auth_headers(error_frame)

        if case == "relay":
            assert reply is None
            assert error_frame.get_header(StreamHeaderKey.FAILED_DESTINATION) == "destination.job"
            assert error_frame.get_header(StreamHeaderKey.STREAM_REQ_ID) == "request-11"
        else:
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
        assert error_frame.get_prop(MessagePropKey.ADMIN_TRANSPORT_GRANT) is None

    def test_pending_admin_cannot_ack_another_sites_transfer(self, auth_server, monkeypatch):
        server = auth_server
        monkeypatch.setattr("nvflare.fuel.hci.server.sess.threading.Thread.start", lambda _: None)
        monkeypatch.setattr("nvflare.fuel.f3.streaming.byte_streamer.reliable_retry_scheduler", MagicMock())
        manager = SessionManager(MagicMock())
        server.admin_server = SimpleNamespace(sess_mgr=manager)
        core = MagicMock()
        core.fire_and_forget.return_value = {}
        streamer = server.cell.byte_streamer = ByteStreamer(core)
        task = TxTask(core, 1024, "site-channel", "topic", "site-a", {}, BlobStream(b"OK", {}), True, False, True)
        monkeypatch.setattr(ByteStreamer, "tx_task_map", {task.sid: task})
        try:
            request, grant = register_admin_transport(manager)
            token = request.get_header(CellMessageHeaderKeys.TOKEN)
            request.add_headers(
                {
                    MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                    MessageHeaderKey.TOPIC: STREAM_ACK_TOPIC,
                    MessageHeaderKey.MSG_TYPE: MessageType.REQ,
                    MessageHeaderKey.DESTINATION: "server",
                    StreamHeaderKey.DATA_TYPE: StreamDataType.ACK,
                    StreamHeaderKey.STREAM_ID: task.sid,
                    StreamHeaderKey.SEQUENCE: 0,
                    StreamHeaderKey.OFFSET: 2,
                    CellMessageHeaderKeys.TOKEN_SIGNATURE: server.sign_auth_token(grant.user_name, token),
                }
            )
            task.send_loop()
            assert task.stopping
            assert server._validate_auth_headers(request).get_header(MessageHeaderKey.RETURN_CODE) == (
                F3ReturnCode.UNAUTHENTICATED
            )
            assert not task.stream_future.done()

            manager.create_session(grant, "org", "lead")
            assert server._validate_auth_headers(request) is None
            streamer._ack_handler(request)
            assert not task.stream_future.done()
        finally:
            task.stop()
            manager.shutdown()

    def test_revoked_admin_stream_only_reacks_matching_completed_request(self, auth_server, monkeypatch):
        server = auth_server
        monkeypatch.setattr("nvflare.fuel.hci.server.sess.threading.Thread.start", lambda _: None)
        monkeypatch.setattr(RxTask, "rx_task_map", {})
        manager = SessionManager(MagicMock())
        server.admin_server = SimpleNamespace(sess_mgr=manager)
        core = MagicMock()
        core.fire_and_forget.return_value = {}
        server.cell.byte_receiver = ByteReceiver(core)
        task = None
        try:
            frame, grant = register_admin_transport(manager)
            session, _ = manager.create_session(grant, "org", "lead")
            token = frame.get_header(CellMessageHeaderKeys.TOKEN)
            frame.add_headers(
                {
                    MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                    MessageHeaderKey.TOPIC: STREAM_DATA_TOPIC,
                    MessageHeaderKey.DESTINATION: "server",
                    CellMessageHeaderKeys.TOKEN_SIGNATURE: server.sign_auth_token(grant.user_name, token),
                    StreamHeaderKey.STREAM_ID: 1,
                    StreamHeaderKey.STREAM_REQ_ID: "logout-request",
                    StreamHeaderKey.CHANNEL: CellChannel.HCI,
                    StreamHeaderKey.TOPIC: "command",
                    StreamHeaderKey.SEQUENCE: 0,
                    StreamHeaderKey.DATA_TYPE: StreamDataType.FINAL,
                    StreamHeaderKey.RELIABLE: True,
                    StreamHeaderKey.SIZE: 1,
                }
            )
            frame.payload = b"x"
            assert server._validate_auth_headers(frame) is None
            task = RxTask.find_or_create_task(frame, core)
            assert task.process_chunk(frame)
            assert task.completed
            manager.end_session_by_id(session.sess_id)
            frame.headers = dict(frame.headers)
            frame.set_prop(MessagePropKey.ADMIN_TRANSPORT_GRANT, None)
            core.fire_and_forget.reset_mock()

            def reject(frame):
                reply = server._validate_auth_headers(frame)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
                assert RxTask.rx_task_map == {(grant.origin, 1): task}

            reject(frame)
            core.fire_and_forget.assert_called_once()
            _, topic, _, ack = core.fire_and_forget.call_args.args
            assert topic == STREAM_ACK_TOPIC
            assert ack.get_prop(MessagePropKey.TARGET_AUTH_PEER) == grant.peer
            assert ack.get_header(StreamHeaderKey.SEQUENCE) == 0

            for stream_id, sequence in ((1, 0), (2, 5)):
                # A different correlation or a fresh out-of-order stream receives a bounded error.
                core.fire_and_forget.reset_mock()
                frame.set_header(StreamHeaderKey.STREAM_REQ_ID, "different-request")
                frame.set_header(StreamHeaderKey.STREAM_ID, stream_id)
                frame.set_header(StreamHeaderKey.SEQUENCE, sequence)
                reject(frame)
                topic_calls = [call.args[1] for call in core.fire_and_forget.call_args_list]
                assert topic_calls == [STREAM_ERROR_TOPIC, STREAM_ACK_TOPIC]
                error = core.fire_and_forget.call_args_list[0].args[3]
                assert error.get_prop(MessagePropKey.TARGET_AUTH_PEER) == grant.peer
                assert error.get_header(StreamHeaderKey.ERROR_TYPE) == StreamSessionInactive.__name__
        finally:
            if task and task.cleanup_deadline:
                task.cleanup_deadline.cancel()
            manager.shutdown()

    @pytest.mark.parametrize("peer_binding", ["certificate", "connection"])
    def test_revoked_admin_can_ack_only_its_pinned_reply(self, auth_server, monkeypatch, peer_binding):
        server = auth_server
        monkeypatch.setattr("nvflare.fuel.hci.server.sess.threading.Thread.start", lambda _: None)
        monkeypatch.setattr("nvflare.fuel.f3.streaming.byte_streamer.reliable_retry_scheduler", MagicMock())
        manager = SessionManager(MagicMock())
        server.admin_server = SimpleNamespace(sess_mgr=manager)
        core = MagicMock()
        core.fire_and_forget.return_value = {}
        streamer = server.cell.byte_streamer = ByteStreamer(core)
        connection = object() if peer_binding == "connection" else None
        try:
            ack, grant = register_admin_transport(manager, user="lead@test.org", connection=connection)
            session, _ = manager.create_session(grant, "org", "lead")
            token = ack.get_header(CellMessageHeaderKeys.TOKEN)
            ack.add_headers(
                {
                    MessageHeaderKey.CHANNEL: STREAM_CHANNEL,
                    MessageHeaderKey.TOPIC: STREAM_ACK_TOPIC,
                    MessageHeaderKey.MSG_TYPE: MessageType.REQ,
                    MessageHeaderKey.DESTINATION: "server",
                    StreamHeaderKey.DATA_TYPE: StreamDataType.ACK,
                    StreamHeaderKey.SEQUENCE: 0,
                    StreamHeaderKey.OFFSET: 2,
                    CellMessageHeaderKeys.TOKEN_SIGNATURE: server.sign_auth_token(grant.user_name, token),
                }
            )
            manager.end_session_by_id(session.sess_id)
            assert manager.get_transport(ack) is None

            task = TxTask(
                cell=core,
                chunk_size=1024,
                channel=CellChannel.RETURN_ONLY,
                topic="hci_channel:command",
                target=grant.origin,
                headers={},
                stream=BlobStream(b"OK", {}),
                reliable=True,
                secure=False,
                optional=True,
                target_peer=grant.peer,
            )
            monkeypatch.setattr(ByteStreamer, "tx_task_map", {task.sid: task})
            try:
                task.send_loop()
                assert task.stopping and not task.stream_future.done()
                ack.set_header(StreamHeaderKey.STREAM_ID, task.sid)

                peer_key = MessagePropKey.CONNECTION if connection else MessagePropKey.PEER_CERT_FINGERPRINT
                original_endpoint = ack.get_prop(MessagePropKey.ENDPOINT)
                for key, value in (
                    (peer_key, object()),
                    (MessagePropKey.ENDPOINT, Endpoint("site-a")),
                ):
                    ack.set_prop(key, value)
                    reply = server._validate_auth_headers(ack)
                    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
                    streamer._ack_handler(ack)
                    assert not task.stream_future.done()
                    ack.set_prop(key, grant.peer if key == peer_key else original_endpoint)

                ack.set_header(StreamHeaderKey.STREAM_ID, task.sid + 1)
                ack.set_header(StreamHeaderKey.CHANNEL, CellChannel.HCI)
                assert server._validate_auth_headers(ack).get_header(MessageHeaderKey.RETURN_CODE) == (
                    F3ReturnCode.UNAUTHENTICATED
                )

                ack.set_header(StreamHeaderKey.STREAM_ID, task.sid)
                ack.set_header(MessageHeaderKey.DESTINATION, "another-cell")
                assert server._validate_auth_headers(ack).get_header(MessageHeaderKey.RETURN_CODE) == (
                    F3ReturnCode.UNAUTHENTICATED
                )

                ack.set_header(MessageHeaderKey.DESTINATION, "server")
                ack.set_header(MessageHeaderKey.MSG_TYPE, MessageType.REPLY)
                assert server._validate_auth_headers(ack).get_header(MessageHeaderKey.RETURN_CODE) == (
                    F3ReturnCode.UNAUTHENTICATED
                )

                ack.set_header(MessageHeaderKey.MSG_TYPE, MessageType.REQ)
                assert server._validate_auth_headers(ack) is None
                streamer._ack_handler(ack)
                assert task.stream_future.done()
                assert task.stream_future.result(timeout=0) == 2
                assert manager.get_transport(ack) is None
                assert ack.get_prop(MessagePropKey.ADMIN_TRANSPORT_GRANT) is None
            finally:
                if not task.stream_future.done():
                    task.cancel()
        finally:
            manager.shutdown()

    @pytest.mark.parametrize("secure", [False, True])
    def test_server_registers_auth_or_transit_filter_and_secure_disconnect_cleanup(self, secure):
        server = object.__new__(FederatedServer)
        server.lock = MagicMock()
        server.cell = MagicMock()
        server.engine = MagicMock()
        server._register_cellnet_cbs = MagicMock()
        server._non_regular_auth_clients = NonRegularAuthRegistry()

        with patch("nvflare.private.fed.server.fed_server.BaseServer.deploy"):
            server.deploy(
                args=MagicMock(),
                grpc_args={"service": {"target": "localhost:8002"}},
                secure_train=secure,
            )

        server.cell.core_cell.add_incoming_filter.assert_called_once_with(
            channel="*",
            topic="*",
            cb=server._validate_auth_headers if secure else server._strip_peer_transit_headers,
        )
        if secure:
            monitor = server.cell.core_cell.communicator.register_monitor.call_args.args[0]
            peer = Endpoint("relay-1")
            monitor.register("relay-1", "live", peer.name, peer)
            assert monitor.resolve("relay-1", "live") == peer.name
            peer.state = EndpointState.DISCONNECTED
            monitor.state_change(peer)
            assert monitor.resolve("relay-1", "live") is None

    def test_create_job_cell_allows_missing_server_config_for_non_secure_cell(self):
        server = object.__new__(FederatedServer)
        server.engine = MagicMock()

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.NetAgent") as net_agent_cls,
            patch("nvflare.private.fed.server.fed_server.ServerCommandAgent") as command_agent_cls,
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        ):
            cell = MagicMock()
            cell_cls.return_value = cell
            net_agent_cls.return_value = MagicMock()
            command_agent_cls.return_value = MagicMock()

            result = server.create_job_cell("job-1", "tcp://root", "tcp://parent", False, None)

        assert result is cell
        assert cell_cls.call_args.kwargs["credentials"] == {}
        assert cell_cls.call_args.kwargs["auth_identity"] is None
        assert cell_cls.call_args.kwargs["auth_identity_map"] is None

    def test_create_job_cell_uses_auth_identity_from_server_config(self):
        server = object.__new__(FederatedServer)
        server.engine = MagicMock()
        auth_identity_map = {"server": "server-cn"}

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.NetAgent") as net_agent_cls,
            patch("nvflare.private.fed.server.fed_server.ServerCommandAgent") as command_agent_cls,
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        ):
            cell_cls.return_value = MagicMock()
            net_agent_cls.return_value = MagicMock()
            command_agent_cls.return_value = MagicMock()

            server.create_job_cell(
                "job-1",
                "tcp://root",
                "tcp://parent",
                False,
                {
                    ConnPropKey.AUTH_IDENTITY: "server-cn",
                    ConnPropKey.AUTH_IDENTITY_MAP: auth_identity_map,
                },
            )

        assert cell_cls.call_args.kwargs["auth_identity"] == "server-cn"
        assert cell_cls.call_args.kwargs["auth_identity_map"] == auth_identity_map

    def test_create_job_cell_pins_both_tls_roles_to_job_credential(self):
        server = object.__new__(FederatedServer)
        server.engine = MagicMock()

        with (
            patch("nvflare.private.fed.server.fed_server.Cell") as cell_cls,
            patch("nvflare.private.fed.server.fed_server.NetAgent") as net_agent_cls,
            patch("nvflare.private.fed.server.fed_server.ServerCommandAgent") as command_agent_cls,
            patch("nvflare.private.fed.server.fed_server.mpm.add_cleanup_cb"),
        ):
            cell_cls.return_value = MagicMock()
            net_agent_cls.return_value = MagicMock()
            command_agent_cls.return_value = MagicMock()

            server.create_job_cell(
                "job-1",
                "tcp://root",
                "tcp://parent",
                True,
                {
                    SecureTrainConst.SSL_ROOT_CERT: "/ws/startup/rootCA.pem",
                    SecureTrainConst.SSL_CERT: "/ws/job-1/job_cert/job.crt",
                    SecureTrainConst.PRIVATE_KEY: "/ws/job-1/job_cert/job.key",
                },
            )

        credentials = cell_cls.call_args.kwargs["credentials"]
        assert credentials[DriverParams.CA_CERT.value] == "/ws/startup/rootCA.pem"
        for role in (DriverParams.SERVER_CERT, DriverParams.CLIENT_CERT):
            assert credentials[role.value] == "/ws/job-1/job_cert/job.crt"
        for role in (DriverParams.SERVER_KEY, DriverParams.CLIENT_KEY):
            assert credentials[role.value] == "/ws/job-1/job_cert/job.key"

    def test_set_cell_preserves_server_command_agent_aux_callback(self):
        server, engine, cell, aux_callback = self._create_job_cell_with_command_agent(HotState(ssid="ssid"))

        assert engine.cell is cell
        assert aux_callback.__self__ is server.command_agent
        assert aux_callback.__func__ is ServerCommandAgent.aux_communicate

    @pytest.mark.parametrize(
        "server_state,request_ssid",
        [
            (HotState(ssid="expected-ssid"), "wrong-ssid"),
            (ServerState(ssid="expected-ssid"), "expected-ssid"),
        ],
    )
    def test_server_job_aux_callback_rejects_invalid_ssid_or_state(self, server_state, request_ssid):
        _, engine, _, aux_callback = self._create_job_cell_with_command_agent(server_state)
        fl_ctx = MagicMock()
        fl_ctx.get_engine.return_value = engine
        engine.new_context = MagicMock(return_value=nullcontext(fl_ctx))
        engine.dispatch = MagicMock()
        request = new_cell_message(
            {
                MessageHeaderKey.TOPIC: "test_topic",
                CellMessageHeaderKeys.SSID: request_ssid,
            },
            Shareable(),
        )

        result = aux_callback(request)

        assert result.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.AUTHENTICATION_ERROR
        engine.dispatch.assert_not_called()

    def test_hot_state_defaults_to_non_empty_session_id(self):
        assert HotState().ssid == DEFAULT_SERVICE_SESSION_ID

    @pytest.mark.parametrize("server_state, expected", [(HotState(), ["extra_job"])])
    def test_heart_beat_abort_jobs(self, server_state, expected):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=100,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )

            server.server_state = server_state
            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token",
                    CellMessageHeaderKeys.SSID: "ssid",
                    CellMessageHeaderKeys.CLIENT_NAME: "client_name",
                    CellMessageHeaderKeys.PROJECT_NAME: "task_name",
                    CellMessageHeaderKeys.JOB_IDS: ["extra_job"],
                },
                Shareable(),
            )

            result = server.client_heartbeat(request)
            assert result.get_header(CellMessageHeaderKeys.ABORT_JOBS, []) == expected

    @pytest.mark.parametrize(
        "run_processes, exception_run_processes, expected",
        [
            ({"job1": {}}, {}, []),
            ({}, {}, ["job1"]),
            ({}, {"job1": {}}, ["job1"]),
        ],
        ids=["server-running", "server-completed", "server-failed"],
    )
    def test_sync_client_jobs_aborts_clients_after_server_exit(self, run_processes, exception_run_processes, expected):
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )
            server.engine.run_processes = run_processes
            server.engine.exception_run_processes = exception_run_processes
            request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job1"]}, Shareable())

            assert server._sync_client_jobs(request, "token-1") == expected
            if exception_run_processes:
                client = MagicMock()
                client.name = "C1"
                server.client_manager.clients = {"token-1": client}
                request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())

                assert server._sync_client_jobs(request, "token-1") == []
                server.engine.job_runner.fail_run.assert_not_called()

    @pytest.mark.parametrize("origin", ["server.job-1", "server"])
    @pytest.mark.parametrize("stored_status", [RunStatus.RUNNING, RunStatus.FINISHED_COMPLETED])
    def test_late_sj_heartbeat_preserves_verdict_without_waiting_for_clients(self, monkeypatch, origin, stored_status):
        server = object.__new__(FederatedServer)
        server.logger = MagicMock()
        engine = server.engine = MagicMock()
        engine.lock = Lock()
        engine.run_processes, engine.exception_run_processes = {}, {}
        job = SimpleNamespace(job_id="job-1", run_aborted=False, meta={JobMetaKey.STATUS: stored_status})
        manager = engine.get_component.return_value
        manager.get_job.return_value = job
        manager.set_status.side_effect = lambda _jid, status, _ctx: job.meta.update({JobMetaKey.STATUS: status})
        ctx = FLContextManager(engine=engine).new_context()
        engine.new_context.side_effect = lambda: nullcontext(ctx)
        runner = engine.job_runner = JobRunner("/tmp")
        runner._save_workspace = MagicMock()
        runner._fire_job_lifecycle_event = MagicMock()
        if stored_status == RunStatus.RUNNING:
            runner.running_jobs["job-1"] = job
            runner._pending_client_outcomes["job-1"] = {"site-1"}

        # Authenticate a delayed message sent before SJ exit (or the simulator's
        # parent-cell heartbeat), while the live process entry is already gone.
        reply = server._listen_command(_parent_command(origin, origin, ServerCommandNames.HEARTBEAT, job_id="job-1"))
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
        engine.abort_app_on_server.assert_called_once_with("job-1")
        clock = ManualClock(now=0)
        clock.sleep = lambda _: setattr(runner, "ask_to_stop", True)
        monkeypatch.setattr(runner_module, "time", clock)
        runner._job_complete_process(engine)

        assert job.meta[JobMetaKey.STATUS] == RunStatus.FINISHED_COMPLETED
        assert not job.run_aborted
        if stored_status == RunStatus.RUNNING:
            manager.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_COMPLETED, ctx)
            runner._save_workspace.assert_called_once()
            assert not runner.is_client_outcome_pending("job-1", "site-1")
        else:
            manager.set_status.assert_not_called()
            runner._save_workspace.assert_not_called()

    def test_sync_client_jobs_legacy_reports_missing_immediately(self):
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=False),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            server.engine.run_processes = {"job1": {RunProcessKey.PARTICIPANTS: {token: client}}}
            server.engine.notify_dead_job = MagicMock()

            no_job_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())
            server._sync_client_jobs(no_job_request, token)

            server.engine.notify_dead_job.assert_called_once_with("job1", "C1", "missing job on client")

    def test_sync_client_jobs_reports_missing_only_after_prior_seen_when_enabled(self):
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            server.engine.run_processes = {"job1": {RunProcessKey.PARTICIPANTS: {token: client}}}
            server.engine.notify_dead_job = MagicMock()

            no_job_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())
            server._sync_client_jobs(no_job_request, token)
            server.engine.notify_dead_job.assert_not_called()

            job_present_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job1"]}, Shareable())
            server._sync_client_jobs(job_present_request, token)
            server.engine.notify_dead_job.assert_not_called()

            server._sync_client_jobs(no_job_request, token)
            server.engine.notify_dead_job.assert_called_once_with("job1", "C1", "missing job on client")

    def test_sync_client_jobs_default_requires_prior_report(self):
        """Default behaviour (require_previous_report=True) must not fire on the
        first missing-job heartbeat — no config override needed."""
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            server.engine.run_processes = {"job1": {RunProcessKey.PARTICIPANTS: {token: client}}}
            server.engine.notify_dead_job = MagicMock()

            # First heartbeat: client says it has no job1 — should NOT fire yet
            no_job_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())
            server._sync_client_jobs(no_job_request, token)
            server.engine.notify_dead_job.assert_not_called()

    def test_sync_client_jobs_tracking_in_server_attr_not_job_info(self):
        """Positive observations must be recorded in server._job_reported_clients,
        NOT injected into the job_info dict."""
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            job_info = {RunProcessKey.PARTICIPANTS: {token: client}}
            server.engine.run_processes = {"job1": job_info}
            server.engine.notify_dead_job = MagicMock()

            # Positive observation heartbeat
            job_present_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job1"]}, Shareable())
            server._sync_client_jobs(job_present_request, token)

            # Token recorded in server attribute
            assert "job1" in server._job_reported_clients
            assert token in server._job_reported_clients["job1"]

            # NOT injected into job_info dict
            assert "_reported_clients" not in job_info

    def test_sync_client_jobs_cleans_up_stale_job_tracking(self):
        """When a job is removed from run_processes the corresponding tracking
        entry in _job_reported_clients must be purged on the next sync call."""
        with (
            patch("nvflare.private.fed.server.fed_server.ServerEngine"),
            patch("nvflare.private.fed.server.fed_server.ConfigService.get_bool_var", return_value=True),
        ):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )

            token = "token-1"
            client = MagicMock()
            client.name = "C1"
            server.engine.run_processes = {"job1": {RunProcessKey.PARTICIPANTS: {token: client}}}
            server.engine.notify_dead_job = MagicMock()

            # Positive observation — entry created in _job_reported_clients
            job_present = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job1"]}, Shareable())
            server._sync_client_jobs(job_present, token)
            assert "job1" in server._job_reported_clients

            # Job finishes — removed from run_processes
            server.engine.run_processes = {}

            # Next sync call for any client should purge the stale entry
            other_request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: []}, Shareable())
            server._sync_client_jobs(other_request, token)
            assert "job1" not in server._job_reported_clients

            # A missing client report after SJ exit does not invalidate its outcome.
            server.client_manager.clients = {token: client}
            fl_ctx = MagicMock()
            server.engine.new_context.return_value = nullcontext(fl_ctx)
            server._sync_client_jobs(other_request, token)
            server.engine.job_runner.fail_run.assert_not_called()

    def test_disabled_client_heartbeat_is_rejected(self, tmp_path):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            args = MagicMock()
            args.workspace = str(tmp_path)
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=args,
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )
            server.server_state = HotState()
            server.client_manager.disable_client("client_name")

            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token",
                    CellMessageHeaderKeys.SSID: "ssid",
                    CellMessageHeaderKeys.CLIENT_NAME: "client_name",
                    CellMessageHeaderKeys.PROJECT_NAME: "project_name",
                    CellMessageHeaderKeys.JOB_IDS: [],
                },
                Shareable(),
            )

            result = server.client_heartbeat(request)

            assert result.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
            assert "disabled" in result.get_header(MessageHeaderKey.ERROR)
            assert "token" not in server.client_manager.clients

    def test_heartbeat_after_restart_restores_org_from_direct_mtls_peer(self):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )
            server.server_state = HotState()
            private_key, public_key = generate_keys()
            cert = generate_cert(Identity("site-a", org="org_a"), Identity("root"), private_key, public_key)
            connection = MagicMock()
            connection.connector.params = {DriverParams.SCHEME.value: "grpcs"}
            connection.get_conn_properties.return_value = {
                DriverParams.PEER_CERT.value: cert.public_bytes(serialization.Encoding.DER)
            }
            request = new_cell_message(
                {
                    MessageHeaderKey.ORIGIN: "site-a",
                    CellMessageHeaderKeys.TOKEN: "token-from-before-restart",
                    CellMessageHeaderKeys.SSID: "ssid",
                    CellMessageHeaderKeys.CLIENT_NAME: "site-a",
                    CellMessageHeaderKeys.PROJECT_NAME: "project_name",
                    CellMessageHeaderKeys.JOB_IDS: [],
                },
                Shareable(),
            )
            request.set_prop(MessagePropKey.ENDPOINT, Endpoint("site-a"))
            request.set_prop(MessagePropKey.CONNECTION, connection)

            server.client_heartbeat(request)

            client = server.client_manager.clients["token-from-before-restart"]
            assert client.get_prop(ClientPropKey.ORG) == "org_a"

    def test_process_job_failure_compatibility_entry_point(self):
        server = object.__new__(FederatedServer)
        server.process_job_outcome = MagicMock()
        request = new_cell_message({}, {})

        reply = server.process_job_failure(request)

        server.process_job_outcome.assert_called_once_with(request)
        assert reply is server.process_job_outcome.return_value

    @pytest.mark.parametrize("handler_name", ["process_job_failure", "process_job_outcome"])
    def test_registered_job_outcome_callback_preserves_handler_override(self, handler_name):
        calls = []
        expected_reply = new_cell_message({}, {})

        def handle_report(server, request):
            calls.append((server, request))
            return expected_reply

        custom_server_class = type("CustomServer", (FederatedServer,), {handler_name: handle_report})
        server = object.__new__(custom_server_class)
        server.cell = MagicMock()
        server.logger = MagicMock()
        with patch("nvflare.private.fed.server.fed_server.threading.Thread"):
            server._register_cellnet_cbs()
        outcome_cb = next(
            call.kwargs["cb"]
            for call in server.cell.register_request_cb.call_args_list
            if call.kwargs["topic"] == "report_job_failure"
        )
        request = new_cell_message({}, {})

        reply = outcome_cb(request)

        assert calls == [(server, request)]
        assert reply is expected_reply

    def test_registered_legacy_override_can_delegate_to_authenticated_outcome_handler(self):
        calls = []

        class CustomServer(FederatedServer):
            def process_job_failure(self, request):
                calls.append(request)
                return super().process_job_failure(request)

        server = object.__new__(CustomServer)
        server.cell = MagicMock()
        server.logger = MagicMock()
        server.client_manager = MagicMock()
        server.client_manager.is_from_authorized_client.return_value = False
        server.engine = MagicMock()
        with patch("nvflare.private.fed.server.fed_server.threading.Thread"):
            server._register_cellnet_cbs()
        outcome_cb = next(
            call.kwargs["cb"]
            for call in server.cell.register_request_cb.call_args_list
            if call.kwargs["topic"] == "report_job_failure"
        )
        request = new_cell_message(
            {CellMessageHeaderKeys.TOKEN: "unauthorized-token", MessageHeaderKey.ORIGIN: "site-1"},
            {JobOutcomeMsgKey.JOB_ID: "job-1"},
        )

        reply = outcome_cb(request)

        assert calls == [request]
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
        server.client_manager.is_from_authorized_client.assert_called_once_with("unauthorized-token")
        server.engine.job_runner.fail_run.assert_not_called()
        server.engine.job_runner.stop_run.assert_not_called()

    def test_process_job_outcome_stops_run_for_reported_unsafe_client_failure(self):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )

            server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
            server.client_manager.clients = {"token-1": MagicMock(name="site-1")}
            server.client_manager.clients["token-1"].name = "site-1"
            fl_ctx = MagicMock()
            runner = _outcome_runner(server, fl_ctx)

            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token-1",
                    MessageHeaderKey.ORIGIN: "site-1",
                },
                {
                    JobOutcomeMsgKey.JOB_ID: "job-1",
                    JobOutcomeMsgKey.CODE: ProcessExitCode.UNSAFE_COMPONENT,
                    JobOutcomeMsgKey.REASON: "fatal client failure",
                },
            )

            server.process_job_outcome(request)

            assert runner.running_jobs["job-1"].run_aborted
            assert server.engine.exception_run_processes["job-1"][RunProcessKey.ABORT_REQUESTED]
            runner._stop_run.assert_called_once_with("job-1", fl_ctx)
            assert not runner.is_client_outcome_pending("job-1", "site-1")

    @pytest.mark.parametrize(
        "failure_code, expected_code",
        [
            (ProcessExitCode.CONFIG_ERROR, ProcessExitCode.EXCEPTION),
            (ProcessExitCode.EXCEPTION, ProcessExitCode.EXCEPTION),
            (ProcessExitCode.INFRASTRUCTURE_ERROR, ProcessExitCode.INFRASTRUCTURE_ERROR),
            (JobReturnCode.ABORTED, JobReturnCode.ABORTED),
        ],
    )
    def test_process_job_outcome_fails_run_for_reported_client_failures(self, failure_code, expected_code):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )

            server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
            server.client_manager.clients = {"token-1": MagicMock(name="site-1")}
            server.client_manager.clients["token-1"].name = "site-1"
            fl_ctx = MagicMock()
            runner = _outcome_runner(server, fl_ctx)

            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token-1",
                    MessageHeaderKey.ORIGIN: "site-1",
                },
                {
                    JobOutcomeMsgKey.JOB_ID: "job-1",
                    JobOutcomeMsgKey.CODE: failure_code,
                    JobOutcomeMsgKey.REASON: "fatal client failure",
                },
            )

            server.process_job_outcome(request)

            assert server.engine.exception_run_processes["job-1"][RunProcessKey.PROCESS_RETURN_CODE] == expected_code
            assert not runner.running_jobs["job-1"].run_aborted
            runner._stop_run.assert_called_once_with("job-1", fl_ctx)
            assert not runner.is_client_outcome_pending("job-1", "site-1")

    @pytest.mark.parametrize(
        "return_code", [JobReturnCode.SUCCESS, JobReturnCode.EXECUTION_ERROR, JobReturnCode.UNKNOWN]
    )
    def test_process_job_outcome_resolves_non_failure_result_without_failing_run(self, return_code):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )

            server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
            server.client_manager.clients = {"token-1": MagicMock(name="site-1")}
            server.client_manager.clients["token-1"].name = "site-1"
            runner = _outcome_runner(server, MagicMock())

            request = new_cell_message(
                {
                    CellMessageHeaderKeys.TOKEN: "token-1",
                    MessageHeaderKey.ORIGIN: "site-1",
                },
                {
                    JobOutcomeMsgKey.JOB_ID: "job-1",
                    JobOutcomeMsgKey.CODE: return_code,
                    JobOutcomeMsgKey.REASON: None,
                },
            )

            # Existing clients use the original topic and payload keys. Exercise dispatch
            # through the registered callback so both wire and Python compatibility are covered.
            assert JobFailureMsgKey is JobOutcomeMsgKey
            server.cell = MagicMock()
            with patch("nvflare.private.fed.server.fed_server.threading.Thread"):
                server._register_cellnet_cbs()
            server.cell.register_request_cb.assert_any_call(
                channel=CellChannel.SERVER_MAIN,
                topic=CellChannelTopic.REPORT_JOB_FAILURE,
                cb=server.process_job_failure,
            )
            outcome_cb = next(
                call.kwargs["cb"]
                for call in server.cell.register_request_cb.call_args_list
                if call.kwargs["topic"] == "report_job_failure"
            )
            result = outcome_cb(request)

            assert result.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
            assert not server.engine.exception_run_processes
            runner._stop_run.assert_not_called()
            assert not runner.is_client_outcome_pending("job-1", "site-1")
            result = server.process_job_outcome(request)
            assert result.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK

    @pytest.mark.parametrize("report_raises", [False, True])
    def test_process_job_outcome_binds_resource_report_to_authenticated_client(self, report_raises):
        with patch("nvflare.private.fed.server.fed_server.ServerEngine"):
            server = FederatedServer(
                project_name="project_name",
                min_num_clients=1,
                max_num_clients=10,
                cmd_modules=None,
                heart_beat_timeout=600,
                args=MagicMock(),
                secure_train=False,
                snapshot_persistor=MagicMock(),
            )
            server.client_manager.is_from_authorized_client = MagicMock(return_value=True)
            client = MagicMock()
            client.name = "site-1"
            server.client_manager.clients = {"token-1": client}
            server.engine.run_processes = {}
            manager = server.engine.get_component.return_value
            manager.accept_resource_report.return_value = "accepted"
            if report_raises:
                manager.accept_resource_report.side_effect = RuntimeError("write failed")
            report = b"{}"
            request = new_cell_message(
                {CellMessageHeaderKeys.TOKEN: "token-1", MessageHeaderKey.ORIGIN: "spoofed-name"},
                {
                    JobOutcomeMsgKey.JOB_ID: "job-1",
                    JobOutcomeMsgKey.RESOURCE_GENERATION: "run-1",
                    JobOutcomeMsgKey.CODE: ProcessExitCode.EXCEPTION,
                    JobOutcomeMsgKey.RESOURCE_REPORT: report,
                },
            )

            reply = server.process_job_outcome(request)

            manager.accept_resource_report.assert_called_once_with("job-1", "run-1", "site-1", report, ANY)
            assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
            assert reply.payload == {
                JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: "server_error" if report_raises else "accepted"
            }
            server.engine.job_runner.process_client_outcome.assert_not_called()

    def test_notify_dead_client_preserves_completed_server_outcome(self):
        server = object.__new__(FederatedServer)
        server.logger = MagicMock()
        server.engine = MagicMock()
        server.engine.run_processes = {}
        server.engine.job_runner.get_client_outcome_jobs.return_value = {"job-1"}
        client = MagicMock()
        client.name = "site-1"

        server.notify_dead_client(client)

        server.engine.job_runner.fail_run.assert_not_called()
        server.engine.job_runner.resolve_client_outcome.assert_called_once_with("job-1", "site-1")


class TestGetValidatedSiteConfig:
    """_get_validated_site_config doesn't depend on instance state beyond
    self.logger and the class-level size cap, so we drive it with a MagicMock
    self instead of constructing a full FederatedServer."""

    def _call(self, shareable):
        mock_self = MagicMock()
        mock_self._SITE_CONFIG_MAX_SERIALIZED_BYTES = FederatedServer._SITE_CONFIG_MAX_SERIALIZED_BYTES
        return FederatedServer._get_validated_site_config(mock_self, shareable, "site-1")

    def test_returns_none_when_missing(self):
        assert self._call(Shareable()) is None

    def test_returns_none_when_not_a_dict(self):
        s = Shareable()
        s[ClientRegMsgKey.SITE_CONFIG] = ["bad"]
        assert self._call(s) is None

    def test_returns_none_when_not_json_serializable(self):
        s = Shareable()
        s[ClientRegMsgKey.SITE_CONFIG] = {"x": {1, 2, 3}}  # set is not JSON-serializable
        assert self._call(s) is None

    def test_returns_none_when_oversized(self):
        s = Shareable()
        s[ClientRegMsgKey.SITE_CONFIG] = {"blob": "a" * (FederatedServer._SITE_CONFIG_MAX_SERIALIZED_BYTES + 1)}
        assert self._call(s) is None

    def test_returns_dict_when_valid(self):
        site_config = {"format_version": 1, "labels": {"region": "us-east"}}
        s = Shareable()
        s[ClientRegMsgKey.SITE_CONFIG] = site_config
        assert self._call(s) == site_config


@pytest.mark.parametrize("origin", ["site-a", "relay-1.site-a", "site-a.job"])
def test_unmapped_signed_token_cannot_authorize_application_traffic(auth_server, origin):
    server = auth_server
    request = new_cell_message(
        {
            MessageHeaderKey.ORIGIN: origin,
            MessageHeaderKey.DESTINATION: "server.job-a",
            MessageHeaderKey.CHANNEL: "collab",
            CellMessageHeaderKeys.CLIENT_NAME: "site-a",
            CellMessageHeaderKeys.TOKEN: "unmapped",
            CellMessageHeaderKeys.TOKEN_SIGNATURE: server.sign_auth_token("site-a", "unmapped"),
        },
        None,
    )
    request.set_prop(MessagePropKey.ENDPOINT, Endpoint(origin))
    reply = server._validate_auth_headers(request)
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


def test_shutdown_acknowledgement_can_arrive_after_client_logout(auth_server, monkeypatch):
    server = auth_server
    client = Client("site-a", "site-token")
    fqcn = "relay.site-a"
    client.set_fqcn(fqcn)
    server.client_manager.clients[client.token] = client
    target = SimpleNamespace(name=client.name, token=client.token, fqcn=fqcn)
    cell = CoreCell.__new__(CoreCell)
    cell.logger = MagicMock()
    cell.my_info = FqcnInfo("server")
    cell.communicator = server.cell.core_cell.communicator
    cell.waiters = {}
    cell.in_reply_filter_reg = Registry()
    cell.msg_stats_pool = MagicMock()
    cell.sent_msg_counter_pool = MagicMock()
    cell.num_sar_reqs = cell.req_hw = 0
    server.cell.core_cell = cell
    signature = server.sign_auth_token(client.name, client.token)

    ack = None

    def deliver_requests(targets):
        nonlocal ack
        request = targets[fqcn].message
        server.client_manager.clients.pop(client.token)
        ack = new_cell_message(
            {
                MessageHeaderKey.ORIGIN: fqcn,
                MessageHeaderKey.DESTINATION: "server",
                MessageHeaderKey.CHANNEL: request.get_header(MessageHeaderKey.CHANNEL),
                MessageHeaderKey.TOPIC: request.get_header(MessageHeaderKey.TOPIC),
                MessageHeaderKey.REQ_ID: request.get_header(MessageHeaderKey.REQ_ID),
                MessageHeaderKey.MSG_TYPE: MessageType.REPLY,
                CellMessageHeaderKeys.CLIENT_NAME: client.name,
                CellMessageHeaderKeys.TOKEN: client.token,
                CellMessageHeaderKeys.TOKEN_SIGNATURE: signature,
            },
            ok_reply(body="Shutting down"),
        )
        ack.set_prop(MessagePropKey.ENDPOINT, Endpoint("relay"))
        assert server._validate_auth_headers(ack) is None
        encode_payload(ack)
        cell._process_reply(fqcn, ack, MessageType.REPLY)
        return {fqcn: ""}

    monkeypatch.setattr(cell, "_send_target_messages", deliver_requests)
    requests = {client.token: AdminMessage(topic=TrainingTopic.SHUTDOWN, body="")}
    replies = send_requests(cell, "admin", requests, {client.token: target})
    assert [result.reply.body for result in replies] == ["Shutting down"]
    assert not server.client_manager.clients
    assert not cell.waiters
    expired = server._validate_auth_headers(ack)
    assert expired.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED


@pytest.mark.parametrize("disconnected", [False, True])
def test_registration_reply_retains_live_token_or_rejects_disconnected_transport(disconnected):
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.engine = MagicMock()
    context = FLContext()
    server.engine.new_context.return_value = nullcontext(context)
    server._ready_for_registration = MagicMock(return_value=None)
    server.client_manager = MagicMock()
    client = Client("relay-1", "proposed-token")
    client.set_fqcn("relay-1")
    server.client_manager.authenticate.return_value = client
    server.server_state = SimpleNamespace(ssid="session")
    server.sign_auth_token = MagicMock(return_value="signature")
    server._generate_reply = lambda headers, payload, fl_ctx: payload
    server._non_regular_auth_clients = NonRegularAuthRegistry()
    peer = Endpoint("relay-1")
    server._non_regular_auth_clients.register("relay-1", "live-token", "relay-1", peer)
    if disconnected:
        peer.state = EndpointState.DISCONNECTED
        server._non_regular_auth_clients.state_change(peer)
    request = new_cell_message(
        {CellMessageHeaderKeys.CLIENT_NAME: "relay-1", CellMessageHeaderKeys.CLIENT_TYPE: ClientType.RELAY}, Shareable()
    )
    request.set_prop(MessagePropKey.ENDPOINT, peer)
    result = server.register_client(request)
    if disconnected:
        assert result.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.UNAUTHENTICATED
        server.sign_auth_token.assert_not_called()
        assert server._non_regular_auth_clients.resolve("relay-1", "live-token") is None
        return
    assert result[CellMessageHeaderKeys.TOKEN] == "live-token"
    server.sign_auth_token.assert_called_once_with("relay-1", "live-token")
    assert server._non_regular_auth_clients.resolve("relay-1", "live-token") == "relay-1"
    assert server._non_regular_auth_clients.resolve("relay-1", "proposed-token") is None


@pytest.mark.parametrize(
    "client_code, expected_status",
    [
        (ProcessExitCode.CONFIG_ERROR, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (ProcessExitCode.EXCEPTION, RunStatus.FINISHED_EXECUTION_EXCEPTION),
        (ProcessExitCode.INFRASTRUCTURE_ERROR, RunStatus.FINISHED_ABNORMAL),
        (ProcessExitCode.UNSAFE_COMPONENT, RunStatus.FINISHED_ABORTED),
        (JobReturnCode.ABORTED, RunStatus.FINISHED_ABORTED),
    ],
)
@pytest.mark.parametrize("server_state", ["running", "reported-success", "exited", "finalized"])
@pytest.mark.parametrize("report_format", ["none", "combined", "detached"])
def test_client_failure_cannot_override_finished_server_outcome(
    client_code, expected_status, server_state, report_format
):
    runner = JobRunner("/tmp")
    runner.log_info = MagicMock()
    runner._stop_run = MagicMock()
    job = MagicMock(job_id="job-1", run_aborted=False)
    runner.running_jobs = {} if server_state == "finalized" else {"job-1": job}
    runner._pending_client_outcomes = {} if server_state == "finalized" else {"job-1": {"site-1"}}
    engine = MagicMock()
    engine.lock = Lock()
    engine.job_runner = runner
    engine.run_processes = {"job-1": {RunProcessKey.PARTICIPANTS: {}}}
    engine.exception_run_processes = {}
    fl_ctx = MagicMock()
    fl_ctx.get_engine.return_value = engine
    engine.new_context.side_effect = lambda: nullcontext(fl_ctx)

    server = object.__new__(FederatedServer)
    server.engine = engine
    server.logger = MagicMock()
    server.server_state = HotState()
    server.client_manager = MagicMock()
    server.client_manager.is_from_authorized_client.return_value = True
    client = MagicMock()
    client.name = "site-1"
    server.client_manager.clients = {"token-1": client}
    payload = {JobOutcomeMsgKey.JOB_ID: "job-1", JobOutcomeMsgKey.CODE: client_code}
    engine.run_processes["job-1"][RunProcessKey.PARTICIPANTS] = {"token-1": client}
    report = json.dumps(_participant_summary()).encode()
    store_report = engine.get_component.return_value.accept_resource_report
    store_report.return_value = "accepted"
    if report_format == "detached":
        payload[JobOutcomeMsgKey.RESOURCE_GENERATION] = "run-1"
        payload[JobOutcomeMsgKey.RESOURCE_REPORT] = report
    elif report_format == "combined":
        payload[JobOutcomeMsgKey.RESOURCE_REPORT] = {"participant_summary": report}

    if server_state != "running":
        # Exercise the real SJ status handler, including the window before process exit.
        reply = server._listen_command(
            _parent_command(
                "server.job-1",
                "server.job-1",
                ServerCommandNames.UPDATE_RUN_STATUS,
                job_id="job-1",
                execution_error=False,
            )
        )
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
        if server_state in ("exited", "finalized"):
            engine.run_processes.clear()

    reply = server.process_job_outcome(
        new_cell_message(
            {CellMessageHeaderKeys.TOKEN: "token-1", MessageHeaderKey.ORIGIN: "site-1"},
            payload,
        )
    )

    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    if report_format == "detached":
        assert reply.payload == {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: "accepted"}
        store_report.assert_called_once_with("job-1", "run-1", "site-1", report, fl_ctx)
        if server_state == "running":
            assert runner.is_client_outcome_pending("job-1", "site-1")
    else:
        assert reply.payload is None
        store_report.assert_not_called()
    status = (
        RunStatus.FINISHED_ABORTED
        if job.run_aborted
        else runner._classify_finished_job_status(engine.exception_run_processes.get("job-1"))
    )
    if server_state == "running" and report_format != "detached":
        assert status == expected_status
        runner._stop_run.assert_called_once_with("job-1", fl_ctx)
    else:
        assert status == RunStatus.FINISHED_COMPLETED
        assert not engine.exception_run_processes
        runner._stop_run.assert_not_called()


def _make_cleanup_grace_server(monkeypatch):
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server._job_reported_clients_lock = Lock()
    server._job_reported_clients = {}
    client = SimpleNamespace(name="site-1")
    server.client_manager = SimpleNamespace(clients={"token-1": client}, is_from_authorized_client=lambda _: True)
    engine = MagicMock()
    engine.lock = Lock()
    engine.run_processes = {}
    engine.exception_run_processes = {}
    server.engine = engine
    runner = JobRunner("/tmp")
    engine.job_runner = runner
    runner.log_info = MagicMock()
    runner.log_debug = MagicMock()
    runner.fire_event = MagicMock()
    runner._save_workspace = MagicMock()
    runner.abort_client_run = MagicMock()
    engine.client_manager = server.client_manager
    ctx = FLContextManager(engine=engine).new_context()
    engine.new_context.side_effect = lambda: nullcontext(ctx)
    job = SimpleNamespace(job_id="job-1", run_aborted=False, meta={})
    clock = ManualClock()
    engine.job_completion_times = {"job-1": clock.monotonic()}
    clock.sleep = lambda _: runner.stop()
    monkeypatch.setattr(runner_module, "time", clock)
    return server, runner, job, clock, ctx


@pytest.mark.parametrize("terminal_metadata", [False, True])
def test_successful_client_cleanup_survives_immediate_terminal_publication(monkeypatch, terminal_metadata):
    server, runner, job, clock, ctx = _make_cleanup_grace_server(monkeypatch)
    request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job-1"]}, Shareable())
    if terminal_metadata:
        server.engine.exception_run_processes["job-1"] = {
            RunProcessKey.PROCESS_FINISHED: True,
            RunProcessKey.PARTICIPANTS: {"token-1": server.client_manager.clients["token-1"]},
        }
    # SJ has exited before startup registration. Heartbeat must not interrupt
    # normal client END_RUN work even in this early window.
    assert server._sync_client_jobs(request, "token-1") == []
    clock.advance(10)
    runner.running_jobs = {"job-1": job}
    during_archive = []
    runner._save_workspace.side_effect = lambda *_: during_archive.append(server._sync_client_jobs(request, "token-1"))
    runner._job_complete_process(server.engine)

    assert during_archive == [[]]
    server.engine.get_component.return_value.set_status.assert_called_once_with(
        "job-1", RunStatus.FINISHED_COMPLETED, ctx
    )
    runner._save_workspace.assert_called_once()
    runner.abort_client_run.assert_not_called()
    assert not runner.running_jobs
    assert server._sync_client_jobs(request, "token-1") == []
    # A real authenticated late failure has no authority during local client cleanup.
    reply = server.process_job_outcome(
        new_cell_message(
            {CellMessageHeaderKeys.TOKEN: "token-1", MessageHeaderKey.ORIGIN: "site-1"},
            {JobOutcomeMsgKey.JOB_ID: "job-1", JobOutcomeMsgKey.CODE: ProcessExitCode.EXCEPTION},
        )
    )
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
    server.engine.get_component.return_value.set_status.assert_called_once()
    clock.advance(49)
    assert server._sync_client_jobs(request, "token-1") == []
    clock.advance(1)
    assert server._sync_client_jobs(request, "token-1") == ["job-1"]
    assert not runner._client_cleanup_deadlines
    clock.advance(1)
    assert server._sync_client_jobs(request, "token-1") == ["job-1"]


@pytest.mark.parametrize("aborted", [False, True])
def test_failed_or_aborted_client_cleanup_is_immediate(monkeypatch, aborted):
    server, runner, job, _clock, ctx = _make_cleanup_grace_server(monkeypatch)
    job.run_aborted = aborted
    runner.running_jobs = {"job-1": job}
    server.engine.exception_run_processes = {
        "job-1": {
            RunProcessKey.PARTICIPANTS: {"token-1": server.client_manager.clients["token-1"]},
            RunProcessKey.PROCESS_RETURN_CODE: ProcessExitCode.EXCEPTION,
        }
    }
    request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job-1"]}, Shareable())
    assert server._sync_client_jobs(request, "token-1") == ["job-1"]
    runner._job_complete_process(server.engine)
    expected = RunStatus.FINISHED_ABORTED if aborted else RunStatus.FINISHED_EXECUTION_EXCEPTION
    server.engine.get_component.return_value.set_status.assert_called_once_with("job-1", expected, ctx)
    assert not runner._client_cleanup_deadlines
    if not aborted:
        runner.abort_client_run.assert_called_once_with("job-1", ["site-1"], ctx)


def test_client_cleanup_deadline_is_not_extended_by_slow_archival(monkeypatch):
    server, runner, job, clock, _ctx = _make_cleanup_grace_server(monkeypatch)
    runner.running_jobs = {"job-1": job}
    request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job-1"]}, Shareable())
    aborts = []

    def archive(*_):
        clock.advance(60)
        aborts.append(server._sync_client_jobs(request, "token-1"))
        clock.advance(10)
        aborts.append(server._sync_client_jobs(request, "token-1"))

    runner._save_workspace.side_effect = archive
    runner._job_complete_process(server.engine)
    assert aborts == [["job-1"], ["job-1"]]
    assert server._sync_client_jobs(request, "token-1") == ["job-1"]
    assert not runner._client_cleanup_deadlines


def test_accepted_abort_revokes_provisional_client_cleanup(monkeypatch):
    server, runner, job, _clock, ctx = _make_cleanup_grace_server(monkeypatch)
    runner.running_jobs = {"job-1": job}
    runner._stop_run = MagicMock()
    request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job-1"]}, Shareable())
    assert server._sync_client_jobs(request, "token-1") == []
    assert runner.stop_run("job-1", ctx) == ""
    assert server._sync_client_jobs(request, "token-1") == ["job-1"]
    assert not runner._client_cleanup_deadlines
    runner._job_complete_process(server.engine)
    server.engine.get_component.return_value.set_status.assert_called_once_with(
        "job-1", RunStatus.FINISHED_ABORTED, ctx
    )


@pytest.mark.parametrize("first_event", ["status-report", "process-exit"])
@pytest.mark.parametrize("first_heartbeat_at", [30, 61])
@pytest.mark.parametrize("registered", [False, True])
def test_cleanup_deadline_uses_first_observation_despite_delayed_reconciliation(
    monkeypatch, first_event, first_heartbeat_at, registered
):
    server, runner, job, clock, ctx = _make_cleanup_grace_server(monkeypatch)
    # All observers share one isolated monotonic clock, starting at a valid zero.
    clock.advance(-clock.monotonic())
    monkeypatch.setattr(server_module, "time", clock)
    monkeypatch.setattr(engine_module, "time", clock)
    clock.sleep = clock.advance
    info = {RunProcessKey.PARTICIPANTS: server.client_manager.clients}
    engine = server.engine
    engine.job_completion_times = {}
    engine.run_processes = {"job-1": info}
    if first_event == "status-report":
        reply = server._listen_command(
            _parent_command("server.job-1", "server.job-1", ServerCommandNames.UPDATE_RUN_STATUS, job_id="job-1")
        )
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
        clock.advance(10)
    with (
        patch.object(engine_module, "get_return_code", return_value=0),
        patch.object(engine_module.glob, "glob", return_value=[]),
    ):
        ServerEngine.wait_for_complete(engine, "/tmp", "job-1", MagicMock())
    assert not engine.run_processes
    # Neither a heartbeat nor completion scan runs until this point.
    clock.advance(first_heartbeat_at - clock.monotonic())
    if registered:
        runner.running_jobs["job-1"] = job
    request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job-1"]}, Shareable())
    expected = [] if first_heartbeat_at < 60 else ["job-1"]
    assert server._sync_client_jobs(request, "token-1") == expected
    if first_heartbeat_at < 60:
        clock.advance(60 - clock.monotonic())
        assert server._sync_client_jobs(request, "token-1") == ["job-1"]
    # Delayed registration/archival must not reset an already-expired window.
    runner.running_jobs["job-1"] = job
    clock.sleep = lambda _: runner.stop()
    runner._job_complete_process(engine)
    engine.get_component.return_value.set_status.assert_called_once_with("job-1", RunStatus.FINISHED_COMPLETED, ctx)
    assert server._sync_client_jobs(request, "token-1") == ["job-1"]


def test_missing_completion_timestamp_does_not_grant_a_fresh_cleanup_window(monkeypatch):
    server, runner, job, _clock, _ctx = _make_cleanup_grace_server(monkeypatch)
    server.engine.job_completion_times = {}
    runner.running_jobs["job-1"] = job
    request = new_cell_message({CellMessageHeaderKeys.JOB_IDS: ["job-1"]}, Shareable())
    assert server._sync_client_jobs(request, "token-1") == ["job-1"]


@pytest.mark.parametrize("runner_fails", [True, False])
def test_run_engine_reports_server_runner_failure_as_execution_error(runner_fails):
    server = FederatedServer.__new__(FederatedServer)
    server.logger = MagicMock()
    server.engine = MagicMock()
    context_manager = FLContextManager(
        engine=server.engine, identity_name="server", job_id="job-1", public_stickers={}, private_stickers={}
    )
    server.engine.new_context.side_effect = context_manager.new_context
    server.server_runner = MagicMock()
    if runner_fails:
        server.server_runner.run.side_effect = ValueError("invalid client hierarchy")

    server.run_engine()

    with server.engine.new_context() as fl_ctx:
        assert bool(fl_ctx.get_prop(FLContextKey.FATAL_SYSTEM_ERROR, False)) is runner_fails


@pytest.mark.parametrize("code", [ProcessExitCode.EXCEPTION, ProcessExitCode.UNSAFE_COMPONENT])
@pytest.mark.parametrize("eligible", [False, True])
def test_detached_resource_report_does_not_block_an_independent_client_outcome(code, eligible):
    server = object.__new__(FederatedServer)
    server.logger = MagicMock()
    server.server_state = HotState()
    site = SimpleNamespace(name="site-1")
    server.client_manager = SimpleNamespace(
        clients={"token": site}, is_from_authorized_client=lambda token: token == "token"
    )
    engine = server.engine = MagicMock()
    fl_ctx = MagicMock()
    runner = _outcome_runner(server, fl_ctx)
    if not eligible:
        runner.resolve_client_outcome("job-1", "site-1")
    headers = {CellMessageHeaderKeys.TOKEN: "token", MessageHeaderKey.ORIGIN: "site-1"}

    def accept_report(*_):
        for lock in (runner.lock, engine.lock):
            assert lock.acquire(blocking=False)
            lock.release()
        assert not engine.exception_run_processes
        assert runner.is_client_outcome_pending("job-1", "site-1") is eligible
        outcome = server.process_job_outcome(
            new_cell_message(headers, {JobOutcomeMsgKey.JOB_ID: "job-1", JobOutcomeMsgKey.CODE: code})
        )
        assert outcome.get_header(MessageHeaderKey.RETURN_CODE) == F3ReturnCode.OK
        return "accepted"

    engine.get_component.return_value.accept_resource_report.side_effect = accept_report
    report = server.process_job_outcome(
        new_cell_message(
            headers,
            {
                JobOutcomeMsgKey.JOB_ID: "job-1",
                JobOutcomeMsgKey.RESOURCE_GENERATION: "run-1",
                JobOutcomeMsgKey.RESOURCE_REPORT: b"{}",
            },
        )
    )
    assert report.payload == {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: "accepted"}
    assert not runner.is_client_outcome_pending("job-1", "site-1")
    if eligible:
        process = engine.exception_run_processes["job-1"]
        if code == ProcessExitCode.UNSAFE_COMPONENT:
            assert process[RunProcessKey.ABORT_REQUESTED]
        else:
            assert process[RunProcessKey.PROCESS_RETURN_CODE] == code
        runner._stop_run.assert_called_once_with("job-1", fl_ctx)
    else:
        assert not engine.exception_run_processes
        runner._stop_run.assert_not_called()
