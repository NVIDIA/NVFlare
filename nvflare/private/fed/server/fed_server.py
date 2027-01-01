# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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

import ipaddress
import json
import os
import socket
import threading
import time
from abc import ABC, abstractmethod
from threading import Lock
from typing import Dict, List, Optional

from cryptography.hazmat.primitives import hashes

import nvflare
from nvflare.apis.client import Client
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import (
    ConfigVarName,
    ConnPropKey,
    FLContextKey,
    MachineStatus,
    RunProcessKey,
    SecureTrainConst,
    ServerCommandKey,
    ServerCommandNames,
    SiteType,
    SystemComponents,
    SystemConfigs,
)
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import NotAuthenticated
from nvflare.apis.shareable import Shareable
from nvflare.apis.workspace import Workspace
from nvflare.fuel.common.excepts import ConfigError
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.core_cell import Message
from nvflare.fuel.f3.cellnet.core_cell import make_reply as make_cellnet_reply
from nvflare.fuel.f3.cellnet.defs import IdentityChallengeKey, MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as F3ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.identity import ADMIN_LISTENER_KEY
from nvflare.fuel.f3.cellnet.net_agent import NetAgent
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.mpm import MainProcessMonitor as mpm
from nvflare.fuel.f3.streaming.stream_const import (
    STREAM_ACK_TOPIC,
    STREAM_CHANNEL,
    STREAM_DATA_TOPIC,
    STREAM_ERROR_TOPIC,
    StreamHeaderKey,
)
from nvflare.fuel.sec.admin_cert import admin_cert_expiry
from nvflare.fuel.sec.authn import add_authentication_headers, is_message_origin_trusted, strip_authentication_headers
from nvflare.fuel.utils.admin_name_utils import is_valid_admin_client_name
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.private import defs as private_defs
from nvflare.private.defs import (
    CellChannel,
    CellChannelTopic,
    CellMessageHeaderKeys,
    ClientRegMsgKey,
    ClientRegSession,
    ClientType,
    InternalFLContextKey,
    JobOutcomeMsgKey,
    new_cell_message,
)
from nvflare.private.fed.authenticator import MISSING_CLIENT_FQCN, validate_auth_headers
from nvflare.private.fed.resource_stats.coordinator import RESOURCE_REPORT_SERVER_ERROR
from nvflare.private.fed.server.auth_registry import NonRegularAuthRegistry
from nvflare.private.fed.server.cred_keeper import CredKeeper
from nvflare.private.fed.server.server_command_agent import ServerCommandAgent
from nvflare.private.fed.server.server_runner import ServerRunner
from nvflare.private.fed.utils.identity_utils import TokenVerifier, encode_auth_token
from nvflare.private.fed.utils.job_cert_utils import workspace_transfer_cell_name
from nvflare.private.stream_runner import TOPIC_STREAM_ABORT, TOPIC_STREAM_REQUEST
from nvflare.security.logging import secure_format_exception
from nvflare.widgets.fed_event import ServerFedEventRunner

from .client_manager import ClientManager
from .run_manager import RunManager
from .server_engine import ServerEngine
from .server_state import ABORT_RUN, ACTION, MESSAGE, NIS, HotState, ServerState
from .server_status import ServerStatus


def _parse_ip_address(host: str):
    value = host.strip().strip("[]")
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        try:
            return ipaddress.IPv4Address(socket.inet_aton(value))
        except OSError:
            return None


def _normalize_loopback_host(host: str) -> str:
    """Return a loopback bind address, preserving an empty host as wildcard shorthand."""
    if host == "":
        return host
    if host.rstrip(".").lower() == "localhost":
        return "127.0.0.1"
    address = _parse_ip_address(host)
    if address is None:
        return host
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if isinstance(address, ipaddress.IPv4Address) and address.is_loopback:
        return str(address)
    # F3 URL parsing and TCP drivers do not yet support IPv6 end to end.
    return "127.0.0.1" if address.is_loopback else host


def _is_loopback_host(host: str) -> bool:
    normalized_host = _normalize_loopback_host(host)
    try:
        return ipaddress.ip_address(normalized_host).is_loopback
    except ValueError:
        return False


def _normalize_admin_host(host: str) -> str:
    """Normalize a configured admin bind host and reject unsupported IPv6 listeners."""
    if not isinstance(host, str):
        raise ConfigError(f"admin_host must be a string but got {type(host)}")
    host = host.strip()
    if not host:
        raise ConfigError("admin_host must not be empty")
    normalized_host = _normalize_loopback_host(host)
    address = _parse_ip_address(host)
    if address is None:
        return normalized_host
    if isinstance(address, ipaddress.IPv6Address) and normalized_host == host:
        raise ConfigError(f"IPv6 admin_host is not supported: {host}")
    return normalized_host


class BaseServer(ABC):
    def __init__(
        self,
        project_name=None,
        min_num_clients=2,
        max_num_clients=10,
        heart_beat_timeout=600,
        handlers: Optional[List[FLComponent]] = None,
        shutdown_period=30.0,
    ):
        """Base server that provides the clients management and server deployment."""
        self.project_name = project_name
        self.min_num_clients = max(min_num_clients, 1)
        self.max_num_clients = max(max_num_clients, 1)

        self.heart_beat_timeout = heart_beat_timeout
        self.handlers = handlers

        self.client_manager = ClientManager(
            project_name=self.project_name, min_num_clients=self.min_num_clients, max_num_clients=self.max_num_clients
        )

        self.cell = None
        self.admin_server = None
        self.lock = Lock()
        self.snapshot_lock = Lock()
        self.fl_ctx = FLContext()
        self.platform = None
        self.shutdown_period = shutdown_period

        self.shutdown = False
        self.status = ServerStatus.NOT_STARTED

        self.abort_signal = None
        self.executor = None

        self.logger = get_obj_logger(self)

    def get_all_clients(self) -> Dict[str, Client]:
        """Get the list of registered clients.

        Returns:
            A dict of {client_token: client}
        """
        return self.client_manager.get_clients()

    def get_cell(self):
        return self.cell

    @abstractmethod
    def remove_client_data(self, token):
        pass

    def close(self):
        """Shutdown the server."""
        try:
            if self.lock:
                self.lock.release()
        except RuntimeError:
            self.logger.info("canceling sync locks")
        self.logger.info("server off")
        return 0

    def deploy(self, args, grpc_args=None, secure_train=False, enable_admin_listener=True):
        """Start the server and listen on the configured ports."""
        target = grpc_args["service"].get("target", "0.0.0.0:6007")
        scheme = grpc_args["service"].get("scheme", "grpc")

        if secure_train:
            root_cert = grpc_args[SecureTrainConst.SSL_ROOT_CERT]
            ssl_cert = grpc_args[SecureTrainConst.SSL_CERT]
            private_key = grpc_args[SecureTrainConst.PRIVATE_KEY]

            credentials = {
                DriverParams.CA_CERT.value: root_cert,
                DriverParams.SERVER_CERT.value: ssl_cert,
                DriverParams.SERVER_KEY.value: private_key,
            }

            conn_security = grpc_args.get(ConnPropKey.CONNECTION_SECURITY)
            if conn_security:
                credentials[DriverParams.CONNECTION_SECURITY.value] = conn_security
        else:
            credentials = {}
        parent_url = None

        parts = target.split(":")
        if len(parts) != 2:
            raise RuntimeError(f"bad service target: {target}")

        service_host = parts[0]
        listening_host = _normalize_loopback_host(service_host) if _is_loopback_host(service_host) else None
        fl_port = int(parts[1])

        url_host = listening_host or "0"
        root_url = [f"{scheme}://{url_host}:{fl_port}"]
        if enable_admin_listener:
            admin_port = int(grpc_args.get("admin_port", fl_port))
            configured_admin_host = grpc_args.get("admin_host")
            admin_host = url_host if configured_admin_host is None else _normalize_admin_host(configured_admin_host)
            if configured_admin_host is not None:
                configured_address = _parse_ip_address(configured_admin_host)
                if (
                    isinstance(configured_address, ipaddress.IPv6Address)
                    and admin_host != configured_admin_host.strip()
                ):
                    self.logger.warning(
                        f"IPv6 loopback admin_host '{configured_admin_host.strip()}' is bound as '{admin_host}' "
                        "because F3 listeners do not yet support IPv6 end to end"
                    )
            if admin_port == fl_port and admin_host != url_host:
                raise ConfigError(
                    "admin_port must differ from the FL service port when admin_host uses a different bind host"
                )
            if configured_admin_host is not None and not secure_train and not _is_loopback_host(admin_host):
                self.logger.warning(
                    f"insecure admin listener is exposed on non-loopback host '{admin_host}'; "
                    "set secure_train=true or configure admin_host as a loopback address with a distinct admin_port"
                )
            admin_url = f"{scheme}://{admin_host}:{admin_port}?{ADMIN_LISTENER_KEY}=true"
            if admin_port == fl_port:
                root_url = [admin_url]
            else:
                root_url.append(admin_url)

        my_fqcn = FQCN.ROOT_SERVER
        auth_identity = grpc_args.get(ConnPropKey.AUTH_IDENTITY)
        auth_identity_map = grpc_args.get(ConnPropKey.AUTH_IDENTITY_MAP)
        self.cell = Cell(
            fqcn=my_fqcn,
            root_url=root_url,
            secure=secure_train,
            credentials=credentials,
            create_internal_listener=True,
            parent_url=parent_url,
            internal_listener_host=listening_host,
            auth_identity=auth_identity,
            auth_identity_map=auth_identity_map,
        )

        self.cell.start()
        mpm.add_cleanup_cb(self.cell.stop)

        # return self.start()
        cleanup_thread = threading.Thread(target=self.client_cleanup)
        # heartbeat_thread.daemon = True
        cleanup_thread.start()

    def client_cleanup(self):
        last_remove_time = 0.0
        remove_interval = 5.0
        check_interval = 0.2
        while not self.shutdown:
            now = time.time()
            if now - last_remove_time > remove_interval:
                self.remove_dead_clients()
                last_remove_time = now

            # We want to sleep very little to check the self.shutdown quickly
            # so that when self.shutdown is set we can return quickly.
            # Without this, when the server parent cell ends, this thread will not end until 15 secs later.
            # This will cause MPM's cleanup to fail!
            time.sleep(check_interval)

    def set_admin_server(self, admin_server):
        self.admin_server = admin_server

    def remove_dead_clients(self):
        # Clean and remove the dead client without heartbeat.
        self.logger.debug("trying to remove dead clients .......")
        delete = []
        for token, client in self.client_manager.get_clients().items():
            if client.last_connect_time < time.time() - self.heart_beat_timeout:
                delete.append(token)
        for token in delete:
            client = self.logout_client(token)
            self.logger.info(
                "Remove the dead Client. Name: {}.  Total clients: {}".format(
                    client.name, len(self.client_manager.get_clients())
                )
            )

    def logout_client(self, token):
        client = self.client_manager.remove_client(token)
        self.remove_client_data(token)
        if self.admin_server:
            self.admin_server.client_dead(token)
        self.notify_dead_client(client)
        return client

    def notify_dead_client(self, client):
        """Called to do further processing of the dead client

        Args:
            client: the dead client

        Returns:

        """
        pass

    def fl_shutdown(self):
        self.shutdown = True
        start = time.time()
        while self.client_manager.clients:
            # Wait for the clients to shut down and quite first.
            time.sleep(0.1)
            if time.time() - start > self.shutdown_period:
                self.logger.info("There are still clients connected. But shutdown the server after timeout.")
                break
        self.close()
        if self.executor:
            self.executor.shutdown()


class FederatedServer(BaseServer):
    def __init__(
        self,
        project_name=None,
        min_num_clients=2,
        max_num_clients=10,
        cmd_modules=None,
        heart_beat_timeout=600,
        handlers: Optional[List[FLComponent]] = None,
        args=None,
        secure_train=False,
        snapshot_persistor=None,
        shutdown_period=30.0,
        check_engine_frequency=3.0,
    ):
        """Federated server services.

        Args:
            project_name: server project name.
            min_num_clients: minimum number of contributors at each round.
            max_num_clients: maximum number of contributors at each round.
            cmd_modules: command modules.
            heart_beat_timeout: heartbeat timeout
            handlers: A list of handler
            args: arguments
            secure_train: whether to use secure communication
        """
        BaseServer.__init__(
            self,
            project_name=project_name,
            min_num_clients=min_num_clients,
            max_num_clients=max_num_clients,
            heart_beat_timeout=heart_beat_timeout,
            handlers=handlers,
            shutdown_period=shutdown_period,
        )

        self.contributed_clients = {}
        self.tokens = None
        self.round_started = time.time()

        with self.lock:
            self.reset_tokens()

        self.cmd_modules = cmd_modules

        self.builder = None

        self.engine = self._create_server_engine(args, snapshot_persistor)
        self.run_manager = None
        self.server_runner = None
        self.command_agent = None
        self.check_engine_frequency = check_engine_frequency

        self.processors = {}
        self.runner_config = None
        self.secure_train = secure_train

        self.workspace = args.workspace
        if isinstance(self.workspace, str):
            self.client_manager.set_disabled_clients_file(os.path.join(self.workspace, "disabled_clients.json"))
        self.snapshot_location = None
        self.server_state: ServerState = HotState()
        self.snapshot_persistor = snapshot_persistor

        self.reg_lock = threading.Lock()
        self.name_to_reg = {}
        self._non_regular_auth_clients = NonRegularAuthRegistry(
            lambda name: self.cell.core_cell.communicator.find_endpoint(name)
        )
        self.cred_keeper = CredKeeper()

        # Tracks per-job which client tokens have been positively observed running the job.
        # Keyed by job_id -> set of client tokens.  Used by _sync_client_jobs() to require
        # a prior positive heartbeat before classifying a client's missing job as "dead".
        # Entries are cleaned up as soon as the job is no longer in run_processes.
        self._job_reported_clients: Dict[str, set] = {}
        self._job_reported_clients_lock = threading.Lock()

        # these are used when the server sends a message to itself.
        self.my_own_auth_client_name = "server"
        self.my_own_token = "server"
        self.my_own_token_signature = None

    def _register_cellnet_cbs(self):
        self.cell.register_request_cb(
            channel=CellChannel.SERVER_MAIN,
            topic=CellChannelTopic.Challenge,
            cb=self.client_challenge,
        )

        self.cell.register_request_cb(
            channel=CellChannel.SERVER_MAIN,
            topic=CellChannelTopic.Register,
            cb=self.register_client,
        )

        self.cell.register_request_cb(
            channel=CellChannel.SERVER_MAIN,
            topic=CellChannelTopic.Quit,
            cb=self.quit_client,
        )
        self.cell.register_request_cb(
            channel=CellChannel.SERVER_MAIN,
            topic=CellChannelTopic.HEART_BEAT,
            cb=self.client_heartbeat,
        )

        self.cell.register_request_cb(
            channel=CellChannel.SERVER_MAIN,
            topic=CellChannelTopic.REPORT_JOB_OUTCOME,
            # Preserve existing overrides through the legacy forwarding method.
            cb=self.process_job_failure,
        )

        self.cell.register_request_cb(
            channel=CellChannel.SERVER_PARENT_LISTENER,
            topic="*",
            cb=self._listen_command,
        )

        self.max_reg_duration = ConfigService.get_float_var(
            name=ConfigVarName.MAX_REG_DURATION,
            conf=SystemConfigs.RESOURCES_CONF,
            default=60.0,
        )

        self.logger.info(f"max_reg_duration={self.max_reg_duration}")

        # set up a thread to regularly check expired reg sessions
        reg_checker = threading.Thread(target=self._check_regs, daemon=True)
        reg_checker.start()

    def _add_auth_headers(self, message: Message):
        """Authenticate parent/server-job traffic without exporting server credentials.

        Downstream clients, admins and relays authenticate server traffic through
        their established upstream transport instead of a reusable bearer token.
        Args:
            message: the message for which to add the headers
        Returns: None
        """
        origin = message.get_header(MessageHeaderKey.ORIGIN)
        dest = message.get_header(MessageHeaderKey.DESTINATION)
        channel = message.get_header(MessageHeaderKey.CHANNEL)
        topic = message.get_header(MessageHeaderKey.TOPIC)
        if dest != FQCN.ROOT_SERVER and not FQCN.is_ancestor(FQCN.ROOT_SERVER, dest or ""):
            strip_authentication_headers(message)
            return
        if not self.my_own_token_signature:
            self.my_own_token_signature = self.sign_auth_token(self.my_own_auth_client_name, self.my_own_token)

        add_authentication_headers(
            message, self.my_own_auth_client_name, self.my_own_token, self.my_own_token_signature
        )
        self.logger.debug(f"added auth headers:  {origin=} {dest=} {channel=} {topic=}")

    def _strip_peer_transit_headers(self, message: Message):
        origin = message.get_header(MessageHeaderKey.ORIGIN)
        destination = message.get_header(MessageHeaderKey.DESTINATION)
        server_to_client = (
            isinstance(origin, str)
            and FQCN.is_ancestor(FQCN.ROOT_SERVER, origin)
            and destination != FQCN.ROOT_SERVER
            and not FQCN.is_ancestor(FQCN.ROOT_SERVER, destination or "")
        )
        if not server_to_client and not message.get_header(MessageHeaderKey.SERVER_TRANSIT_REQUIRED, False):
            return

        # A client event routed through this server still needs its normal
        # authentication headers at the server job. Never forward a direct URL.
        if isinstance(destination, str) and FQCN.is_parent(FQCN.ROOT_SERVER, destination):
            message.remove_header(MessageHeaderKey.CONN_URL)
            return

        # Cross-client requests and replies authenticate at the server boundary,
        # but a peer client must never receive another client's bearer material
        # or an invitation to create a direct ad-hoc connector. Keep the transit
        # marker so downstream routing knows that the server boundary was crossed.
        for key in [
            CellMessageHeaderKeys.CLIENT_NAME,
            CellMessageHeaderKeys.TOKEN,
            CellMessageHeaderKeys.TOKEN_SIGNATURE,
            CellMessageHeaderKeys.SSID,
        ]:
            message.remove_header(key)
        if message.get_header(MessageHeaderKey.SERVER_TRANSIT_REQUIRED, False):
            message.remove_header(MessageHeaderKey.CONN_URL)

    def _validate_auth_headers(self, message: Message):
        """Validate auth headers from messages that go through the server.
        Args:
            message: the message to validate
        Returns:
        """
        id_asserter = self._get_id_asserter()
        if not id_asserter:
            self._strip_peer_transit_headers(message)
            return None

        token_verifier = TokenVerifier(id_asserter.cert)
        local_fqcn = self.cell.get_fqcn() if getattr(self, "cell", None) else None

        if local_fqcn is None or not is_message_origin_trusted(message, local_fqcn):
            self.logger.warning("rejected message: origin does not belong to sending peer")
            return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED, error="origin does not belong to sending peer")

        channel = message.get_header(MessageHeaderKey.CHANNEL)
        topic = message.get_header(MessageHeaderKey.TOPIC)
        origin = message.get_header(MessageHeaderKey.ORIGIN)
        peer = message.get_prop(MessagePropKey.ENDPOINT)
        destination = message.get_header(MessageHeaderKey.DESTINATION)
        is_local = destination == local_fqcn
        is_stream_data = channel == STREAM_CHANNEL and topic == STREAM_DATA_TOPIC
        application_channel = message.get_header(StreamHeaderKey.CHANNEL) if is_stream_data else channel
        is_registration = channel == CellChannel.SERVER_MAIN and topic in (
            CellChannelTopic.Register,
            CellChannelTopic.Challenge,
        )
        is_goodbye = channel == CellChannel.CELLNET and topic == CellChannelTopic.Bye and is_local
        peer_name = getattr(peer, "name", None)
        direct_admin_origin = origin == peer_name and is_valid_admin_client_name(origin)
        direct_admin = is_local and direct_admin_origin
        direct_hci = direct_admin and application_channel == CellChannel.HCI
        admin_origin = is_valid_admin_client_name(origin) or is_valid_admin_client_name(peer_name)
        # Legacy signatures authenticate the concatenation. Check that same
        # string so moving part of a token into the name cannot hide its type.
        client_name = message.get_header(CellMessageHeaderKeys.CLIENT_NAME)
        token = message.get_header(CellMessageHeaderKeys.TOKEN)
        admin_token = (
            isinstance(client_name, str)
            and isinstance(token, str)
            and private_defs.ADMIN_TRANSPORT_TOKEN_PREFIX in client_name + token
        )

        recovery_heartbeat = False
        registered_relay = False
        pending_shutdown_reply = False
        job_client = None

        def resolve_origin(name, token):
            nonlocal recovery_heartbeat, registered_relay, pending_shutdown_reply, job_client
            result = self._resolve_client_fqcn_for_auth(name, token, origin, peer)
            if not result:
                job_client = self._get_job_client_for_auth(name, token, origin)
                if job_client is not None:
                    if not self._job_token_allows_message(message, origin):
                        return MISSING_CLIENT_FQCN
                    result = origin
            if result and admin_origin and not admin_token:
                registry = getattr(self, "_non_regular_auth_clients", None)
                registered_relay = registry is not None and registry.resolve(name, token, peer=peer) == result
            if (
                not result
                and not admin_token
                and channel == CellChannel.SERVER_MAIN
                and topic == CellChannelTopic.HEART_BEAT
                and FQCN.split(origin)[-1] == name
                and name not in (FQCN.ROOT_SERVER, private_defs.AUTH_CLIENT_NAME_FOR_SJ)
            ):
                # A signed parent-site heartbeat can restore a lost registration.
                # It cannot authorize job traffic or any other application channel.
                recovery_heartbeat = is_local
                return origin
            if (
                not result
                and not admin_token
                and is_local
                and channel == CellChannel.CLIENT_MAIN
                and token not in self.client_manager.clients
                and self.cell.core_cell.matches_pending_reply_identity(message, (name, token))
            ):
                pending_shutdown_reply = True
                return origin
            return result

        # Direct admin tokens are authenticated by their signature here and
        # bound to the transport grant or pinned reply peer below.
        reply = validate_auth_headers(
            message=message,
            token_verifier=token_verifier,
            logger=self.logger,
            client_fqcn_resolver=None if direct_admin_origin and admin_token else resolve_origin,
            local_cell_fqcn=local_fqcn,
        )
        if reply:
            return reply

        if job_client is not None and is_local and application_channel == CellChannel.AUX_COMMUNICATION:
            message.set_prop(
                MessagePropKey.JOB_LOG_STREAMING_ALLOWED, self.client_manager.is_job_log_streaming_allowed(job_client)
            )

        registered_client = self.client_manager.clients.get(token) if admin_origin and isinstance(token, str) else None
        non_admin_origin = (
            recovery_heartbeat
            or registered_relay
            or pending_shutdown_reply
            or (registered_client is not None and registered_client.name == client_name)
        )
        if pending_shutdown_reply:
            # A retired registration can complete its own shutdown response.
            # It has no authority to advertise a new connection.
            message.remove_header(MessageHeaderKey.CONN_URL)
        if is_goodbye and admin_origin:
            sess_mgr = getattr(self.admin_server, "sess_mgr", None)
            if sess_mgr:
                sess_mgr.close_transport(message)
        elif not (is_registration or is_goodbye) and (
            application_channel == CellChannel.HCI or (admin_origin and not non_admin_origin) or admin_token
        ):
            if (
                is_local
                and channel == STREAM_CHANNEL
                and topic == STREAM_ACK_TOPIC
                and self.cell.byte_streamer.accepts_reply_ack(message)
            ):
                self._strip_peer_transit_headers(message)
                return None
            sess_mgr = getattr(self.admin_server, "sess_mgr", None)
            grant = sess_mgr and sess_mgr.get_transport(message, require_session=not direct_hci)
            if not grant:
                reply_peer = message.get_prop(MessagePropKey.PEER_CERT_FINGERPRINT) or message.get_prop(
                    MessagePropKey.CONNECTION
                )
                if direct_hci and not is_stream_data:
                    message.set_prop(MessagePropKey.TARGET_AUTH_PEER, reply_peer)
                else:
                    if (
                        direct_admin
                        and is_stream_data
                        and reply_peer is not None
                        and application_channel in (CellChannel.HCI, CellChannel.AUX_COMMUNICATION)
                    ):
                        self.cell.byte_receiver.reject_inactive(message, reply_peer)
                    return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED, error="inactive admin registration")
            message.set_prop(MessagePropKey.ADMIN_TRANSPORT_GRANT, grant)
        self._strip_peer_transit_headers(message)
        return None

    def _resolve_client_fqcn_for_auth(self, client_name: str, token: str, origin: str = "", peer=None):
        if origin == FQCN.ROOT_SERVER or client_name == FQCN.ROOT_SERVER:
            # Only this server's in-process endpoint may originate parent-server messages.
            local_peer = self.cell.core_cell.communicator.local_endpoint
            if client_name == token == origin == FQCN.ROOT_SERVER and peer is local_peer:
                return FQCN.ROOT_SERVER
            return MISSING_CLIENT_FQCN
        client = self.client_manager.clients.get(token)
        if client and client.name == client_name:
            return client.get_fqcn() or MISSING_CLIENT_FQCN
        registry = getattr(self, "_non_regular_auth_clients", None)
        delegated = registry.resolve(client_name, token) if registry else None
        if delegated:
            return delegated
        if client_name == private_defs.AUTH_CLIENT_NAME_FOR_SJ:
            # Bind both the job runner and its workspace bootstrap to the signed job ID.
            bootstrap = FQCN.join([FQCN.ROOT_SERVER, workspace_transfer_cell_name(token)])
            if origin == bootstrap:
                return bootstrap
            return f"{FQCN.ROOT_SERVER}.{token}"
        return MISSING_CLIENT_FQCN

    def _get_job_client_for_auth(self, client_name: str, token: str, origin: str):
        """Find the server-owned participant for the exact surviving job origin."""
        if not isinstance(origin, str) or FQCN.SEPARATOR not in origin:
            return None
        engine = getattr(self, "engine", None)
        if engine is None:
            return None
        job_id = origin.rsplit(FQCN.SEPARATOR, 1)[-1]
        with engine.lock:
            info = engine.run_processes.get(job_id)
            participants = info.get(RunProcessKey.PARTICIPANTS, {}) if info else {}
            client = participants.get(token)
            if not client or client.name != client_name or not client.get_fqcn():
                return None
            job_fqcn = f"{client.get_fqcn()}.{job_id}"
            if origin != job_fqcn or self.client_manager.is_client_disabled(client_name):
                return None
            return client

    def _job_token_allows_message(self, message: Message, job_origin: str) -> bool:
        """Keep superseded credentials within one job and its parent recovery/log paths."""
        channel = message.get_header(MessageHeaderKey.CHANNEL)
        topic = message.get_header(MessageHeaderKey.TOPIC)
        if channel == STREAM_CHANNEL and topic == STREAM_DATA_TOPIC:
            channel = message.get_header(StreamHeaderKey.CHANNEL)
            topic = message.get_header(StreamHeaderKey.TOPIC)
        # Bulk dispatch restores inner channels without rerunning this filter.
        # Site lifecycle operations must never promote a job-only credential.
        if channel in (CellChannel.CELLNET, CellChannel.SERVER_MAIN):
            return False
        job_id = job_origin.rsplit(FQCN.SEPARATOR, 1)[-1]
        destination = message.get_header(MessageHeaderKey.DESTINATION)
        server_job = f"{FQCN.ROOT_SERVER}.{job_id}"
        if isinstance(destination, str) and (destination == server_job or FQCN.is_ancestor(server_job, destination)):
            return True
        if destination != FQCN.ROOT_SERVER:
            # Peer-to-peer algorithms route through the server too. Trust only
            # destinations derived from this job's server-owned participants.
            if not isinstance(destination, str):
                return False
            with self.engine.lock:
                info = self.engine.run_processes.get(job_id)
                participants = info.get(RunProcessKey.PARTICIPANTS, {}) if info else {}
                for client in participants.values():
                    fqcn = client.get_fqcn()
                    if fqcn:
                        peer_job = f"{fqcn}.{job_id}"
                        if destination == peer_job or FQCN.is_ancestor(peer_job, destination):
                            return True
            return False
        if channel == STREAM_CHANNEL and topic in (STREAM_ACK_TOPIC, STREAM_ERROR_TOPIC):
            return True
        if channel == CellChannel.AUX_COMMUNICATION:
            return topic in (TOPIC_STREAM_REQUEST, TOPIC_STREAM_ABORT)
        return (
            channel == CellChannel.SERVER_PARENT_LISTENER
            and topic == ServerCommandNames.GET_CLIENTS
            and message.get_header(CellMessageHeaderKeys.JOB_ID) == job_id
        )

    def sign_auth_token(self, client_name: str, token: str):
        id_asserter = self._get_id_asserter()
        if not id_asserter:
            return "NA"
        return id_asserter.sign(encode_auth_token(client_name, token), return_str=True)

    def verify_auth_token(self, client_name: str, token: str, signature):
        id_asserter = self._get_id_asserter()
        if not id_asserter:
            return True

        token_verifier = TokenVerifier(id_asserter.cert)
        return token_verifier.verify(client_name, token, signature)

    def _check_regs(self):
        while True:
            with self.reg_lock:
                expired_regs = []
                now = time.time()
                for client_name, reg in self.name_to_reg.items():
                    if now - reg.reg_start_time > self.max_reg_duration:
                        self.logger.warning(f"dropped expired reg session: not done in {self.max_reg_duration} secs")
                        expired_regs.append(client_name)
                for c in expired_regs:
                    self.name_to_reg.pop(c, None)
            time.sleep(5.0)

    def _listen_command(self, request: Message) -> Message:
        job_id = request.get_header(CellMessageHeaderKeys.JOB_ID)
        command = request.get_header(MessageHeaderKey.TOPIC)
        data = request.payload

        origin = request.get_header(MessageHeaderKey.ORIGIN)
        peer = request.get_prop(MessagePropKey.ENDPOINT)
        # CoreCell validates the origin against the transport peer before dispatch.
        if not peer or FQCN.validate(job_id) or FQCN.SEPARATOR in job_id:
            return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED)

        is_server_job = peer.name == origin == f"{FQCN.ROOT_SERVER}.{job_id}"

        if command == ServerCommandNames.GET_CLIENTS:
            if not is_server_job:
                client_fqcn = self._resolve_client_fqcn_for_auth(
                    request.get_header(CellMessageHeaderKeys.CLIENT_NAME),
                    request.get_header(CellMessageHeaderKeys.TOKEN),
                )
                if (not client_fqcn or origin != f"{client_fqcn}.{job_id}") and (
                    not isinstance(origin, str)
                    or not origin.endswith(f".{job_id}")
                    or not self._get_job_client_for_auth(
                        request.get_header(CellMessageHeaderKeys.CLIENT_NAME),
                        request.get_header(CellMessageHeaderKeys.TOKEN),
                        origin,
                    )
                ):
                    return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED)

            if job_id in self.engine.run_processes:
                # CJs only need to know whether their SJ still exists during recovery.
                clients = self.engine.run_processes[job_id].get(RunProcessKey.PARTICIPANTS) if is_server_job else {}
                return_data = {ServerCommandKey.CLIENTS: clients, ServerCommandKey.JOB_ID: job_id}
            else:
                return_data = {ServerCommandKey.CLIENTS: None, ServerCommandKey.JOB_ID: job_id}

            return make_cellnet_reply(F3ReturnCode.OK, "", return_data)
        elif command == ServerCommandNames.UPDATE_RUN_STATUS:
            if not is_server_job:
                return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED)
            execution_error = data.get("execution_error")
            with self.engine.lock:
                run_process_info = self.engine.run_processes.get(job_id)
                if run_process_info is not None:
                    if execution_error:
                        run_process_info[RunProcessKey.PROCESS_EXE_ERROR] = True
                        self.engine.exception_run_processes[job_id] = run_process_info
                    run_process_info.setdefault(RunProcessKey.COMPLETION_OBSERVED_AT, time.monotonic())
                    run_process_info[RunProcessKey.PROCESS_FINISHED] = True
                reply = make_cellnet_reply(F3ReturnCode.OK, "", None)
                return reply
        elif command == ServerCommandNames.HEARTBEAT:
            # The simulator sends its heartbeat locally from the parent cell.
            is_self_heartbeat = origin == peer.name == FQCN.ROOT_SERVER
            if not is_server_job and not is_self_heartbeat:
                return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED)
            if job_id not in self.engine.run_processes:
                # A queued heartbeat can arrive after SJ exit. Request process
                # cleanup without changing the verdict owned by completion handling.
                self.engine.abort_app_on_server(job_id)
                self.logger.info(f"Received a heartbeat for untracked server job {job_id}; requested process cleanup.")
            return make_cellnet_reply(F3ReturnCode.OK, "", None)
        else:
            return make_cellnet_reply(F3ReturnCode.INVALID_REQUEST, "", None)

    def _create_server_engine(self, args, snapshot_persistor):
        return ServerEngine(
            server=self, args=args, client_manager=self.client_manager, snapshot_persistor=snapshot_persistor
        )

    def create_job_cell(self, job_id, root_url, parent_url, secure_train, server_config) -> Cell:
        server_config = server_config or {}
        my_fqcn = FQCN.join([FQCN.ROOT_SERVER, job_id])
        if secure_train:
            root_cert = server_config[SecureTrainConst.SSL_ROOT_CERT]
            ssl_cert = server_config[SecureTrainConst.SSL_CERT]
            private_key = server_config[SecureTrainConst.PRIVATE_KEY]

            # both TLS roles use the job credential so directory-based back-fill never picks a site cert
            credentials = {
                DriverParams.CA_CERT.value: root_cert,
                DriverParams.SERVER_CERT.value: ssl_cert,
                DriverParams.SERVER_KEY.value: private_key,
                DriverParams.CLIENT_CERT.value: ssl_cert,
                DriverParams.CLIENT_KEY.value: private_key,
            }

            conn_security = server_config.get(ConnPropKey.CONNECTION_SECURITY)
            if conn_security:
                credentials[DriverParams.CONNECTION_SECURITY.value] = conn_security
        else:
            credentials = {}

        auth_identity = server_config.get(ConnPropKey.AUTH_IDENTITY)
        auth_identity_map = server_config.get(ConnPropKey.AUTH_IDENTITY_MAP)
        cell = Cell(
            fqcn=my_fqcn,
            root_url=root_url,
            secure=secure_train,
            credentials=credentials,
            create_internal_listener=False,
            parent_url=parent_url,
            auth_identity=auth_identity,
            auth_identity_map=auth_identity_map,
        )

        cell.start()
        net_agent = NetAgent(cell)
        mpm.add_cleanup_cb(net_agent.close)
        mpm.add_cleanup_cb(cell.stop)

        self.command_agent = ServerCommandAgent(self.engine, cell)
        self.command_agent.start()

        return cell

    # @property
    def task_meta_info(self, client_name):
        """Task meta information.

        The model_meta_info uniquely defines the current model,
        it is used to reject outdated client's update.
        """
        meta_info = {
            CellMessageHeaderKeys.PROJECT_NAME: self.project_name,
            CellMessageHeaderKeys.CLIENT_NAME: client_name,
        }
        return meta_info

    def remove_client_data(self, token):
        self.tokens.pop(token, None)

    def reset_tokens(self):
        """Reset the token set.

        After resetting, each client can take a token
        and start fetching the current global model.
        This function is not thread-safe.
        """
        self.tokens = dict()
        for token, client in self.get_all_clients().items():
            self.tokens[token] = self.task_meta_info(client.name)

    def _before_service(self, fl_ctx: FLContext):
        # before the service processing
        fl_ctx.remove_prop(FLContextKey.COMMUNICATION_ERROR)
        fl_ctx.remove_prop(FLContextKey.UNAUTHENTICATED)

    def _generate_reply(self, headers, payload, fl_ctx: FLContext):
        # process after the service processing
        unauthenticated = fl_ctx.get_prop(FLContextKey.UNAUTHENTICATED)
        if unauthenticated:
            return make_cellnet_reply(rc=F3ReturnCode.UNAUTHENTICATED, error=unauthenticated)

        error = fl_ctx.get_prop(FLContextKey.COMMUNICATION_ERROR)
        if error:
            return make_cellnet_reply(rc=F3ReturnCode.COMM_ERROR, error=error)
        else:
            return_message = new_cell_message(headers, payload)
            return_message.set_header(MessageHeaderKey.RETURN_CODE, F3ReturnCode.OK)
            return return_message

    def _get_id_asserter(self):
        with self.engine.new_context() as fl_ctx:
            return self.cred_keeper.get_id_asserter(fl_ctx)

    def _ready_for_registration(self, fl_ctx: FLContext):
        self._before_service(fl_ctx)
        state_check = self.server_state.register(fl_ctx)
        return self._handle_state_check(state_check, fl_ctx)

    def client_challenge(self, request: Message) -> Message:
        with self.reg_lock:
            self.logger.debug(f"received challenge request from {request.headers}")
            with self.engine.new_context() as fl_ctx:
                error = self._ready_for_registration(fl_ctx)
                if error is not None:
                    self.logger.debug(f"not ready for reg: {error}")
                    return make_cellnet_reply(rc=F3ReturnCode.COMM_ERROR, error=error)

                secure_mode = fl_ctx.get_prop(FLContextKey.SECURE_MODE, False)
                if not secure_mode:
                    return make_cellnet_reply(rc=F3ReturnCode.UNAUTHENTICATED, error="server is not in secure mode")

            reg_origin = request.get_header(MessageHeaderKey.ORIGIN)
            self.logger.debug(f"received challenge request from {reg_origin}: me={id(self)}")
            reg = self.name_to_reg.pop(reg_origin, None)
            if reg:
                self.logger.warning(f"received duplicate challenge from client {reg_origin} without register")
            reg = ClientRegSession(reg_origin)
            self.name_to_reg[reg_origin] = reg
            client_nonce = request.get_header(IdentityChallengeKey.NONCE)
            id_asserter = self._get_id_asserter()
            signature = id_asserter.sign_common_name(client_nonce)
            reply = Shareable()
            reply[IdentityChallengeKey.NONCE] = reg.nonce
            reply[IdentityChallengeKey.SIGNATURE] = signature
            reply[IdentityChallengeKey.COMMON_NAME] = id_asserter.cn
            reply[IdentityChallengeKey.CERT] = id_asserter.cert_data
            self.logger.debug(f"challenge ok: {reply=}")
            return make_cellnet_reply(rc=F3ReturnCode.OK, body=reply)

    # Cap on serialized site_config so a misbehaving client cannot push large blobs
    # into Client objects and downstream job metadata.
    _SITE_CONFIG_MAX_SERIALIZED_BYTES = 64 * 1024

    def _get_validated_site_config(self, shareable: Shareable, client_name: str):
        site_config = shareable.get(ClientRegMsgKey.SITE_CONFIG)
        if site_config is None:
            return None

        if not isinstance(site_config, dict):
            self.logger.warning(
                f"dropping site config from client {client_name}: "
                f"expected dict but got {type(site_config).__name__}"
            )
            return None

        try:
            serialized_size = len(json.dumps(site_config))
        except (TypeError, ValueError) as e:
            self.logger.warning(f"dropping site config from client {client_name}: not JSON-serializable ({e})")
            return None

        if serialized_size > self._SITE_CONFIG_MAX_SERIALIZED_BYTES:
            self.logger.warning(
                f"dropping site config from client {client_name}: "
                f"serialized size {serialized_size} exceeds limit "
                f"{self._SITE_CONFIG_MAX_SERIALIZED_BYTES}"
            )
            return None

        return site_config

    def register_client(self, request: Message) -> Message:
        """Register a new client.
        Each client must be registered before being able to run jobs.
        """

        with self.engine.new_context() as fl_ctx:
            error = self._ready_for_registration(fl_ctx)
            if error is not None:
                return make_cellnet_reply(rc=F3ReturnCode.COMM_ERROR, error=error)

            try:
                secure_mode = fl_ctx.get_prop(FLContextKey.SECURE_MODE, False)
                if secure_mode:
                    reg_origin = request.get_header(MessageHeaderKey.ORIGIN)
                    with self.reg_lock:
                        reg = self.name_to_reg.pop(reg_origin, None)
                        if not reg:
                            self.logger.error(f"no registration session for client {reg_origin}: me={id(self)}")
                            return make_cellnet_reply(rc=F3ReturnCode.UNAUTHENTICATED, error="no registration session")
                        fl_ctx.set_prop(
                            key=InternalFLContextKey.CLIENT_REG_SESSION, value=reg, private=True, sticky=False
                        )

                data = request.payload
                assert isinstance(data, Shareable)
                shared_fl_ctx = data.get_peer_context()
                fl_ctx.set_peer_context(shared_fl_ctx)

                # Set client type in context for event handlers (e.g., CC validation)
                client_type = request.get_header(CellMessageHeaderKeys.CLIENT_TYPE)
                if client_type:
                    fl_ctx.set_prop(key=FLContextKey.CLIENT_TYPE, value=client_type, private=False, sticky=False)

                client_name = request.get_header(CellMessageHeaderKeys.CLIENT_NAME)
                fl_ctx.set_prop(key=FLContextKey.CLIENT_NAME, value=client_name, private=True, sticky=False)
                site_config = self._get_validated_site_config(data, client_name)
                if site_config is not None and client_type != ClientType.REGULAR:
                    self.logger.warning(f"dropping site config from non-regular client {client_name}: {client_type}")
                    site_config = None

                self.engine.fire_event(EventType.CLIENT_REGISTER_RECEIVED, fl_ctx=fl_ctx)

                exceptions = fl_ctx.get_prop(FLContextKey.EXCEPTIONS)
                if exceptions:
                    for _, exception in exceptions.items():
                        if isinstance(exception, NotAuthenticated):
                            raise exception

                if site_config is not None:
                    fl_ctx.set_prop(key=FLContextKey.CLIENT_SITE_CONFIG, value=site_config, private=True, sticky=False)

                client = self.client_manager.authenticate(request, fl_ctx)
                if client and client.token:
                    if client_type not in (ClientType.REGULAR, ClientType.ADMIN):
                        client.token = self._non_regular_auth_clients.register(
                            client.name, client.token, client.get_fqcn(), request.get_prop(MessagePropKey.ENDPOINT)
                        )
                        if not client.token:
                            return make_cellnet_reply(
                                rc=F3ReturnCode.UNAUTHENTICATED, error="registration transport is no longer active"
                            )
                    accepted_site_config = client.get_site_config()
                    if accepted_site_config:
                        self.logger.info(
                            f"client {client.name} registered with site_config keys: "
                            f"{sorted(accepted_site_config.keys())}"
                        )
                    if client_type == ClientType.REGULAR:
                        self.tokens[client.token] = self.task_meta_info(client.name)
                        if self.admin_server:
                            self.admin_server.client_heartbeat(client.token, client.name, client.get_fqcn())

                    if client_type == ClientType.ADMIN:
                        cert = fl_ctx.get_prop(InternalFLContextKey.VERIFIED_ADMIN_CERT)
                        sess_mgr = getattr(self.admin_server, "sess_mgr", None)
                        if not (
                            cert
                            and sess_mgr
                            and is_valid_admin_client_name(client.get_fqcn())
                            and sess_mgr.register_transport(
                                request,
                                client.name,
                                client.token,
                                cert.fingerprint(hashes.SHA256()),
                                admin_cert_expiry(cert),
                            )
                        ):
                            return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED, error="invalid admin registration")

                    token_signature = self.sign_auth_token(client.name, client.token)

                    result = {
                        CellMessageHeaderKeys.TOKEN: client.token,
                        CellMessageHeaderKeys.TOKEN_SIGNATURE: token_signature,
                        CellMessageHeaderKeys.SSID: self.server_state.ssid,
                        CellMessageHeaderKeys.FEDERATION_PROTOCOL_VERSION: private_defs.FEDERATION_PROTOCOL_VERSION,
                        CellMessageHeaderKeys.NVFLARE_VERSION: nvflare.__version__,
                    }

                    # Add CC info if present
                    cc_info = fl_ctx.get_prop("_cc_info")
                    if cc_info:
                        result["_cc_info"] = cc_info
                else:
                    result = {}
                self.engine.fire_event(EventType.CLIENT_REGISTER_PROCESSED, fl_ctx=fl_ctx)
                reply = self._generate_reply(headers={}, payload=result, fl_ctx=fl_ctx)
                if result and client_type == ClientType.ADMIN:
                    peer = request.get_prop(MessagePropKey.PEER_CERT_FINGERPRINT) or request.get_prop(
                        MessagePropKey.CONNECTION
                    )
                    reply.set_prop(MessagePropKey.TARGET_AUTH_PEER, peer)
                return reply
            except NotAuthenticated as e:
                self.logger.error(f"Failed to authenticate the register_client: {secure_format_exception(e)}")
                return make_cellnet_reply(rc=F3ReturnCode.UNAUTHENTICATED, error="register_client unauthenticated")

    def _handle_state_check(self, state_check, fl_ctx: FLContext):
        if state_check.get(ACTION) in [NIS, ABORT_RUN]:
            fl_ctx.set_prop(FLContextKey.COMMUNICATION_ERROR, state_check.get(MESSAGE), sticky=False)
            return state_check.get(MESSAGE)
        return None

    def quit_client(self, request: Message) -> Message:
        """Existing client quits the federated training process.

        Server will stop sharing the global model with the client,
        further contribution will be rejected.

        This function does not change min_num_clients and max_num_clients.
        """

        with self.engine.new_context() as fl_ctx:
            client = self.client_manager.validate_client(request, fl_ctx)
            if client:
                token = client.get_token()
                self.logout_client(token)

                data = request.payload
                assert isinstance(data, Shareable)
                shared_fl_ctx = data.get_peer_context()
                fl_ctx.set_peer_context(shared_fl_ctx)
                self.engine.fire_event(EventType.CLIENT_QUIT, fl_ctx=fl_ctx)

            headers = {CellMessageHeaderKeys.MESSAGE: "Removed client"}
            return self._generate_reply(headers=headers, payload=None, fl_ctx=fl_ctx)

    def process_job_outcome(self, request: Message):
        """Handle a live client outcome or an independent resource report."""
        payload = request.payload
        client = request.get_header(key=MessageHeaderKey.ORIGIN)

        # Validate sender identity using token only.
        # Note: validate_client() cannot be used here because the
        # REPORT_JOB_OUTCOME message (sent by ClientExecutor via
        # send_request) does not carry a PROJECT_NAME header —
        # only TOKEN is injected by the outgoing auth filter.
        token = request.get_header(CellMessageHeaderKeys.TOKEN)
        if not token or not self.client_manager.is_from_authorized_client(token):
            self.logger.warning(f"Dropped unauthenticated job outcome report from {client}")
            return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED, "", None)

        if not isinstance(payload, dict):
            self.logger.error(
                f"dropped bad job outcome report from {client}: expect payload to be dict but got {type(payload)}"
            )
            return make_cellnet_reply(F3ReturnCode.INVALID_REQUEST, "", None)
        job_id = payload.get(JobOutcomeMsgKey.JOB_ID)
        if not isinstance(job_id, str) or not job_id:
            self.logger.error(f"dropped bad job outcome report from {client}: no job_id")
            return make_cellnet_reply(F3ReturnCode.INVALID_REQUEST, "", None)

        registered_client = self.client_manager.clients.get(token)
        if registered_client is None:
            return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED, "", None)
        client_name = registered_client.name
        report = payload.get(JobOutcomeMsgKey.RESOURCE_REPORT)
        # Older clients include an optional report dictionary in their live outcome.
        combined_outcome = JobOutcomeMsgKey.CODE in payload and isinstance(report, dict)
        if JobOutcomeMsgKey.RESOURCE_GENERATION in payload or (
            JobOutcomeMsgKey.RESOURCE_REPORT in payload and not combined_outcome
        ):
            if client_name == SiteType.SERVER:
                return make_cellnet_reply(F3ReturnCode.UNAUTHENTICATED, "", None)
            if not isinstance(self.server_state, HotState):
                return make_cellnet_reply(F3ReturnCode.COMM_ERROR, "server not in service", None)
            # Report receipt is independent of the running-job registry. A
            # telemetry retry can never apply a client exit code.
            generation = payload.get(JobOutcomeMsgKey.RESOURCE_GENERATION)
            try:
                with self.engine.new_context() as fl_ctx:
                    manager = self.engine.get_component(SystemComponents.JOB_MANAGER)
                    status = manager.accept_resource_report(job_id, generation, client_name, report, fl_ctx)
            except Exception as e:
                self.logger.error(f"Failed to store resource report for job {job_id}: {secure_format_exception(e)}")
                status = RESOURCE_REPORT_SERVER_ERROR
            return make_cellnet_reply(F3ReturnCode.OK, "", {JobOutcomeMsgKey.RESOURCE_REPORT_STATUS: status})

        code = payload.get(JobOutcomeMsgKey.CODE)
        reason = payload.get(JobOutcomeMsgKey.REASON, "?")
        with self.engine.new_context() as fl_ctx:
            self.engine.job_runner.process_client_outcome(job_id, client_name, code, fl_ctx)
        self.logger.info(f"Client {client_name} reported outcome for job {job_id}: code={code}, reason={reason}")
        return make_cellnet_reply(F3ReturnCode.OK, "", None)

    def process_job_failure(self, request: Message):
        """Compatibility entry point; use process_job_outcome for all terminal results."""
        return self.process_job_outcome(request)

    def client_heartbeat(self, request: Message) -> Message:

        with self.engine.new_context() as fl_ctx:
            self._before_service(fl_ctx)

            state_check = self.server_state.heartbeat(fl_ctx)
            error = self._handle_state_check(state_check, fl_ctx)
            if error is not None:
                return make_cellnet_reply(rc=F3ReturnCode.COMM_ERROR, error=error)

            data = request.payload
            assert isinstance(data, Shareable)
            shared_fl_ctx = data.get_peer_context()
            fl_ctx.set_peer_context(shared_fl_ctx)
            self.engine.fire_event(EventType.CLIENT_HEARTBEAT_RECEIVED, fl_ctx=fl_ctx)

            token = request.get_header(CellMessageHeaderKeys.TOKEN)
            client_name = request.get_header(CellMessageHeaderKeys.CLIENT_NAME)
            client_fqcn = request.get_header(MessageHeaderKey.ORIGIN)
            if self.client_manager.is_client_disabled(client_name):
                return make_cellnet_reply(rc=F3ReturnCode.UNAUTHENTICATED, error=f"Client '{client_name}' is disabled")
            if self.client_manager.heartbeat(token, client_name, client_fqcn, fl_ctx, request=request):
                self.tokens[token] = self.task_meta_info(client_name)
            unauthenticated = fl_ctx.get_prop(FLContextKey.UNAUTHENTICATED, None)
            if isinstance(unauthenticated, str) and unauthenticated:
                return make_cellnet_reply(rc=F3ReturnCode.UNAUTHENTICATED, error=str(unauthenticated))
            if self.admin_server:
                self.admin_server.client_heartbeat(token, client_name, client_fqcn)

            abort_runs = self._sync_client_jobs(request, token)
            reply = self._generate_reply(
                headers={CellMessageHeaderKeys.MESSAGE: "Heartbeat response"}, payload=None, fl_ctx=fl_ctx
            )

            if abort_runs:
                reply.set_header(CellMessageHeaderKeys.ABORT_JOBS, abort_runs)

                display_runs = ",".join(abort_runs)
                self.logger.debug(
                    f"These jobs: {display_runs} are not running on the server. "
                    f"Ask client: {client_name} to abort these runs."
                )
            self.engine.fire_event(EventType.CLIENT_HEARTBEAT_PROCESSED, fl_ctx=fl_ctx)
            return reply

    def _sync_client_jobs(self, request, client_token):
        # jobs that are running on client but not on server need to be aborted!
        client_jobs = request.get_header(CellMessageHeaderKeys.JOB_IDS)
        if not isinstance(client_jobs, (list, tuple, set)):
            client_jobs = []

        client_jobs = set(client_jobs)
        server_jobs = set(self.engine.run_processes)
        # Successful CJs may still be saving/flushing local artifacts. This
        # bounded grace changes only orphan cancellation, never SJ publication.
        cleanup_jobs = self.engine.job_runner.get_client_cleanup_jobs(self.engine)
        jobs_need_abort = list(client_jobs.difference(server_jobs, cleanup_jobs))

        require_previous_report = ConfigService.get_bool_var(
            name=ConfigVarName.SYNC_CLIENT_JOBS_REQUIRE_PREVIOUS_REPORT,
            conf=SystemConfigs.APPLICATION_CONF,
            default=True,
        )

        with self._job_reported_clients_lock:
            # Remove stale tracking entries for jobs that are no longer running.
            for stale_job_id in list(self._job_reported_clients.keys()):
                if stale_job_id not in server_jobs:
                    del self._job_reported_clients[stale_job_id]

            # Record jobs that this client has reported at least once.
            # If require_previous_report is enabled, we only treat "missing job on client"
            # as dead-job after first positive observation.
            for job_id in server_jobs.intersection(client_jobs):
                job_info = self.engine.run_processes.get(job_id)
                if not job_info:
                    continue

                participating_clients = job_info.get(RunProcessKey.PARTICIPANTS, None)
                if not participating_clients or client_token not in participating_clients:
                    continue

                self._job_reported_clients.setdefault(job_id, set()).add(client_token)

            # Also check jobs that are running on server but not on the client.
            jobs_on_server_but_not_on_client = list(server_jobs.difference(client_jobs))
            dead_job_notifications = []
            if jobs_on_server_but_not_on_client:
                for job_id in jobs_on_server_but_not_on_client:
                    job_info = self.engine.run_processes.get(job_id)
                    if not job_info:
                        continue

                    participating_clients = job_info.get(RunProcessKey.PARTICIPANTS, None)
                    if not participating_clients:
                        continue

                    # this is a dict: token => nvflare.apis.client.Client
                    client = participating_clients.get(client_token, None)
                    if not client:
                        continue

                    reported_clients = self._job_reported_clients.get(job_id, set())
                    if (not require_previous_report) or (client_token in reported_clients):
                        dead_job_notifications.append((client, job_id))

        for client, job_id in dead_job_notifications:
            self._notify_dead_job(client, job_id, "missing job on client")

        return jobs_need_abort

    def _notify_dead_job(self, client, job_id: str, reason: str):
        try:
            self.engine.notify_dead_job(job_id, client.name, reason)
        except Exception as ex:
            self.logger.info(
                f"Failed to notify_dead_job to runner process of job {job_id}: {secure_format_exception(ex)}"
            )

    def notify_dead_client(self, client):
        """Called to do further processing of the dead client

        Args:
            client: the dead client

        Returns:

        """
        job_runner = self.engine.job_runner
        for job_id in job_runner.get_client_outcome_jobs(client.name):
            job_runner.resolve_client_outcome(job_id, client.name)

        # find all RUNs that this client is participating
        for job_id, process_info in self.engine.run_processes.items():
            assert isinstance(process_info, dict)
            participating_clients = process_info.get(RunProcessKey.PARTICIPANTS, None)
            if participating_clients and client.token in participating_clients:
                self._notify_dead_job(client, job_id, "client dead")

    def start_run(self, job_id, run_root, conf, args, snapshot):
        # Create the FL Engine
        workspace = Workspace(args.workspace, SiteType.SERVER, args.config_folder)
        self.run_manager = self.create_run_manager(workspace, job_id)
        self.engine.set_run_manager(self.run_manager)
        self.engine.set_configurator(conf)
        self.engine.asked_to_stop = False

        fed_event_runner = ServerFedEventRunner()
        self.run_manager.add_handler(fed_event_runner)

        try:
            self.server_runner = ServerRunner(config=self.runner_config, job_id=job_id, engine=self.engine)
            self.run_manager.add_handler(self.server_runner)
            self.run_manager.add_component("_Server_Runner", self.server_runner)

            with self.engine.new_context() as fl_ctx:

                if snapshot:
                    self.engine.restore_components(snapshot=snapshot, fl_ctx=FLContext())

                fl_ctx.set_prop(FLContextKey.APP_ROOT, run_root, sticky=True)
                fl_ctx.set_prop(FLContextKey.CURRENT_RUN, job_id, private=False, sticky=True)
                fl_ctx.set_prop(FLContextKey.WORKSPACE_ROOT, args.workspace, private=True, sticky=True)
                fl_ctx.set_prop(FLContextKey.ARGS, args, private=True, sticky=True)
                fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, private=True)
                fl_ctx.set_prop(FLContextKey.SECURE_MODE, self.secure_train, private=True, sticky=True)
                fl_ctx.set_prop(FLContextKey.RUNNER, self.server_runner, private=True, sticky=True)

            engine_thread = threading.Thread(target=self.run_engine)
            engine_thread.start()

            self.engine.engine_info.status = MachineStatus.STARTED
            while self.engine.engine_info.status != MachineStatus.STOPPED:
                if self.engine.asked_to_stop:
                    self.engine.engine_info.status = MachineStatus.STOPPED

                self._send_parent_heartbeat(job_id)
                time.sleep(self.check_engine_frequency)

        finally:
            self.engine.engine_info.status = MachineStatus.STOPPED
            self.run_manager = None

    def _send_parent_heartbeat(self, job_id):
        if self.cell:
            request = new_cell_message({CellMessageHeaderKeys.JOB_ID: job_id}, {})
            self.cell.fire_and_forget(
                targets=FQCN.ROOT_SERVER,
                channel=CellChannel.SERVER_PARENT_LISTENER,
                topic=ServerCommandNames.HEARTBEAT,
                message=request,
            )

    def create_run_manager(self, workspace, job_id):
        return RunManager(
            server_name=self.project_name,
            engine=self.engine,
            job_id=job_id,
            workspace=workspace,
            components=self.runner_config.components,
            client_manager=self.client_manager,
            handlers=self.runner_config.handlers,
        )

    def authentication_check(self, request: Message, state_check):
        error = None
        # server_state = self.engine.server.server_state
        if state_check.get(ACTION) in [NIS, ABORT_RUN]:
            # return make_reply(ReturnCode.AUTHENTICATION_ERROR, state_check.get(MESSAGE), fobs.dumps(None))
            error = state_check.get(MESSAGE)
        client_ssid = request.get_header(CellMessageHeaderKeys.SSID, None)
        if client_ssid != self.server_state.ssid:
            # return make_reply(ReturnCode.AUTHENTICATION_ERROR, "Request from invalid client SSID",
            #                   fobs.dumps(None))
            error = "Request from unknown client SSID"
        return error

    def abort_run(self):
        with self.engine.new_context() as fl_ctx:
            if self.server_runner:
                self.server_runner.abort(fl_ctx)

    def run_engine(self):
        self.engine.engine_info.status = MachineStatus.STARTED
        try:
            self.server_runner.run()
        except Exception as e:
            self.logger.error(f"FL server execution exception: {secure_format_exception(e)}")
            with self.engine.new_context() as fl_ctx:
                fl_ctx.set_prop(key=FLContextKey.FATAL_SYSTEM_ERROR, value=True, private=True, sticky=True)
        finally:
            # self.engine.update_job_run_status()
            self.stop_run_engine_cell()

        self.engine.engine_info.status = MachineStatus.STOPPED

    def stop_run_engine_cell(self):
        # self.cell.stop()
        # mpm.stop()
        pass

    def deploy(self, args, grpc_args=None, secure_train=False, enable_admin_listener=True):
        super().deploy(args, grpc_args, secure_train, enable_admin_listener=enable_admin_listener)

        target = grpc_args["service"].get("target", "0.0.0.0:6007")
        with self.lock:
            self.server_state = HotState(host=target.split(":")[0], port=target.split(":")[1])

        self.engine.initialize_comm(self.cell)
        self._register_cellnet_cbs()

        core_cell = self.cell.core_cell
        if secure_train:
            core_cell.communicator.register_monitor(self._non_regular_auth_clients)
            core_cell.add_incoming_filter(
                channel="*",
                topic="*",
                cb=self._validate_auth_headers,
            )

            core_cell.add_outgoing_reply_filter(channel="*", topic="*", cb=self._add_auth_headers)
            core_cell.add_outgoing_request_filter(channel="*", topic="*", cb=self._add_auth_headers)
        else:
            core_cell.add_incoming_filter(channel="*", topic="*", cb=self._strip_peer_transit_headers)

    def stop_training(self):
        self.status = ServerStatus.STOPPED
        self.logger.info("Server app stopped.\n\n")

    def fl_shutdown(self):
        self.engine.stop_all_jobs()
        self.engine.fire_event(EventType.SYSTEM_END, self.engine.new_context())

        super().fl_shutdown()

    def close(self):
        """Shutdown the server."""
        self.logger.info("shutting down server")
        self.shutdown = True
        return super().close()
