# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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
import math
import os
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from hashlib import sha256
from typing import Dict, List, Optional

import msgpack
from cryptography import x509

from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.identity import (
    CellIdentityResolver,
    get_param,
    is_admin_listener,
    is_mtls_connection,
    is_passive_mtls_connection,
)
from nvflare.fuel.f3.comm_error import CommError
from nvflare.fuel.f3.connection import BytesAlike, Connection, ConnState, FrameReceiver
from nvflare.fuel.f3.drivers.connector_info import ConnectorInfo, Mode
from nvflare.fuel.f3.drivers.driver import ConnMonitor, Driver
from nvflare.fuel.f3.drivers.driver_params import DriverCap, DriverParams
from nvflare.fuel.f3.drivers.net_utils import ssl_required
from nvflare.fuel.f3.endpoint import Endpoint, EndpointMonitor, EndpointState
from nvflare.fuel.f3.message import Message, MessageReceiver
from nvflare.fuel.f3.sfm.constants import FLARE_PROTOCOL_VERSION, HandshakeKeys, Types
from nvflare.fuel.f3.sfm.heartbeat_monitor import HeartbeatMonitor
from nvflare.fuel.f3.sfm.prefix import PREFIX_LEN, Prefix
from nvflare.fuel.f3.sfm.sfm_conn import SfmConnection
from nvflare.fuel.f3.sfm.sfm_endpoint import SfmEndpoint
from nvflare.fuel.f3.stats_pool import StatsPoolManager
from nvflare.fuel.utils.admin_name_utils import is_valid_admin_client_name
from nvflare.fuel.utils.buffer_list import BufferList
from nvflare.security.logging import secure_format_exception, secure_format_traceback

FRAME_THREAD_POOL_SIZE = 100
CONN_THREAD_POOL_SIZE = 16
INIT_WAIT = 1
MAX_WAIT = 10
SILENT_RECONNECT_TIME = 5
SELF_ADDR = "0.0.0.0:0"

log = logging.getLogger(__name__)

handle_lock = threading.Lock()
handle_count = 0


def _peer_cert(conn_props: dict):
    der = get_param(conn_props, DriverParams.PEER_CERT)
    return x509.load_der_x509_certificate(der) if der else None


def get_handle():
    global handle_lock, handle_count
    with handle_lock:
        handle_count += 1

    return "CH%05d" % handle_count


class ConnManager(ConnMonitor):
    """SFM connection manager
    The class is responsible for maintaining state of SFM connections and pumping data through them
    """

    def __init__(self, local_endpoint: Endpoint, identity_resolver: CellIdentityResolver = None):
        self.local_endpoint = local_endpoint
        self.identity_resolver = identity_resolver if identity_resolver else CellIdentityResolver(local_endpoint.name)

        # Active connectors
        self.connectors: Dict[str, ConnectorInfo] = {}

        # A dict of SFM connections, key is connection name
        self.sfm_conns: Dict[str, SfmConnection] = {}

        # A dict of SfmEndpoint for finding endpoint by name
        self.sfm_endpoints: Dict[str, SfmEndpoint] = {}

        # A list of Endpoint monitors
        self.monitors: List[EndpointMonitor] = []
        self.endpoint_notifications: Dict[str, deque[tuple[Endpoint, EndpointState]]] = {}

        # App/receiver mapping
        self.receivers: Dict[int, MessageReceiver] = {}

        self.started = False
        self.stopped = False
        self.conn_mgr_executor = ThreadPoolExecutor(CONN_THREAD_POOL_SIZE, "conn_mgr")
        self.frame_mgr_executor = ThreadPoolExecutor(FRAME_THREAD_POOL_SIZE, "frame_mgr")
        self.lock = threading.Lock()
        self.null_conn = NullConnection()
        stats = StatsPoolManager.get_pool("sfm_send_frame")
        if not stats:
            stats = StatsPoolManager.add_time_hist_pool(
                "sfm_send_frame", "SFM send_frame time in secs", scope=local_endpoint.name
            )
        self.send_frame_stats = stats
        self.heartbeat_monitor = HeartbeatMonitor(self.sfm_conns)

    def add_connector(self, driver: Driver, params: dict, mode: Mode) -> str:

        # Validate parameters
        capabilities = driver.capabilities()
        support_ssl = capabilities.get(DriverCap.SUPPORT_SSL, False)

        if ssl_required(params) and not support_ssl:
            scheme = params.get(DriverParams.SCHEME.value, "Unknown")
            raise CommError(
                CommError.BAD_CONFIG,
                f"Connector with scheme {scheme} requires SSL but " f"driver {driver.get_name()} doesn't support it",
            )

        handle = get_handle()
        connector = ConnectorInfo(handle, driver, params, mode, 0, 0, False, threading.Event())
        driver.register_conn_monitor(self)
        with self.lock:
            if self.stopped:
                raise CommError(CommError.CLOSED, "Connection manager is stopped")
            self.connectors[handle] = connector

        log.debug(f"Connector {connector} is created")

        if self.started:
            self.start_connector(connector)

        return handle

    def remove_connector(self, handle: str):
        with self.lock:
            connector = self.connectors.pop(handle, None)
        if connector:
            connector.stopped.set()
            completion = connector.driver.shutdown()
            if isinstance(completion, Future):
                completion.result()
            elif isinstance(completion, threading.Event):
                completion.wait()
            log.debug(f"Connector {connector} is removed")
        else:
            log.error(f"Unknown connector handle: {handle}")

    def start(self):
        with self.lock:
            for handle in sorted(self.connectors.keys()):
                connector = self.connectors[handle]
                if not connector.started:
                    self.start_connector(connector)

        self.heartbeat_monitor.start()

        self.started = True

    def stop(self):

        self.heartbeat_monitor.stop()

        with self.lock:
            self.stopped = True
            connectors = list(self.connectors.values())
        completions = []
        first_error = None
        for connector in connectors:
            connector.stopped.set()
            try:
                completion = connector.driver.shutdown()
            except Exception as ex:
                if first_error is None:
                    first_error = ex
                continue
            if isinstance(completion, (Future, threading.Event)):
                completions.append(completion)

        # Request cancellation from every driver before waiting for any one.
        for completion in completions:
            try:
                if isinstance(completion, Future):
                    completion.result()
                else:
                    completion.wait()
            except Exception as ex:
                if first_error is None:
                    first_error = ex

        for executor in (self.conn_mgr_executor, self.frame_mgr_executor):
            try:
                executor.shutdown(True)
            except Exception as ex:
                if first_error is None:
                    first_error = ex

        if first_error is not None:
            raise first_error

    def find_endpoint(self, name: str) -> Optional[Endpoint]:

        sfm_endpoint = self.sfm_endpoints.get(name)
        if not sfm_endpoint:
            log.debug(f"Endpoint {name} doesn't exist")
            return None

        return sfm_endpoint.endpoint

    def remove_endpoint(self, name: str):

        sfm_endpoint = self.sfm_endpoints.get(name)
        if not sfm_endpoint:
            log.debug(f"Endpoint {name} doesn't exist or already removed")
            return

        for sfm_conn in sfm_endpoint.connections:
            sfm_conn.conn.close()

        self.sfm_endpoints.pop(name)
        log.debug(f"Endpoint {name} is removed")

    def get_connections(self, name: str) -> Optional[List[SfmConnection]]:

        sfm_endpoint = self.sfm_endpoints.get(name)
        if not sfm_endpoint:
            log.debug("Endpoint {name} doesn't exist")
            return None

        return sfm_endpoint.connections

    def has_connection_on_connector(self, name: str, handle: str) -> bool:
        route = self.sfm_endpoints.get(name)
        return bool(route and route.endpoint.state == EndpointState.READY and route.get_connection_on_connector(handle))

    def send_message(
        self,
        endpoint: Endpoint,
        app_id: int,
        headers: Optional[dict],
        payload: BytesAlike,
        *,
        connector_handle: Optional[str] = None,
        target_peer=None,
        require_passive_mtls: bool = False,
    ):
        """Send a message to endpoint for app

        The message is asynchronous, no response is expected.

        Args:
            endpoint: An endpoint to send the message to
            app_id: Application ID
            headers: headers, optional
            payload: message payload, optional
            connector_handle: restrict delivery to this connector, when provided
            require_passive_mtls: require a connection accepted by an mTLS listener

        Raises:
            CommError: If any error happens while sending the data
        """

        # Flatten buffer list so drivers don't have to deal with it
        if isinstance(payload, list):
            flat_payload = BufferList(payload).flatten()
        else:
            flat_payload = payload

        if endpoint.name == self.local_endpoint.name:
            if target_peer is not None:
                raise CommError(CommError.CLOSED, "Authenticated peer is unavailable")
            self.send_loopback_message(endpoint, app_id, headers, flat_payload)
            return

        sfm_endpoint = self.sfm_endpoints.get(endpoint.name)
        if not sfm_endpoint:
            raise CommError(CommError.CLOSED, f"Endpoint {endpoint.name} not available, may be disconnected")

        state = sfm_endpoint.endpoint.state
        if state != EndpointState.READY:
            raise CommError(CommError.NOT_READY, f"Endpoint {endpoint.name} is not ready: {state}")

        stream_id = sfm_endpoint.next_stream_id()

        # Select the connection used for the actual send, since the routing
        # check may have raced with a disconnect or a replacement handshake.
        if connector_handle is not None:
            sfm_conn = sfm_endpoint.get_connection_on_connector(connector_handle)
            if not sfm_conn:
                raise CommError(CommError.CLOSED, f"Configured connector to {endpoint.name} is unavailable")
        else:
            sfm_conn = sfm_endpoint.get_connection(stream_id)
        if require_passive_mtls and (not sfm_conn or not is_passive_mtls_connection(sfm_conn.conn)):
            raise CommError(CommError.CLOSED, f"No passive mTLS connection to {endpoint.name} is available")
        if not sfm_conn:
            log.error("Logic error, ready endpoint has no connections")
            raise CommError(CommError.ERROR, f"Endpoint {endpoint.name} has no connection")

        if target_peer is not None:
            cert = get_param(sfm_conn.conn.get_conn_properties(), DriverParams.PEER_CERT)
            actual_peer = sha256(cert).digest() if cert else sfm_conn.conn
            if target_peer != actual_peer:
                raise CommError(CommError.CLOSED, "Authenticated peer changed")

        # TODO: If multiple connections, should retry a diff connection on errors
        start = time.perf_counter()

        sfm_conn.send_data(app_id, stream_id, headers, flat_payload)

        self.send_frame_stats.record_value(
            category=sfm_conn.conn.connector.driver.get_name(), value=time.perf_counter() - start
        )

    def register_message_receiver(self, app_id: int, receiver: MessageReceiver):
        if self.receivers.get(app_id):
            raise CommError(CommError.BAD_CONFIG, f"Receiver for app {app_id} is already registered")

        self.receivers[app_id] = receiver

    def add_endpoint_monitor(self, monitor: EndpointMonitor):
        self.monitors.append(monitor)

    # Internal methods

    def start_connector(self, connector: ConnectorInfo):
        """Start connector in a new thread"""

        if connector.started:
            return

        log.info(f"Connector {connector} is starting")

        try:
            self.conn_mgr_executor.submit(self.start_connector_task, connector)
        except RuntimeError:
            log.debug("Connector start skipped — executor already shut down")

    @staticmethod
    def start_connector_task(connector: ConnectorInfo):
        """Start connector in a new thread
        This function will loop as long as connector is not stopped
        """

        connector.started = True
        if connector.mode == Mode.ACTIVE:
            starter = connector.driver.connect
        else:
            starter = connector.driver.listen

        wait = INIT_WAIT
        quiet_reconnect = connector.params.get(DriverParams.QUIET_RECONNECT.value, False)
        while not connector.stopped.is_set():
            start_time = time.time()
            try:
                starter(connector)
            except Exception as ex:
                fail_msg = (
                    f"Connector {connector} failed with exception {type(ex).__name__}: {secure_format_exception(ex)}"
                )
                if quiet_reconnect or wait < SILENT_RECONNECT_TIME:
                    log.debug(fail_msg)
                else:
                    log.error(fail_msg)

            if connector.stopped.is_set():
                log.debug(f"Connector {connector} has stopped")
                break

            # After a long run, resetting wait
            run_time = time.time() - start_time
            if run_time > MAX_WAIT:
                log.debug(f"Driver for {connector} had a long run ({run_time} sec), resetting wait")
                wait = INIT_WAIT

            reconnect_msg = f"Retrying {connector} in {wait} seconds"
            # First few retries may happen in normal shutdown, show it as debug
            if quiet_reconnect or wait < SILENT_RECONNECT_TIME:
                log.debug(reconnect_msg)
            else:
                log.info(reconnect_msg)

            connector.stopped.wait(wait)

            # Exponential backoff
            wait *= 2
            if wait > MAX_WAIT:
                wait = MAX_WAIT

    def state_change(self, connection: Connection):
        try:
            state = connection.state
            connector = connection.connector
            if state == ConnState.CONNECTED:
                log.info(f"Connection {connection} is created: PID: {os.getpid()}")
                self.handle_new_connection(connection)
                with self.lock:
                    connector.total_conns += 1
                    connector.curr_conns += 1
            elif state == ConnState.CLOSED:
                log.info(f"Connection {connection} is closed PID: {os.getpid()}")
                self.close_connection(connection)
                with self.lock:
                    connector.curr_conns -= 1
            else:
                log.error(f"Unknown state: {state}")
        except Exception as ex:
            log.error(f"Error handling state change: {secure_format_exception(ex)}")
            log.debug(secure_format_traceback())

    def process_frame_task(self, sfm_conn: SfmConnection, frame: BytesAlike, on_done=None):

        if self.stopped:
            if on_done:
                on_done()
            return

        try:
            prefix = Prefix.from_bytes(frame)
            log.debug(f"Received frame: {prefix} on {sfm_conn.conn}")

            mv = frame if isinstance(frame, memoryview) else memoryview(frame)
            if prefix.header_len == 0:
                headers = None
            else:
                headers = msgpack.unpackb(mv[PREFIX_LEN : PREFIX_LEN + prefix.header_len])

            if prefix.type in (Types.HELLO, Types.READY):
                data = self.get_dict_payload(prefix, frame)
                version = data.get(HandshakeKeys.FLARE_PROTOCOL)
                if type(version) is not int or version != FLARE_PROTOCOL_VERSION:
                    name = data.get(HandshakeKeys.ENDPOINT_NAME)
                    log.warning(f"Rejecting endpoint {name}: incompatible FLARE protocol {version!r}")
                    sfm_conn.conn.close()
                    # Report the failed attempt without touching an existing endpoint of the same name.
                    endpoint = Endpoint(name, data)
                    endpoint.state = EndpointState.ERROR
                    self.notify_monitors(endpoint)
                    return

                if prefix.type == Types.HELLO:
                    sfm_conn.send_handshake(Types.READY)

                # Older peers send PING only while receive-idle. They cannot keep
                # our receive deadline alive during a long one-way DATA send.
                peer_interval = data.get(HandshakeKeys.HEARTBEAT_INTERVAL)
                sfm_conn.peer_heartbeat_interval = (
                    peer_interval
                    if type(peer_interval) in (int, float) and math.isfinite(peer_interval) and peer_interval > 0
                    else 0.0
                )
                self.update_endpoint(sfm_conn, data)
            elif prefix.type == Types.PING:
                sfm_conn.send_heartbeat_async(Types.PONG)
            elif prefix.type == Types.PONG:
                log.debug(f"PONG received for {sfm_conn.conn}")
                # No action is needed for PONG. The last_activity is already updated
            elif prefix.type == Types.DATA:
                if sfm_conn.sfm_endpoint is None:
                    # READY may arrive before the concurrent handshake task finishes attaching the endpoint.
                    log.debug("Ignoring DATA before endpoint attachment")
                    return
                receiver = self.receivers.get(prefix.app_id)
                if receiver:
                    if prefix.length > PREFIX_LEN + prefix.header_len:
                        wants_view = getattr(receiver, "wants_memoryview", None)
                        use_view = (
                            wants_view(headers)
                            if callable(wants_view)
                            else getattr(receiver, "accepts_memoryview", False)
                        )
                        if use_view:
                            payload = mv[PREFIX_LEN + prefix.header_len :]
                        elif getattr(sfm_conn.conn, "prefers_bytes_payload", False):
                            payload = bytes(mv[PREFIX_LEN + prefix.header_len :])
                        else:
                            payload = frame[PREFIX_LEN + prefix.header_len :]
                    else:
                        payload = None

                    message = Message(headers, payload)
                    receiver.process_message(sfm_conn.sfm_endpoint.endpoint, sfm_conn.conn, prefix.app_id, message)
                else:
                    log.debug(f"No receiver registered for App ID {prefix.app_id}, message ignored")

            else:
                log.error(f"Received unsupported frame type {prefix.type} on {sfm_conn.get_name()}")
        except RuntimeError as ex:
            if self.stopped:
                log.debug(f"Frame processing interrupted by shutdown: {secure_format_exception(ex)}")
            else:
                log.error(f"Error processing frame: {secure_format_exception(ex)}")
                log.debug(secure_format_traceback())
        except Exception as ex:
            log.error(f"Error processing frame: {secure_format_exception(ex)}")
            log.debug(secure_format_traceback())
        finally:
            if on_done:
                on_done()

    def process_frame(self, sfm_conn: SfmConnection, frame: BytesAlike, on_done=None):
        if self.stopped:
            log.debug(f"Frame received after shutdown for connection {sfm_conn.get_name()}")
            if on_done:
                on_done()
            return

        try:
            prefix = Prefix.from_bytes(frame)
        except RuntimeError:
            log.debug(f"Frame received after shutdown for connection {sfm_conn.get_name()}")
            if on_done:
                on_done()
            return
        except Exception:
            # Keep malformed-frame reporting in process_frame_task, which owns
            # the normal frame parser's exception handling.
            prefix = None

        if prefix is not None and prefix.type == Types.PING:
            if on_done:
                on_done()
            sfm_conn.send_heartbeat_async(Types.PONG)
            return
        if prefix is not None and prefix.type == Types.PONG:
            if on_done:
                on_done()
            log.debug(f"PONG received for {sfm_conn.conn}")
            return

        try:
            future = self.frame_mgr_executor.submit(self.process_frame_task, sfm_conn, frame, on_done)
        except RuntimeError:
            if on_done:
                on_done()
            log.debug(f"Frame received after shutdown for connection {sfm_conn.get_name()}")
            return
        except BaseException:
            if on_done:
                on_done()
            raise

        if on_done:
            future.add_done_callback(lambda _fut: on_done())

    def update_endpoint(self, sfm_conn: SfmConnection, data: dict):

        endpoint_name = data.pop(HandshakeKeys.ENDPOINT_NAME)
        if not endpoint_name:
            raise CommError(CommError.BAD_DATA, f"Handshake without endpoint name for connection {sfm_conn.get_name()}")

        endpoint_name = FQCN.normalize(endpoint_name)
        err = FQCN.validate(endpoint_name)
        if err:
            sfm_conn.conn.close()
            raise CommError(
                CommError.BAD_DATA,
                f"Invalid endpoint name '{endpoint_name}' for connection {sfm_conn.get_name()}: {err}",
            )

        if endpoint_name == self.local_endpoint.name:
            raise CommError(
                CommError.BAD_DATA, f"Duplicate endpoint name {endpoint_name} for connection {sfm_conn.get_name()}"
            )

        conn_props = sfm_conn.conn.get_conn_properties()
        # Both sides of an mTLS connection must bind the claimed endpoint to
        # the authenticated peer certificate, including active gRPC connections.
        if is_mtls_connection(sfm_conn.conn.connector.params):
            peer_cn = get_param(conn_props, DriverParams.PEER_CN)
            if not peer_cn or peer_cn == "N/A":
                sfm_conn.conn.close()
                raise CommError(CommError.BAD_DATA, f"mTLS peer identity is unavailable for {sfm_conn.get_name()}")
            if (
                is_valid_admin_client_name(endpoint_name)
                and sfm_conn.conn.connector.mode == Mode.PASSIVE
                and not is_admin_listener(sfm_conn.conn.connector.params)
            ):
                sfm_conn.conn.close()
                raise CommError(
                    CommError.BAD_DATA,
                    f"Admin endpoint '{endpoint_name}' can only connect through an admin listener",
                )
            try:
                self.identity_resolver.require_match(
                    endpoint_name,
                    peer_cn,
                    f"connection {sfm_conn.get_name()}",
                    peer_cert=_peer_cert(conn_props),
                )
            except ValueError as ex:
                sfm_conn.conn.close()
                raise CommError(CommError.BAD_DATA, str(ex))

        endpoint = Endpoint(endpoint_name, data)
        endpoint.state = EndpointState.READY
        if conn_props:
            endpoint.conn_props.update(conn_props)

        with self.lock:
            if sfm_conn.conn.state is ConnState.CLOSED:
                return

            sfm_endpoint = self.sfm_endpoints.get(endpoint_name)
            if sfm_endpoint is None:
                sfm_endpoint = SfmEndpoint(endpoint)

            evicted = sfm_endpoint.add_connection(sfm_conn)
            sfm_endpoint.endpoint = endpoint
            sfm_conn.sfm_endpoint = sfm_endpoint
            sfm_conn.conn.handshake_complete = True
            self.sfm_endpoints[endpoint_name] = sfm_endpoint

        try:
            # A driver may report CLOSED synchronously from close().
            for old_conn in evicted:
                old_conn.conn.close()
        finally:
            # A goodbye can remove the Cell route before the old transport reports
            # DISCONNECTED. Republish the route if this handshake is still current.
            with self.lock:
                ready = self.find_endpoint(endpoint_name) is endpoint and endpoint.state is EndpointState.READY
                drain = ready and self.queue_endpoint_notification(endpoint)
            if drain:
                self.drain_endpoint_notifications(endpoint_name)

    def queue_endpoint_notification(self, endpoint: Endpoint) -> bool:
        """Queue under self.lock and return whether the caller owns delivery for this peer."""
        if not self.monitors:
            return False

        event = (endpoint, endpoint.state)
        pending = self.endpoint_notifications.get(endpoint.name)
        if pending is not None:
            pending.append(event)
            return False

        self.endpoint_notifications[endpoint.name] = deque([event])
        return True

    def drain_endpoint_notifications(self, name: str):
        while True:
            with self.lock:
                pending = self.endpoint_notifications[name]
                if not pending:
                    del self.endpoint_notifications[name]
                    return

                endpoint, state = pending.popleft()
                if state is EndpointState.READY and (
                    endpoint.state is not EndpointState.READY or self.find_endpoint(name) is not endpoint
                ):
                    continue

            # Keep ownership until callbacks finish so a later disconnect cannot
            # overtake this event. Callbacks may reenter the manager and queue work.
            self.notify_monitors(endpoint)

    def notify_monitors(self, endpoint: Endpoint):

        if not self.monitors:
            log.debug("No endpoint monitor registered")
            return

        for monitor in self.monitors:
            try:
                monitor.state_change(endpoint)
            except Exception as ex:
                log.error(f"Error notifying endpoint monitor for {endpoint.name}: {secure_format_exception(ex)}")
                log.debug(secure_format_traceback())

    @staticmethod
    def get_dict_payload(prefix, frame):
        mv = frame if isinstance(frame, memoryview) else memoryview(frame)
        return msgpack.unpackb(mv[(PREFIX_LEN + prefix.header_len) :])

    def handle_new_connection(self, connection: Connection):

        sfm_conn = SfmConnection(connection, self.local_endpoint, heartbeat_interval=self.heartbeat_monitor.interval)
        with self.lock:
            self.sfm_conns[sfm_conn.get_name()] = sfm_conn

        connection.register_frame_receiver(SfmFrameReceiver(self, sfm_conn))

        if connection.connector.mode == Mode.ACTIVE:
            sfm_conn.send_handshake(Types.HELLO)

    def close_connection(self, connection: Connection):

        with self.lock:
            name = connection.name
            if name not in self.sfm_conns:
                log.debug(f"Connection {name} has closed with no endpoint assigned")
                return

            sfm_conn = self.sfm_conns.pop(name)
            sfm_endpoint = sfm_conn.sfm_endpoint
            if sfm_endpoint is None:
                log.debug(f"Connection {name} is closed before SFM handshake")
                return

            endpoint = sfm_endpoint.endpoint
            old_state = endpoint.state
            sfm_endpoint.remove_connection(sfm_conn)

            state = EndpointState.READY if sfm_endpoint.connections else EndpointState.DISCONNECTED
            endpoint.state = state
            drain = old_state != state and self.queue_endpoint_notification(endpoint)

        if drain:
            self.drain_endpoint_notifications(endpoint.name)

    def send_loopback_message(self, endpoint: Endpoint, app_id: int, headers: Optional[dict], payload: BytesAlike):
        """Send message to itself"""

        if self.stopped:
            return

        # Call receiver in a different thread to avoid deadlock
        try:
            self.frame_mgr_executor.submit(self.loopback_message_task, endpoint, app_id, headers, payload)
        except RuntimeError as e:
            log.debug(f"Loopback submit skipped: {e}")

    def loopback_message_task(self, endpoint: Endpoint, app_id: int, headers: Optional[dict], payload: BytesAlike):

        receiver = self.receivers.get(app_id)
        if not receiver:
            log.debug(f"No receiver registered for App ID {app_id}, loopback message ignored")
            return

        try:
            receiver.process_message(endpoint, self.null_conn, app_id, Message(headers, payload))
        except Exception as ex:
            log.error(f"Loopback message error: {secure_format_exception(ex)}")


class SfmFrameReceiver(FrameReceiver):
    def __init__(self, conn_manager: ConnManager, conn: SfmConnection):
        self.conn_manager = conn_manager
        self.conn = conn

    def process_frame(self, frame: BytesAlike):
        self.process_frame_with_release(frame, None)

    def process_frame_with_release(self, frame: BytesAlike, release):
        try:
            self.conn.record_receive_activity()
            self.conn_manager.process_frame(self.conn, frame, on_done=release)
        except Exception as ex:
            if release:
                release()
            log.error(f"Error processing frame: {secure_format_exception(ex)}")
            log.debug(secure_format_traceback())
        except BaseException:
            if release:
                release()
            raise

    def on_receive_progress(self):
        self.conn.record_receive_activity()


class NullConnection(Connection):
    """A mock connection used for loopback messages"""

    def __init__(self):
        connector = ConnectorInfo("Null", None, {}, Mode.ACTIVE, 0, 0, False, threading.Event())
        super().__init__(connector)

    def get_conn_properties(self) -> dict:
        return {DriverParams.LOCAL_ADDR.value: SELF_ADDR, DriverParams.PEER_ADDR.value: SELF_ADDR}

    def close(self):
        pass

    def send_frame(self, frame: BytesAlike):
        raise CommError(CommError.NOT_SUPPORTED, "Can't send data on Null connection")
