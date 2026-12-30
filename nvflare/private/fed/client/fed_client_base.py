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

import threading
import time
from pathlib import Path
from typing import List, Optional

from nvflare.apis.filter import Filter
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import ConnPropKey, FLContextKey, SecureTrainConst, ServerCommandKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import FLCommunicationError
from nvflare.apis.shareable import ReservedHeaderKey, Shareable
from nvflare.apis.signal import Signal
from nvflare.fuel.data_event.utils import get_scope_property, set_scope_property
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.net_agent import NetAgent
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.mpm import MainProcessMonitor as mpm
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.security.logging import secure_format_exception

from .client_status import ClientStatus
from .communicator import Communicator
from .upgrade import DEFAULT_UPGRADE_PROBE_INTERVAL, wait_for_server


class FederatedClientBase:
    """The client-side base implementation of federated learning.

    This class provide the tools function which will be used in both FedClient and FedClientLite.
    """

    def __init__(
        self,
        client_name,
        client_args,
        secure_train,
        server_args=None,
        retry_timeout=30,
        client_state_processors: Optional[List[Filter]] = None,
        handlers: Optional[List[FLComponent]] = None,
        compression=None,
        args=None,
        components=None,
        cell: Cell = None,
    ):
        """To init FederatedClientBase.

        Args:
            client_name: client name
            client_args: client config args
            secure_train: True/False to indicate secure train
            server_args: server config args
            retry_timeout: retry timeout
            client_state_processors: client state processor filters
            handlers: handlers
            compression: communication compression algorithm
            cell: CellNet communicator
        """
        self.logger = get_obj_logger(self)

        self.client_name = client_name
        self.token = None
        self.token_signature = None
        self.ssid = None
        self.client_args = client_args
        self.servers = server_args
        self.cell = cell
        self.net_agent = None
        self.args = args
        self.engine_create_timeout = client_args.get("engine_create_timeout", 30.0)
        self.cell_check_frequency = client_args.get("cell_check_frequency", 0.005)
        client_args["client_name"] = client_name

        self.communicator = Communicator(
            client_config=client_args,
            secure_train=secure_train,
            client_state_processors=client_state_processors,
            compression=compression,
            cell=cell,
            client_register_interval=client_args.get("client_register_interval", 2.0),
            timeout=client_args.get("communication_timeout", 300.0),
            maint_msg_timeout=client_args.get("maint_msg_timeout", 30.0),
        )
        self._shutdown_lock = threading.Lock()
        self._log_upload_lock = threading.Lock()

        self.secure_train = secure_train
        self.handlers = handlers
        self.components = components

        self.heartbeat_done = False
        self.fl_ctx = FLContext()
        self.platform = None
        self.abort_signal = Signal()
        self.engine = None
        self.client_runner = None

        self.status = ClientStatus.NOT_STARTED
        self.remote_tasks = None

        self.sp_established = False

    def connect_to_server(self, project_name, target, scheme="grpc"):
        """Establish the connection to the FL Server using the configured target.

        Args:
            project_name: the project name (key into self.servers)
            target: the host:port of the server
            scheme: communication scheme (grpc, tcp, etc.)
        """
        host_name = target.split(":")[0]
        set_scope_property(scope_name=self.client_name, value=host_name, key=FLContextKey.SERVER_HOST_NAME)

        self.servers[project_name]["target"] = target
        # Mark established BEFORE _create_cell so client_train.py can proceed
        # to create the ClientEngine; _create_cell then blocks until that
        # engine is set on this client. Failures in _create_cell are surfaced
        # via the connect_error / connect_thread.is_alive() guards in
        # client_train.py's wait loop and via the engine setup path.
        self.sp_established = True

        scheme_location = scheme + "://" + target
        if self.cell:
            self.cell.change_server_root(scheme_location)
        else:
            self._create_cell(target, scheme)

        self.logger.info(f"Connected to server: {scheme_location}")

    def _create_cell(self, location, scheme):
        """Create my cell.

        Args:
            location: the location of the Server
            scheme: communication protocol (grpc, http, tcp, etc).

        Returns: None

        Note that the client can be connected to the server either directly or via bridge nodes.
        The client's FQCN is different, depending on how the connection is made.

        """
        # Determine the CP's fqcn
        root_url = scheme + "://" + location
        root_conn_security = self.client_args.get(ConnPropKey.CONNECTION_SECURITY)

        relay_conn_props = get_scope_property(self.client_name, ConnPropKey.RELAY_CONN_PROPS, {})
        self.logger.debug(f"got {ConnPropKey.RELAY_CONN_PROPS}: {relay_conn_props}")

        relay_fqcn = relay_conn_props.get(ConnPropKey.FQCN)
        if relay_fqcn:
            root_url = None  # do not connect to server if relay is used

        cp_conn_props = get_scope_property(self.client_name, ConnPropKey.CP_CONN_PROPS)
        cp_fqcn = cp_conn_props.get(ConnPropKey.FQCN)
        client_auth_identity = cp_conn_props.get(ConnPropKey.AUTH_IDENTITY, self.client_name)
        auth_identity_map = {cp_fqcn: client_auth_identity}
        relay_identity = relay_conn_props.get(ConnPropKey.AUTH_IDENTITY, relay_conn_props.get(ConnPropKey.IDENTITY))
        if relay_fqcn and relay_identity:
            auth_identity_map[relay_fqcn] = relay_identity

        root_conn_props = get_scope_property(self.client_name, ConnPropKey.ROOT_CONN_PROPS, {})
        root_identity = root_conn_props.get(ConnPropKey.AUTH_IDENTITY, root_conn_props.get(ConnPropKey.IDENTITY))
        if root_identity:
            auth_identity_map[FQCN.ROOT_SERVER] = root_identity

        configured_identity_map = self.client_args.get(ConnPropKey.AUTH_IDENTITY_MAP)
        if configured_identity_map:
            auth_identity_map.update(configured_identity_map)

        parent_resources = None
        if self.args.job_id:
            # I am CJ
            me = "CJ"
            my_fqcn = FQCN.join([cp_fqcn, self.args.job_id])
            parent_url = cp_conn_props.get(ConnPropKey.URL)
            parent_conn_sec = cp_conn_props.get(ConnPropKey.CONNECTION_SECURITY)
            create_internal_listener = False
            # Task workers join the job cell with the job's own credential, scoped to this cell and its
            # descendants, so cells under it authenticate as the job, not as their own leaf name.
            auth_identity_map[my_fqcn] = client_auth_identity
            if parent_conn_sec:
                parent_resources = {DriverParams.CONNECTION_SECURITY.value: parent_conn_sec}
        else:
            # I am CP
            me = "CP"
            my_fqcn = cp_fqcn
            parent_url = relay_conn_props.get(ConnPropKey.URL)
            create_internal_listener = True
            relay_conn_security = relay_conn_props.get(ConnPropKey.CONNECTION_SECURITY)
            if relay_conn_security:
                parent_resources = {DriverParams.CONNECTION_SECURITY.value: relay_conn_security}

        if self.secure_train:
            root_cert = self.client_args[SecureTrainConst.SSL_ROOT_CERT]
            ssl_cert = self.client_args[SecureTrainConst.SSL_CERT]
            private_key = self.client_args[SecureTrainConst.PRIVATE_KEY]

            credentials = {
                DriverParams.CA_CERT.value: root_cert,
                DriverParams.CLIENT_CERT.value: ssl_cert,
                DriverParams.CLIENT_KEY.value: private_key,
            }
            if self.args.job_id:
                # the CJ's ssl_cert is its job credential; pin the server-role credential to it
                # too: otherwise, on listener-enabled sites, the site's server cert gets
                # back-filled from the startup kit and message crypto prefers it over CLIENT_CERT
                credentials[DriverParams.SERVER_CERT.value] = ssl_cert
                credentials[DriverParams.SERVER_KEY.value] = private_key
        else:
            credentials = {}

        if root_conn_security:
            # this is the default conn sec
            credentials[DriverParams.CONNECTION_SECURITY.value] = root_conn_security

        self.logger.debug(f"{me=}: {my_fqcn=} {root_url=} {parent_url=}")
        if not self.args.job_id:
            wait_for_server(
                fqcn=my_fqcn,
                peer_fqcn=relay_fqcn or FQCN.ROOT_SERVER,
                url=parent_url or root_url,
                secure=self.secure_train,
                credentials=credentials,
                resources=parent_resources,
                identity_map=auth_identity_map,
                abort_signal=self.abort_signal,
                retry_interval=self.client_args.get("upgrade_probe_interval", DEFAULT_UPGRADE_PROBE_INTERVAL),
            )

        self.cell = Cell(
            fqcn=my_fqcn,
            root_url=root_url,
            secure=self.secure_train,
            credentials=credentials,
            create_internal_listener=create_internal_listener,
            parent_url=parent_url,
            parent_resources=parent_resources,
            auth_identity=client_auth_identity,
            auth_identity_map=auth_identity_map,
        )
        self.cell.start()
        self.communicator.set_cell(self.cell)
        self.net_agent = NetAgent(self.cell)
        mpm.add_cleanup_cb(self.net_agent.close)
        mpm.add_cleanup_cb(self.cell.stop)

        if self.args.job_id:
            start = time.time()
            self.logger.info("Wait for client_runner to be created.")
            while not self.client_runner:
                if time.time() - start > self.engine_create_timeout:
                    raise RuntimeError(f"Failed get client_runner after {self.engine_create_timeout} seconds")
                time.sleep(self.cell_check_frequency)
            self.logger.info(f"Got client_runner after {time.time() - start} seconds")
            self.client_runner.engine.cell = self.cell
            self.client_runner.set_cell(self.cell)
        else:
            start = time.time()
            self.logger.info("Wait for engine to be created.")
            while not self.engine:
                if time.time() - start > self.engine_create_timeout:
                    raise RuntimeError(f"Failed to get engine after {time.time() - start} seconds")
                time.sleep(self.cell_check_frequency)
            self.logger.info(f"Got engine after {time.time() - start} seconds")
            self.engine.cell = self.cell
            self.engine.admin_agent.register_cell_cb()

    def client_register(self, project_name, fl_ctx: FLContext):
        """Register the client to the FL server.

        Args:
            project_name: FL study project name.
            fl_ctx: FLContext

        """
        if not self.token:
            try:
                self.token, self.token_signature, self.ssid = self.communicator.client_registration(
                    self.client_name, project_name, fl_ctx
                )

                if self.token is not None:
                    self.fl_ctx.set_prop(FLContextKey.CLIENT_NAME, self.client_name, private=False)
                    self.logger.info(
                        "Successfully registered client:{} for project {}.".format(self.client_name, project_name)
                    )

            except FLCommunicationError:
                self.communicator.heartbeat_done = True

    def fetch_execute_task(self, project_name, fl_ctx: FLContext, timeout=None):
        """Fetch a task from the server.

        Args:
            project_name: FL study project name
            fl_ctx: FLContext
            timeout: timeout for the getTask message sent tp server

        Returns:
            A CurrentTask message from server
        """
        try:
            self.logger.debug("Starting to fetch execute task.")
            task = self.communicator.pull_task(project_name, self.token, self.ssid, fl_ctx, timeout=timeout)

            return task
        except FLCommunicationError as e:
            self.logger.info(secure_format_exception(e))

    def push_execute_result(self, project_name, shareable: Shareable, fl_ctx: FLContext, timeout=None):
        """Submit execution results of a task to server.

        Args:
            project_name: FL study project name
            shareable: Shareable object
            fl_ctx: FLContext
            timeout: how long to wait for reply from server

        Returns:
            A FederatedSummary message from the server.
        """
        try:
            self.logger.info("Starting to push execute result.")
            execute_task_name = shareable.get_header(ReservedHeaderKey.TASK_NAME)
            if not execute_task_name:
                execute_task_name = fl_ctx.get_prop(FLContextKey.TASK_NAME)

            return_code = self.communicator.submit_update(
                project_name,
                self.token,
                self.ssid,
                fl_ctx,
                self.client_name,
                shareable,
                execute_task_name,
                timeout=timeout,
            )

            return return_code
        except FLCommunicationError as e:
            self.logger.info(secure_format_exception(e))

    def send_heartbeat(self, project_name, interval):
        try:
            if self.token:
                start = time.time()
                while not self.engine:
                    time.sleep(1.0)
                    if time.time() - start > 60.0:
                        raise RuntimeError("No engine created. Failed to start the heartbeat process.")
                self.communicator.send_heartbeat(
                    self.servers, project_name, self.token, self.ssid, self.client_name, self.engine, interval
                )
        except FLCommunicationError:
            self.communicator.heartbeat_done = True

    def quit_remote(self, project_name, fl_ctx: FLContext):
        """Sending the last message to the server before leaving.

        Args:
            fl_ctx: FLContext

        Returns: N/A

        """
        return self.communicator.quit_remote(self.servers, project_name, self.token, self.ssid, fl_ctx)

    def _get_project_name(self):
        """Get name of the project that the site is part of.

        Returns:

        """
        s = tuple(self.servers)  # self.servers is a dict of project_name => server config
        return s[0]

    def heartbeat(self, interval):
        """Sends a heartbeat from the client to the server."""
        return self.send_heartbeat(self._get_project_name(), interval)

    def pull_task(self, fl_ctx: FLContext, timeout=None):
        """Fetch remote models and update the local client's session."""
        result = self.fetch_execute_task(self._get_project_name(), fl_ctx, timeout)
        if result:
            shareable = result.payload
            return True, shareable.get_header(ServerCommandKey.TASK_NAME), shareable
        else:
            return False, None, None

    def push_results(self, shareable: Shareable, fl_ctx: FLContext, timeout=None):
        """Push the local model to multiple servers."""
        return self.push_execute_result(self._get_project_name(), shareable, fl_ctx, timeout)

    def register(self, fl_ctx: FLContext):
        """Register the client with the server."""
        return self.client_register(self._get_project_name(), fl_ctx)

    def run_heartbeat(self, interval):
        """Periodically runs the heartbeat."""
        try:
            self.heartbeat(interval)
        except:
            self.logger.error("Failed to start run_heartbeat.")

    def start_heartbeat(self, interval=30):
        heartbeat_thread = threading.Thread(target=self.run_heartbeat, args=[interval])
        heartbeat_thread.daemon = True
        heartbeat_thread.start()

    def logout_client(self, fl_ctx: FLContext):
        """Logout the client from the server.

        Args:
            fl_ctx: FLContext

        Returns: N/A

        """
        return self.quit_remote(self._get_project_name(), fl_ctx)

    def set_client_engine(self, engine):
        self.engine = engine

    def set_client_runner(self, client_runner):
        self.client_runner = client_runner

    def stop_cell(self):
        """Stop the cell communication"""
        if self.communicator.cell:
            self.communicator.cell.stop()

    def send_request_before_shutdown(self, **kwargs):
        """Send an authenticated request unless client shutdown has started."""
        with self._shutdown_lock:
            if self.communicator.heartbeat_done:
                return None
            return self.cell.send_request(**kwargs)

    def upload_log_before_shutdown(self, upload, *args):
        """Keep logout behind a pending upload without delaying other jobs' outcome reports."""
        with self._log_upload_lock:
            if not self.communicator.heartbeat_done:
                upload(*args)

    def close(self, shutdown_marker: Optional[str] = None):
        """Drain authenticated sends, signal shutdown or restart, then log out."""
        with self._log_upload_lock, self._shutdown_lock:
            # The supervisor allows five seconds from seeing the marker. Keep the
            # log request and abort waits outside that window, but still guard Quit.
            if shutdown_marker:
                Path(shutdown_marker).touch()
            self.communicator.heartbeat_done = True
            self.terminate()

            if self.engine:
                fl_ctx = self.engine.new_context()
            else:
                fl_ctx = FLContext()
            self.logout_client(fl_ctx)
            self.logger.info(f"Logout client: {self.client_name} from server.")

        return 0

    def terminate(self):
        """Terminating the local client session."""
        self.logger.info(f"Shutting down client run: {self.client_name}")
