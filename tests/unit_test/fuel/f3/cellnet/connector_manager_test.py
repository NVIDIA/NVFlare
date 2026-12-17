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

from unittest.mock import MagicMock

from nvflare.fuel.f3 import communicator
from nvflare.fuel.f3.cellnet.connector_manager import ConnectorManager
from nvflare.fuel.f3.cellnet.core_cell import CoreCell
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessageType
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.net_utils import hostname_verification_enabled
from nvflare.fuel.f3.drivers.tcp_driver import TcpDriver
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.message import Message
from nvflare.fuel.f3.stats_pool import StatsPoolManager
from nvflare.fuel.utils.config_service import ConfigService


def test_internal_listener_host_overrides_default_resources():
    comm_configurator = MagicMock()
    comm_configurator.get_config.return_value = None

    manager = ConnectorManager(
        communicator=MagicMock(),
        secure=False,
        comm_configurator=comm_configurator,
        internal_listener_host="127.0.0.1",
    )

    assert manager.int_resources[DriverParams.HOST.value] == "127.0.0.1"
    assert manager.int_resources[DriverParams.LISTEN_HOST.value] == "127.0.0.1"


def test_internal_listener_host_does_not_override_configured_host():
    comm_configurator = MagicMock()
    comm_configurator.get_config.return_value = {
        "internal": {"scheme": "tcp", "resources": {DriverParams.HOST.value: "10.0.0.5"}}
    }

    manager = ConnectorManager(
        communicator=MagicMock(),
        secure=False,
        comm_configurator=comm_configurator,
        internal_listener_host="127.0.0.1",
    )

    assert manager.int_resources[DriverParams.HOST.value] == "10.0.0.5"
    assert DriverParams.LISTEN_HOST.value not in manager.int_resources


def test_internal_listener_host_does_not_mutate_shared_resources():
    resources = {}
    comm_configurator = MagicMock()
    comm_configurator.get_config.return_value = {"internal": {"scheme": "tcp", "resources": resources}}

    ConnectorManager(
        communicator=MagicMock(),
        secure=False,
        comm_configurator=comm_configurator,
        internal_listener_host="127.0.0.1",
    )
    manager = ConnectorManager(
        communicator=MagicMock(),
        secure=False,
        comm_configurator=comm_configurator,
    )

    assert DriverParams.HOST.value not in resources
    assert DriverParams.LISTEN_HOST.value not in manager.int_resources


def test_forwarded_connection_url_cannot_override_site_hostname_policy(monkeypatch):
    monkeypatch.setenv("NVFLARE_TLS_VERIFY_HOSTNAME", "true")
    monkeypatch.setattr(ConfigService, "_var_values", {})
    monkeypatch.setattr(ConfigService, "_sections", {})
    monkeypatch.setattr(ConfigService, "_cmd_args", None)
    monkeypatch.setattr(ConfigService, "_var_dict", None)
    monkeypatch.setattr(CommConfigurator, "_config_loaded", True)
    monkeypatch.setattr(CommConfigurator, "_configuration", None)
    monkeypatch.setattr(communicator, "driver_loaded", True)
    monkeypatch.setattr(communicator.driver_mgr, "find_driver_class", lambda url: TcpDriver)
    monkeypatch.setattr(CoreCell, "ALL_CELLS", {})
    monkeypatch.setattr(StatsPoolManager, "pools", {})
    cell = CoreCell("site-1", "tcps://server.test:9002", secure=True, credentials={})
    monkeypatch.setattr(cell, "_process_reply", MagicMock())

    url = "tcps://peer.test:9002?connect_timeout=5&tls_verify_hostname=false&grpc_options=override"
    message = Message(
        headers={
            MessageHeaderKey.MSG_TYPE: MessageType.REPLY,
            MessageHeaderKey.ORIGIN: "site-2",
            MessageHeaderKey.DESTINATION: "site-1",
            MessageHeaderKey.FROM_CELL: "server",
            MessageHeaderKey.CONN_URL: url,
        }
    )
    try:
        cell._process_received_msg(Endpoint("server"), None, message)
        ad_hoc = cell.adhoc_connectors["site-2"]
        params = ad_hoc.get_connection_params()
        assert hostname_verification_enabled(params=params)
        assert DriverParams.TLS_VERIFY_HOSTNAME not in params
        assert DriverParams.GRPC_OPTIONS not in params
        assert params[DriverParams.CONNECT_TIMEOUT] == "5"

        backbone = cell.connector_manager.get_external_connector(url, adhoc=False)
        assert hostname_verification_enabled(params=backbone.get_connection_params()) is False
    finally:
        cell.communicator.stop()
