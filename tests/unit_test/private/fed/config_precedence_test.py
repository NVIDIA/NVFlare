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

import json
from argparse import Namespace
from unittest.mock import patch

import pytest

from nvflare.apis.fl_constant import ConfigVarName, ConnectionSecurity, ConnPropKey, SystemConfigs
from nvflare.apis.workspace import Workspace
from nvflare.fuel.data_event.data_bus import DataBus
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.sfm.heartbeat_monitor import HeartbeatMonitor
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.private.fed.app import fl_conf
from nvflare.private.fed.app.relay import relay
from nvflare.private.fed.client.client_json_config import ClientJsonConfigurator
from nvflare.private.fed.server.server_json_config import ServerJsonConfigurator

SUPPORT = "tests.unit_test.private.fed.config_precedence_test_utils"


@pytest.fixture(autouse=True)
def isolate_configuration(monkeypatch):
    for name, value in (
        ("_sections", {}),
        ("_config_path", []),
        ("_cmd_args", None),
        ("_var_dict", None),
        ("_var_values", {}),
    ):
        monkeypatch.setattr(ConfigService, name, value)
    monkeypatch.setattr(CommConfigurator, "_config_loaded", False)
    monkeypatch.setattr(CommConfigurator, "_configuration", None)
    monkeypatch.setattr(DataBus(), "data_store", {})
    monkeypatch.setenv("NVFLARE_HEARTBEAT_INTERVAL", "31")
    monkeypatch.delenv("NVFLARE_TASK_CHECK_TIMEOUT", raising=False)
    monkeypatch.delenv("NVFLARE_DEAD_CLIENT_GRACE_PERIOD", raising=False)


def workspace(tmp_path, server):
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    return Workspace(str(tmp_path), site_name="server" if server else "site-1")


@pytest.mark.parametrize("server", [False, True])
@pytest.mark.parametrize("site_comm", [None, "json", "json.default"])
@pytest.mark.parametrize("override", [False, True])
def test_site_settings_are_ready_before_component_construction(tmp_path, monkeypatch, server, site_comm, override):
    ws = workspace(tmp_path, server)
    startup = tmp_path / "startup"
    local = tmp_path / "local"
    startup_name = "fed_server.json" if server else "fed_client.json"
    startup_data = {"origin": "startup", "servers": [{"service": {"scheme": "grpc", "target": "server:8002"}}]}
    if not server:
        startup_data["client"] = {"name": "site-1"}
    (startup / startup_name).write_text(json.dumps(startup_data))
    (startup / "comm_config.json.default").write_text('{"heartbeat_interval": 19}')
    (local / "resources.json.default").write_text(
        json.dumps({"origin": "site", "components": [{"id": "reader", "path": SUPPORT + ".CommunicationReader"}]})
    )
    site_data = {"heartbeat_interval": 25}
    if site_comm:
        (local / ("comm_config." + site_comm)).write_text(json.dumps(site_data))
    job_app = tmp_path / "job-abc" / "app" / "custom"
    job_app.mkdir(parents=True)
    for name in ("resources.json", startup_name, "comm_config.json"):
        (job_app / name).write_text('{"origin": "job", "heartbeat_interval": 17}')
    monkeypatch.chdir(tmp_path)
    # A read made before startup must not prevent the registered override from taking effect.
    ConfigService.get_int_var("heartbeat_interval", default=60)
    kv_list = ["uid=site-1"] + (["heartbeat_interval=42"] if override else [])
    config_type = fl_conf.FLServerStarterConfiger if server else fl_conf.FLClientStarterConfiger
    with patch.object(fl_conf, "ServerDeployer"), patch.object(fl_conf, "BaseClientDeployer"):
        config = config_type(ws, Namespace(workspace=str(tmp_path), job_id=None), kv_list=kv_list)
        config.configure()

    expected = 42 if override else 25 if site_comm else 31
    assert config.components["reader"].value == expected
    assert HeartbeatMonitor({}).interval == expected  # Construction does not start this thread.
    assert ConfigService.get_section(SystemConfigs.STARTUP_CONF)["origin"] == "startup"
    assert ConfigService.get_section(SystemConfigs.RESOURCES_CONF)["origin"] == "site"
    assert ConfigService.load_configuration("resources.json")["origin"] == "site"
    assert str(tmp_path) not in ConfigService._config_path
    assert CommConfigurator().get_config() == (site_data if site_comm else None)
    ConfigService.initialize(section_files={}, config_path=[str(job_app)])
    assert CommConfigurator().get_config() == (site_data if site_comm else None)


@pytest.mark.parametrize("server", [False, True])
@pytest.mark.parametrize("stray_file", ["startup", "resources"])
def test_site_sections_come_from_the_selected_site_files(tmp_path, monkeypatch, server, stray_file):
    ws = workspace(tmp_path, server)
    startup_name = "fed_server.json" if server else "fed_client.json"
    startup_data = {"origin": "startup", "servers": [{"service": {"scheme": "grpc", "target": "server:8002"}}]}
    if not server:
        startup_data["client"] = {"name": "site-1"}
    (tmp_path / "startup" / startup_name).write_text(json.dumps(startup_data))
    (tmp_path / "local" / "resources.json.default").write_text('{"origin": "site"}')
    stray = tmp_path / "local" / "custom" / "copy"
    stray.mkdir(parents=True)
    stray_name = startup_name if stray_file == "startup" else "resources.json"
    (stray / stray_name).write_text(
        json.dumps({"origin": "stray", "components": [{"id": "stray", "path": SUPPORT + ".CommunicationReader"}]})
    )
    monkeypatch.chdir(tmp_path)
    config_type = fl_conf.FLServerStarterConfiger if server else fl_conf.FLClientStarterConfiger
    with patch.object(fl_conf, "ServerDeployer"), patch.object(fl_conf, "BaseClientDeployer"):
        config = config_type(ws, Namespace(workspace=str(tmp_path), job_id=None), kv_list=["uid=site-1"])
        config.configure()

    assert ConfigService.get_section(SystemConfigs.STARTUP_CONF)["origin"] == "startup"
    assert ConfigService.get_section(SystemConfigs.RESOURCES_CONF)["origin"] == "site"
    assert "stray" not in config.components


@pytest.mark.parametrize("server", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_resolved_job_settings_are_ready_in_component_constructors(tmp_path, server, override):
    ws = workspace(tmp_path, server)
    app = tmp_path / "job-a" / ("app_server" if server else "app_site-1")
    (app / "config").mkdir(parents=True)
    variable = ConfigVarName.DEAD_CLIENT_GRACE_PERIOD if server else ConfigVarName.TASK_CHECK_TIMEOUT
    data = {"format_version": 2, "configured_timeout": 42.0, variable: "{configured_timeout}"}
    if server:
        data["workflows"] = [{"id": "reader", "path": SUPPORT + ".ConfigReadingController"}]
    else:
        data["executors"] = [{"tasks": ["*"], "executor": {"path": SUPPORT + ".ConfigReadingExecutor"}}]
    path = app / "config" / ("config_fed_server.json" if server else "config_fed_client.json")
    path.write_text(json.dumps(data))
    args = Namespace(
        workspace=str(tmp_path), job_id="job-a", client_name="site-1", sp_scheme="grpc", sp_target="server:8002"
    )
    config_type = ServerJsonConfigurator if server else ClientJsonConfigurator
    config = config_type(ws, str(path), args, str(app), kv_list=[variable + "=43"] if override else [])
    config.configure()

    reader = config.workflows[0].controller if server else config.executors[0].executor
    assert reader.value == (43.0 if override else 42.0)
    assert ConfigService.get_float_var(variable, SystemConfigs.APPLICATION_CONF) == reader.value


@pytest.mark.parametrize("file_present", [False, True])
@pytest.mark.parametrize("override", [False, True])
def test_relay_registers_settings_before_communication_construction(tmp_path, monkeypatch, file_present, override):
    workspace(tmp_path, server=False)
    parent = {
        ConnPropKey.ADDRESS: "server:8002",
        ConnPropKey.SCHEME: "grpc",
        ConnPropKey.FQCN: FQCN.ROOT_SERVER,
        ConnPropKey.IDENTITY: "server",
        ConnPropKey.CONNECTION_SECURITY: ConnectionSecurity.CLEAR,
    }
    relay_config = {"project_name": "test", "server_identity": "server", "identity": "relay-1", "connect_to": parent}
    (tmp_path / "startup" / "relay.json").write_text(json.dumps(relay_config))
    if file_present:
        (tmp_path / "local" / "comm_config.json").write_text('{"heartbeat_interval": 17}')
    nested = tmp_path / "other-config"
    nested.mkdir()
    (nested / "comm_config.json").write_text('{"heartbeat_interval": 13}')
    (tmp_path / "startup" / "comm_config.json.default").write_text('{"heartbeat_interval": 19}')
    args = Namespace(
        workspace=str(tmp_path), relay_config="relay.json", set=["heartbeat_interval=42"] if override else []
    )
    observed = []

    class ReachedCommunicationBoundary(Exception):
        pass

    def construct_cell(**kwargs):
        observed.append(CommConfigurator().get_heartbeat_interval(60))
        raise ReachedCommunicationBoundary()

    monkeypatch.setattr(relay, "configure_logging", lambda *args: None)
    monkeypatch.setattr(relay, "CellnetMonitor", lambda *args: None)
    (tmp_path / "startup" / "rootCA.pem").write_text("inert")
    monkeypatch.setattr(relay, "enhance_credential_info", lambda *args: None)
    monkeypatch.setattr(relay, "Cell", construct_cell)
    monkeypatch.setattr(relay.flare_decomposers, "register", lambda: None)
    with pytest.raises(ReachedCommunicationBoundary):
        relay.main(args)
    assert observed == [42 if override else 17 if file_present else 31]


@pytest.mark.parametrize("provisioned_ca", [False, True])
def test_relay_uses_the_provisioned_root_certificate(tmp_path, monkeypatch, provisioned_ca):
    workspace(tmp_path, server=False)
    parent = {
        ConnPropKey.ADDRESS: "server:8002",
        ConnPropKey.SCHEME: "grpc",
        ConnPropKey.FQCN: FQCN.ROOT_SERVER,
        ConnPropKey.IDENTITY: "server",
        ConnPropKey.CONNECTION_SECURITY: ConnectionSecurity.CLEAR,
    }
    relay_config = {"project_name": "test", "server_identity": "server", "identity": "relay-1", "connect_to": parent}
    (tmp_path / "startup" / "relay.json").write_text(json.dumps(relay_config))
    provisioned = tmp_path / "startup" / "rootCA.pem"
    if provisioned_ca:
        provisioned.write_text("provisioned")
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "rootCA.pem").write_text("archived")
    observed = []

    class ReachedCommunicationBoundary(Exception):
        pass

    def record_credentials(credentials):
        observed.append(credentials[relay.DriverParams.CA_CERT.value])
        raise ReachedCommunicationBoundary()

    monkeypatch.setattr(relay, "configure_logging", lambda *args: None)
    monkeypatch.setattr(relay, "CellnetMonitor", lambda *args: None)
    monkeypatch.setattr(relay, "enhance_credential_info", record_credentials)
    monkeypatch.setattr(relay.flare_decomposers, "register", lambda: None)
    args = Namespace(workspace=str(tmp_path), relay_config="relay.json", set=[])
    if provisioned_ca:
        with pytest.raises(ReachedCommunicationBoundary):
            relay.main(args)
        assert observed == [str(provisioned)]
    else:
        with pytest.raises(ValueError, match="rootCA.pem"):
            relay.main(args)
        assert observed == []
