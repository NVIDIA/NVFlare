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

import pytest

from nvflare.apis.workspace import Workspace
from nvflare.fuel.f3.comm_config import CommConfigurator, load_site_comm_config
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.net_utils import hostname_verification_enabled
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.private.fed.app import fl_conf
from nvflare.tool.package_checker.utils import _client_probe_params


@pytest.fixture
def configurator(monkeypatch):
    ConfigService.reset()
    CommConfigurator.reset()
    monkeypatch.delenv("NVFLARE_STREAMING_MAX_BLOB_SIZE", raising=False)
    monkeypatch.setattr(ConfigService, "load_configuration", lambda file_basename: None)
    yield CommConfigurator()
    ConfigService.reset()
    CommConfigurator.reset()


def test_tls_verify_hostname_is_off_by_default(configurator):
    assert configurator.get_tls_verify_hostname() is False


@pytest.mark.parametrize("invalid", ["on", "true ", "", "2"])
def test_tls_hostname_policy_rejects_malformed_environment_values(configurator, monkeypatch, invalid):
    monkeypatch.setenv("NVFLARE_TLS_VERIFY_HOSTNAME", invalid)
    with pytest.raises(ValueError, match="tls_verify_hostname must be a boolean"):
        configurator.get_tls_verify_hostname(default=True)


@pytest.mark.parametrize("config", [{"tls_verify_hostname": None}, {"tls_verify_hostname": []}])
def test_tls_hostname_policy_rejects_malformed_site_values(configurator, config):
    configurator.config = config
    with pytest.raises(ValueError, match="tls_verify_hostname must be a boolean"):
        configurator.get_tls_verify_hostname(default=True)


@pytest.mark.parametrize("configured", [True, False])
def test_tls_verify_hostname_reads_the_site_setting(tmp_path, configurator, configured):
    (tmp_path / "comm_config.json").write_text('{"tls_verify_hostname": %s}' % str(configured).lower())
    configurator.config = load_site_comm_config(str(tmp_path))
    assert configurator.get_tls_verify_hostname() is configured


@pytest.mark.parametrize("suffix", ["", ".default"])
@pytest.mark.parametrize(
    "extension, module, content",
    [
        ("json", None, '{"tls_verify_hostname": true, "grpc": {"options": [["grpc.default_authority", "site.test"]]}}'),
        ("conf", "pyhocon", 'tls_verify_hostname = true\ngrpc.options = [["grpc.default_authority", "site.test"]]'),
        ("yml", "omegaconf", 'tls_verify_hostname: true\ngrpc:\n  options: [["grpc.default_authority", "site.test"]]'),
        ("yaml", "omegaconf", 'tls_verify_hostname: true\ngrpc:\n  options: [["grpc.default_authority", "site.test"]]'),
    ],
)
def test_site_loader_reads_supported_files_at_top_level(tmp_path, extension, module, content, suffix):
    if module:
        pytest.importorskip(module)
    local = tmp_path / "local"
    nested = local / "job"
    nested.mkdir(parents=True)
    (tmp_path / "comm_config.json").write_text('{"tls_verify_hostname": false}')
    (nested / "comm_config.json").write_text('{"tls_verify_hostname": false}')
    assert load_site_comm_config(str(local)) is None

    (local / f"comm_config.{extension}{suffix}").write_text(content)

    assert load_site_comm_config(str(local)) == {
        "tls_verify_hostname": True,
        "grpc": {"options": [["grpc.default_authority", "site.test"]]},
    }


def test_site_loader_matches_runtime_precedence(tmp_path):
    pytest.importorskip("omegaconf")
    (tmp_path / "comm_config.json.default").write_text('{"tls_verify_hostname": false}')
    (tmp_path / "comm_config.yaml").write_text("tls_verify_hostname: true")

    assert load_site_comm_config(str(tmp_path)) == {"tls_verify_hostname": True}


@pytest.mark.parametrize(
    "site_policy, env_policy, expected",
    [(None, "true", True), (True, None, True), (False, "true", False), (None, None, None)],
)
def test_client_startup_and_preflight_take_hostname_policy_from_the_site(
    tmp_path, monkeypatch, site_policy, env_policy, expected
):
    startup = tmp_path / "startup"
    local = tmp_path / "local"
    job = tmp_path / "job-id" / "app_site-1" / "config"
    startup.mkdir()
    local.mkdir()
    job.mkdir(parents=True)
    (startup / "fed_client.json").write_text(json.dumps({"client": {"connection_security": "clear"}}))
    (local / "resources.json").write_text("{}")
    (job / "comm_config.json").write_text('{"tls_verify_hostname": false, "max_message_size": 9000}')
    if site_policy is not None:
        (local / "comm_config.json.default").write_text(json.dumps({"tls_verify_hostname": site_policy}))
    if env_policy is None:
        monkeypatch.delenv("NVFLARE_TLS_VERIFY_HOSTNAME", raising=False)
    else:
        monkeypatch.setenv("NVFLARE_TLS_VERIFY_HOSTNAME", env_policy)
    monkeypatch.setattr(fl_conf, "set_scope_property", lambda *args: None)
    ConfigService.reset()
    CommConfigurator.reset()
    try:
        workspace = Workspace(str(tmp_path), "site-1")
        fl_conf.FLClientStarterConfiger(
            workspace, Namespace(workspace=str(tmp_path), job_id=None), ["uid=site-1"]
        ).configure()
        preflight = _client_probe_params(str(startup))

        assert preflight[DriverParams.TLS_VERIFY_HOSTNAME] is expected
        runtime = CommConfigurator()
        assert runtime.get_max_message_size() == 9000
        assert runtime.get_tls_verify_hostname(default=None) is expected
        for default in (False, True):
            assert hostname_verification_enabled(default=default) is hostname_verification_enabled(
                default=default, params=preflight
            )
    finally:
        ConfigService.reset()
        CommConfigurator.reset()
