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

import ast
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from nvflare.fuel.f3 import comm_config
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.utils.config_service import ConfigService


@pytest.fixture
def configurator(monkeypatch):
    ConfigService.reset()
    CommConfigurator.reset()
    monkeypatch.delenv("NVFLARE_STREAMING_MAX_BLOB_SIZE", raising=False)
    monkeypatch.setattr(ConfigService, "load_configuration", lambda file_basename: None)
    yield CommConfigurator()
    ConfigService.reset()
    CommConfigurator.reset()


def test_streaming_max_blob_size_defaults_to_four_gib(configurator):
    assert configurator.get_streaming_max_blob_size() == 4 * 1024 * 1024 * 1024


@pytest.mark.parametrize("initial", [None, 17])
@pytest.mark.parametrize("updated", [None, 42])
@pytest.mark.parametrize("environment", [None, 31])
def test_reload_applies_to_new_readers_without_changing_existing_configuration(
    tmp_path, monkeypatch, initial, updated, environment
):
    monkeypatch.setattr(CommConfigurator, "_config_loaded", False)
    monkeypatch.setattr(CommConfigurator, "_configuration", None)
    monkeypatch.setattr(ConfigService, "_cmd_args", None)
    monkeypatch.setattr(ConfigService, "_var_dict", None)
    monkeypatch.setattr(ConfigService, "_var_values", {})
    monkeypatch.delenv("NVFLARE_HEARTBEAT_INTERVAL", raising=False)
    if environment is not None:
        monkeypatch.setenv("NVFLARE_HEARTBEAT_INTERVAL", str(environment))
    path = tmp_path / "comm_config.json"
    if initial is not None:
        path.write_text(json.dumps({"heartbeat_interval": initial}))
    CommConfigurator.reload_from_dir(str(tmp_path))
    existing = CommConfigurator()
    fallback = environment if environment is not None else 60
    assert existing.get_heartbeat_interval(60) == (initial if initial is not None else fallback)

    if updated is None:
        path.unlink(missing_ok=True)
    else:
        path.write_text(json.dumps({"heartbeat_interval": updated}))
    CommConfigurator.reload_from_dir(str(tmp_path))

    assert CommConfigurator().get_heartbeat_interval(60) == (updated if updated is not None else fallback)
    assert existing.get_heartbeat_interval(60) == (initial if initial is not None else fallback)


@pytest.mark.parametrize("site_file", [None, "comm_config.json", "comm_config.json.default"])
def test_reload_reads_only_the_top_level_site_file(tmp_path, monkeypatch, site_file):
    monkeypatch.setattr(CommConfigurator, "_config_loaded", False)
    monkeypatch.setattr(CommConfigurator, "_configuration", None)
    nested = tmp_path / "custom" / "pkg"
    nested.mkdir(parents=True)
    (nested / "comm_config.json").write_text('{"heartbeat_interval": 7}')
    site_data = {"heartbeat_interval": 25}
    if site_file:
        (tmp_path / site_file).write_text(json.dumps(site_data))

    CommConfigurator.reload_from_dir(str(tmp_path))

    assert CommConfigurator().get_config() == (site_data if site_file else None)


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
def test_tls_verify_hostname_reads_the_site_setting(tmp_path, configured):
    (tmp_path / "comm_config.json").write_text('{"tls_verify_hostname": %s}' % str(configured).lower())
    ConfigService.reset()
    CommConfigurator.reload_from_dir(str(tmp_path))
    try:
        assert CommConfigurator().get_tls_verify_hostname() is configured
    finally:
        ConfigService.reset()
        CommConfigurator.reset()


def test_comm_config_does_not_import_net_utils():
    from nvflare.fuel.f3.drivers import driver_params, net_utils

    tree = ast.parse(Path(comm_config.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.module != "nvflare.fuel.f3.drivers.net_utils"
            assert not (node.level == 1 and node.module == "drivers.net_utils")
            if node.module in {"nvflare.fuel.f3.drivers", "drivers"} and (node.level in (0, 1)):
                assert all(alias.name != "net_utils" for alias in node.names)
        elif isinstance(node, ast.Import):
            assert all(alias.name != "nvflare.fuel.f3.drivers.net_utils" for alias in node.names)

    assert net_utils.MAX_FRAME_SIZE == driver_params.MAX_FRAME_SIZE
    assert net_utils.MAX_HEADER_SIZE == driver_params.MAX_HEADER_SIZE
    assert net_utils.MAX_PAYLOAD_SIZE == driver_params.MAX_PAYLOAD_SIZE
    assert comm_config.MAX_PAYLOAD_SIZE == driver_params.MAX_PAYLOAD_SIZE
    assert comm_config.DEFAULT_MAX_MSG_SIZE == driver_params.MAX_PAYLOAD_SIZE


def test_hostname_verification_enabled_resolves_comm_configurator_dynamically():
    from nvflare.fuel.f3.drivers import net_utils

    with patch("nvflare.fuel.f3.comm_config.CommConfigurator") as mock_cls:
        mock_cls.return_value.get_tls_verify_hostname.return_value = True
        assert net_utils.hostname_verification_enabled(default=False) is True
        mock_cls.return_value.get_tls_verify_hostname.assert_called_once_with(default=False)
