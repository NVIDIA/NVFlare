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
from unittest.mock import patch

import pytest

from nvflare.apis.workspace import Workspace
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.drivers.net_utils import hostname_verification_enabled
from nvflare.fuel.hci.client.api import AdminAPI
from nvflare.fuel.hci.client.config import secure_load_admin_config
from nvflare.fuel.sec.security_content_service import LoadResult
from nvflare.fuel.utils.config_service import ConfigService


def test_selected_admin_kit_keeps_its_own_hostname_policy(tmp_path, monkeypatch):
    kits = []
    admin = {
        "host": "localhost",
        "port": 8002,
        "project_name": "test-project",
        "ca_cert": "rootCA.pem",
        "client_cert": "client.crt",
        "client_key": "client.key",
    }
    monkeypatch.delenv("NVFLARE_TLS_VERIFY_HOSTNAME", raising=False)
    strict_options = [["grpc.ssl_target_name_override", "strict.example"]]
    relaxed_options = [["grpc.ssl_target_name_override", "relaxed.example"]]
    for name, settings in (
        ("strict", {"tls_verify_hostname": True, "grpc": {"options": strict_options}}),
        ("relaxed", {"tls_verify_hostname": False, "grpc": {"options": relaxed_options}}),
        ("default", {}),
    ):
        kit = tmp_path / name
        for directory in ("startup", "local"):
            (kit / directory).mkdir(parents=True)
        (kit / "startup" / "fed_admin.json").write_text(json.dumps({"admin": admin}))
        (kit / "local" / "comm_config.json").write_text(json.dumps(settings))
        kits.append(kit)

    monkeypatch.chdir(kits[1])
    monkeypatch.setattr(CommConfigurator, "_config_loaded", True)
    monkeypatch.setattr(CommConfigurator, "_configuration", {"tls_verify_hostname": False})
    monkeypatch.setattr(ConfigService, "_var_dict", {"tls_verify_hostname": False})
    with (
        patch("nvflare.fuel.hci.client.config.SecurityContentManager.load_json", return_value=(admin, LoadResult.OK)),
        patch("nvflare.fuel.hci.client.api.Cell", side_effect=RuntimeError("stop before starting transport")) as cell,
    ):
        for kit in kits:
            api = AdminAPI(
                user_name="tester@example.com",
                admin_config=secure_load_admin_config(Workspace(str(kit))).get_admin_config(),
                cmd_modules=[],
            )
            with pytest.raises(RuntimeError, match="stop before starting transport"):
                api.connect(timeout=1)

    credentials = [call.kwargs["credentials"] for call in cell.call_args_list]
    assert [hostname_verification_enabled(default=True, params=params) for params in credentials] == [
        True,
        False,
        True,
    ]
    assert hostname_verification_enabled(default=False, params=credentials[-1]) is False
    assert [params["grpc_options"] for params in credentials] == [strict_options, relaxed_options, None]
