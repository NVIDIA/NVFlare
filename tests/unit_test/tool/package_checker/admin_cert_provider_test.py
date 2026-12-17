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

from nvflare.tool.package_checker.utils import check_socket_server_running


@pytest.mark.parametrize("verify_hostname", [True, False])
@pytest.mark.parametrize("extension", ["json", "yml"])
def test_socket_preflight_uses_site_hostname_policy(tmp_path, verify_hostname, extension):
    if extension == "yml":
        pytest.importorskip("omegaconf")
    startup = tmp_path / "startup"
    startup.mkdir()
    local = tmp_path / "local"
    local.mkdir()
    (local / f"comm_config.{extension}").write_text(json.dumps({"tls_verify_hostname": verify_hostname}))
    with (
        patch("nvflare.tool.package_checker.utils.get_ssl_context") as ssl_context,
        patch("nvflare.tool.package_checker.utils.socket.create_connection"),
    ):
        assert check_socket_server_running(str(startup), "listener.example.com", 8002)
    params = ssl_context.call_args.args[0]
    assert params["tls_verify_hostname"] is verify_hostname
    assert ssl_context.call_args.kwargs == {"ssl_server": False}
    ssl_context.return_value.wrap_socket.assert_called_once()
