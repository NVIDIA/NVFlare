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

import shutil
import subprocess

import pytest
import yaml

from nvflare.tool.deploy.deploy_common import KitInfo
from nvflare.tool.deploy.k8s_deploy import _write_helm_chart
from nvflare.tool.deploy.k8s_stage import _patch_k8_stage_values


@pytest.mark.skipif(shutil.which("helm") is None, reason="Helm is required to render the client chart")
def test_client_chart_projects_staged_files_and_tls_secret_read_only(tmp_path):
    kit = KitInfo(tmp_path, "client", "site-1", None, None, None)
    parent = {"docker_image": "flare:test", "client_tls_secret": "site-1-tls"}
    chart = _write_helm_chart(kit, {"parent": parent})
    render = ["helm", "template", "site-1", str(chart), "--show-only", "templates/client-deployment.yaml"]
    unstaged = subprocess.run(render, capture_output=True, text=True, timeout=30)
    assert unstaged.returncode != 0 and "requires a staged startup Secret" in unstaged.stderr

    items = [{"key": "f0000", "path": "rootCA.pem"}, {"key": "f0001", "path": "fed_client.json"}]
    _patch_k8_stage_values(tmp_path, "demo", "site-local", [], "site-startup", items)
    manifest = subprocess.run(render, capture_output=True, text=True, timeout=30, check=True)
    spec = yaml.safe_load(manifest.stdout)["spec"]["template"]["spec"]
    volume = next(v for v in spec["volumes"] if v["name"] == "workspace-startup")
    assert [source["secret"] for source in volume["projected"]["sources"]] == [
        {"name": "site-startup", "items": items},
        {
            "name": "site-1-tls",
            "items": [{"key": "tls.crt", "path": "client.crt"}, {"key": "tls.key", "path": "client.key"}],
        },
    ]
    mount = next(m for m in spec["containers"][0]["volumeMounts"] if m["name"] == volume["name"])
    assert mount["mountPath"] == "/var/tmp/nvflare/workspace/startup" and mount["readOnly"]
