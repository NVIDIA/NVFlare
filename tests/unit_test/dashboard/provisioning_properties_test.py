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
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from nvflare.dashboard.application import blob
from nvflare.dashboard.application.constants import FLARE_DASHBOARD_NAMESPACE
from nvflare.dashboard.application.models import Project, db
from nvflare.dashboard.application.store import Store
from nvflare.dashboard.application.validation import load_provisioning_properties
from nvflare.lighter.constants import PropKey, ProvFileName
from nvflare.lighter.impl.static_file import StaticFileBuilder

PROJECT_URL = FLARE_DASHBOARD_NAMESPACE + "/api/v1/project"


@pytest.fixture
def unfrozen_project(app):
    with app.app_context():
        project = Project.query.first()
        original = {column.name: getattr(project, column.name) for column in Project.__table__.columns}
        project.frozen = False
        project.project_props = ""
        project.server_props = ""
        db.session.commit()
    try:
        yield
    finally:
        with app.app_context():
            project = Project.query.first()
            for key, value in original.items():
                setattr(project, key, value)
            db.session.commit()


@pytest.mark.parametrize(
    "field,value",
    [
        ("project_props", {"custom_ca_cert": "operator-setting"}),
        ("server_props", {"custom_ca_cert": "operator-setting"}),
        ("project_props", {"api_version": 2}),
        ("project_props", {"allow_log_streaming": "false"}),
        ("project_props", {"connection_security": "unknown"}),
        ("project_props", []),
        ("server_props", None),
        ("server_props", {"admin_port": True}),
        ("server_props", {"admin_port": "8511"}),
        ("server_props", {"fed_learn_port": 65536}),
        ("server_props", {"default_host": "https://server.example.com"}),
        ("server_props", {"default_host": "x" * 64 + ".example.com"}),
        ("server_props", {"host_names": ["valid.example.com", 123]}),
        ("server_props", {"host_names": [".".join(["x" * 63] * 4)]}),
    ],
)
def test_project_patch_rejects_unsupported_provisioning_properties(
    app, client, auth_header, unfrozen_project, field, value
):
    before = client.get(PROJECT_URL).json
    response = client.patch(
        PROJECT_URL,
        headers=auth_header,
        json={"title": "Uncommitted settings", "server1": "localhost", "frozen": True, field: value},
    )
    assert response.status_code == 400
    assert field in response.json["errors"]
    assert client.get(PROJECT_URL).json == before
    with app.app_context():
        project = Project.query.first()
        assert project.project_props == project.server_props == ""


def test_project_patch_persists_and_clears_supported_settings(client, auth_header, unfrozen_project):
    project_props = {"connection_security": "tls", "allow_log_streaming": False}
    server_props = {
        "connection_security": "mtls",
        "fed_learn_port": 8510,
        "admin_port": 8511,
        "use_aio": True,
        "default_host": "server.example.com",
        "host_names": ["127.0.0.1", "alias.example.com"],
    }
    response = client.patch(
        PROJECT_URL, headers=auth_header, json={"project_props": project_props, "server_props": server_props}
    )
    assert response.status_code == 200
    project = client.get(PROJECT_URL).json["project"]
    assert project["project_props"] == project_props
    assert project["server_props"] == server_props

    response = client.patch(PROJECT_URL, headers=auth_header, json={"server_props": {}})
    assert response.status_code == 200
    project = client.get(PROJECT_URL).json["project"]
    assert "server_props" not in project
    assert project["project_props"] == project_props


@pytest.mark.parametrize("stored", ["", "{bad json", "[]", '"string"', "null"])
def test_legacy_non_object_settings_are_ignored(stored):
    assert load_provisioning_properties("project_props", stored) == {}
    assert load_provisioning_properties("server_props", stored) == {}


def test_reissued_server_kit_preserves_legacy_string_ports(app, unfrozen_project, monkeypatch, tmp_path):
    generated = []

    def capture_kit(command, *, cwd):
        kit = Path(cwd)
        generated.append(json.loads((kit / "startup" / ProvFileName.FED_SERVER_JSON).read_text()))
        (kit / "tmp.zip").write_bytes(b"test kit")
        return CompletedProcess(command, 0)

    monkeypatch.setattr(blob, "subprocess", SimpleNamespace(run=capture_kit))
    monkeypatch.setenv("NVFL_WEB_ROOT", str(tmp_path))
    with app.app_context():
        Store.set_project({"short_name": "legacy_ports", "server1": "localhost", "frozen": True})
        project = Project.query.first()
        project.server_props = json.dumps({"fed_learn_port": "8510", "admin_port": "8511"})
        db.session.commit()
        blob.gen_server_blob("0" * 32)

    (config,) = generated
    assert config["servers"][0]["service"]["target"] == "localhost:8510"
    assert config["servers"][0]["admin_port"] == 8511


@pytest.mark.parametrize("config_name", ["properties.yml", "properties.json"])
def test_kit_provisioning_prefers_operator_settings_and_filters_legacy_properties(
    app, client, unfrozen_project, monkeypatch, tmp_path, config_name
):
    class ReachedProvisioning(Exception):
        pass

    captured = []

    def inspect_project(_provisioner, project, **_kwargs):
        captured.append(project)
        raise ReachedProvisioning

    monkeypatch.setattr(blob.Provisioner, "provision", inspect_project)
    monkeypatch.setenv("NVFL_WEB_ROOT", str(tmp_path))
    ca_path = tmp_path / "operator-ca.pem"
    with app.app_context():
        Store.set_project({"short_name": "props_test", "server1": "localhost", "frozen": True})
        project = Project.query.first()
        ca_path.write_bytes(project.root_cert)
        # The fake provisioner inspects the input without opening paths from legacy records.
        project.project_props = json.dumps(
            {"allow_log_streaming": False, "connection_security": "MTLS", "custom_ca_cert": "ignored-project"}
        )
        project.server_props = json.dumps(
            {
                "fed_learn_port": 8510,
                "admin_port": True,
                "custom_ca_cert": "ignored-server",
                "host_names": "alt.example.com",
            }
        )
        db.session.commit()

        operator_settings = {
            "project": {"connection_security": "tls"},
            "server": {"fed_learn_port": 8512},
        }
        ca_scope = "project" if config_name.endswith(".yml") else "server"
        operator_settings[ca_scope]["custom_ca_cert"] = str(ca_path)
        # JSON is also valid YAML. Exercise both supported file names.
        (tmp_path / config_name).write_text(json.dumps(operator_settings), encoding="utf-8")
        with pytest.raises(ReachedProvisioning):
            blob.gen_server_blob("0" * 32)

    project_record = client.get(PROJECT_URL).json["project"]
    assert project_record["project_props"] == {"allow_log_streaming": False, "connection_security": "mtls"}
    assert project_record["server_props"] == {"fed_learn_port": 8510, "host_names": "alt.example.com"}

    (generated,) = captured
    assert generated.get_prop(PropKey.API_VERSION) == 3
    assert generated.get_prop(PropKey.ALLOW_LOG_STREAMING) is False
    assert generated.get_prop(PropKey.CONN_SECURITY) == "tls"
    server = generated.get_server()
    assert server.get_prop(PropKey.FED_LEARN_PORT) == 8512
    assert server.get_prop(PropKey.ADMIN_PORT) == 8512
    assert server.get_prop(PropKey.HOST_NAMES) == "alt.example.com"
    assert server.get_prop_fb(PropKey.CUSTOM_CA_CERT) == str(ca_path)

    kit_dir = tmp_path / "server_kit"
    kit_dir.mkdir()
    ctx = SimpleNamespace(get_kit_dir=lambda _site: str(kit_dir))
    assert StaticFileBuilder._build_conn_properties(server, ctx) == "tls"
    assert (kit_dir / ProvFileName.CUSTOM_CA_CERT_FILE_NAME).read_bytes() == ca_path.read_bytes()
