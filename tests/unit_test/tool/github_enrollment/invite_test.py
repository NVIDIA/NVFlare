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

import base64
import json
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from cryptography import x509
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from cryptography.x509.oid import ExtendedKeyUsageOID

from nvflare.lighter.constants import CtxKey
from nvflare.lighter.prov_utils import prepare_builders
from nvflare.lighter.provision import prepare_project
from nvflare.lighter.provisioner import Provisioner
from nvflare.lighter.utils import load_crt_bytes, verify_cert_chain
from nvflare.tool.github_enrollment import github, invite, signer

REPO = "repos/org/project"


def _config(org="sites"):
    return {
        "api_version": 3,
        "name": "demo",
        "participants": [
            {"name": "server.example.org", "type": "server", "org": org, "admin_port": 8003},
            {"name": "site-1", "type": "client", "org": "sites"},
        ],
        "builders": [
            {"path": "nvflare.lighter.impl.workspace.WorkspaceBuilder"},
            {"path": "nvflare.lighter.impl.static_file.StaticFileBuilder", "args": {"scheme": "grpc"}},
            {"path": "nvflare.lighter.impl.cert.CertBuilder", "args": {"root_valid_days": 7}},
            {"path": "nvflare.lighter.impl.signature.SignatureBuilder"},
        ],
    }


def _provision(tmp_path, org="sites"):
    config = _config(org)
    ctx = Provisioner(str(tmp_path / "workspace"), prepare_builders(config)).provision(prepare_project(config))
    assert ctx[CtxKey.PROVISION_SUCCESS]
    return ctx


def _invite(tmp_path, org="sites"):
    project_file = tmp_path / "project.yml"
    project_file.write_text(yaml.safe_dump(_config(org)))
    args = Namespace(repository="github://org/project", project_file=str(project_file))
    return invite.invite(args)


@pytest.fixture
def remote(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    responses = {
        REPO: {"id": 15, "default_branch": "trunk"},
        REPO + "/branches/trunk": {"commit": {"sha": "old", "commit": {"tree": {"sha": "base"}}}},
        REPO + "/git/trees/base": {"tree": [{"path": "README.md"}]},
        REPO + "/git/trees": {"sha": "new"},
        REPO + "/git/commits": {"sha": "updated"},
    }

    def api(path, method="GET", payload=None):
        if method == "PATCH":
            assert (path, payload) == (REPO + "/git/refs/heads/trunk", {"sha": "updated"})
            return
        if path == REPO + "/git/trees":
            assert payload["base_tree"] == "base"
            responses["files"] = {item["path"]: item["content"] for item in payload["tree"]}
        if path == REPO + "/git/commits":
            assert payload["parents"] == ["old"]
        return responses[path]

    monkeypatch.setattr(github, "api", api)
    monkeypatch.setattr(github, "gh", Mock())
    return responses


def _uploaded_key():
    args, kwargs = github.gh.call_args
    assert args == ("secret", "set", "NVFLARE_ENROLLMENT_KEY", "--repo", "github.com/org/project")
    return load_pem_private_key(base64.b64decode(kwargs["data"]), password=None)


def test_publication_keeps_the_root_key_local_and_uploads_a_restricted_signer(tmp_path, remote):
    ctx = _provision(tmp_path)
    result = _invite(tmp_path)

    assert result["join_command"] == "nvflare join github://org/project"
    files = remote["files"]
    assert set(files) == {"project.json", "participants.yml", "enroll.py", ".github/workflows/nvflare-enroll.yml"}
    assert "PRIVATE KEY" not in "".join(files.values())
    assert yaml.safe_load(files["participants.yml"]) == []
    profile = json.loads(files["project.json"])
    server = Path(ctx.get_result_location()) / "server.example.org" / "startup"
    assert profile["root_ca"] == (server / "rootCA.pem").read_text()
    assert (profile["protocol"], profile["host"], profile["scheme"]) == (signer.PROTOCOL, "server.example.org", "grpc")
    assert (profile["port"], profile["admin_port"], profile["repository_id"]) == (8002, 8003, 15)

    root = ctx[CtxKey.ROOT_CERT]
    enrollment_ca = load_crt_bytes(profile["enrollment_ca"].encode())
    verify_cert_chain(enrollment_ca, [], root)
    assert enrollment_ca.subject.rfc4514_string() == f"CN={signer.CA_NAME}"
    assert enrollment_ca.not_valid_after_utc == root.not_valid_after_utc
    assert enrollment_ca.extensions.get_extension_for_class(x509.BasicConstraints).value.path_length == 0
    assert list(enrollment_ca.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value) == [
        ExtendedKeyUsageOID.CLIENT_AUTH
    ]
    github.gh.assert_called_once()
    uploaded = _uploaded_key().public_key().public_numbers()
    assert uploaded == enrollment_ca.public_key().public_numbers()
    assert uploaded != root.public_key().public_numbers()

    workflow = yaml.safe_load(files[".github/workflows/nvflare-enroll.yml"])
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["run-name"].startswith(signer.TITLE + " #")
    steps = workflow["jobs"]["enroll"]["steps"]
    assert [step["with"]["path"] for step in steps if "upload-artifact" in step.get("uses", "")] == ["client.crt"]


def test_requires_a_provisioned_project(tmp_path, remote):
    with pytest.raises(ValueError, match="nvflare provision"):
        _invite(tmp_path)
    github.gh.assert_not_called()


def test_sites_cannot_share_the_organization_of_enrolled_users(tmp_path, remote):
    _provision(tmp_path, "Participants")
    with pytest.raises(ValueError, match="reserved for enrolled users"):
        _invite(tmp_path, "Participants")
    assert "files" not in remote
    github.gh.assert_not_called()


def test_inviting_again_keeps_the_roster_and_root_and_rotates_the_signer(tmp_path, remote):
    _provision(tmp_path)
    _invite(tmp_path)
    original = json.loads(remote["files"]["project.json"])
    remote[REPO + "/git/trees/base"]["tree"] = [{"path": filename} for filename in remote["files"]]

    _invite(tmp_path)

    assert "participants.yml" not in remote["files"]
    second = json.loads(remote["files"]["project.json"])
    assert second["root_ca"] == original["root_ca"]
    assert second["enrollment_ca"] != original["enrollment_ca"]
    rotated = load_crt_bytes(second["enrollment_ca"].encode())
    assert _uploaded_key().public_key().public_numbers() == rotated.public_key().public_numbers()
