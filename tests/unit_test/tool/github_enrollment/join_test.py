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
import io
import json
import stat
import zipfile
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import pytest
from cryptography import x509
from cryptography.hazmat.primitives.serialization import Encoding

from nvflare.lighter.utils import (
    Identity,
    generate_cert,
    generate_keys,
    load_crt_chain,
    serialize_cert,
    serialize_pri_key,
    verify_cert_chain,
)
from nvflare.tool.cert.cert_commands import _generate_csr
from nvflare.tool.github_enrollment import github, join, signer
from nvflare.tool.github_enrollment.invite import _enrollment_ca
from nvflare.tool.kit.kit_config import validate_admin_startup_kit

ALICE = "alice@users.noreply.github.com"


@pytest.fixture
def enrollment(tmp_path, monkeypatch):
    private, public = generate_keys()
    root = generate_cert(Identity("demo"), Identity("demo"), private, public, ca=True, valid_days=7)
    ca, ca_key = _enrollment_ca(root, private)
    profile = {
        "protocol": signer.PROTOCOL,
        "project": "demo",
        "repository_id": 12,
        "scheme": "grpc",
        "host": "server.example.org",
        "port": 8002,
        "admin_port": 8003,
        "root_ca": serialize_cert(root).decode(),
        "enrollment_ca": serialize_cert(ca).decode(),
    }
    user = {"id": 42, "login": "alice", "type": "User"}
    response = io.BytesIO()
    state = {"replace_key": False, "sign_with_root": False, "roster": b"- Alice\n- carol\n", "profile": profile}

    def mock_gh(*args, data=None):
        assert args[0] == "api"
        path = args[1]
        if path == "user":
            return json.dumps(user).encode()
        assert path.startswith("repos/org/project/")
        path = path.removeprefix("repos/org/project/")
        if path == "contents/participants.yml":
            return state["roster"]
        if path == "contents/project.json":
            return json.dumps(profile).encode()
        if path == "issues":
            assert args[2:] == ("--method", "POST", "--input", "-")
            issue = json.loads(data)
            assert set(issue) == {"title", "body"}
            csr = x509.load_der_x509_csr(base64.b64decode(issue["body"]))
            assert csr.is_signature_valid
            if state["replace_key"]:
                _, other = _generate_csr(ALICE, "participants", "lead")
                issue["body"] = base64.b64encode(x509.load_pem_x509_csr(other).public_bytes(Encoding.DER)).decode()
            event = {"action": "opened", "repository": {"id": 12}, "issue": dict(issue, user=user), "sender": user}
            if state["sign_with_root"]:
                signed = signer.sign(
                    event, dict(profile, enrollment_ca=profile["root_ca"]), state["roster"], serialize_pri_key(private)
                )
            else:
                signed = signer.sign(event, profile, state["roster"], serialize_pri_key(ca_key))
            with zipfile.ZipFile(response, "w") as bundle:
                bundle.writestr("client.crt", signed)
            return b'{"number": 7}'
        if path == "actions/artifacts?name=nvflare-7":
            return b'{"artifacts":[{"name":"nvflare-7","id":8,"expired":false,"size_in_bytes":3000}]}'
        if path == "actions/artifacts/8/zip":
            return response.getvalue()
        pytest.fail(f"Unexpected GitHub request to {path}")

    monkeypatch.setattr(github, "gh", mock_gh)
    monkeypatch.chdir(tmp_path)
    args = Namespace(repository="github://org/project")
    return args, state, root


def test_round_trip_builds_an_mtls_kit_without_sharing_the_key(enrollment):
    args, _, root = enrollment
    result = join.join(args)
    kit = Path(result["output_dir"])
    assert kit == Path("workspace").resolve() / "demo" / "prod_00" / ALICE
    validate_admin_startup_kit(str(kit))
    startup = kit / "startup"
    assert stat.S_IMODE((startup / "client.key").stat().st_mode) == 0o600
    assert (startup / "rootCA.pem").read_bytes() == serialize_cert(root)
    cert, enrollment_ca = load_crt_chain(startup / "client.crt")
    verify_cert_chain(cert, [enrollment_ca], root)
    assert cert.subject == signer.subject(ALICE)
    assert cert.not_valid_after_utc == root.not_valid_after_utc
    assert not cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca
    admin = json.loads((startup / "fed_admin.json").read_text())["admin"]
    assert (admin["host"], admin["port"], admin["connection_security"]) == ("server.example.org", 8003, "mtls")
    with pytest.raises(ValueError, match="already exists"):
        join.join(args)


def test_rejects_someone_elses_certificate_even_for_same_account(enrollment):
    args, state, _ = enrollment
    state["replace_key"] = True
    with pytest.raises(ValueError, match="different private key"):
        join.join(args)
    assert not Path("workspace").exists()


def test_rejects_a_certificate_issued_outside_the_enrollment_ca(enrollment):
    args, state, _ = enrollment
    state["sign_with_root"] = True
    with pytest.raises(ValueError, match="does not match your enrolled identity"):
        join.join(args)
    assert not Path("workspace").exists()


def test_unlisted_user_cannot_open_a_request(enrollment):
    args, state, _ = enrollment
    state["roster"] = b"[]\n"
    with pytest.raises(ValueError, match="not on the roster"):
        join.join(args)


def test_project_set_up_with_another_protocol_stops_before_a_request(enrollment):
    args, state, _ = enrollment
    state["profile"]["protocol"] = signer.PROTOCOL + 1
    with pytest.raises(ValueError, match="enrollment protocol"):
        join.join(args)


def test_rejected_request_fails_without_waiting_for_the_timeout(monkeypatch):
    runs = [
        {"display_title": "NVFlare enrollment #6", "status": "completed", "conclusion": "failure", "html_url": "other"},
        {"display_title": "NVFlare enrollment #7", "status": "completed", "conclusion": "failure", "html_url": "run-7"},
    ]
    responses = {
        "repos/org/project/actions/artifacts?name=nvflare-7": {"artifacts": []},
        "repos/org/project/actions/workflows/nvflare-enroll.yml/runs?event=issues&per_page=100": {
            "workflow_runs": runs
        },
    }
    monkeypatch.setattr(github, "api", responses.__getitem__)
    monkeypatch.setattr(join, "time", Mock(monotonic=Mock(return_value=10)))
    with pytest.raises(RuntimeError, match="run-7"):
        join._wait_for_certificate("repos/org/project", 7)
    join.time.sleep.assert_not_called()


def test_no_artifact_has_a_bounded_wait(monkeypatch):
    running = {"display_title": "NVFlare enrollment #7", "status": "in_progress", "conclusion": None}
    monkeypatch.setattr(github, "api", Mock(return_value={"artifacts": [], "workflow_runs": [running]}))
    monkeypatch.setattr(join, "time", Mock(monotonic=Mock(side_effect=[10, 12, 15])))
    monkeypatch.setattr(join, "_TIMEOUT", 5)
    with pytest.raises(TimeoutError, match="issue #7"):
        join._wait_for_certificate("repos/org/project", 7)
    join.time.sleep.assert_called_once_with(3)
