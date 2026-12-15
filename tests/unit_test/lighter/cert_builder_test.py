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

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes

from nvflare.lighter.constants import CtxKey, ParticipantType, PropKey
from nvflare.lighter.entity import Participant, Project
from nvflare.lighter.impl.cert import CertBuilder
from nvflare.lighter.impl.workspace import WorkspaceBuilder
from nvflare.lighter.provisioner import Provisioner
from nvflare.lighter.utils import load_crt, load_private_key, serialize_cert


def _make_project():
    return Project(
        name="test-project",
        description="certificate validity test",
        participants=[
            Participant(type=ParticipantType.SERVER, name="server1", org="test_org"),
            Participant(type=ParticipantType.CLIENT, name="site-1", org="test_org"),
        ],
    )


def _kit_dir(workspace, participant_name):
    return workspace / "test-project" / "prod_00" / participant_name / "startup"


def _server_cert(workspace):
    return load_crt(str(_kit_dir(workspace, "server1") / "server.crt"))


def _cert_state_file(workspace):
    return workspace / "test-project" / "state" / "cert.json"


def test_provisioned_certificates_carry_wildcard_host_names(tmp_path):
    project = Project(
        name="test-project",
        description="wildcard host names",
        participants=[
            Participant(
                type=ParticipantType.SERVER,
                name="server1",
                org="test_org",
                props={"host_names": ["*.fl.example.com", "10.1.2.3"]},
            ),
            Participant(
                type=ParticipantType.CLIENT,
                name="site-1",
                org="test_org",
                props={
                    "listening_host": {
                        "default_host": "node1.cluster.example.com",
                        "host_names": ["*.cluster.example.com"],
                        "port": 8102,
                    }
                },
            ),
        ],
    )

    Provisioner(str(tmp_path), [WorkspaceBuilder(), CertBuilder()]).provision(project)

    def dns_names(cert):
        return cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(
            x509.DNSName
        )

    assert dns_names(_server_cert(tmp_path)) == ["server1", "*.fl.example.com"]
    listener_cert = load_crt(str(_kit_dir(tmp_path, "site-1") / "server.crt"))
    assert dns_names(listener_cert) == ["node1.cluster.example.com", "*.cluster.example.com"]


@pytest.mark.parametrize("legacy_no_san", [False, True])
def test_reprovision_refreshes_changed_server_names_under_existing_ca(tmp_path, legacy_no_san):
    project = _make_project()
    provisioner = Provisioner(str(tmp_path), [WorkspaceBuilder(), CertBuilder()])
    assert not provisioner.provision(project).get(CtxKey.BUILD_ERROR)
    old_cert = _server_cert(tmp_path)
    root_pem = (_kit_dir(tmp_path, "server1") / "rootCA.pem").read_bytes()

    server = project.get_server()
    if legacy_no_san:
        state_file = _cert_state_file(tmp_path)
        state = json.loads(state_file.read_text())
        root_key = load_private_key(state[CtxKey.ROOT_PRI_KEY])
        legacy_cert = (
            x509.CertificateBuilder()
            .subject_name(old_cert.subject)
            .issuer_name(old_cert.issuer)
            .public_key(old_cert.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(old_cert.not_valid_before_utc)
            .not_valid_after(old_cert.not_valid_after_utc)
            .sign(root_key, hashes.SHA256())
        )
        state[server.subject]["cert"] = serialize_cert(legacy_cert).decode("ascii")
        state_file.write_text(json.dumps(state))
    server.set_prop(PropKey.HOST_NAMES, ["*.cluster.example.com"])
    provisioner = Provisioner(str(tmp_path), [WorkspaceBuilder(), CertBuilder()])
    assert not provisioner.provision(project).get(CtxKey.BUILD_ERROR)
    reprovisioned_kit = tmp_path / "test-project" / "prod_01" / "server1" / "startup"
    new_cert = load_crt(str(reprovisioned_kit / "server.crt"))
    names = new_cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert names.get_values_for_type(x509.DNSName) == ["server1", "*.cluster.example.com"]
    assert new_cert.public_key() == old_cert.public_key()
    assert (reprovisioned_kit / "rootCA.pem").read_bytes() == root_pem
