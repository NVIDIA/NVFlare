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

import datetime
import json
import os
import stat
from unittest.mock import patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.x509.oid import NameOID

from nvflare.fuel.sec.cert_uri import CA_URI_KIND, JOB_CA_URI_VALUE, cert_uri_values
from nvflare.lighter.constants import CtxKey, ParticipantType, PropKey, ProvFileName
from nvflare.lighter.entity import Participant, Project
from nvflare.lighter.impl.cert import CertBuilder
from nvflare.lighter.impl.workspace import WorkspaceBuilder
from nvflare.lighter.prov_utils import prepare_builders
from nvflare.lighter.provisioner import Provisioner
from nvflare.lighter.utils import (
    Identity,
    generate_cert,
    generate_keys,
    load_crt,
    load_private_key,
    serialize_cert,
    serialize_pri_key,
    verify_cert,
    verify_cert_chain,
)


def _make_project():
    return Project(
        name="test-project",
        description="certificate validity test",
        participants=[
            Participant(type=ParticipantType.SERVER, name="server1", org="test_org"),
            Participant(type=ParticipantType.CLIENT, name="site-1", org="test_org"),
        ],
    )


def _cert_builder_from_project_config(root_valid_days):
    config = {
        "builders": [
            {
                "path": "nvflare.lighter.impl.cert.CertBuilder",
                "args": {"root_valid_days": root_valid_days},
            }
        ]
    }
    return prepare_builders(config)[0]


def _provision(workspace, cert_builder):
    provisioner = Provisioner(str(workspace), [WorkspaceBuilder(), cert_builder])
    return provisioner.provision(_make_project())


def _kit_dir(workspace, participant_name):
    return workspace / "test-project" / "prod_00" / participant_name / "startup"


def _server_cert(workspace):
    return load_crt(str(_kit_dir(workspace, "server1") / "server.crt"))


def test_default_root_validity_is_reported(tmp_path, capsys):
    workspace = tmp_path / "workspace"

    ctx = _provision(workspace, CertBuilder())

    assert not ctx.get(CtxKey.BUILD_ERROR)
    root_cert = ctx[CtxKey.ROOT_CERT]
    assert root_cert.not_valid_after_utc - root_cert.not_valid_before_utc == datetime.timedelta(days=360)
    assert (
        f"Root CA validity: NotBefore={root_cert.not_valid_before_utc.isoformat()}, "
        f"NotAfter={root_cert.not_valid_after_utc.isoformat()}" in capsys.readouterr().out
    )


def test_project_config_custom_root_validity_preserves_leaf_default(tmp_path):
    workspace = tmp_path / "workspace"

    ctx = _provision(workspace, _cert_builder_from_project_config(3650))

    assert not ctx.get(CtxKey.BUILD_ERROR)
    root_cert = ctx[CtxKey.ROOT_CERT]
    leaf_cert = _server_cert(workspace)
    assert root_cert.not_valid_after_utc - root_cert.not_valid_before_utc == datetime.timedelta(days=3650)
    assert leaf_cert.not_valid_after_utc - leaf_cert.not_valid_before_utc == datetime.timedelta(days=360)
    assert leaf_cert.not_valid_after_utc <= root_cert.not_valid_after_utc


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.0, "3650", "ten years", None, [], {}])
def test_project_config_rejects_invalid_root_valid_days(value):
    with pytest.raises(ValueError, match="root_valid_days must be a positive integer"):
        _cert_builder_from_project_config(value)


def test_existing_root_validity_mismatch_fails_clearly(tmp_path):
    workspace = tmp_path / "workspace"
    first_ctx = _provision(workspace, CertBuilder())
    assert not first_ctx.get(CtxKey.BUILD_ERROR)

    second_ctx = _provision(workspace, CertBuilder(root_valid_days=3650))

    assert second_ctx.get(CtxKey.BUILD_ERROR)
    error = "\n".join(second_ctx.get_errors())
    assert "root_valid_days=3650 does not match the existing root CA certificate's actual validity of 360 days" in error
    assert "root_valid_days only controls a newly generated root" in error


def test_existing_root_with_matching_validity_is_reused(tmp_path):
    workspace = tmp_path / "workspace"
    first_ctx = _provision(workspace, _cert_builder_from_project_config(3650))

    second_ctx = _provision(workspace, _cert_builder_from_project_config(3650))

    assert not second_ctx.get(CtxKey.BUILD_ERROR)
    assert second_ctx[CtxKey.ROOT_CERT].serial_number == first_ctx[CtxKey.ROOT_CERT].serial_number


@pytest.mark.parametrize("root_source", ["project", "state"])
def test_full_root_subject_is_preserved_in_issued_certificates(tmp_path, root_source):
    root_key, root_pub = generate_keys()
    template = generate_cert(Identity("root"), Identity("root"), root_key, root_pub, ca=True)
    subject = x509.Name(
        [
            x509.RelativeDistinguishedName([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Root Org")]),
            x509.RelativeDistinguishedName(
                [
                    x509.NameAttribute(NameOID.COMMON_NAME, "root"),
                    x509.NameAttribute(NameOID.ORGANIZATIONAL_UNIT_NAME, "Research"),
                ]
            ),
        ]
    )
    builder = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(root_pub)
        .serial_number(template.serial_number)
        .not_valid_before(template.not_valid_before_utc)
        .not_valid_after(template.not_valid_after_utc)
    )
    for extension in template.extensions:
        builder = builder.add_extension(extension.value, extension.critical)
    root = builder.sign(root_key, hashes.SHA256())
    root.verify_directly_issued_by(root)

    project = _make_project()
    project.get_clients()[0].set_prop("listening_host", "site-1")
    project.add_participant(Participant(ParticipantType.RELAY, "relay-1", "test_org", {"listening_host": "relay-1"}))
    project.add_participant(
        Participant(ParticipantType.ADMIN, "admin@example.com", "test_org", {"role": "project_admin"})
    )
    workspace = tmp_path / "workspace"
    if root_source == "project":
        project.serialized_root_cert = serialize_cert(root)
        project.root_private_key = root_key
    else:
        state_dir = workspace / project.name / "state"
        state_dir.mkdir(parents=True)
        (state_dir / "cert.json").write_text(
            json.dumps(
                {
                    CtxKey.ROOT_CERT: serialize_cert(root).decode("ascii"),
                    CtxKey.ROOT_PRI_KEY: serialize_pri_key(root_key).decode("ascii"),
                }
            )
        )

    ctx = Provisioner(str(workspace), [WorkspaceBuilder(), CertBuilder()]).provision(project)

    assert not ctx.get(CtxKey.BUILD_ERROR), ctx.get_errors()
    assert ctx[CtxKey.ROOT_CERT] == root
    for participant, basename in (
        ("server1", "server"),
        ("server1", "job_ca"),
        ("site-1", "client"),
        ("site-1", "server"),
        ("relay-1", "client"),
        ("relay-1", "server"),
        ("admin@example.com", "client"),
    ):
        cert = load_crt(str(_kit_dir(workspace, participant) / f"{basename}.crt"))
        assert cert.issuer == root.subject
        cert.verify_directly_issued_by(root)
        if basename != "job_ca":
            verify_cert_chain(cert, [], root)


def test_leaf_validity_is_bounded_by_shorter_root(tmp_path):
    workspace = tmp_path / "workspace"
    builder = CertBuilder(root_valid_days=1)

    with patch.object(builder, "_generate_cert", wraps=builder._generate_cert) as generate_cert:
        ctx = _provision(workspace, builder)

    assert not ctx.get(CtxKey.BUILD_ERROR)
    root_cert = ctx[CtxKey.ROOT_CERT]
    leaf_cert = _server_cert(workspace)
    bounded_calls = [call for call in generate_cert.call_args_list if call.kwargs.get("not_valid_after")]
    assert bounded_calls
    assert all(call.kwargs["not_valid_before"] is not None for call in bounded_calls)
    assert leaf_cert.not_valid_before_utc == bounded_calls[0].kwargs["not_valid_before"].replace(microsecond=0)
    assert leaf_cert.not_valid_before_utc >= root_cert.not_valid_before_utc
    assert leaf_cert.not_valid_after_utc == root_cert.not_valid_after_utc
    assert leaf_cert.not_valid_after_utc - leaf_cert.not_valid_before_utc <= datetime.timedelta(days=1)


def test_job_ca_can_be_disabled(tmp_path):
    workspace = tmp_path / "workspace"

    ctx = _provision(workspace, CertBuilder(enable_job_ca=False))

    assert not ctx.get(CtxKey.BUILD_ERROR)
    assert not (_kit_dir(workspace, "server1") / ProvFileName.JOB_CA_CERT).exists()
    assert not (_kit_dir(workspace, "server1") / ProvFileName.JOB_CA_KEY).exists()


def test_job_ca_written_to_server_kit_by_default(tmp_path):
    workspace = tmp_path / "workspace"

    ctx = _provision(workspace, CertBuilder())

    assert not ctx.get(CtxKey.BUILD_ERROR)
    job_ca_cert_path = _kit_dir(workspace, "server1") / ProvFileName.JOB_CA_CERT
    job_ca_key_path = _kit_dir(workspace, "server1") / ProvFileName.JOB_CA_KEY
    assert job_ca_cert_path.exists()
    assert job_ca_key_path.exists()
    assert stat.S_IMODE(os.stat(job_ca_key_path).st_mode) == 0o600
    assert not (_kit_dir(workspace, "site-1") / ProvFileName.JOB_CA_CERT).exists()
    assert not (_kit_dir(workspace, "site-1") / ProvFileName.JOB_CA_KEY).exists()

    job_ca_cert = load_crt(str(job_ca_cert_path))
    basic_constraints = job_ca_cert.extensions.get_extension_for_class(x509.BasicConstraints)
    assert basic_constraints.value.ca is True
    assert basic_constraints.value.path_length == 0
    key_usage = job_ca_cert.extensions.get_extension_for_class(x509.KeyUsage)
    assert key_usage.value.key_cert_sign is True
    assert cert_uri_values(job_ca_cert, CA_URI_KIND) == [JOB_CA_URI_VALUE]
    verify_cert(job_ca_cert, ctx[CtxKey.ROOT_CERT].public_key())
    assert job_ca_cert.not_valid_after_utc <= ctx[CtxKey.ROOT_CERT].not_valid_after_utc


def test_job_ca_reused_on_reprovision(tmp_path):
    workspace = tmp_path / "workspace"
    _provision(workspace, CertBuilder(enable_job_ca=True))
    first_cert = load_crt(str(_kit_dir(workspace, "server1") / ProvFileName.JOB_CA_CERT))

    second_ctx = _provision(workspace, CertBuilder(enable_job_ca=True))

    assert not second_ctx.get(CtxKey.BUILD_ERROR)
    second_cert = load_crt(str(_kit_dir(workspace, "server1") / ProvFileName.JOB_CA_CERT))
    assert first_cert.serial_number == second_cert.serial_number


@pytest.mark.parametrize("value", [0, 1, "true", None, [], {}])
def test_rejects_invalid_enable_job_ca(value):
    with pytest.raises(ValueError, match="enable_job_ca must be a bool"):
        CertBuilder(enable_job_ca=value)


def test_expired_job_ca_regenerated_on_reprovision(tmp_path):
    workspace = tmp_path / "workspace"
    _provision(workspace, CertBuilder(enable_job_ca=True))

    state_file = next(workspace.glob("**/cert.json"))
    state = json.loads(state_file.read_text())
    root_key = load_private_key(state[CtxKey.ROOT_PRI_KEY])
    subject = "job_ca.test-project"
    now = datetime.datetime.now(datetime.timezone.utc)
    _, expired_pub = generate_keys()
    expired_cert = generate_cert(
        Identity(subject),
        Identity("test-project"),
        root_key,
        expired_pub,
        ca=True,
        ca_path_length=0,
        not_valid_before=now - datetime.timedelta(days=2),
        not_valid_after=now - datetime.timedelta(days=1),
    )
    state[subject]["cert"] = serialize_cert(expired_cert).decode("ascii")
    state_file.write_text(json.dumps(state))

    second_ctx = _provision(workspace, CertBuilder(enable_job_ca=True))

    assert not second_ctx.get(CtxKey.BUILD_ERROR)
    new_cert = load_crt(str(_kit_dir(workspace, "server1") / ProvFileName.JOB_CA_CERT))
    assert new_cert.serial_number != expired_cert.serial_number
    assert new_cert.not_valid_after_utc > now


def _cert_state_file(workspace):
    return workspace / "test-project" / "state" / "cert.json"


@pytest.fixture
def default_umask():
    previous = os.umask(0o022)
    yield
    os.umask(previous)


def test_certificate_state_is_created_owner_only(tmp_path, default_umask):
    workspace = tmp_path / "workspace"

    ctx = _provision(workspace, CertBuilder())

    assert not ctx.get(CtxKey.BUILD_ERROR)
    assert stat.S_IMODE(os.stat(_cert_state_file(workspace)).st_mode) == 0o600


def test_reprovision_makes_legacy_certificate_state_owner_only(tmp_path, default_umask):
    workspace = tmp_path / "workspace"
    _provision(workspace, CertBuilder())
    state_file = _cert_state_file(workspace)
    os.chmod(state_file, 0o644)
    saved_root_key = json.loads(state_file.read_text())[CtxKey.ROOT_PRI_KEY]

    ctx = _provision(workspace, CertBuilder())

    assert not ctx.get(CtxKey.BUILD_ERROR)
    assert stat.S_IMODE(os.stat(state_file).st_mode) == 0o600
    assert json.loads(state_file.read_text())[CtxKey.ROOT_PRI_KEY] == saved_root_key
    assert not os.path.exists(f"{state_file}.tmp")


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


def test_supplied_root_cannot_change_when_reusing_cached_certificates(tmp_path):
    project = _make_project()
    identity = Identity("supplied-root")
    key, public_key = generate_keys()
    root = generate_cert(identity, identity, key, public_key, ca=True)
    project.serialized_root_cert = serialize_cert(root)
    project.root_private_key = key
    provisioner = Provisioner(str(tmp_path), [WorkspaceBuilder(), CertBuilder()])
    assert not provisioner.provision(project).get(CtxKey.BUILD_ERROR)

    workspace = tmp_path / project.name
    state_file = workspace / "state" / "cert.json"
    state_before = state_file.read_bytes()
    assert CtxKey.ROOT_CERT not in json.loads(state_before)
    project.add_client("site-2", "test_org", {})

    other_key, other_public_key = generate_keys()
    other_root = generate_cert(identity, identity, other_key, other_public_key, ca=True)
    project.serialized_root_cert = serialize_cert(other_root)
    project.root_private_key = other_key
    rejected = provisioner.provision(project)

    assert rejected.get(CtxKey.BUILD_ERROR)
    assert any("did not issue the cached certificate" in str(error) for error in rejected.get_errors())
    assert state_file.read_bytes() == state_before
    assert not (workspace / "prod_01").exists()

    project.serialized_root_cert = serialize_cert(root)
    project.root_private_key = key
    accepted = provisioner.provision(project)
    assert not accepted.get(CtxKey.BUILD_ERROR), accepted.get_errors()
    new_cert = load_crt(str(workspace / "prod_01" / "site-2" / "startup" / "client.crt"))
    new_cert.verify_directly_issued_by(root)
