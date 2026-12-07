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

import ctypes
import datetime
import errno
import json
import os
import stat
import sys
from unittest.mock import patch

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.x509.oid import NameOID

from nvflare.fuel.sec.cert_uri import CA_URI_KIND, JOB_CA_URI_VALUE, cert_uri_values
from nvflare.lighter.constants import CtxKey, ParticipantType, ProvFileName
from nvflare.lighter.entity import Participant, Project
from nvflare.lighter.impl.cert import CertBuilder, _CertState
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


def test_certificate_state_is_private_on_first_and_repeat_provision(tmp_path):
    previous_umask = os.umask(0o022)
    try:
        ctx = _provision(tmp_path, CertBuilder())
    finally:
        os.umask(previous_umask)

    assert ctx[CtxKey.PROVISION_SUCCESS], ctx.get_errors()
    state_dir = tmp_path / "test-project" / "state"
    cert_file = state_dir / "cert.json"
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(cert_file.stat().st_mode) == 0o600

    original_state = cert_file.read_bytes()
    state_dir.chmod(0o755)
    cert_file.chmod(0o644)
    ctx = _provision(tmp_path, CertBuilder())

    assert ctx[CtxKey.PROVISION_SUCCESS], ctx.get_errors()
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE(cert_file.stat().st_mode) == 0o600
    assert cert_file.read_bytes() == original_state


def test_provision_without_cert_builder_preserves_shared_state(tmp_path):
    project = _make_project()
    state_dir = tmp_path / project.name / "state"
    state_dir.mkdir(parents=True)
    state_dir.chmod(0o750)
    custom_file = state_dir / "builder-state"
    custom_file.write_text("custom state")

    ctx = Provisioner(str(tmp_path), [WorkspaceBuilder()]).provision(project)

    assert ctx[CtxKey.PROVISION_SUCCESS], ctx.get_errors()
    assert not ctx.get_warnings()
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o750
    assert list(state_dir.iterdir()) == [custom_file]


def test_new_private_keys_are_hidden_from_existing_state_readers(tmp_path):
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    cert_file = state_dir / "cert.json"
    cert_file.write_text("{}")
    cert_file.chmod(0o644)

    with cert_file.open() as legacy_reader:
        state = _CertState(str(state_dir))
        state.add_subject_pri_key("new-site", "new private key")
        state.persist()
        assert json.load(legacy_reader) == {}
    assert _CertState(str(state_dir)).get_subject_pri_key("new-site") == "new private key"


def test_failed_state_write_preserves_saved_keys(tmp_path):
    cert_file = tmp_path / "cert.json"
    cert_file.write_text('{"root_pri_key": "saved key"}')
    state = _CertState(str(tmp_path))
    state.content["invalid"] = object()
    with pytest.raises(TypeError):
        state.persist()
    assert list(tmp_path.iterdir()) == [cert_file]
    assert cert_file.read_text() == '{"root_pri_key": "saved key"}'


@pytest.mark.parametrize("fail_at", [None, "file", "directory"])
def test_certificate_state_syncs_before_and_after_replace(tmp_path, fail_at):
    cert_file = tmp_path / "cert.json"
    cert_file.write_text("{}")
    state = _CertState(str(tmp_path))
    state.set_root_pri_key("new key")
    synced = []

    def sync(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            assert info.st_ino == tmp_path.stat().st_ino
            assert json.loads(cert_file.read_text()) == state.content
            synced.append("directory")
        else:
            assert info.st_size > 0
            assert cert_file.read_text() == "{}"
            synced.append("file")
        if synced[-1] == fail_at:
            raise OSError(errno.EIO, "sync failed")

    with patch("os.fsync", side_effect=sync):
        if fail_at:
            with pytest.raises(OSError, match="sync failed"):
                state.persist()
        else:
            state.persist()
    assert synced == (["file"] if fail_at == "file" else ["file", "directory"])
    assert json.loads(cert_file.read_text()) == ({} if fail_at == "file" else state.content)


def test_certificate_state_permission_error_identifies_owner_and_path(tmp_path):
    cert_file = tmp_path / "cert.json"
    cert_file.write_text("{}")
    denied = PermissionError(errno.EPERM, os.strerror(errno.EPERM))
    with patch("os.fchmod", side_effect=[None, denied]), pytest.raises(PermissionError, match="owner") as exc:
        _CertState(str(tmp_path))
    assert exc.value.errno == errno.EPERM
    assert exc.value.filename == str(cert_file)


@pytest.mark.parametrize("foreign_entry", ["directory", "file"])
def test_signing_rejects_foreign_owner_before_changing_permissions(tmp_path, foreign_entry):
    cert_file = tmp_path / "cert.json"
    cert_file.write_text("{}")
    tmp_path.chmod(0o750)
    cert_file.chmod(0o640)
    foreign_path = tmp_path if foreign_entry == "directory" else cert_file
    foreign_inode = foreign_path.stat().st_ino
    fstat, stat_path = os.fstat, os.stat

    def foreign_owner(info):
        if info.st_ino != foreign_inode:
            return info
        fields = list(info)
        fields[stat.ST_UID] = os.geteuid() + 1
        return os.stat_result(fields)

    with (
        patch("os.fstat", side_effect=lambda fd: foreign_owner(fstat(fd))),
        patch("os.stat", side_effect=lambda *args, **kwargs: foreign_owner(stat_path(*args, **kwargs))),
        pytest.raises(PermissionError, match="owner") as exc,
    ):
        _CertState(str(tmp_path))
    assert exc.value.filename == str(foreign_path)
    assert stat.S_IMODE(tmp_path.stat().st_mode) == 0o750
    assert stat.S_IMODE(cert_file.stat().st_mode) == 0o640


def test_certificate_state_rejects_unenforced_owner_only_permissions(tmp_path):
    cert_file = tmp_path / "cert.json"
    cert_file.write_text("{}")
    cert_file.chmod(0o644)
    with patch("os.fchmod"), pytest.raises(PermissionError, match="owner-only") as exc:
        _CertState(str(tmp_path))
    assert exc.value.filename == str(cert_file)


def test_unsupported_macos_acl_identifies_filesystem_and_path(tmp_path):
    with (
        patch("nvflare.lighter.utils.sys.platform", "darwin"),
        patch("nvflare.lighter.utils.ctypes.CDLL") as libc,
        patch("ctypes.get_errno", return_value=errno.ENOTSUP),
        pytest.raises(OSError, match="filesystem") as exc,
    ):
        libc.return_value.acl_init.return_value = 1
        libc.return_value.acl_set_fd.return_value = -1
        _CertState(str(tmp_path))
    assert exc.value.errno == errno.ENOTSUP
    assert exc.value.filename == str(tmp_path)


@pytest.mark.parametrize("linked_entry", ["state", "cert.json", "hard-linked cert.json"])
def test_certificate_state_does_not_follow_links(tmp_path, linked_entry):
    project_dir = tmp_path / "test-project"
    state_dir = project_dir / "state"
    state_dir.mkdir(parents=True)
    state = _CertState(str(state_dir))

    outside = tmp_path / "outside"
    outside.mkdir()
    outside.chmod(0o755)
    target = outside / "cert.json"
    target.write_text('{"original": true}')
    target.chmod(0o644)
    if linked_entry == "state":
        state_dir.rmdir()
        state_dir.symlink_to(outside, target_is_directory=True)
    elif linked_entry == "cert.json":
        (state_dir / "cert.json").symlink_to(target)
    else:
        (state_dir / "cert.json").hardlink_to(target)

    ctx = _provision(tmp_path, CertBuilder())
    assert ctx.get(CtxKey.BUILD_ERROR)
    assert not (project_dir / "wip").exists()
    with pytest.raises(OSError):
        _CertState(str(state_dir))
    with pytest.raises(OSError):
        state.persist()

    ctx = Provisioner(str(tmp_path), [WorkspaceBuilder()]).provision(_make_project())
    assert ctx[CtxKey.PROVISION_SUCCESS], ctx.get_errors()
    assert any(str(state_dir) in warning for warning in ctx.get_warnings())
    assert stat.S_IMODE(outside.stat().st_mode) == 0o755
    assert stat.S_IMODE(target.stat().st_mode) == 0o644
    assert target.read_text() == '{"original": true}'


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS extended ACLs")
@pytest.mark.parametrize("existing", [False, True], ids=["fresh", "legacy"])
def test_certificate_state_clears_inherited_acl(tmp_path, existing):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.acl_from_text.restype = libc.acl_get_file.restype = ctypes.c_void_p
    acl_type_extended = 0x100  # macOS sys/acl.h

    def has_acl(path):
        assert path.exists()
        acl = ctypes.c_void_p(libc.acl_get_file(os.fsencode(path), acl_type_extended))
        if acl:
            libc.acl_free(acl)
            return True
        assert ctypes.get_errno() == errno.ENOENT
        return False

    grant = b"!#acl 1\ngroup::everyone::allow,file_inherit,directory_inherit:read,execute\n"
    acl = ctypes.c_void_p(libc.acl_from_text(grant))
    assert acl
    try:
        assert libc.acl_set_file(os.fsencode(tmp_path), acl_type_extended, acl) == 0
    finally:
        libc.acl_free(acl)

    state_dir = tmp_path / "test-project" / "state"
    cert_file = state_dir / "cert.json"
    if existing:
        state_dir.mkdir(mode=0o700, parents=True)
        cert_file.touch(mode=0o600)
        assert has_acl(state_dir) and has_acl(cert_file)

    ctx = Provisioner(str(tmp_path), [WorkspaceBuilder()]).provision(_make_project())
    assert ctx[CtxKey.PROVISION_SUCCESS], ctx.get_errors()
    assert not has_acl(state_dir)
    if not existing:
        _CertState(str(state_dir)).persist()
    assert not has_acl(cert_file)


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
