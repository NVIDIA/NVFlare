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

"""Tests for push_folder key-load guard in FileTransferModule."""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nvflare.fuel.hci.client import file_transfer
from nvflare.fuel.hci.client.api import AdminAPI
from nvflare.fuel.hci.client.api_spec import AdminConfigKey, CommandContext
from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.hci.client.file_transfer import FileTransferModule
from nvflare.fuel.hci.reg import CommandEntry
from nvflare.fuel.sec.admin_cert_provider import AdminCertFiles, clear_cached_admin_cert_files
from nvflare.lighter.utils import (
    Identity,
    generate_cert,
    generate_keys,
    load_crt_chain,
    serialize_cert,
    serialize_pri_key,
)


def _make_cmd_entry(scope_name="admin", cmd_name="push_folder"):
    """Create a real CommandEntry with a minimal scope mock."""
    scope = MagicMock()
    scope.name = scope_name
    return CommandEntry(
        scope=scope,
        name=cmd_name,
        desc="",
        usage="push_folder <folder>",
        handler=None,
        authz_func=None,
        visible=True,
        confirm=None,
        client_cmd=None,
    )


def _make_push_folder_args_and_ctx(key_path, cert_path, folder_name="test_job"):
    """Build mock args and CommandContext for push_folder."""
    args = [None, folder_name]

    api = MagicMock()
    api.client_key = key_path
    api.client_cert = cert_path
    api.admin_cert_provider_config = None

    ctx = MagicMock()
    ctx.get_command_entry.return_value = _make_cmd_entry()
    ctx.get_api.return_value = api

    return args, ctx


class TestPushFolderKeyGuard:
    """Test that load_private_key_file + sign_folders are skipped when key absent."""

    def _run_push_folder(self, tmp_path, key_path, cert_path):
        """Helper: create upload dir structure and call push_folder."""
        upload_dir = str(tmp_path / "upload")
        download_dir = str(tmp_path / "dl")
        os.makedirs(upload_dir, exist_ok=True)
        os.makedirs(download_dir, exist_ok=True)

        folder_name = "test_job"
        os.makedirs(os.path.join(upload_dir, folder_name), exist_ok=True)

        module = FileTransferModule(upload_dir=upload_dir, download_dir=download_dir)
        args, ctx = _make_push_folder_args_and_ctx(key_path, cert_path, folder_name)

        with (
            patch("nvflare.fuel.hci.client.file_transfer.load_private_key_file") as mock_load,
            patch("nvflare.fuel.hci.client.file_transfer.sign_folders") as mock_sign,
            patch("nvflare.fuel.hci.client.file_transfer.zip_directory_to_file"),
            patch.object(ctx.get_api.return_value, "server_execute", return_value={}),
        ):
            module.push_folder(args, ctx)
            return mock_load, mock_sign

    def test_key_none_skips_signing(self, tmp_path):
        """key_path=None: neither load nor sign called."""
        mock_load, mock_sign = self._run_push_folder(tmp_path, None, None)
        mock_load.assert_not_called()
        mock_sign.assert_not_called()

    def test_key_empty_string_skips_signing(self, tmp_path):
        """key_path='': neither load nor sign called."""
        mock_load, mock_sign = self._run_push_folder(tmp_path, "", None)
        mock_load.assert_not_called()
        mock_sign.assert_not_called()

    def test_key_path_set_but_file_missing_skips_signing(self, tmp_path):
        """key_path points to nonexistent file: guard clause 2 fails, skip."""
        missing_key = str(tmp_path / "nonexistent.key")
        mock_load, mock_sign = self._run_push_folder(tmp_path, missing_key, "cert.crt")
        mock_load.assert_not_called()
        mock_sign.assert_not_called()

    def test_key_present_cert_none_skips_signing(self, tmp_path):
        """Key file exists but cert is None: guard clause 3 fails, skip."""
        key_file = tmp_path / "test.key"
        key_file.write_text("fake key content")
        mock_load, mock_sign = self._run_push_folder(tmp_path, str(key_file), None)
        mock_load.assert_not_called()
        mock_sign.assert_not_called()

    def test_key_present_cert_empty_skips_signing(self, tmp_path):
        """Key file exists but cert is empty string: guard clause 3 fails, skip."""
        key_file = tmp_path / "test.key"
        key_file.write_text("fake key content")
        mock_load, mock_sign = self._run_push_folder(tmp_path, str(key_file), "")
        mock_load.assert_not_called()
        mock_sign.assert_not_called()

    def test_both_present_signing_occurs(self, tmp_path):
        """Key and cert both present: load and sign are called."""
        key_file = tmp_path / "test.key"
        key_file.write_text("fake key content")

        upload_dir = str(tmp_path / "upload")
        download_dir = str(tmp_path / "dl")
        os.makedirs(upload_dir, exist_ok=True)
        os.makedirs(download_dir, exist_ok=True)

        folder_name = "test_job"
        os.makedirs(os.path.join(upload_dir, folder_name), exist_ok=True)

        module = FileTransferModule(upload_dir=upload_dir, download_dir=download_dir)
        args, ctx = _make_push_folder_args_and_ctx(str(key_file), "/path/to/cert.crt", folder_name)

        fake_key = MagicMock()
        with (
            patch("nvflare.fuel.hci.client.file_transfer.load_private_key_file", return_value=fake_key) as mock_load,
            patch("nvflare.fuel.hci.client.file_transfer.sign_folders") as mock_sign,
            patch("nvflare.fuel.hci.client.file_transfer.zip_directory_to_file"),
            patch.object(ctx.get_api.return_value, "server_execute", return_value={}),
        ):
            module.push_folder(args, ctx)
            mock_load.assert_called_once_with(str(key_file))
            mock_sign.assert_called_once()

    def test_sign_folders_exception_returns_error(self, tmp_path):
        """sign_folders raising an exception returns ERROR_RUNTIME instead of crashing."""
        key_file = tmp_path / "test.key"
        key_file.write_text("fake key content")

        upload_dir = str(tmp_path / "upload")
        download_dir = str(tmp_path / "dl")
        os.makedirs(upload_dir, exist_ok=True)
        os.makedirs(download_dir, exist_ok=True)

        folder_name = "test_job"
        os.makedirs(os.path.join(upload_dir, folder_name), exist_ok=True)

        module = FileTransferModule(upload_dir=upload_dir, download_dir=download_dir)
        args, ctx = _make_push_folder_args_and_ctx(str(key_file), "/path/to/cert.crt", folder_name)

        with (
            patch(
                "nvflare.fuel.hci.client.file_transfer.load_private_key_file",
                side_effect=ValueError("corrupted key"),
            ),
        ):
            result = module.push_folder(args, ctx)

        assert result["status"] == APIStatus.ERROR_RUNTIME
        assert "corrupted key" in result["details"]


def test_push_folder_preserves_submit_args_after_folder(tmp_path):
    upload_dir = str(tmp_path / "upload")
    download_dir = str(tmp_path / "dl")
    os.makedirs(os.path.join(upload_dir, "test_job"), exist_ok=True)
    os.makedirs(download_dir, exist_ok=True)

    module = FileTransferModule(upload_dir=upload_dir, download_dir=download_dir)
    args, ctx = _make_push_folder_args_and_ctx(None, None, "test_job")
    args.extend(["--submit-token", "retry-1"])

    with (
        patch("nvflare.fuel.hci.client.file_transfer.zip_directory_to_file"),
        patch.object(ctx.get_api.return_value, "server_execute", return_value={}) as server_execute,
    ):
        result = module.push_folder(args, ctx)

    assert result == {}
    server_execute.assert_called_once()
    command = server_execute.call_args.args[0]
    assert command == "admin.push_folder test_job --submit-token retry-1"


def test_push_folder_refreshes_provider_cert_before_signing(tmp_path):
    upload_dir = str(tmp_path / "upload")
    download_dir = str(tmp_path / "dl")
    folder_name = "test_job"
    os.makedirs(os.path.join(upload_dir, folder_name), exist_ok=True)
    os.makedirs(download_dir, exist_ok=True)

    key_file = tmp_path / "test.key"
    key_file.write_text("fake key content")
    module = FileTransferModule(upload_dir=upload_dir, download_dir=download_dir)
    args, ctx = _make_push_folder_args_and_ctx(str(key_file), "/path/to/cert.crt", folder_name)
    api = ctx.get_api.return_value
    api.ensure_client_cert_valid = MagicMock()
    api.admin_cert_provider_config = {"provider": "step_ca"}
    key = MagicMock()
    cert = MagicMock()
    cert.public_key.return_value = key.public_key.return_value

    with (
        patch("nvflare.fuel.hci.client.file_transfer.load_private_key_file", return_value=key),
        patch("nvflare.fuel.hci.client.file_transfer.load_crt_chain", return_value=[cert]),
        patch("nvflare.fuel.hci.client.file_transfer.sign_folders"),
        patch("nvflare.fuel.hci.client.file_transfer.zip_directory_to_file"),
        patch.object(api, "server_execute", return_value={}) as server_execute,
    ):
        module.push_folder(args, ctx)

    api.ensure_client_cert_valid.assert_called_once_with()
    assert server_execute.call_args.args[0] == "admin.push_folder test_job"


@pytest.mark.parametrize("failure", ["logout", "logout_during_signing", "malformed_certificate", "mismatched_key"])
def test_provider_job_submission_blocks_upload_when_signing_credentials_are_unusable(tmp_path, monkeypatch, failure):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    root_key, root_pub = generate_keys()
    root_identity = Identity("root")
    root_path = tmp_path / "rootCA.pem"
    root_path.write_bytes(serialize_cert(generate_cert(root_identity, root_identity, root_key, root_pub, ca=True)))
    admin_key, admin_pub = generate_keys()
    admin_identity = Identity("admin@example.com", "nvidia", "project_admin")
    provider_cert = generate_cert(admin_identity, root_identity, root_key, admin_pub)
    cert_path, key_path = tmp_path / "admin.crt", tmp_path / "admin.key"
    cert_path.write_bytes(serialize_cert(provider_cert))
    key_path.write_bytes(serialize_pri_key(admin_key))
    provider_config = {"provider": "test:obtain"}

    def issue(config, root_ca_file):
        return AdminCertFiles(client_cert=str(cert_path), client_key=str(key_path))

    monkeypatch.setattr("nvflare.fuel.sec.admin_cert_provider._load_provider", lambda provider: issue)
    api = AdminAPI(
        user_name=admin_identity.name,
        admin_config={AdminConfigKey.CA_CERT: str(root_path), AdminConfigKey.ADMIN_CERT_PROVIDER: provider_config},
        cmd_modules=[],
    )
    api.server_sess_active = True
    assert Path(api.client_key).is_file()
    assert Path(api.client_cert).is_file()
    cleared = []

    def logout():
        cleared.append(clear_cached_admin_cert_files(provider_config, str(root_path)))

    if failure == "logout":
        logout()
    elif failure == "logout_during_signing":
        # Clear the cache after reading both credentials but before the signer copies the certificate.
        def read_then_logout(path):
            chain = load_crt_chain(path)
            logout()
            return chain

        monkeypatch.setattr(file_transfer, "load_crt_chain", read_then_logout)
    elif failure == "malformed_certificate":
        Path(api.client_cert).write_bytes(b"unusable certificate")
    else:
        Path(api.client_key).write_bytes(serialize_pri_key(root_key))

    upload_dir, download_dir = tmp_path / "upload", tmp_path / "download"
    job = upload_dir / "test_job"
    job.mkdir(parents=True)
    (job / "meta.json").write_text("{}")
    download_dir.mkdir()
    module = FileTransferModule(str(upload_dir), str(download_dir))
    ctx = CommandContext()
    ctx.set_api(api)
    ctx.set_command_entry(_make_cmd_entry())

    def unexpected_upload(command, cmd_ctx):
        Path(cmd_ctx.get_requester().file_name).unlink()
        pytest.fail("An upload was attempted with unusable provider signing credentials.")

    monkeypatch.setattr(api, "server_execute", unexpected_upload)

    result = module.push_folder(["push_folder", job.name], ctx)

    assert result["status"] == APIStatus.ERROR_CERT
    assert "sign in again" in result["details"]
    assert ctx.get_requester() is None
    if failure.startswith("logout"):
        assert cleared == [1]
        assert not Path(api.client_key).exists()


@pytest.mark.parametrize("has_refresh_hook", [True, False])
def test_push_folder_stops_when_certificate_refresh_fails_or_is_missing(tmp_path, has_refresh_hook):
    upload_dir = tmp_path / "upload"
    (upload_dir / "test_job").mkdir(parents=True)
    download_dir = tmp_path / "dl"
    download_dir.mkdir()
    key_file = tmp_path / "test.key"
    key_file.write_text("fake key content")
    module = FileTransferModule(upload_dir=str(upload_dir), download_dir=str(download_dir))
    args, ctx = _make_push_folder_args_and_ctx(str(key_file), "/path/to/cert.crt")
    api = ctx.get_api.return_value
    if has_refresh_hook:
        api.ensure_client_cert_valid.side_effect = ValueError("certificate provider failed")
    else:
        del api.ensure_client_cert_valid

    with (
        patch("nvflare.fuel.hci.client.file_transfer.sign_folders") as sign,
        patch("nvflare.fuel.hci.client.file_transfer.zip_directory_to_file") as zip_folder,
    ):
        result = module.push_folder(args, ctx)

    assert result["status"] == APIStatus.ERROR_RUNTIME
    assert "Failed to refresh admin certificate" in result["details"]
    sign.assert_not_called()
    zip_folder.assert_not_called()
    api.server_execute.assert_not_called()


def test_push_folder_reconnects_when_cell_is_missing_after_failed_renewal_reconnect(tmp_path):
    upload_dir = str(tmp_path / "upload")
    download_dir = str(tmp_path / "dl")
    folder_name = "test_job"
    os.makedirs(os.path.join(upload_dir, folder_name), exist_ok=True)
    os.makedirs(download_dir, exist_ok=True)

    key_file = tmp_path / "test.key"
    key_file.write_text("fake key content")
    module = FileTransferModule(upload_dir=upload_dir, download_dir=download_dir)
    args, ctx = _make_push_folder_args_and_ctx(str(key_file), "/path/to/cert.crt", folder_name)
    api = ctx.get_api.return_value
    api.ensure_client_cert_valid = MagicMock(return_value=False)
    api.cell = None
    api.is_ready.return_value = False
    api.login.return_value = {"status": APIStatus.SUCCESS}

    with (
        patch("nvflare.fuel.hci.client.file_transfer.load_private_key_file", return_value=MagicMock()),
        patch("nvflare.fuel.hci.client.file_transfer.sign_folders"),
        patch("nvflare.fuel.hci.client.file_transfer.zip_directory_to_file"),
        patch.object(api, "server_execute", return_value={}),
    ):
        result = module.push_folder(args, ctx)

    assert result == {}
    api.connect.assert_called_once_with()
    api.login.assert_called_once_with()


def test_push_folder_retries_login_when_cell_exists_but_session_is_not_ready(tmp_path):
    upload_dir = str(tmp_path / "upload")
    download_dir = str(tmp_path / "dl")
    folder_name = "test_job"
    os.makedirs(os.path.join(upload_dir, folder_name), exist_ok=True)
    os.makedirs(download_dir, exist_ok=True)

    key_file = tmp_path / "test.key"
    key_file.write_text("fake key content")
    module = FileTransferModule(upload_dir=upload_dir, download_dir=download_dir)
    args, ctx = _make_push_folder_args_and_ctx(str(key_file), "/path/to/cert.crt", folder_name)
    api = ctx.get_api.return_value
    api.ensure_client_cert_valid = MagicMock(return_value=False)
    api.cell = object()
    api.is_ready.return_value = False
    api.login.side_effect = [
        {"status": APIStatus.ERROR_RUNTIME, "details": "temporary login failure"},
        {"status": APIStatus.SUCCESS},
    ]

    with (
        patch("nvflare.fuel.hci.client.file_transfer.load_private_key_file", return_value=MagicMock()),
        patch("nvflare.fuel.hci.client.file_transfer.sign_folders"),
        patch("nvflare.fuel.hci.client.file_transfer.zip_directory_to_file"),
        patch.object(api, "server_execute", return_value={}) as server_execute,
    ):
        first_result = module.push_folder(args, ctx)
        second_result = module.push_folder(args, ctx)

    assert first_result["status"] == APIStatus.ERROR_RUNTIME
    assert second_result == {}
    assert api.connect.call_count == 2
    assert api.login.call_count == 2
    server_execute.assert_called_once()
