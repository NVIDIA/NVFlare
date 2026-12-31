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
import os
import stat
import tempfile
import zipfile
from contextlib import suppress
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from nvflare.app_opt.job_launcher.workspace_cell_transfer import (
    BOOTSTRAP_CONNECT_TIMEOUT,
    ENV_PERSISTENT_WORKSPACE,
    ENV_WORKSPACE_OWNER_FQCN,
    ENV_WORKSPACE_TRANSFER_TOKEN,
    WORKSPACE_READY_FILE,
    WorkspaceTransferManager,
    _bootstrap_auth_identity_map,
    _bootstrap_credentials,
    _create_bootstrap_cell,
    _hash_file,
    _initialize_workspace_config,
    _install_job_cert,
    _wait_for_bootstrap_ready,
    _zip_results_to_file,
    _zip_workspace_to_file,
    download_workspace,
    make_workspace_transfer_fqcn,
    upload_results,
    upload_results_on_shutdown,
    workspace_download_complete,
)
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.core_cell import CoreCell
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.identity import CellIdentityResolver
from nvflare.fuel.f3.cellnet.utils import make_reply, new_cell_message
from nvflare.fuel.f3.comm_config import DEFAULT_MAX_MSG_SIZE, CommConfigurator
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.stats_pool import StatsPoolManager
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.lighter.utils import Identity, generate_cert, generate_keys
from nvflare.private.fed.resource_stats.handoff import write_terminal_handoff
from nvflare.private.fed.utils.job_cert_utils import job_cert_uris
from tests.timing_utils import isolate_time

JOB_ID = "abc12345-dead-beef-0000-111122223333"


def _write_file(path: str, content: bytes = b"data") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(content)


def _make_workspace(root: str, job_id: str) -> None:
    _write_file(os.path.join(root, "local", "resources.json"), b'{"resources":{}}')
    _write_file(os.path.join(root, job_id, "app", "config", "config_train.json"), b'{"rounds":3}')


def _make_zip(path: str, entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)


def _make_zip_with_symlink(path: str, link_name: str, link_target: str, file_entries: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo(link_name)
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, link_target)
        for name, content in file_entries.items():
            zf.writestr(name, content)


class _FakeCell:
    def __init__(self, fqcn="owner.cell", reply=None, backbone_ready=True, connected=True):
        self._fqcn = fqcn
        self.reply = reply
        self.callbacks = {}
        self.requests = []
        self.backbone_ready = backbone_ready
        self.connected = connected

    def get_fqcn(self):
        return self._fqcn

    def register_request_cb(self, channel, topic, cb):
        self.callbacks[(channel, topic)] = cb

    def send_request(self, **kwargs):
        self.requests.append(kwargs)
        if callable(self.reply):
            return self.reply(kwargs)
        return self.reply

    def is_backbone_ready(self):
        if callable(self.backbone_ready):
            return self.backbone_ready()
        return self.backbone_ready

    def is_cell_connected(self, _target_fqcn):
        if callable(self.connected):
            return self.connected()
        return self.connected

    def stop(self):
        pass


class TestGetOrCreate:
    @pytest.mark.parametrize("owner_fqcn, owner_cn", [("server", "server"), ("site-1", "site-1")])
    def test_bootstrap_fqcn_is_accepted_by_job_cert_binding(self, owner_fqcn, owner_cn):
        resolver = CellIdentityResolver(local_fqcn=owner_fqcn, prefix_identity_map={owner_fqcn: owner_cn})
        fqcn = make_workspace_transfer_fqcn(owner_fqcn, JOB_ID)

        def job_credential(job_id):
            key, pub_key = generate_keys()
            return generate_cert(
                Identity(owner_cn), Identity(owner_cn), key, pub_key, uri_names=job_cert_uris(owner_fqcn, job_id)
            )

        resolver.require_match(fqcn, owner_cn, "bootstrap", peer_cert=job_credential(JOB_ID))
        with pytest.raises(ValueError, match="outside that scope"):
            resolver.require_match(fqcn, owner_cn, "bootstrap", peer_cert=job_credential("other-job"))

    def test_returns_same_manager_for_same_cell(self):
        owner_cell = _FakeCell(fqcn="site-1.parent")
        first = WorkspaceTransferManager.get_or_create(owner_cell)
        second = WorkspaceTransferManager.get_or_create(owner_cell)
        try:
            assert first is second
        finally:
            # handlers are registered once per (channel, topic); same manager means one pair
            assert len(owner_cell.callbacks) == 2


class TestWorkspaceTransferManager:
    def test_workspace_bundle_excludes_internal_study_config_files(self):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            _make_workspace(ws_root, JOB_ID)
            _write_file(
                os.path.join(ws_root, "local", "study_data.yaml"),
                b"study-a:\n  training:\n    source: nvfldata\n    mode: ro\n",
            )
            _write_file(os.path.join(ws_root, "local", "study_runtime.yaml"), b"format_version: 2\nstudies: {}\n")
            _write_file(os.path.join(ws_root, "local", "custom", "helper.py"), b"VALUE = 1\n")
            zip_path = os.path.join(tmp, "workspace.zip")

            _zip_workspace_to_file(ws_root, JOB_ID, zip_path)

            with zipfile.ZipFile(zip_path) as zf:
                names = set(zf.namelist())
            assert "local/resources.json" in names
            assert "local/custom/helper.py" in names
            assert f"{JOB_ID}/app/config/config_train.json" in names
            assert "local/study_data.yaml" not in names
            assert "local/study_runtime.yaml" not in names
            assert "local/datasets.yaml" not in names  # the site has none

    @pytest.mark.parametrize(
        "study, expected",
        [("oncology", ["clinical_records"]), ("cardiology", ["echo"]), ("default", [])],
    )
    def test_workspace_bundle_carries_only_the_jobs_study_part_of_datasets_yaml(self, study, expected):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            _make_workspace(ws_root, JOB_ID)
            _write_file(
                os.path.join(ws_root, "local", "datasets.yaml"),
                b"format_version: 1\n"
                b"studies:\n"
                b"  oncology: {datasets: {clinical_records: {type: parquet, uri: 'file:///data/oncology/clinical_records'}}}\n"
                b"  cardiology: {datasets: {echo: {type: csv, uri: 'file:///data/cardiology/echo.csv'}}}\n"
                b"usage: {catalog: {limits: {max_records: 5}}}\n",
            )
            zip_path = os.path.join(tmp, "workspace.zip")

            _zip_workspace_to_file(ws_root, JOB_ID, zip_path, study)

            with zipfile.ZipFile(zip_path) as zf:
                part = yaml.safe_load(zf.read("local/datasets.yaml"))
            assert [name for entry in part["studies"].values() for name in entry["datasets"]] == expected
            assert set(part["studies"]) <= {study}
            assert part["usage"] == {"catalog": {"limits": {"max_records": 5}}}

    @pytest.mark.parametrize(
        "uri",
        [
            "jdbc:sqlserver://db:1433;password=SECRET",
            "jdbc:mysql://user:SECRET@db/study",
            "postgresql://db/study?sslpassword=SECRET",
        ],
    )
    def test_database_password_is_not_bundled(self, tmp_path, uri, caplog):
        root = tmp_path / "site"
        _make_workspace(str(root), JOB_ID)
        dataset = {"type": "sql", "uri": uri}
        config = {"format_version": 1, "studies": {"oncology": {"datasets": {"echo": dataset}}}}
        (root / "local" / "datasets.yaml").write_text(yaml.safe_dump(config))
        bundle = tmp_path / "workspace.zip"

        _zip_workspace_to_file(str(root), JOB_ID, str(bundle), "oncology")

        with zipfile.ZipFile(bundle) as zf:
            part = zf.read("local/datasets.yaml").decode()
        assert "SECRET" not in part + caplog.text
        assert "invalid_site_configuration" in yaml.safe_load(part)

    def test_an_invalid_site_file_reaches_the_job_as_a_rejected_part(self):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            _make_workspace(ws_root, JOB_ID)
            _write_file(
                os.path.join(ws_root, "local", "datasets.yaml"),
                b"format_version: 1\nstudies:\n  cardiology: {datasets: {echo: {type: csv}}}\n",  # no uri: invalid
            )
            zip_path = os.path.join(tmp, "workspace.zip")

            _zip_workspace_to_file(ws_root, JOB_ID, zip_path, "oncology")

            with zipfile.ZipFile(zip_path) as zf:
                part = zf.read("local/datasets.yaml")
            assert b"cardiology" not in part and b"echo" not in part
            assert "invalid_site_configuration" in yaml.safe_load(part)

    def test_configmap_backing_files_do_not_bypass_filtering(self):
        # local/ as kubelet projects a ConfigMap: real files in ..<timestamp>/, visible names linked through ..data
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            _make_workspace(ws_root, JOB_ID)
            local = os.path.join(ws_root, "local")
            backing = os.path.join(local, "..2026_11_14_00_00_00.123456789")
            _write_file(
                os.path.join(backing, "datasets.yaml"),
                b"format_version: 1\nstudies:\n  oncology: {datasets: {clinical_records: {type: parquet, uri: 'file:///o'}}}\n"
                b"  cardiology: {datasets: {echo: {type: csv, uri: 'file:///e'}}}\n",
            )
            _write_file(os.path.join(backing, "study_runtime.yaml"), b"format_version: 2\nstudies: {}\n")
            _write_file(os.path.join(backing, "site.json"), b"{}")
            os.symlink(os.path.basename(backing), os.path.join(local, "..data"))
            for name in ("datasets.yaml", "study_runtime.yaml", "site.json"):
                os.symlink(os.path.join("..data", name), os.path.join(local, name))
            zip_path = os.path.join(tmp, "workspace.zip")

            _zip_workspace_to_file(ws_root, JOB_ID, zip_path, "oncology")

            with zipfile.ZipFile(zip_path) as zf:
                names = set(zf.namelist())
                assert not any("/.." in name for name in names)
                assert "local/study_runtime.yaml" not in names
                assert zf.read("local/site.json") == b"{}"  # visible files keep their content
                assert b"cardiology" not in b"".join(zf.read(name) for name in names if name.startswith("local/"))
                assert list(yaml.safe_load(zf.read("local/datasets.yaml"))["studies"]) == ["oncology"]

    def test_the_download_sends_the_study_given_at_add_job(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root:
            _make_workspace(ws_root, JOB_ID)
            _write_file(
                os.path.join(ws_root, "local", "datasets.yaml"),
                b"format_version: 1\nstudies:\n  oncology: {datasets: {clinical_records: {type: parquet, uri: 'file:///o'}}}\n"
                b"  cardiology: {datasets: {echo: {type: csv, uri: 'file:///e'}}}\n",
            )
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            transfer_token = manager.add_job(JOB_ID, ws_root, "oncology")
            sent = {}

            def add_file(downloader, file_name):
                with zipfile.ZipFile(file_name) as zf:
                    sent["part"] = yaml.safe_load(zf.read("local/datasets.yaml"))
                return "ref-1"

            fake_downloader = MagicMock()
            fake_downloader.tx_id = "tx-1"
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.ObjectDownloader",
                lambda *args, **kwargs: fake_downloader,
            )
            monkeypatch.setattr("nvflare.app_opt.job_launcher.workspace_cell_transfer.add_file", add_file)
            request = new_cell_message({}, {"job_id": JOB_ID, "transfer_token": transfer_token})
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            manager._handle_prepare_download(request)

            assert list(sent["part"]["studies"]) == ["oncology"]

    @pytest.mark.parametrize("worker_template", ["worker.yaml", r"worker\private.yaml"])
    def test_workspace_bundle_excludes_study_runtime_pod_templates(self, worker_template):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            _make_workspace(ws_root, JOB_ID)
            _write_file(
                os.path.join(ws_root, "local", "study_runtime.yaml"),
                (
                    "format_version: 2\n"
                    "studies:\n"
                    "  study-a:\n"
                    "    pod_template: pod_specs/h100-pod.yaml\n"
                    f"    worker_pod_template: 'pod_specs/{worker_template}'\n"
                    "  study-b:\n"
                    "    pod_template:\n"
                    "      spec: {}\n"
                ).encode(),
            )
            _write_file(os.path.join(ws_root, "local", "pod_specs", "h100-pod.yaml"), b"kind: Pod\n")
            _write_file(os.path.join(ws_root, "local", "pod_specs", worker_template), b"kind: Pod\n")
            _write_file(os.path.join(ws_root, "local", "custom", "helper.py"), b"VALUE = 1\n")
            zip_path = os.path.join(tmp, "workspace.zip")

            _zip_workspace_to_file(ws_root, JOB_ID, zip_path)

            with zipfile.ZipFile(zip_path) as zf:
                names = set(zf.namelist())
            assert "local/resources.json" in names
            assert "local/custom/helper.py" in names
            assert f"{JOB_ID}/app/config/config_train.json" in names
            assert "local/study_runtime.yaml" not in names
            assert "local/pod_specs/h100-pod.yaml" not in names
            assert "local/pod_specs/" + worker_template.replace(os.sep, "/") not in names

    @pytest.mark.parametrize("zip_fn", [_zip_workspace_to_file, _zip_results_to_file])
    def test_bundles_preserve_job_directories_starting_with_two_dots(self, zip_fn, tmp_path):
        output = tmp_path / JOB_ID / "..results" / "metrics.json"
        output.parent.mkdir(parents=True)
        output.write_bytes(b'{"score": 1}')
        bundle = tmp_path / "bundle.zip"

        zip_fn(str(tmp_path), JOB_ID, str(bundle))

        with zipfile.ZipFile(bundle) as zf:
            assert zf.read(f"{JOB_ID}/..results/metrics.json") == b'{"score": 1}'

    @pytest.mark.parametrize("zip_fn", [_zip_workspace_to_file, _zip_results_to_file])
    def test_bundles_exclude_job_credential(self, zip_fn):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            _make_workspace(ws_root, JOB_ID)
            _write_file(os.path.join(ws_root, JOB_ID, "job_cert", "job.crt"), b"cert")
            _write_file(os.path.join(ws_root, JOB_ID, "job_cert", "job.key"), b"key")
            zip_path = os.path.join(tmp, "bundle.zip")

            zip_fn(ws_root, JOB_ID, zip_path)

            with zipfile.ZipFile(zip_path) as zf:
                names = set(zf.namelist())
            assert f"{JOB_ID}/app/config/config_train.json" in names
            assert not any(name.startswith(f"{JOB_ID}/job_cert/") for name in names)

    def test_prepare_download_returns_ref_for_valid_token(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root:
            _make_workspace(ws_root, JOB_ID)
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            transfer_token = manager.add_job(JOB_ID, ws_root)

            fake_downloader = MagicMock()
            fake_downloader.tx_id = "tx-1"
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.ObjectDownloader",
                lambda *args, **kwargs: fake_downloader,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.add_file",
                lambda downloader, file_name: "ref-1",
            )

            request = new_cell_message({}, {"job_id": JOB_ID, "transfer_token": transfer_token})
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            reply = manager._handle_prepare_download(request)
            try:
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
                assert reply.payload["ref_id"] == "ref-1"
                bundle_path = manager.jobs[JOB_ID].download_bundle_path
                assert os.path.exists(bundle_path)
                assert reply.payload["sha256"] == _hash_file(bundle_path)
            finally:
                manager.remove_job(JOB_ID)

    def test_prepare_download_rejects_wrong_token(self):
        with tempfile.TemporaryDirectory() as ws_root:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            manager.add_job(JOB_ID, ws_root)
            request = new_cell_message({}, {"job_id": JOB_ID, "transfer_token": "wrong-token"})
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            try:
                reply = manager._handle_prepare_download(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED
            finally:
                manager.remove_job(JOB_ID)

    def test_prepare_download_allows_missing_origin_when_token_matches(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root:
            _make_workspace(ws_root, JOB_ID)
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            transfer_token = manager.add_job(JOB_ID, ws_root)

            fake_downloader = MagicMock()
            fake_downloader.tx_id = "tx-1"
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.ObjectDownloader",
                lambda *args, **kwargs: fake_downloader,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.add_file",
                lambda downloader, file_name: "ref-1",
            )

            request = new_cell_message({}, {"job_id": JOB_ID, "transfer_token": transfer_token})
            try:
                reply = manager._handle_prepare_download(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
            finally:
                manager.remove_job(JOB_ID)

    def test_prepare_download_returns_error_when_bundle_creation_fails(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            transfer_token = manager.add_job(JOB_ID, ws_root)

            def _boom(*_args, **_kwargs):
                raise OSError("disk full")

            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._zip_workspace_to_file",
                _boom,
            )

            request = new_cell_message({}, {"job_id": JOB_ID, "transfer_token": transfer_token})
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            try:
                reply = manager._handle_prepare_download(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
                assert "failed to prepare workspace download" in reply.get_header(MessageHeaderKey.ERROR)
            finally:
                manager.remove_job(JOB_ID)

    def test_publish_results_extracts_job_dir_only(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            transfer_token = manager.add_job(JOB_ID, ws_root)

            zip_path = os.path.join(tmp, "results.zip")
            _make_zip(zip_path, {f"{JOB_ID}/result.txt": b"done"})
            zip_sha = _hash_file(zip_path)

            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file",
                lambda **kwargs: (None, zip_path),
            )

            request = new_cell_message(
                {},
                {"job_id": JOB_ID, "ref_id": "ref-1", "transfer_token": transfer_token, "sha256": zip_sha},
            )
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            try:
                reply = manager._handle_publish_results(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
                with open(os.path.join(ws_root, JOB_ID, "result.txt"), "rb") as fh:
                    assert fh.read() == b"done"
                assert JOB_ID not in manager.jobs
            finally:
                manager.remove_job(JOB_ID)

    def test_publish_results_rejects_other_job_dir(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            transfer_token = manager.add_job(JOB_ID, ws_root)

            zip_path = os.path.join(tmp, "results.zip")
            _make_zip(zip_path, {"other-job/result.txt": b"oops"})
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file",
                lambda **kwargs: (None, zip_path),
            )

            request = new_cell_message(
                {},
                {"job_id": JOB_ID, "ref_id": "ref-1", "transfer_token": transfer_token},
            )
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            try:
                reply = manager._handle_publish_results(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
                assert not os.path.exists(os.path.join(ws_root, "other-job", "result.txt"))
            finally:
                manager.remove_job(JOB_ID)

    def test_publish_results_rejects_symlink_entries(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            transfer_token = manager.add_job(JOB_ID, ws_root)

            zip_path = os.path.join(tmp, "results-symlink.zip")
            _make_zip_with_symlink(
                zip_path,
                f"{JOB_ID}/link",
                "../../startup",
                {f"{JOB_ID}/link/result.txt": b"oops"},
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file",
                lambda **kwargs: (None, zip_path),
            )

            request = new_cell_message(
                {},
                {"job_id": JOB_ID, "ref_id": "ref-1", "transfer_token": transfer_token},
            )
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            try:
                reply = manager._handle_publish_results(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
                assert "symlink not allowed" in reply.get_header(MessageHeaderKey.ERROR)
            finally:
                manager.remove_job(JOB_ID)

    def test_publish_results_returns_error_on_unexpected_os_error(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            transfer_token = manager.add_job(JOB_ID, ws_root)

            zip_path = os.path.join(tmp, "results.zip")
            _make_zip(zip_path, {f"{JOB_ID}/result.txt": b"done"})
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file",
                lambda **kwargs: (None, zip_path),
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.os.makedirs",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
            )

            request = new_cell_message(
                {},
                {"job_id": JOB_ID, "ref_id": "ref-1", "transfer_token": transfer_token},
            )
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            try:
                reply = manager._handle_publish_results(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
                assert "unexpected error processing results" in reply.get_header(MessageHeaderKey.ERROR)
            finally:
                manager.remove_job(JOB_ID)

    def test_publish_results_rejects_wrong_token(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            manager.add_job(JOB_ID, ws_root)

            zip_path = os.path.join(tmp, "results.zip")
            _make_zip(zip_path, {f"{JOB_ID}/result.txt": b"done"})
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file",
                lambda **kwargs: (None, zip_path),
            )

            request = new_cell_message(
                {},
                {"job_id": JOB_ID, "ref_id": "ref-1", "transfer_token": "wrong-token"},
            )
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            try:
                reply = manager._handle_publish_results(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.UNAUTHENTICATED
            finally:
                manager.remove_job(JOB_ID)

    def test_publish_results_requires_origin_for_download(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            transfer_token = manager.add_job(JOB_ID, ws_root)

            zip_path = os.path.join(tmp, "results.zip")
            _make_zip(zip_path, {f"{JOB_ID}/result.txt": b"done"})
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file",
                lambda **kwargs: (None, zip_path),
            )

            request = new_cell_message(
                {},
                {"job_id": JOB_ID, "ref_id": "ref-1", "transfer_token": transfer_token},
            )
            try:
                reply = manager._handle_publish_results(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
            finally:
                manager.remove_job(JOB_ID)

    def test_prepare_download_rejects_missing_token(self):
        with tempfile.TemporaryDirectory() as ws_root:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            manager.add_job(JOB_ID, ws_root)
            request = new_cell_message({}, {"job_id": JOB_ID})
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            try:
                reply = manager._handle_prepare_download(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
            finally:
                manager.remove_job(JOB_ID)

    def test_publish_results_rejects_missing_token(self):
        with tempfile.TemporaryDirectory() as ws_root:
            owner_cell = _FakeCell(fqcn="site-1.parent")
            manager = WorkspaceTransferManager(owner_cell)
            manager.add_job(JOB_ID, ws_root)
            request = new_cell_message({}, {"job_id": JOB_ID, "ref_id": "ref-1"})
            request.set_header(MessageHeaderKey.ORIGIN, make_workspace_transfer_fqcn(owner_cell.get_fqcn(), JOB_ID))
            try:
                reply = manager._handle_publish_results(request)
                assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.INVALID_REQUEST
            finally:
                manager.remove_job(JOB_ID)


class TestWorkspaceBootstrapHelpers:
    def test_wait_for_bootstrap_ready_succeeds_after_connection(self, monkeypatch):
        readiness = iter([False, False, True])
        fake_cell = _FakeCell(
            fqcn="site-1.parent",
            backbone_ready=lambda: next(readiness),
            connected=True,
        )
        monkeypatch.setattr("nvflare.app_opt.job_launcher.workspace_cell_transfer.time.sleep", lambda _: None)
        _wait_for_bootstrap_ready(fake_cell, "site-1.parent", timeout=BOOTSTRAP_CONNECT_TIMEOUT)

    def test_wait_for_bootstrap_ready_times_out(self, monkeypatch):
        fake_cell = _FakeCell(fqcn="site-1.parent", backbone_ready=False, connected=False)
        ticks = iter([0.0, 0.05, 0.11])
        monkeypatch.setattr("nvflare.app_opt.job_launcher.workspace_cell_transfer.time.sleep", lambda _: None)
        monkeypatch.setattr(
            "nvflare.app_opt.job_launcher.workspace_cell_transfer.time.monotonic",
            lambda: next(ticks),
        )
        with pytest.raises(RuntimeError, match="failed to connect to parent"):
            _wait_for_bootstrap_ready(fake_cell, "site-1.parent", timeout=0.1)

    def test_download_workspace_noop_when_env_not_set(self, monkeypatch):
        monkeypatch.delenv(ENV_WORKSPACE_OWNER_FQCN, raising=False)
        monkeypatch.delenv(ENV_WORKSPACE_TRANSFER_TOKEN, raising=False)
        args = SimpleNamespace(workspace="/tmp/workspace", job_id=JOB_ID, parent_url="tcp://parent")
        download_workspace(args, secure_mode=False)

    def test_download_workspace_raises_when_token_missing(self, monkeypatch):
        monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1.parent")
        monkeypatch.delenv(ENV_WORKSPACE_TRANSFER_TOKEN, raising=False)
        args = SimpleNamespace(workspace="/tmp/workspace", job_id=JOB_ID, parent_url="tcp://parent")
        with pytest.raises(RuntimeError, match=ENV_WORKSPACE_TRANSFER_TOKEN):
            download_workspace(args, secure_mode=False)

    @pytest.mark.parametrize("persistent", [False, True])
    def test_download_workspace_extracts_bundle(self, monkeypatch, persistent):
        monkeypatch.setenv(ENV_PERSISTENT_WORKSPACE, "1" if persistent else "0")
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            zip_path = os.path.join(tmp, "workspace.zip")
            _make_zip(
                zip_path,
                {
                    "local/resources.json": b'{"resources":{}}',
                    f"{JOB_ID}/app/config/config_train.json": b'{"rounds":3}',
                },
            )
            zip_sha = _hash_file(zip_path)
            fake_cell = _FakeCell(
                fqcn="site-1.parent",
                reply=make_reply(ReturnCode.OK, body={"job_id": JOB_ID, "ref_id": "ref-1", "sha256": zip_sha}),
            )
            monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1.parent")
            monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._get_bootstrap_cell",
                lambda *a, **kw: fake_cell,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._close_bootstrap_cell",
                lambda: None,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file",
                lambda **kwargs: (None, zip_path),
            )
            args = SimpleNamespace(
                workspace=ws_root,
                job_id=JOB_ID,
                parent_url="tcp://parent",
                root_url="tcp://root",
            )

            download_workspace(args, secure_mode=False)

            request = fake_cell.requests[0]["request"]
            assert request.payload["transfer_token"] == "token-1"
            assert os.path.exists(os.path.join(ws_root, "local", "resources.json"))
            assert os.path.exists(os.path.join(ws_root, JOB_ID, "app", "config", "config_train.json"))
            config_path = os.path.join(ws_root, JOB_ID, "app", "config", "config_train.json")
            _write_file(config_path, b"updated on the PVC")
            download_workspace(args, secure_mode=False)
            with open(config_path, "rb") as stream:
                assert stream.read() == (b"updated on the PVC" if persistent else b'{"rounds":3}')
            assert len(fake_cell.requests) == (1 if persistent else 2)
            assert os.path.exists(os.path.join(ws_root, WORKSPACE_READY_FILE)) == persistent

    @pytest.mark.parametrize("kind", ["symlink", "pipe", "directory"])
    def test_workspace_initialization_record_must_be_a_regular_file(self, tmp_path, monkeypatch, kind):
        record = tmp_path / WORKSPACE_READY_FILE
        if kind == "symlink":
            other = tmp_path / "other"
            other.write_text(JOB_ID)
            record.symlink_to(other)
        elif kind == "pipe":
            os.mkfifo(record)
        else:
            record.mkdir()
        assert not workspace_download_complete(str(tmp_path))
        monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1.parent")
        monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
        monkeypatch.setenv(ENV_PERSISTENT_WORKSPACE, "1")
        with pytest.raises(RuntimeError, match="initialization marker must be a regular file"):
            download_workspace(SimpleNamespace(workspace=str(tmp_path), job_id=JOB_ID), secure_mode=False)

    def test_upload_results_noop_when_env_not_set(self, monkeypatch):
        monkeypatch.delenv(ENV_WORKSPACE_OWNER_FQCN, raising=False)
        monkeypatch.delenv(ENV_WORKSPACE_TRANSFER_TOKEN, raising=False)
        args = SimpleNamespace(workspace="/tmp/workspace", job_id=JOB_ID, parent_url="tcp://parent")
        upload_results(args, secure_mode=False)

    def test_upload_results_raises_when_token_missing(self, monkeypatch):
        monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1.parent")
        monkeypatch.delenv(ENV_WORKSPACE_TRANSFER_TOKEN, raising=False)
        args = SimpleNamespace(workspace="/tmp/workspace", job_id=JOB_ID, parent_url="tcp://parent")
        with pytest.raises(RuntimeError, match=ENV_WORKSPACE_TRANSFER_TOKEN):
            upload_results(args, secure_mode=False)

    def test_upload_results_raises_when_run_dir_missing(self, monkeypatch, tmp_path):
        monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1.parent")
        monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
        args = SimpleNamespace(workspace=str(tmp_path), job_id=JOB_ID, parent_url="tcp://parent")

        run_dir = tmp_path / JOB_ID
        with suppress(OSError):
            write_terminal_handoff(run_dir, {}, launch_generation="test-launch")
        assert not run_dir.exists(), "optional resource handoff recreated the result directory"

        with pytest.raises(RuntimeError, match="results workspace does not exist"):
            upload_results_on_shutdown(args, secure_mode=False)

    def test_upload_results_publishes_ref_to_parent(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root:
            _write_file(os.path.join(ws_root, JOB_ID, "result.txt"), b"done")
            fake_cell = _FakeCell(fqcn="site-1.parent", reply=make_reply(ReturnCode.OK, body={"job_id": JOB_ID}))
            fake_downloader = MagicMock()
            fake_downloader.tx_id = "tx-upload"

            monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1.parent")
            monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._get_bootstrap_cell",
                lambda *a, **kw: fake_cell,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._close_bootstrap_cell",
                lambda: None,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.ObjectDownloader",
                lambda *args, **kwargs: fake_downloader,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.add_file",
                lambda downloader, file_name: "ref-upload",
            )

            args = SimpleNamespace(
                workspace=ws_root,
                job_id=JOB_ID,
                parent_url="tcp://parent",
                root_url="tcp://root",
            )

            upload_results(args, secure_mode=False)

            request = fake_cell.requests[0]["request"]
            assert request.payload["job_id"] == JOB_ID
            assert request.payload["ref_id"] == "ref-upload"
            assert request.payload["transfer_token"] == "token-1"
            fake_downloader.delete_transaction.assert_called_once_with()

    def test_upload_results_raises_on_negative_reply(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root:
            _write_file(os.path.join(ws_root, JOB_ID, "result.txt"), b"done")
            fake_cell = _FakeCell(
                fqcn="site-1.parent",
                reply=make_reply(ReturnCode.COMM_ERROR, error="receiver failed"),
            )
            fake_downloader = MagicMock()
            fake_downloader.tx_id = "tx-upload"

            monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1.parent")
            monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._get_bootstrap_cell",
                lambda *a, **kw: fake_cell,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._close_bootstrap_cell",
                lambda: None,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.ObjectDownloader",
                lambda *args, **kwargs: fake_downloader,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.add_file",
                lambda downloader, file_name: "ref-upload",
            )

            args = SimpleNamespace(
                workspace=ws_root,
                job_id=JOB_ID,
                parent_url="tcp://parent",
                root_url="tcp://root",
            )

            with pytest.raises(RuntimeError, match="results upload failed"):
                upload_results(args, secure_mode=False)

            fake_downloader.delete_transaction.assert_called_once_with()

    def test_upload_results_waits_for_bootstrap_ready(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root:
            _write_file(os.path.join(ws_root, JOB_ID, "result.txt"), b"done")
            fake_cell = _FakeCell(fqcn="site-1.parent", reply=make_reply(ReturnCode.OK, body={"job_id": JOB_ID}))
            fake_downloader = MagicMock()
            wait_calls = []

            monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1.parent")
            monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._get_bootstrap_cell",
                lambda *a, **kw: fake_cell,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._wait_for_bootstrap_ready",
                lambda cell, owner_fqcn: wait_calls.append((cell, owner_fqcn)),
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._close_bootstrap_cell",
                lambda: None,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.ObjectDownloader",
                lambda *args, **kwargs: fake_downloader,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.add_file",
                lambda downloader, file_name: "ref-upload",
            )

            args = SimpleNamespace(
                workspace=ws_root,
                job_id=JOB_ID,
                parent_url="tcp://parent",
                root_url="tcp://root",
            )

            upload_results(args, secure_mode=False)

            assert wait_calls == [(fake_cell, "site-1.parent")]

    def test_upload_results_cleans_temp_bundle_when_zip_creation_fails(self, monkeypatch):
        with tempfile.TemporaryDirectory() as ws_root, tempfile.TemporaryDirectory() as tmp:
            _write_file(os.path.join(ws_root, JOB_ID, "result.txt"), b"done")
            created = {}

            real_named_temporary_file = tempfile.NamedTemporaryFile

            def _named_tmp(*args, **kwargs):
                tmp_file = real_named_temporary_file(*args, dir=tmp, **kwargs)
                created["path"] = tmp_file.name
                return tmp_file

            monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1.parent")
            monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer.tempfile.NamedTemporaryFile",
                _named_tmp,
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._zip_results_to_file",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")),
            )
            monkeypatch.setattr(
                "nvflare.app_opt.job_launcher.workspace_cell_transfer._close_bootstrap_cell",
                lambda: None,
            )

            args = SimpleNamespace(
                workspace=ws_root,
                job_id=JOB_ID,
                parent_url="tcp://parent",
                root_url="tcp://root",
            )

            with pytest.raises(OSError, match="disk full"):
                upload_results(args, secure_mode=False)

            assert created["path"]
            assert not os.path.exists(created["path"])

    def test_upload_results_on_shutdown_propagates_publication_failure(self, monkeypatch):
        args = SimpleNamespace(job_id=JOB_ID)
        monkeypatch.setattr(
            "nvflare.app_opt.job_launcher.workspace_cell_transfer.upload_results",
            MagicMock(side_effect=RuntimeError("publication failed")),
        )

        with pytest.raises(RuntimeError, match="publication failed"):
            upload_results_on_shutdown(args, secure_mode=False)

    def test_upload_results_on_shutdown_preserves_primary_failure(self, monkeypatch):
        args = SimpleNamespace(job_id=JOB_ID)
        log = MagicMock()
        monkeypatch.setattr(
            "nvflare.app_opt.job_launcher.workspace_cell_transfer.upload_results",
            MagicMock(side_effect=RuntimeError("publication failed")),
        )

        with pytest.raises(RuntimeError, match="execution failed"):
            try:
                raise RuntimeError("execution failed")
            finally:
                upload_results_on_shutdown(args, secure_mode=False, log=log)

        log.error.assert_called_once()


class TestBootstrapAuthIdentityMap:
    def test_maps_logical_root_to_fed_client_server_identity(self, tmp_path):
        startup = tmp_path / "startup"
        startup.mkdir()
        (startup / "fed_client.json").write_text(
            json.dumps(
                {
                    "servers": [{"name": "project", "identity": "gcp-server"}],
                    "client": {"auth_identity_map": {"relay-a": "relay-a-cn"}},
                }
            )
        )

        identity_map = _bootstrap_auth_identity_map(str(startup))

        assert identity_map[FQCN.ROOT_SERVER] == "gcp-server"
        assert identity_map["relay-a"] == "relay-a-cn"

    def test_prefers_auth_identity_over_identity(self, tmp_path):
        startup = tmp_path / "startup"
        startup.mkdir()
        (startup / "fed_client.json").write_text(
            json.dumps(
                {
                    "servers": [
                        {
                            "name": "project",
                            "identity": "server",
                            "auth_identity": "gcp-server",
                        }
                    ]
                }
            )
        )

        identity_map = _bootstrap_auth_identity_map(str(startup))

        assert identity_map == {FQCN.ROOT_SERVER: "gcp-server"}

    def test_returns_none_when_startup_has_no_server_identity(self, tmp_path):
        startup = tmp_path / "startup"
        startup.mkdir()

        assert _bootstrap_auth_identity_map(str(startup)) is None

    def test_create_bootstrap_cell_passes_identity_map(self, monkeypatch, tmp_path):
        startup = tmp_path / "startup"
        startup.mkdir()
        (startup / "rootCA.pem").write_text("ca")
        (startup / "fed_client.json").write_text(
            json.dumps({"servers": [{"name": "project", "identity": "gcp-server"}]})
        )
        _write_file(str(tmp_path / JOB_ID / "job_cert" / "job.crt"), b"job-cert")
        _write_file(str(tmp_path / JOB_ID / "job_cert" / "job.key"), b"job-key")

        captured = {}

        class _FakeCell:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def start(self):
                pass

        monkeypatch.setattr("nvflare.app_opt.job_launcher.workspace_cell_transfer.Cell", _FakeCell)
        monkeypatch.setattr("nvflare.app_opt.job_launcher.workspace_cell_transfer.NetAgent", lambda cell: MagicMock())
        monkeypatch.setattr(
            "nvflare.app_opt.job_launcher.workspace_cell_transfer.set_add_auth_headers_filters",
            lambda *args, **kwargs: None,
        )

        args = SimpleNamespace(
            workspace=str(tmp_path),
            job_id=JOB_ID,
            parent_url="tcp://parent",
            root_url="tcp://root",
            client_name="site-1",
            token="token",
            token_signature="sig",
            ssid="ssid",
        )

        _create_bootstrap_cell(args, "site-1", True)

        assert captured["auth_identity_map"] == {FQCN.ROOT_SERVER: "gcp-server"}
        assert captured["secure"] is True
        job_cert_dir = str(tmp_path / JOB_ID / "job_cert")
        for role in (DriverParams.CLIENT_CERT, DriverParams.SERVER_CERT):
            assert captured["credentials"][role.value] == os.path.join(job_cert_dir, "job.crt")
        for role in (DriverParams.CLIENT_KEY, DriverParams.SERVER_KEY):
            assert captured["credentials"][role.value] == os.path.join(job_cert_dir, "job.key")

    def test_bootstrap_credentials_pin_both_tls_roles_to_job_credential(self, tmp_path):
        run_dir = tmp_path / JOB_ID
        job_crt = run_dir / "job_cert" / "job.crt"
        job_key = run_dir / "job_cert" / "job.key"
        _write_file(str(job_crt), b"job-cert")
        _write_file(str(job_key), b"job-key")

        credentials = _bootstrap_credentials(str(run_dir), "/startup/rootCA.pem")

        assert credentials == {
            DriverParams.CA_CERT.value: "/startup/rootCA.pem",
            DriverParams.SERVER_CERT.value: str(job_crt),
            DriverParams.SERVER_KEY.value: str(job_key),
            DriverParams.CLIENT_CERT.value: str(job_crt),
            DriverParams.CLIENT_KEY.value: str(job_key),
        }

    def test_bootstrap_credentials_require_job_credential(self, tmp_path):
        with pytest.raises(RuntimeError, match="requires the job credential"):
            _bootstrap_credentials(str(tmp_path / JOB_ID), "/startup/rootCA.pem")

    def test_install_job_cert_writes_run_dir(self, tmp_path):
        args = SimpleNamespace(workspace=str(tmp_path), job_id=JOB_ID, job_cert_pem="cert-pem", job_key_pem="key-pem")

        _install_job_cert(args)

        cert_path = tmp_path / JOB_ID / "job_cert" / "job.crt"
        key_path = tmp_path / JOB_ID / "job_cert" / "job.key"
        assert cert_path.read_bytes() == b"cert-pem"
        assert key_path.read_bytes() == b"key-pem"
        assert stat.S_IMODE(os.stat(key_path).st_mode) == 0o600

    def test_install_job_cert_noop_without_complete_credential(self, tmp_path):
        args = SimpleNamespace(workspace=str(tmp_path), job_id=JOB_ID, job_cert_pem=None, job_key_pem="key-only")

        _install_job_cert(args)

        assert not (tmp_path / JOB_ID).exists()


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.app_opt.job_launcher.workspace_cell_transfer",
    )


@pytest.fixture(autouse=True)
def _isolate_communication_config(monkeypatch):
    for name, value in (
        ("_sections", {}),
        ("_config_path", []),
        ("_cmd_args", None),
        ("_var_dict", None),
        ("_var_values", {}),
    ):
        monkeypatch.setattr(ConfigService, name, value)
    monkeypatch.setattr(CommConfigurator, "_config_loaded", False)
    monkeypatch.setattr(CommConfigurator, "_configuration", None)


@pytest.mark.parametrize("owner", ["site-1", "server"])
@pytest.mark.parametrize("extension", ["json", "json.default"])
@pytest.mark.parametrize("security", ["mtls", "clear"])
@pytest.mark.parametrize("job_override", [False, True])
def test_downloaded_site_security_replaces_bootstrap_defaults(
    tmp_path, monkeypatch, owner, extension, security, job_override
):
    # Even unstarted configuration probes register Cells and statistics pools.
    monkeypatch.setattr(CoreCell, "ALL_CELLS", {})
    monkeypatch.setattr(StatsPoolManager, "pools", {})
    # Workspace transfer constructs a Cell before the site files are available.
    # The parent link carries its explicit security; a later CJ listener needs
    # the downloaded site settings rather than this early process-wide cache.
    bootstrap = Cell(
        f"{owner}.{JOB_ID}.workspace",
        "tcp://localhost:1234",
        secure=False,
        credentials={},
        create_internal_listener=False,
    )
    assert bootstrap.core_cell.connector_manager.int_resources["connection_security"] == "clear"
    config = {
        "internal": {"scheme": "tcp", "resources": {"host": owner, "port": 8102, "connection_security": security}}
    }
    config["max_message_size"] = 16777216
    text = json.dumps(config)
    bundle = tmp_path / "bundle.zip"
    entries = {f"local/comm_config.{extension}": text.encode()}
    if job_override:
        # A secure launch creates the job credential directory before the site
        # config is extracted. The job's own config must never shadow the site.
        shadow = {
            "internal": {
                "scheme": "tcp",
                "resources": {
                    "host": "job-override",
                    "port": 9001,
                    "connection_security": "clear" if security == "mtls" else "mtls",
                },
            },
            "max_message_size": 1024,
        }
        entries[f"{JOB_ID}/app/config/comm_config.json"] = json.dumps(shadow).encode()
    _make_zip(str(bundle), entries)
    fake = _FakeCell(
        fqcn=owner, reply=make_reply(ReturnCode.OK, body={"ref_id": "ref-1", "sha256": _hash_file(str(bundle))})
    )
    monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, owner)
    monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
    monkeypatch.setattr("nvflare.app_opt.job_launcher.workspace_cell_transfer._get_bootstrap_cell", lambda *_: fake)
    monkeypatch.setattr(
        "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file", lambda **_: (None, str(bundle))
    )
    args = SimpleNamespace(
        workspace=str(tmp_path / "workspace"),
        job_id=JOB_ID,
        job_cert_pem="cert" if job_override else None,
        job_key_pem="key" if job_override else None,
    )
    ConfigService.add_section("existing", {"marker": "kept"})
    job_cell = None
    try:
        download_workspace(args, secure_mode=job_override)
        assert ConfigService.get_section("existing") == {"marker": "kept"}
        # Normal startup initialization still follows the download. Repeating it
        # cannot repair a CommConfigurator that cached the bootstrap defaults.
        ConfigService.initialize(section_files={}, config_path=[args.workspace])
        job_cell = Cell(
            f"{owner}.{JOB_ID}", "tcp://localhost:1234", secure=False, credentials={}, create_internal_listener=False
        )
        manager = job_cell.core_cell.connector_manager
        assert manager.int_resources["connection_security"] == security
        assert job_cell.core_cell.max_msg_size == 16777216
        assert manager.int_resources["host"] == owner
        assert manager.int_resources["port"] == 8102
        assert bootstrap.core_cell.connector_manager.int_resources["connection_security"] == "clear"
    finally:
        if job_cell:
            job_cell.stop()
        bootstrap.stop()


@pytest.mark.parametrize("local_dir_present", [False, True])
@pytest.mark.parametrize("reuse_workspace", [False, True])
def test_job_comm_config_is_ignored_without_site_comm_config(tmp_path, monkeypatch, local_dir_present, reuse_workspace):
    monkeypatch.setattr(CoreCell, "ALL_CELLS", {})
    monkeypatch.setattr(StatsPoolManager, "pools", {})
    bootstrap = None
    if not reuse_workspace:
        bootstrap = Cell(
            f"site-1.{JOB_ID}.workspace",
            "tcp://localhost:1234",
            secure=False,
            credentials={},
            create_internal_listener=False,
        )
    job_config = {
        "internal": {
            "scheme": "tcp",
            "resources": {"host": "job-override", "port": 9001, "connection_security": "mtls"},
        },
        "max_message_size": 1024,
    }
    entries = {f"{JOB_ID}/app/config/comm_config.json": json.dumps(job_config).encode()}
    if local_dir_present:
        entries["local/resources.json"] = b'{"resources":{}}'
    bundle = tmp_path / "bundle.zip"
    _make_zip(str(bundle), entries)
    fake = _FakeCell(
        fqcn="site-1", reply=make_reply(ReturnCode.OK, body={"ref_id": "ref-1", "sha256": _hash_file(str(bundle))})
    )
    monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1")
    monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
    monkeypatch.setattr("nvflare.app_opt.job_launcher.workspace_cell_transfer._get_bootstrap_cell", lambda *_: fake)
    monkeypatch.setattr(
        "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file", lambda **_: (None, str(bundle))
    )
    args = SimpleNamespace(workspace=str(tmp_path / "workspace"), job_id=JOB_ID, job_cert_pem="cert", job_key_pem="key")
    monkeypatch.setenv(ENV_PERSISTENT_WORKSPACE, "1" if reuse_workspace else "0")
    if reuse_workspace:
        # A replacement CJ starts with fresh configuration caches and no
        # bootstrap Cell, but the previous CJ's workspace is already present.
        with zipfile.ZipFile(bundle) as zf:
            zf.extractall(args.workspace)
        (tmp_path / "workspace" / WORKSPACE_READY_FILE).touch()
    job_cell = None
    try:
        download_workspace(args, secure_mode=True)
        assert len(fake.requests) == (0 if reuse_workspace else 1)
        ConfigService.initialize(section_files={}, config_path=[args.workspace])
        job_cell = Cell(
            f"site-1.{JOB_ID}", "tcp://localhost:1234", secure=False, credentials={}, create_internal_listener=False
        )
        manager = job_cell.core_cell.connector_manager
        assert manager.int_resources == {"host": "localhost", "connection_security": "clear"}
        assert job_cell.core_cell.max_msg_size == DEFAULT_MAX_MSG_SIZE
        assert CommConfigurator().get_config() is None
    finally:
        if job_cell:
            job_cell.stop()
        if bootstrap:
            bootstrap.stop()


def test_download_discards_bootstrap_scalar_reads_during_comm_reload(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    bootstrap_config = CommConfigurator()
    assert bootstrap_config.get_config() is None
    assert bootstrap_config.get_max_message_size() == DEFAULT_MAX_MSG_SIZE

    site_config = {"max_message_size": 16777216, "streaming_chunk_size": 65536}
    bundle = tmp_path / "bundle.zip"
    _make_zip(str(bundle), {"local/comm_config.json": json.dumps(site_config).encode()})
    fake = _FakeCell(fqcn="site-1", reply=make_reply(ReturnCode.OK, body={"ref_id": "ref-1"}))
    monkeypatch.setenv(ENV_WORKSPACE_OWNER_FQCN, "site-1")
    monkeypatch.setenv(ENV_WORKSPACE_TRANSFER_TOKEN, "token-1")
    monkeypatch.setattr("nvflare.app_opt.job_launcher.workspace_cell_transfer._get_bootstrap_cell", lambda *_: fake)
    monkeypatch.setattr(
        "nvflare.app_opt.job_launcher.workspace_cell_transfer.download_file", lambda **_: (None, str(bundle))
    )
    reload_from_dir = CommConfigurator.reload_from_dir

    def reload_after_bootstrap_read(config_dir):
        # Deterministically inject a live bootstrap callback's scalar reads just
        # before the downloaded communication config replaces the old defaults.
        assert bootstrap_config.get_max_message_size() == DEFAULT_MAX_MSG_SIZE
        assert bootstrap_config.get_streaming_chunk_size(1234) == 1234
        reload_from_dir(config_dir)

    monkeypatch.setattr(CommConfigurator, "reload_from_dir", reload_after_bootstrap_read)
    args = SimpleNamespace(workspace=str(tmp_path / "workspace"), job_id=JOB_ID)

    download_workspace(args, secure_mode=False)

    job_config = CommConfigurator()
    assert job_config.get_max_message_size() == site_config["max_message_size"]
    assert job_config.get_streaming_chunk_size(1234) == site_config["streaming_chunk_size"]


@pytest.mark.parametrize("startup_present", [False, True])
@pytest.mark.parametrize("local_present", [False, True])
def test_workspace_config_keeps_job_files_out_of_site_lookup(tmp_path, startup_present, local_present):
    job_app = tmp_path / JOB_ID / "app" / "custom"
    job_app.mkdir(parents=True)
    (job_app / "resources.json").write_text('{"origin": "job"}')
    (job_app / "comm_config.json").write_text('{"max_message_size": 3000}')
    startup = tmp_path / "startup"
    if startup_present:
        startup.mkdir()
        (startup / "comm_config.json.default").write_text('{"max_message_size": 1000}')
    local = tmp_path / "local"
    if local_present:
        local.mkdir()
        (local / "resources.json.default").write_text('{"origin": "site"}')
        (local / "comm_config.json").write_text('{"max_message_size": 2000}')

    _initialize_workspace_config(str(tmp_path))

    assert ConfigService.load_configuration("resources.json") == ({"origin": "site"} if local_present else None)
    assert str(tmp_path) not in ConfigService._config_path
    assert CommConfigurator().get_config() == ({"max_message_size": 2000} if local_present else None)
