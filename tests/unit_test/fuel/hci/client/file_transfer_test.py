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

import os
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from nvflare.fuel.hci.client.api_status import APIStatus
from nvflare.fuel.hci.client.event import EventType
from nvflare.fuel.hci.client.file_transfer import FileTransferModule
from nvflare.fuel.hci.cmd_arg_utils import split_to_args
from nvflare.fuel.hci.proto import MetaKey, ProtoKey


@pytest.fixture
def transfer(tmp_path):
    download_dir = tmp_path / "downloads"
    download_dir.mkdir()
    return FileTransferModule(str(tmp_path), str(download_dir)), download_dir


def _pull_args(tx_id="tx-1", folder="job-1", name="result.zip"):
    return [FileTransferModule.PULL_BINARY_FILE_CMD, "server", tx_id, "ref-1", folder, name]


def _folder_context(files):
    ctx = Mock()
    ctx.get_command_entry.return_value.full_command_name.return_value = "download_job"
    ctx.get_api.return_value.server_execute.return_value = {
        ProtoKey.STATUS: APIStatus.SUCCESS,
        ProtoKey.META: {MetaKey.FILES: files, MetaKey.TX_ID: "tx-1", MetaKey.SOURCE_FQCN: "server"},
    }
    return ctx


@pytest.mark.parametrize("name", ["output files/result.zip", "output files\\result.zip"])
def test_pull_binary_passes_nested_path_to_receiver(transfer, name):
    module, download_dir = transfer
    ctx = Mock()
    api = ctx.get_api.return_value
    api.download_file.return_value = 3

    def receive(*args, **kwargs):
        receiver = ctx.set_requester.call_args.args[0]
        receiver.send_request(api, None, ctx)
        return ctx.set_command_result.call_args.args[0]

    api.server_execute.side_effect = receive
    result = module.pull_binary_file(_pull_args(name=name), ctx)

    relative_name = name.replace("\\", "/") if os.name == "nt" else name
    expected = str(download_dir.resolve() / "job-1__tx-1" / relative_name)
    assert result[ProtoKey.STATUS] == APIStatus.SUCCESS
    assert result[ProtoKey.APP_DATA] == expected
    api.download_file.assert_called_once_with("server", "ref-1", expected)


@pytest.mark.parametrize("file_info", [("result.txt",), (None, "ref-1"), ("../outside.txt", "ref-1")])
def test_pull_folder_rejects_invalid_file_metadata_or_path_before_dispatch(transfer, file_info):
    module, download_dir = transfer
    ctx = _folder_context(files=(file_info,))

    assert module.pull_folder(["download_job", "job-1"], ctx)[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
    ctx.get_api.return_value.do_command.assert_not_called()
    assert list(download_dir.iterdir()) == []


@pytest.mark.parametrize("destination", ["", ".", "missing-parent/chosen"])
def test_pull_folder_rejects_unusable_destination_before_request(transfer, destination):
    module, download_dir = transfer
    ctx = _folder_context(files=(("result.txt", "ref-1"),))

    result = module.pull_folder(["download_job", "job-1", destination], ctx)

    assert result[ProtoKey.STATUS] == APIStatus.ERROR_SYNTAX
    ctx.get_api.return_value.server_execute.assert_not_called()
    assert list(download_dir.iterdir()) == []


def test_pull_folder_staging_failure_prevents_file_transfer(transfer, monkeypatch):
    module, download_dir = transfer
    ctx = _folder_context(files=(("result.txt", "ref-1"),))
    monkeypatch.setattr("nvflare.fuel.hci.client.file_transfer.tempfile.mkdtemp", Mock(side_effect=PermissionError))

    result = module.pull_folder(["download_job", "job-1"], ctx)

    assert result[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
    assert result[ProtoKey.DETAILS] == "could not stage the local download"
    ctx.get_api.return_value.do_command.assert_not_called()
    assert list(download_dir.iterdir()) == []


@pytest.mark.parametrize(
    "use_absolute_path,move_succeeds",
    [(False, True), (True, True), (False, False)],
    ids=["relative-destination", "absolute-destination", "failed-move"],
)
def test_pull_folder_keeps_downloaded_files_when_publishing(transfer, monkeypatch, use_absolute_path, move_succeeds):
    module, download_dir = transfer
    name = "team's-result's.txt"
    ctx = _folder_context(files=((name, "ref-1"),))
    (download_dir / "results").mkdir()
    destination = download_dir.resolve() / "results" / "chosen destination"
    destination_arg = str(destination if use_absolute_path else destination.relative_to(download_dir.resolve()))
    if not move_succeeds:
        monkeypatch.setattr(module, "_rename_folder", Mock(return_value=None))

    def download(command):
        _, _, local_tx_id, _, folder_name, file_name, _ = split_to_args(command)
        (download_dir / f"{folder_name}__{local_tx_id}" / file_name).write_text("complete")
        return {ProtoKey.STATUS: APIStatus.SUCCESS}

    ctx.get_api.return_value.do_command.side_effect = download
    result = module.pull_folder(["download_job", "job-1", destination_arg], ctx)

    if move_succeeds:
        assert result[ProtoKey.META][MetaKey.LOCATION] == str(destination)
        assert (destination / name).read_text() == "complete"
        assert list(download_dir.iterdir()) == [download_dir / "results"]
    else:
        assert result[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
        (staging_dir,) = download_dir.glob("job-1__*")
        assert (staging_dir / name).read_text() == "complete"
        assert str(staging_dir.resolve()) in result[ProtoKey.DETAILS]


def test_pull_folder_keeps_preexisting_results_when_transfer_fails(transfer):
    module, download_dir = transfer
    earlier = download_dir / "job-1__tx-1"
    earlier.mkdir()
    previous_result = earlier / "result.txt"
    previous_result.write_text("complete")
    ctx = _folder_context(files=(("result.txt", "ref-1"),))
    failure = {ProtoKey.STATUS: APIStatus.ERROR_RUNTIME}
    ctx.get_api.return_value.do_command.return_value = failure

    assert module.pull_folder(["download_job", "job-1"], ctx) == failure
    assert previous_result.read_text() == "complete"
    assert list(download_dir.iterdir()) == [earlier]


@pytest.fixture
def download_sentinel(transfer):
    _, download_dir = transfer
    sentinel = download_dir.parent / "existing.txt"
    sentinel.write_text("original")
    return sentinel


def _link_test_directory(link, target):
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("directory symlinks require additional privileges on this Windows host")
        raise


@pytest.mark.parametrize("kind", ["parent-component", "absolute", "linked-parent"])
def test_pull_binary_rejects_nonlocal_paths_before_request(transfer, download_sentinel, kind):
    module, download_dir = transfer
    ctx = Mock()
    if kind == "parent-component":
        name = "output/../labels.txt"
    elif kind == "absolute":
        name = str(download_sentinel.resolve())
    else:
        staging = download_dir / "job-1__tx-1"
        staging.mkdir()
        _link_test_directory(staging / "linked", download_sentinel.parent)
        name = "linked/existing.txt"

    result = module.pull_binary_file(_pull_args(name=name), ctx)

    assert result[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
    ctx.set_requester.assert_not_called()
    ctx.get_api.return_value.server_execute.assert_not_called()
    assert download_sentinel.read_text() == "original"


@pytest.mark.parametrize("linked", [False, True], ids=["absolute", "linked-parent"])
def test_pull_folder_rejects_outside_destination_before_request(transfer, download_sentinel, linked):
    module, download_dir = transfer
    ctx = _folder_context(files=(("result.txt", "ref-1"),))
    if linked:
        _link_test_directory(download_dir / "linked", download_sentinel.parent)
        destination = "linked/target"
    else:
        destination = str(download_sentinel.parent.resolve() / "target")

    result = module.pull_folder(["download_job", "job-1", destination], ctx)

    assert result[ProtoKey.STATUS] == APIStatus.ERROR_SYNTAX
    ctx.get_api.return_value.server_execute.assert_not_called()
    ctx.get_api.return_value.do_command.assert_not_called()
    assert download_sentinel.read_text() == "original"
    assert not (download_sentinel.parent / "target").exists()


@pytest.mark.parametrize("entry", ["regular", "hard-linked", "directory"])
def test_binary_destination_requires_a_single_regular_file(transfer, entry):
    module, download_dir = transfer
    path = download_dir / "result.txt"
    if entry == "directory":
        path.mkdir()
    else:
        path.write_text("previous")
        if entry == "hard-linked":
            os.link(path, download_dir / "same-file.txt")

    if entry == "regular":
        assert module._file_path(download_dir, path.name) == path
    else:
        with pytest.raises(ValueError, match="regular file without hard links"):
            module._file_path(download_dir, path.name)


@pytest.mark.parametrize("valid_archive", [True, False], ids=["publish", "discard-corrupt-archive"])
def test_folder_archive_is_extracted_before_publication(transfer, valid_archive):
    module, download_dir = transfer
    ctx = _folder_context(files=(("results.zip", "ref-1"),))
    api = ctx.get_api.return_value
    existing = download_dir / "job-1"
    existing.mkdir()
    previous_result = existing / "previous.txt"
    previous_result.write_text("previous")

    def download(command):
        _, _, local_tx_id, _, folder, name, _ = split_to_args(command)
        archive = download_dir / f"{folder}__{local_tx_id}" / name
        if valid_archive:
            with ZipFile(archive, "w") as zf:
                zf.writestr("metrics.txt", "complete")
        else:
            archive.write_bytes(b"incomplete archive")
        return {ProtoKey.STATUS: APIStatus.SUCCESS, ProtoKey.APP_DATA: str(archive)}

    api.do_command.side_effect = download
    result = module.pull_folder(["download_job", "job-1"], ctx)

    assert previous_result.read_text() == "previous"
    destination = download_dir / "job-1__1"
    if valid_archive:
        assert list(download_dir.glob("job-1__*")) == [destination]
        assert result[ProtoKey.STATUS] == APIStatus.SUCCESS
        assert result[ProtoKey.META][MetaKey.LOCATION] == str(destination.resolve())
        assert (destination / "results" / "metrics.txt").read_text() == "complete"
        assert not (destination / "results.zip").exists()
        assert api.fire_session_event.call_args.args[0] == EventType.AFTER_DOWNLOAD_FILE
    else:
        assert result[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
        assert "failed to unzip" in result[ProtoKey.DETAILS]
        assert list(download_dir.iterdir()) == [existing]
        api.fire_session_event.assert_not_called()


@pytest.mark.skipif(os.name == "nt", reason="POSIX filenames")
@pytest.mark.parametrize("name", ["run_10:30.txt", "aux.txt", "a\\b.txt"])
def test_download_paths_preserve_posix_filenames(tmp_path, name):
    assert FileTransferModule._file_path(tmp_path, name) == tmp_path / name


@pytest.mark.parametrize("names", [("same.txt", "same.txt"), ("file", "file/child.txt")])
def test_pull_folder_rejects_conflicting_destinations_before_transfer(transfer, names):
    module, download_dir = transfer
    ctx = _folder_context(files=[(name, "ref-1") for name in names])
    assert module.pull_folder(["download_job", "job-1"], ctx)[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
    ctx.get_api.return_value.do_command.assert_not_called()
    assert list(download_dir.iterdir()) == []
