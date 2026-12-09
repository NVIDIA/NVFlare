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

import pytest

from nvflare.fuel.hci.client.api_status import APIStatus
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


def _link_directory(path, target):
    try:
        path.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("creating symlinks requires additional privilege on this Windows host")
        raise


@pytest.mark.parametrize(
    "tx_id,folder,name",
    [
        ("tx/1", "job-1", "result.zip"),
        ("tx-1", "job/folder", "result.zip"),
        ("tx-1", "job-1", "logs/.."),
        ("tx-1", "job-1", "/result.zip"),
        ("tx-1", "job-1", "C:result.zip"),
        ("tx-1", "job-1", "result.zip:metadata"),
        ("tx-1", "job-1", "NUL.txt"),
        ("tx-1", "job-1", ""),
        ("tx-1", "job-1", None),
    ],
)
def test_pull_binary_rejects_invalid_path_before_setting_requester(transfer, tx_id, folder, name):
    module, download_dir = transfer
    ctx = Mock()

    result = module.pull_binary_file(_pull_args(tx_id, folder, name), ctx)

    assert result[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
    ctx.get_api.assert_not_called()
    ctx.set_requester.assert_not_called()
    assert list(download_dir.iterdir()) == []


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

    expected = str(download_dir.resolve() / "job-1__tx-1" / "output files" / "result.zip")
    assert result[ProtoKey.STATUS] == APIStatus.SUCCESS
    assert result[ProtoKey.APP_DATA] == expected
    api.download_file.assert_called_once_with("server", "ref-1", expected)


def test_pull_binary_rejects_linked_file_parent(transfer, tmp_path):
    module, download_dir = transfer
    tx_path = download_dir / "job-1__tx-1"
    tx_path.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    _link_directory(tx_path / "results", other)
    ctx = Mock()

    result = module.pull_binary_file(_pull_args(name="results/result.zip"), ctx)

    assert result[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
    ctx.get_api.assert_not_called()
    assert list(other.iterdir()) == []


def test_pull_binary_rejects_hard_link_destination(transfer, tmp_path):
    module, download_dir = transfer
    tx_path = download_dir / "job-1__tx-1"
    tx_path.mkdir()
    original = tmp_path / "original"
    original.write_bytes(b"existing data")
    os.link(original, tx_path / "result.zip")
    ctx = Mock()

    assert module.pull_binary_file(_pull_args(), ctx)[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
    ctx.set_requester.assert_not_called()
    assert original.read_bytes() == b"existing data"


@pytest.mark.parametrize("file_info", [("result.txt",), (None, "ref-1")])
def test_pull_folder_rejects_invalid_file_metadata_before_dispatch(transfer, file_info):
    module, download_dir = transfer
    ctx = _folder_context(files=(file_info,))

    assert module.pull_folder(["download_job", "job-1"], ctx)[ProtoKey.STATUS] == APIStatus.ERROR_RUNTIME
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


@pytest.mark.parametrize("destination", ["", ".", "results/..", "C:results", "missing/result"])
def test_pull_folder_rejects_invalid_destination_before_request(transfer, destination):
    module, download_dir = transfer
    ctx = _folder_context(files=(("result.txt", "ref-1"),))

    result = module.pull_folder(["download_job", "job-1", destination], ctx)

    assert result[ProtoKey.STATUS] == APIStatus.ERROR_SYNTAX
    ctx.get_api.assert_not_called()
    assert list(download_dir.iterdir()) == []


@pytest.mark.skipif(os.name != "posix", reason="requires a native POSIX directory containing a backslash")
def test_absolute_destination_respects_native_download_root(tmp_path):
    download_dir = tmp_path / "local\\downloads"
    download_dir.mkdir()
    module = FileTransferModule(str(tmp_path), str(download_dir))
    destination = download_dir / "result"

    assert module._folder_destination(download_dir.resolve(), str(destination)) == download_dir.resolve() / "result"


@pytest.mark.parametrize("use_link", [False, True], ids=["sibling-directory", "linked-parent"])
def test_pull_folder_rejects_outside_destination_before_request(transfer, tmp_path, use_link):
    module, download_dir = transfer
    sibling = tmp_path / "downloads-sibling"
    sibling.mkdir()
    if use_link:
        _link_directory(download_dir / "linked", sibling)
        destination = "linked/result"
    else:
        destination = str(sibling / "result")
    ctx = _folder_context(files=(("result.txt", "ref-1"),))

    result = module.pull_folder(["download_job", "job-1", destination], ctx)

    assert result[ProtoKey.STATUS] == APIStatus.ERROR_SYNTAX
    ctx.get_api.assert_not_called()
    assert list(sibling.iterdir()) == []


def test_publish_skips_linked_collision_candidate(transfer, tmp_path):
    module, download_dir = transfer
    root = download_dir.resolve()
    source = root / "staging"
    source.mkdir()
    (source / "result.txt").write_text("complete")
    existing = root / "result"
    existing.mkdir()
    (existing / "result.txt").write_text("previous")
    other = tmp_path / "other"
    other.mkdir()
    linked = root / "result__1"
    _link_directory(linked, other)

    location = module._rename_folder(source, root, existing)

    assert location == str(root / "result__2")
    assert (root / "result__2" / "result.txt").read_text() == "complete"
    assert (existing / "result.txt").read_text() == "previous"
    assert linked.is_symlink()
    assert list(other.iterdir()) == []
