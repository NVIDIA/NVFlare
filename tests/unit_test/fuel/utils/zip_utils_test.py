# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

import io
import ntpath
import os
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from nvflare.fuel.utils import zip_utils
from nvflare.fuel.utils.zip_utils import (
    get_all_file_paths,
    ls_zip_from_bytes,
    normpath_for_zip,
    remove_leading_dotdot,
    split_path,
    unzip_all_from_bytes,
    unzip_all_from_file,
    unzip_single_file_from_bytes,
    zip_directory_to_bytes,
)


@pytest.fixture()
def create_fake_dir():
    """
    /a/b/c/
      folder1/
        file1
        file2
      folder2/
        file3
        file4
      folder3/
        folder4/
          file5
        folder5/
      folder6/
      file6
      file7
    """
    temp_dir = Path(tempfile.mkdtemp())
    prefix = os.path.sep.join(["a", "b", "c"])
    root_dir = temp_dir / prefix
    os.makedirs(root_dir)
    os.mkdir(root_dir / "folder1")
    open(root_dir / "folder1" / "file1", "w").close()
    open(root_dir / "folder1" / "file2", "w").close()
    os.mkdir(root_dir / "folder2")
    open(root_dir / "folder2" / "file3", "w").close()
    open(root_dir / "folder2" / "file4", "w").close()
    os.mkdir(root_dir / "folder3")
    os.mkdir(root_dir / "folder3" / "folder4")
    open(root_dir / "folder3" / "folder4" / "file5", "w").close()
    os.mkdir(root_dir / "folder3" / "folder5")
    os.mkdir(root_dir / "folder6")
    open(root_dir / "file6", "w").close()
    open(root_dir / "file7", "w").close()
    yield temp_dir, prefix
    shutil.rmtree(temp_dir)


class TestZipUtils:
    @pytest.mark.parametrize(
        "path, output",
        [
            (os.path.sep.join(["..", "..", "..", "hello"]), "hello"),
            (f".{os.path.sep}hello", "hello"),
            (os.path.sep.join(["..", "..", "..", "hello", "motor"]), f"hello{os.path.sep}motor"),
            (os.path.sep.join(["..", "..", "..", "hello", "..", "motor"]), os.path.sep.join(["hello", "..", "motor"])),
            (f"{os.path.abspath(os.path.sep)}hello", f"{os.path.abspath(os.path.sep)}hello"),
        ],
    )
    def test_remove_leading_dotdot(self, path, output):
        assert remove_leading_dotdot(path) == output

    @pytest.mark.parametrize(
        "path, output",
        [
            ("hello", ("", "hello")),
            (f".{os.path.sep}hello", ("", "hello")),
            (
                os.path.sep.join(["..", "..", "..", "hello", "..", "motor"]),
                (os.path.sep.join(["..", "..", "..", "hello", ".."]), "motor"),
            ),
            (f"{os.path.abspath(os.path.sep)}hello", (os.path.abspath(os.path.sep), "hello")),
            (f"hello{os.path.sep}", ("", "hello")),
            (
                os.path.sep.join(["..", "hello", "..", "motor", ""]),
                (os.path.sep.join(["..", "hello", ".."]), "motor"),
            ),
        ],
    )
    def test_split_path(self, path, output):
        assert split_path(path) == output

    @pytest.mark.parametrize(
        "path, expected",
        [
            ("hello", "hello"),
            ("PPAP\\ABCD", "PPAP/ABCD"),
            ("/home/random_dir/something.txt", "/home/random_dir/something.txt"),
        ],
    )
    def test_normpath_for_zip(self, path, expected):
        assert normpath_for_zip(path) == expected

    def test_get_all_file_paths(self, create_fake_dir):
        tmp_dir, prefix = create_fake_dir
        test_path = os.path.join(tmp_dir, prefix)
        assert len(get_all_file_paths(test_path)) == 13

    def test_zip_unzip(self, create_fake_dir):
        tmp_dir, prefix = create_fake_dir
        first, second = os.path.split(prefix)
        root_dir = os.path.join(tmp_dir, first)
        zip_data = zip_directory_to_bytes(root_dir=root_dir, folder_name=second)

        temp_dir = tempfile.mkdtemp()
        unzip_all_from_bytes(zip_data, output_dir_name=temp_dir)
        for i, j in zip(os.walk(root_dir), os.walk(temp_dir)):
            assert i[1] == j[1]
            assert i[2] == j[2]
        shutil.rmtree(temp_dir)

    @pytest.mark.parametrize(
        "cwd, root_dir, folder_name, expected_base",
        [
            (["a", "b"], "", "c", ["a", "b"]),
            (["a", "b"], "", "./c", ["a", "b"]),
            (["a", "b"], ".", "c", ["a", "b"]),
            (["a", "b"], "c", "", ["a", "b", "c"]),
            (["a", "b", "c"], ".", "", ["a", "b", "c"]),
            (["a", "b", "c"], "", "", ["a", "b", "c"]),
        ],
    )
    def test_zip_relative_root(self, create_fake_dir, monkeypatch, cwd, root_dir, folder_name, expected_base):
        tmp_dir, _ = create_fake_dir
        expected_folder = os.path.basename(os.path.normpath(folder_name)) if folder_name else ""
        expected = zip_directory_to_bytes(os.path.join(tmp_dir, *expected_base), expected_folder)

        monkeypatch.chdir(os.path.join(tmp_dir, *cwd))
        zip_data = zip_directory_to_bytes(root_dir, folder_name)

        names = sorted(i.filename for i in ls_zip_from_bytes(zip_data))
        assert names == sorted(i.filename for i in ls_zip_from_bytes(expected))
        if folder_name:
            assert all(n.startswith("c/") for n in names)

    @pytest.mark.parametrize("file_path", ["file.txt", "nested/file.txt", "nested/deep/file.txt"])
    @pytest.mark.parametrize("output_exists", [False, True])
    def test_unzip_single_file_keeps_relative_path(self, tmp_path, file_path, output_exists):
        archive_bytes = io.BytesIO()
        with ZipFile(archive_bytes, "w") as archive:
            archive.writestr(file_path, b"payload")

        output_dir = tmp_path / "output"
        if output_exists:
            output_dir.mkdir()

        unzip_single_file_from_bytes(archive_bytes.getvalue(), str(output_dir), file_path)

        assert (output_dir / file_path).read_bytes() == b"payload"
        extracted = sorted(p.relative_to(output_dir).as_posix() for p in output_dir.rglob("*") if p.is_file())
        assert extracted == [file_path]

    @pytest.mark.parametrize(
        "original, alias",
        [
            ("file.txt", "./file.txt"),
            ("file.txt", "FILE.TXT"),
            ("caf\u00e9.txt", "cafe\u0301.txt"),
            ("caf\u00e9/", "cafe\u0301/file.txt"),
            ("app/config/config_fed_server.json.default", "app/CONFIG/nested/config_fed_server.json"),
            ("APP/config/nested/config_fed_server.json", "app/config/config_fed_server.json.default"),
        ],
    )
    def test_canonical_paths_reject_late_alias_before_extracting_any_member(self, tmp_path, original, alias):
        data = io.BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr(original, b"original")
            archive.writestr(alias, b"replacement")

        with pytest.raises(ValueError, match="zip entry"):
            unzip_all_from_bytes(data.getvalue(), str(tmp_path), require_canonical_paths=True)
        assert not any(tmp_path.iterdir())

    def test_default_extraction_accepts_leading_dot(self, tmp_path):
        data = io.BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("./file.txt", b"payload")

        unzip_all_from_bytes(data.getvalue(), str(tmp_path))
        assert (tmp_path / "file.txt").read_bytes() == b"payload"

    @pytest.mark.skipif(os.name != "posix", reason="POSIX permits literal colons in filenames")
    @pytest.mark.parametrize("mode", ["bytes", "file", "single"])
    def test_extract_legacy_posix_archive_with_colon_in_name(self, tmp_path, mode):
        member = "x:metrics.csv"
        archive_path = tmp_path / "legacy.zip"
        with ZipFile(archive_path, "w") as archive:
            archive.writestr(member, b"accuracy,1.0")

        output = tmp_path / "output"
        output.mkdir()
        if mode == "bytes":
            unzip_all_from_bytes(archive_path.read_bytes(), str(output))
        elif mode == "file":
            unzip_all_from_file(str(archive_path), str(output))
        else:
            unzip_single_file_from_bytes(archive_path.read_bytes(), str(output), member)

        assert (output / member).read_bytes() == b"accuracy,1.0"

    @pytest.mark.parametrize("member", ["x:metrics.csv", "C:/metrics.csv"])
    def test_extract_rejects_drive_prefix_on_windows(self, monkeypatch, member):
        monkeypatch.setattr(zip_utils, "os", SimpleNamespace(path=ntpath))
        with pytest.raises(ValueError, match="unsafe absolute path"):
            zip_utils._validate_zip_entry_name(member, "C:/output")

    def test_unzip_single_file_can_extract_again(self, tmp_path):
        archive_bytes = io.BytesIO()
        with ZipFile(archive_bytes, "w") as archive:
            archive.writestr("nested/file.txt", b"payload")

        output_dir = tmp_path / "output"
        for _ in range(2):
            unzip_single_file_from_bytes(archive_bytes.getvalue(), str(output_dir), "nested/file.txt")

        assert (output_dir / "nested" / "file.txt").read_bytes() == b"payload"

    @pytest.mark.parametrize("via_symlink", [False, True])
    def test_unzip_single_file_does_not_write_through_existing_hard_link(self, tmp_path, via_symlink):
        archive_bytes = io.BytesIO()
        with ZipFile(archive_bytes, "w") as archive:
            archive.writestr("file.txt", b"payload")

        output_dir = tmp_path / "output"
        output_dir.mkdir()
        outside_file = tmp_path / "outside.txt"
        outside_file.write_bytes(b"original")
        link_path = output_dir / ("linked.txt" if via_symlink else "file.txt")
        os.link(outside_file, link_path)
        if via_symlink:
            (output_dir / "file.txt").symlink_to(link_path)

        with pytest.raises(ValueError, match="hard link"):
            unzip_single_file_from_bytes(archive_bytes.getvalue(), str(output_dir), "file.txt")

        assert (output_dir / "file.txt").read_bytes() == b"original"
        assert outside_file.read_bytes() == b"original"

    def test_unzip_single_file_rejects_unsafe_path_before_creating_output(self, tmp_path):
        output_dir = tmp_path / "output"
        with pytest.raises(ValueError, match="unsafe"):
            unzip_single_file_from_bytes(b"not a zip", str(output_dir), "../file.txt")
        assert not output_dir.exists()
