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
import stat
import unicodedata
from pathlib import Path
from zipfile import ZipFile, ZipInfo


def normpath_for_zip(path):
    """Normalizes the path for zip file.

    Args:
        path (str): the path to be normalized
    """
    path = os.path.normpath(path)
    path = os.path.splitdrive(path)[1]
    # ZIP spec requires forward slashes
    return path.replace("\\", "/")


def remove_leading_dotdot(path: str) -> str:
    path = str(Path(path))
    while path.startswith(f"..{os.path.sep}"):
        path = path[3:]
    return path


def split_path(path: str) -> (str, str):
    """Splits a path into a pair of head and tail.

    It removes trailing `os.path.sep` and call `os.path.split`

    Args:
        path: Path to split

    Returns:
        A tuple of `(head, tail)`
    """
    path = str(Path(path))
    if path.endswith(os.path.sep):
        full_path = path[:-1]
    else:
        full_path = path

    return os.path.split(full_path)


def get_all_file_paths(directory):
    """Gets all file paths in the directory.

    Args:
        directory: directory to get all paths for

    Returns:
        A list of paths of all the files in the provided directory
    """
    file_paths = []

    # crawling through directory and subdirectories
    for root, directories, files in os.walk(directory):
        for filename in files:
            file_paths.append(normpath_for_zip(os.path.join(root, filename)))
        for dir_name in directories:
            file_paths.append(normpath_for_zip(os.path.join(root, dir_name)))

    return file_paths


def _zip_directory(root_dir: str, folder_name: str, output_file):
    """Creates a zip archive file for the specified directory.

    Args:
        root_dir: root path that contains the folder to be zipped
        folder_name: path to the folder to be zipped, relative to root_dir
        output_file: file to write to
    """
    dir_name = normpath_for_zip(os.path.join(root_dir, folder_name))
    if not os.path.exists(dir_name):
        raise FileNotFoundError(f'source directory "{dir_name}" does not exist')

    if not os.path.isdir(dir_name):
        raise NotADirectoryError(f'"{dir_name}" is not a valid directory')

    file_paths = get_all_file_paths(dir_name)
    # keep the folder itself in the archive when folder_name is given
    abs_dir = os.path.abspath(dir_name)
    base_dir = os.path.dirname(abs_dir) if folder_name else abs_dir

    # writing files to a zipfile
    with ZipFile(output_file, "w") as z:
        # writing each file one by one
        for full_path in file_paths:
            rel_path = normpath_for_zip(os.path.relpath(os.path.abspath(full_path), base_dir))
            z.write(full_path, arcname=rel_path)


def zip_directory_to_bytes(root_dir: str, folder_name: str) -> bytes:
    """Compresses a directory and return the bytes value of it.

    Args:
        root_dir: root path that contains the folder to be zipped
        folder_name: path to the folder to be zipped, relative to root_dir
    """
    bio = io.BytesIO()
    _zip_directory(root_dir, folder_name, bio)
    return bio.getvalue()


def zip_directory_to_file(root_dir: str, folder_name: str, output_file):
    """Compresses a directory and return the bytes value of it.

    Args:
        root_dir: root path that contains the folder to be zipped
        folder_name: path to the folder to be zipped, relative to root_dir
        output_file: path of the output file
    """
    _zip_directory(root_dir, folder_name, output_file)


def ls_zip_from_bytes(zip_data: bytes):
    """Returns info of a zip.

    Args:
        zip_data: the input zip data
    """
    with ZipFile(io.BytesIO(zip_data), "r") as z:
        return z.infolist()


def validate_zip_member_name(name: str, *, portable: bool = True) -> None:
    """Check member paths for any platform when writing, or the host when extracting."""
    path = ntpath if portable else os.path
    if name.startswith(("/", "\\")) or path.splitdrive(name)[0]:
        raise ValueError(f"unsafe absolute path in zip entry: {name!r}")
    if ".." in name.replace("\\", "/").split("/"):
        raise ValueError(f"unsafe '..' component in zip entry: {name!r}")


def validate_canonical_zip_paths(z: ZipFile) -> None:
    """Reject job ZIP paths that can alias another entry or shadow a default job config."""
    destinations = {}
    directories = {}
    for info in z.infolist():
        path = info.filename.removesuffix("/")
        parts = path.split("/")
        if "\\" in path or any(part in ("", ".", "..") for part in parts):
            raise ValueError(f"non-canonical zip entry: {info.filename!r}")
        # The submitter and the extraction target can have different filesystem semantics.
        key = unicodedata.normalize("NFC", path).casefold()
        if key in destinations:
            raise ValueError(f"duplicate zip entry: {info.filename!r}")
        destinations[key] = path

        # Different files may share an implicit directory, even without a ZIP entry for it.
        children = directories
        for name in parts if info.is_dir() else parts[:-1]:
            folded = unicodedata.normalize("NFC", name).casefold()
            spelling, children = children.setdefault(folded, (name, {}))
            if spelling != name:
                raise ValueError(f"conflicting directory spelling in zip entry: {info.filename!r}")

    # A case alias of a missing primary config can shadow its .default on disk.
    for key, path in destinations.items():
        if path.endswith(("/config/config_fed_server.json.default", "/config/config_fed_client.json.default")):
            primary = destinations.get(key.removesuffix(".default"))
            if primary and primary != path.removesuffix(".default"):
                raise ValueError(f"non-canonical zip entry: {primary!r}")


def _validate_zip_entry_name(name: str, real_out: str) -> None:
    validate_zip_member_name(name, portable=False)
    resolved = os.path.realpath(os.path.join(real_out, name))
    if resolved != real_out and not resolved.startswith(real_out + os.sep):
        raise ValueError(f"zip entry escapes output dir: {name!r}")


def _is_symlink_entry(info: ZipInfo) -> bool:
    """Return True when the zip entry's stored Unix mode marks it as a symlink."""
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def _validate_zip_entries(z: ZipFile, output_dir_name: str) -> None:
    """Reject zip entries with absolute paths, ".." components, or symlink mode.

    Note: ``zipfile.ZipFile.extractall`` is already safe against path-traversal
    entries — CPython strips ".." components and absolute-path roots from
    member names before extraction (see the zipfile docs and CVE-2014-4616
    hardening), and CPython does not honor stored symlink modes during
    extraction. This pre-check is defense-in-depth: it rejects suspicious
    archives up front with a clear error rather than silently rewriting paths,
    and forbids symlink entries so that any future or non-CPython zipfile that
    *does* honor symlinks cannot be used to set up a TOCTOU traversal.
    """
    real_out = os.path.realpath(output_dir_name)
    for info in z.infolist():
        if _is_symlink_entry(info):
            raise ValueError(f"unsafe symlink entry in zip: {info.filename!r}")
        _validate_zip_entry_name(info.filename, real_out)


def unzip_single_file_from_bytes(zip_data: bytes, output_dir_name: str, file_path: str):
    """Extract a single ZIP entry under the output directory, preserving its relative path.

    Args:
        zip_data: the input zip data
        output_dir_name: the output directory for extracted content
        file_path: file path to file to unzip
    """
    # Validate the requested file_path before any directory creation, so an
    # absolute / ".." file_path can't cause os.makedirs to touch a path
    # outside output_dir_name.
    _validate_zip_entry_name(file_path, os.path.realpath(output_dir_name))

    # ZipFile.extract creates the member's subdirectories relative to this root.
    os.makedirs(output_dir_name, exist_ok=True)

    with ZipFile(io.BytesIO(zip_data), "r") as z:
        info = z.getinfo(file_path)
        if _is_symlink_entry(info):
            raise ValueError(f"unsafe symlink entry in zip: {file_path!r}")
        # Writing through a hard link could modify a file outside this directory.
        destination = os.path.join(output_dir_name, file_path)
        try:
            destination_stat = os.stat(destination)
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISREG(destination_stat.st_mode) and destination_stat.st_nlink > 1:
                raise ValueError(f"unsafe hard link destination: {destination!r}")
        z.extract(file_path, path=output_dir_name)


def unzip_all_from_bytes(zip_data: bytes, output_dir_name: str, *, require_canonical_paths: bool = False):
    """Decompresses a zip and extracts all files to the specified output directory.

    Args:
        zip_data: the input zip data
        output_dir_name: the output directory for extracted content
        require_canonical_paths: reject aliases and duplicate destinations before extracting
    """
    if not os.path.exists(output_dir_name):
        raise FileNotFoundError(f'output directory "{output_dir_name}" does not exist')

    if not os.path.isdir(output_dir_name):
        raise NotADirectoryError(f'"{output_dir_name}" is not a valid directory')

    with ZipFile(io.BytesIO(zip_data), "r") as z:
        if require_canonical_paths:
            validate_canonical_zip_paths(z)
        _validate_zip_entries(z, output_dir_name)
        z.extractall(output_dir_name)


def unzip_all_from_file(zip_file_path: str, output_dir_name: str):
    if not os.path.exists(output_dir_name):
        raise FileNotFoundError(f'output directory "{output_dir_name}" does not exist')

    if not os.path.isdir(output_dir_name):
        raise NotADirectoryError(f'"{output_dir_name}" is not a valid directory')

    if not os.path.exists(zip_file_path):
        raise FileNotFoundError(f'zip file "{zip_file_path}" does not exist')

    if not os.path.isfile(zip_file_path):
        raise ValueError(f'zip file "{zip_file_path}" is not a valid file')

    with ZipFile(zip_file_path, "r") as z:
        _validate_zip_entries(z, output_dir_name)
        z.extractall(output_dir_name)
