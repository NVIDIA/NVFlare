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

import ntpath
import os
import shutil
import stat
import tempfile
from contextlib import contextmanager
from itertools import count
from pathlib import Path

from nvflare.apis.fl_constant import SystemComponents
from nvflare.apis.impl.job_def_manager import SimpleJobDefManager
from nvflare.app_common.storages.filesystem_storage import FilesystemStorage
from nvflare.fuel.sec.audit_rotation import is_audit_segment_name, open_audit_segment, verify_audit_compression
from nvflare.private.fed.utils.audit_config import get_audit_retention_config

_AUDIT_EXPORT_DIR = "nvflare_audit"
_WINDOWS_FILENAME_CHARS = str.maketrans(':<>|"?*', "_______")


def validate_server_audit_storage(workspace, components):
    config = get_audit_retention_config(workspace)
    if config is None:
        return
    manager = components.get(SystemComponents.JOB_MANAGER)
    store = components.get(manager.job_store_id) if isinstance(manager, SimpleJobDefManager) else None
    if isinstance(store, FilesystemStorage):
        # Check the actual filesystem paths, including job-store overrides.
        config.check_disjoint(store._object_path(manager.uri_root), "job store")


@contextmanager
def stage_retained_audit(audit_dir, scratch_root, workspace_sources):
    """Give the workspace archive one copy of each retained server audit segment."""
    if audit_dir is None:
        yield None
        return
    try:
        entries = sorted(audit_dir.iterdir())
    except FileNotFoundError:
        yield None
        return
    raw_segments = [path for path in entries if is_audit_segment_name(path.name) and _regular_file(path)]
    if not raw_segments:
        yield None
        return

    # The workspace and outputs archives unpack into the same directory.
    # A download can be extracted on a filesystem that normalizes names differently.
    used_names = {_download_name(name) for source in workspace_sources for name in os.listdir(source)}
    name = _AUDIT_EXPORT_DIR
    for suffix in count(1):
        if name not in used_names:
            break
        name = f"{_AUDIT_EXPORT_DIR}_{suffix}"

    with tempfile.TemporaryDirectory(prefix=".audit-export-", dir=scratch_root, ignore_cleanup_errors=True) as staging:
        export_dir = Path(staging, name)
        export_dir.mkdir()
        for raw in raw_segments:
            source = _export_source(raw)
            _stage_file(source, export_dir / source.name)
        yield staging


def _download_name(name):
    # Account for Windows archive extraction, where a backslash in a Linux filename
    # is a directory separator and certain characters are replaced.
    _, path = ntpath.splitdrive(name)
    for part in path.split("\\"):
        if part not in ("", ".", ".."):
            normalized = part.translate(_WINDOWS_FILENAME_CHARS).rstrip(". ").casefold()
            if normalized:
                return normalized
    return ""


def _export_source(raw):
    compressed = raw.with_suffix(raw.suffix + ".gz")
    if _regular_file(compressed):
        try:
            verify_audit_compression(raw, compressed)
        except OSError:
            # An unusable compressed copy never displaces the original.
            return raw
        return compressed
    return raw


def _regular_file(path):
    try:
        return stat.S_ISREG(path.stat(follow_symlinks=False).st_mode)
    except FileNotFoundError:
        return False


def _stage_file(source, destination):
    try:
        os.link(source, destination, follow_symlinks=False)
    except OSError:
        # The retained directory can be on a separate disk or a filesystem without hard links.
        with open_audit_segment(source) as input_file, destination.open("xb") as output_file:
            shutil.copyfileobj(input_file, output_file)
    if not _regular_file(destination):
        raise OSError("staged audit segment is not a regular file")
