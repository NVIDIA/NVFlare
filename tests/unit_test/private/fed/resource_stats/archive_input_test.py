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

"""Check metadata and member bounds for legacy resource-summary archives."""

import io
import struct
import zipfile
from zipfile import ZipFile

import pytest

from nvflare.private.fed.resource_stats import archive_reader
from nvflare.private.fed.resource_stats.archive_reader import RESOURCE_SUMMARY_MEMBER, read_archive_resource_summary
from nvflare.private.fed.resource_stats.measurements import canonical_json_bytes
from tests.resource_stats_report_test_utils import _resource_summary


def _write_archive(path, *, extra_members=0):
    summary = _resource_summary()
    with ZipFile(path, "w") as archive:
        archive.writestr(RESOURCE_SUMMARY_MEMBER, canonical_json_bytes(summary))
        for i in range(extra_members):
            archive.writestr(f"unrelated/{i}.txt", b"")
    return summary


def test_archive_index_is_bounded_before_large_directory_read(tmp_path, monkeypatch):
    path = tmp_path / "workspace.zip"
    summary = _write_archive(path, extra_members=100)
    monkeypatch.setattr(archive_reader, "_MAX_ZIP_METADATA_BYTES", 1024)
    with pytest.raises(ValueError, match="ZIP metadata exceeds"):
        read_archive_resource_summary(path, summary["job_id"])


def test_archive_rejects_forged_directory_size_before_allocating(tmp_path, monkeypatch):
    path = tmp_path / "workspace.zip"
    _write_archive(path)
    raw = bytearray(b"x" * 4096 + path.read_bytes())
    monkeypatch.setattr(archive_reader, "_MAX_ZIP_METADATA_BYTES", 1024)
    # The classic end record stores central-directory byte length at offset 12.
    struct.pack_into("<I", raw, len(raw) - 22 + 12, 2048)
    reads = []

    class TrackedStream(io.BytesIO):
        def read(self, size=-1):
            reads.append(size)
            return super().read(size)

    with pytest.raises(ValueError, match="ZIP metadata exceeds"):
        ZipFile(archive_reader._MetadataBoundedReader(TrackedStream(raw)))
    assert max(reads) <= archive_reader._MAX_ZIP_METADATA_BYTES + 1
    assert -1 not in reads


def test_member_body_uses_its_own_limit_after_index_construction(tmp_path, monkeypatch):
    path = tmp_path / "workspace.zip"
    summary = _write_archive(path)
    # The JSON body is larger than the directory budget. Member limits remain
    # independent; the budget does not cap the size of the entire ZIP.
    monkeypatch.setattr(archive_reader, "_MAX_ZIP_METADATA_BYTES", 256)
    assert read_archive_resource_summary(path, summary["job_id"]) == summary


def test_archive_reads_commented_zip64_summary(tmp_path, monkeypatch):
    path = tmp_path / "workspace.zip"
    # Exercise ZIP64 end records without a multi-gigabyte fixture.
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1)
    summary = _write_archive(path)
    with ZipFile(path, "a") as archive:
        archive.comment = b"workspace comment" * 100
    assert read_archive_resource_summary(path, summary["job_id"]) == summary


def test_archive_comment_and_directory_share_metadata_budget(tmp_path, monkeypatch):
    path = tmp_path / "workspace.zip"
    summary = _write_archive(path)
    with ZipFile(path, "a") as archive:
        archive.comment = b"x" * 2048
    monkeypatch.setattr(archive_reader, "_MAX_ZIP_METADATA_BYTES", 1024)
    with pytest.raises(ValueError, match="ZIP metadata exceeds"):
        read_archive_resource_summary(path, summary["job_id"])
