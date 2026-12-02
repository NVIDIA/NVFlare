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

"""Read the resource summary stored by jobs without a report manifest."""

from typing import BinaryIO
from zipfile import BadZipFile, ZipFile

from .report_reader import KIND_RESOURCE_SUMMARY, MAX_RESOURCE_SUMMARY_BYTES, read_resource_report

RESOURCE_SUMMARY_MEMBER = "resource_stats/resource_summary.json"
# Bound end records, comments and the central directory before ZipFile allocates its index.
_MAX_ZIP_METADATA_BYTES = 4 * 1024 * 1024


class _MetadataBoundedReader:
    """Limit index construction without parsing ZIP or ZIP64 structures ourselves."""

    def __init__(self, source: BinaryIO):
        self._source = source
        self.remaining: int | None = _MAX_ZIP_METADATA_BYTES

    def __getattr__(self, name):
        return getattr(self._source, name)

    def read(self, size: int = -1) -> bytes:
        if self.remaining is None:
            return self._source.read(size)
        if size > self.remaining:
            raise ValueError("workspace ZIP metadata exceeds its size limit")
        data = self._source.read(self.remaining + 1 if size < 0 else size)
        self.remaining -= len(data)
        if self.remaining < 0:
            raise ValueError("workspace ZIP metadata exceeds its size limit")
        return data


def read_archive_resource_summary(path, job_id: str) -> dict | None:
    """Read the fixed member, returning None only when it is absent from a valid ZIP."""

    try:
        with open(path, "rb") as stream:
            reader = _MetadataBoundedReader(stream)
            with ZipFile(reader, "r") as archive:
                reader.remaining = None
                matches = [info for info in archive.infolist() if info.filename == RESOURCE_SUMMARY_MEMBER]
                if not matches:
                    return None
                if len(matches) != 1:
                    raise ValueError("workspace contains duplicate resource summaries")
                info = matches[0]
                if info.flag_bits & 0x1:
                    raise ValueError("workspace resource summary is encrypted")
                if info.file_size > MAX_RESOURCE_SUMMARY_BYTES:
                    raise ValueError("workspace resource summary exceeds its size limit")
                try:
                    with archive.open(info) as member:
                        data = member.read(MAX_RESOURCE_SUMMARY_BYTES + 1)
                except Exception as exc:
                    raise ValueError("cannot decode archived resource summary") from exc
                if len(data) != info.file_size:
                    raise ValueError("workspace resource summary length is inconsistent")
    except (BadZipFile, EOFError, OSError, RuntimeError) as exc:
        raise ValueError(f"cannot read workspace archive: {exc}") from exc

    summary = read_resource_report(data, KIND_RESOURCE_SUMMARY)
    if summary["job_id"] != job_id:
        raise ValueError("resource summary job_id does not match selected job")
    return summary
