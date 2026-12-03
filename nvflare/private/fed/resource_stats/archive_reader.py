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

"""Read resource records from WORKSPACE, then separately stored OUTPUTS when missing."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, BinaryIO
from zipfile import BadZipFile, ZipFile

from .measurements import participant_measurements
from .report_reader import (
    KIND_PARTICIPANT_SUMMARY,
    KIND_RESOURCE_SUMMARY,
    MAX_RESOURCE_SUMMARY_BYTES,
    read_resource_report,
)

RESOURCE_STATS_PREFIX = "resource_stats/"
RESOURCE_SUMMARY_MEMBER = f"{RESOURCE_STATS_PREFIX}resource_summary.json"
# Includes the end records, archive comment, and central directory. Bound
# reads before ZipFile allocates its member index, regardless of archive size.
_MAX_ZIP_METADATA_BYTES = 4 * 1024 * 1024


class WorkspaceResourceStatsError(ValueError):
    """Raised when the stored job archives have no valid requested resource record."""


class ParticipantResourceStatsError(WorkspaceResourceStatsError):
    """A site-selection error with a message safe to show to the caller."""


class _MetadataBoundedReader:
    """Limit index construction without parsing ZIP/ZIP64 structures ourselves."""

    def __init__(self, source: BinaryIO):
        self._source = source
        self.remaining: int | None = _MAX_ZIP_METADATA_BYTES

    def __getattr__(self, name):
        return getattr(self._source, name)

    def read(self, size: int = -1) -> bytes:
        if self.remaining is None:
            return self._source.read(size)
        if size > self.remaining:
            raise WorkspaceResourceStatsError("workspace ZIP metadata exceeds its size limit")
        # ZipFile also uses read() for its bounded end-of-file search. Never
        # forward an unbounded read while it is constructing the index.
        data = self._source.read(self.remaining + 1 if size < 0 else size)
        self.remaining -= len(data)
        if self.remaining < 0:
            raise WorkspaceResourceStatsError("workspace ZIP metadata exceeds its size limit")
        return data


class WorkspaceResourceStatsReader:
    """Bounded fixed-member reader; arbitrary workspace paths are never accepted."""

    def __init__(self, workspace_zip: str | os.PathLike[str], *, outputs_archive=None):
        self._workspace_zip = workspace_zip
        self._outputs_archive = outputs_archive  # Stage lazily, only for an absent member.
        self._summary: dict[str, Any] | None = None

    def read_resource_summary(self) -> dict[str, Any]:
        """Read the sole stored resource record, including all participant measurements."""

        data = self._read_exact_member(RESOURCE_SUMMARY_MEMBER, MAX_RESOURCE_SUMMARY_BYTES)
        try:
            summary = read_resource_report(data, KIND_RESOURCE_SUMMARY)
        except ValueError as exc:
            raise WorkspaceResourceStatsError(f"resource summary is invalid: {exc}") from exc
        self._summary = summary
        return summary

    def read_participant_summary(self, participant_name: str) -> dict[str, Any]:
        summary = self._summary or self.read_resource_summary()
        for entry in summary["participants"]:
            if entry["participant_name"] != participant_name:
                continue
            status = entry.get("status")
            if status == "disabled":
                raise ParticipantResourceStatsError("Resource reporting was disabled for the selected site.")
            if status:
                raise ParticipantResourceStatsError("The selected site has no accepted resource report.")
            return {
                "schema_version": summary["schema_version"],
                "kind": KIND_PARTICIPANT_SUMMARY,
                "job_id": summary["job_id"],
                "participant_name": participant_name,
                "reported_at": entry["reported_at"],
                **participant_measurements(entry),
            }
        raise ParticipantResourceStatsError("The selected site is not a participant in this job.")

    def _read_exact_member(self, member_name: str, max_bytes: int) -> bytes:
        try:
            for source in (lambda: self._workspace_zip, self._outputs_archive):
                if source is None:
                    continue
                with self._open_archive(source()) as archive:
                    matches = [info for info in archive.infolist() if info.filename == member_name]
                    if not matches:
                        continue
                    if len(matches) != 1:
                        raise WorkspaceResourceStatsError(
                            f"workspace must contain exactly one {member_name!r} member; found {len(matches)}"
                        )
                    info = matches[0]
                    if info.is_dir() or info.flag_bits & 0x1:
                        raise WorkspaceResourceStatsError(
                            f"workspace member is not a readable regular file: {member_name}"
                        )
                    if info.file_size > max_bytes:
                        raise WorkspaceResourceStatsError(f"workspace member exceeds its size limit: {member_name}")
                    with archive.open(info, "r") as stream:
                        data = stream.read(max_bytes + 1)
                    if len(data) > max_bytes or len(data) != info.file_size:
                        raise WorkspaceResourceStatsError(f"workspace member length is inconsistent: {member_name}")
                    return data
            raise WorkspaceResourceStatsError(f"workspace must contain exactly one {member_name!r} member; found 0")
        except (BadZipFile, KeyError, OSError, RuntimeError, EOFError, TypeError) as exc:
            raise WorkspaceResourceStatsError(f"cannot read workspace archive: {exc}") from exc

    @contextmanager
    def _open_archive(self, source):
        with open(source, "rb") as stream:
            guarded = _MetadataBoundedReader(stream)
            with ZipFile(guarded, "r") as archive:
                guarded.remaining = None
                yield archive
