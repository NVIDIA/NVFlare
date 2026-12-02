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

import logging
import os
import re
import secrets
import stat
import threading
import time
from pathlib import Path

from .handoff import _open_handoff_directory
from .report_reader import JOB_ID_PATTERN, MAX_PARTICIPANT_SUMMARY_BYTES

_logger = logging.getLogger(__name__)
_GENERATION = re.compile(r"[0-9a-f]{32}")
_MAX_AGE = 7 * 24 * 60 * 60
_MAX_BYTES = 64 * 1024 * 1024
_MAX_REPORTS = 1024
_RETRY_INTERVAL = 5.0


class ReportOutbox:
    """Parent-owned spool of immutable reports awaiting a permanent disposition."""

    def __init__(self, directory, deliver):
        self._directory = Path(directory)
        self._deliver = deliver
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stopped = threading.Event()
        self._worker = None
        self._directory_synced = False

    def start(self):
        """Replay reports retained by an earlier parent process."""
        try:
            if self._directory.is_dir():
                with self._lock:
                    self._start_locked()
        except (OSError, RuntimeError):
            _logger.warning("Could not start resource report delivery")

    def stop(self):
        self._stopped.set()
        self._wake.set()

    def put(self, job_id, generation, report: bytes) -> bool:
        if (
            not isinstance(job_id, str)
            or not JOB_ID_PATTERN.fullmatch(job_id)
            or not isinstance(generation, str)
            or not _GENERATION.fullmatch(generation)
            or not 0 < len(report) <= MAX_PARTICIPANT_SUMMARY_BYTES
        ):
            return False
        filename = f"{job_id}.{generation}.json"
        with self._lock:
            directory_fd = _open_handoff_directory(self._directory, create=True)
            try:
                pending = self._pending(directory_fd)
                if not any(name == filename for name, _ in pending):
                    if (
                        len(pending) >= _MAX_REPORTS
                        or sum(info.st_size for _, info in pending) + len(report) > _MAX_BYTES
                    ):
                        return False
                    temporary = f".pending-{secrets.token_hex(16)}"
                    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode=0o600, dir_fd=directory_fd)
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(report)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, filename, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
                os.fsync(directory_fd)
                if not self._directory_synced:
                    # The first stage may also have created the spool directory.
                    parent_fd = os.open(self._directory.parent, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(parent_fd)
                    finally:
                        os.close(parent_fd)
                    self._directory_synced = True
            finally:
                os.close(directory_fd)
            self._start_locked()
        return True

    def _pending(self, directory_fd):
        """List retained reports. Called with the producer lock held."""
        pending = []
        expired = time.time() - _MAX_AGE
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                if entry.name.startswith(".pending-"):
                    os.unlink(entry.name, dir_fd=directory_fd)  # An interrupted local write was not published.
                    continue
                if not entry.name.endswith(".json"):
                    continue
                info = entry.stat(follow_symlinks=False)
                if (
                    not stat.S_ISREG(info.st_mode)
                    or not 0 < info.st_size <= MAX_PARTICIPANT_SUMMARY_BYTES
                    or info.st_mtime < expired
                ):
                    os.unlink(entry.name, dir_fd=directory_fd)
                else:
                    pending.append((entry.name, info))
        return pending

    def _start_locked(self):
        if not self._worker and not self._stopped.is_set():
            worker = threading.Thread(target=self._send_pending, daemon=True)
            worker.start()
            self._worker = worker
        self._wake.set()

    def _send_pending(self):
        try:
            while not self._stopped.is_set():
                self._wake.clear()
                directory_fd = None
                try:
                    with self._lock:
                        directory_fd = _open_handoff_directory(self._directory)
                        pending = self._pending(directory_fd)
                        if not pending:
                            self._worker = None
                            return
                    for name, info in pending:
                        if self._stopped.is_set():
                            return
                        self._send_one(directory_fd, name, info)
                except OSError:
                    _logger.warning("Could not read the resource report outbox")
                finally:
                    if directory_fd is not None:
                        os.close(directory_fd)
                self._wake.wait(_RETRY_INTERVAL)
        finally:
            with self._lock:
                if self._worker is threading.current_thread():
                    self._worker = None

    def _send_one(self, directory_fd, name, info):
        job_id, _, generation = name.removesuffix(".json").rpartition(".")
        try:
            if JOB_ID_PATTERN.fullmatch(job_id) and _GENERATION.fullmatch(generation):
                flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
                with os.fdopen(os.open(name, flags, dir_fd=directory_fd), "rb") as stream:
                    if not os.path.samestat(os.fstat(stream.fileno()), info):
                        return
                    report = stream.read(MAX_PARTICIPANT_SUMMARY_BYTES + 1)
                if 0 < len(report) <= MAX_PARTICIPANT_SUMMARY_BYTES and not self._deliver(job_id, generation, report):
                    return
            with self._lock:
                if os.path.samestat(os.stat(name, dir_fd=directory_fd, follow_symlinks=False), info):
                    os.unlink(name, dir_fd=directory_fd)
        except Exception:
            # Network and storage errors leave the report queued.
            return
