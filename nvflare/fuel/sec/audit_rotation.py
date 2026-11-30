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

"""Retained, per-writer audit files and optional gzip copies."""

import gzip
import os
import re
import shutil
import stat
import tempfile
import threading
import zlib
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from time import monotonic
from uuid import uuid4

_SEGMENT_NAME = re.compile(r"audit\.[0-9a-f]{32}\.[1-9][0-9]*\.jsonl")
_ROTATION_RETRY_SECONDS = 1.0
_WARNING_INTERVAL_SECONDS = 60.0
_COMPRESSION_BACKLOG = 16
_COMPRESSION_SHUTDOWN_SECONDS = 2.0
_CHUNK_BYTES = 256 * 1024
_diagnostic_lock = threading.Lock()
_last_warning = float("-inf")
_warning_worker = None


def is_audit_segment_name(name: str) -> bool:
    """Match original files created by the retained audit writer."""
    return _SEGMENT_NAME.fullmatch(name) is not None


def _write_warning(reason: str):
    try:
        os.write(2, f"Audit file maintenance: {reason}. Existing files are retained.\n".encode("ascii"))
    except Exception:
        pass


def _warn(reason: str):
    global _last_warning, _warning_worker
    try:
        with _diagnostic_lock:
            if _warning_worker is not None and _warning_worker.is_alive():
                return
            now = monotonic()
            if now - _last_warning < _WARNING_INTERVAL_SECONDS:
                return
            _last_warning = now
            # Standard error may be a full pipe. Keep at most one warning in flight.
            worker = threading.Thread(target=_write_warning, args=(reason,), name="audit-warning", daemon=True)
            worker.start()
            _warning_worker = worker
    except Exception:
        # Diagnostics cannot interfere with the writer or depend on application logging.
        pass


def _private_file(path, flags):
    return os.open(path, flags, 0o600)


def _read_segment(path, flags):
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))


@contextmanager
def open_audit_segment(path: Path):
    """Open an ordinary audit file for reading without following symbolic links."""
    with open(path, "rb", opener=_read_segment) as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError("audit compression source is not a regular file")
        yield stream


def verify_audit_compression(raw: Path, compressed: Path) -> None:
    """Raise OSError when a gzip copy cannot be read or differs from the original."""
    try:
        with open_audit_segment(raw) as original, open_audit_segment(compressed) as copy:
            # The gzip reader also returns empty output for an entirely empty input stream.
            if copy.read(2) != b"\x1f\x8b":
                raise OSError("invalid audit gzip stream")
            copy.seek(0)
            with gzip.GzipFile(mode="rb", fileobj=copy) as decoded:
                while True:
                    original_bytes = original.read(_CHUNK_BYTES)
                    if decoded.read(_CHUNK_BYTES) != original_bytes:
                        raise OSError("gzip verification failed")
                    if not original_bytes:
                        break
    except (EOFError, zlib.error) as error:
        raise OSError("invalid audit gzip stream") from error


def _compress_segment(path: Path):
    # A temporary name never matches a retained audit name. Both names are on the same
    # filesystem so a hard link can publish the verified copy without replacing a file.
    fd, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=".audit-compression-")
    try:
        with os.fdopen(fd, "wb") as temporary, open_audit_segment(path) as original:
            with gzip.GzipFile(filename="", mode="wb", fileobj=temporary, mtime=0) as compressed:
                shutil.copyfileobj(original, compressed, _CHUNK_BYTES)
            temporary.flush()
            os.fsync(temporary.fileno())
        verify_audit_compression(path, Path(temporary_name))
        os.link(temporary_name, path.with_name(path.name + ".gz"))
    finally:
        # This is unpublished scratch, never the original or the published name.
        os.unlink(temporary_name)


class _Compressor:
    def __init__(self):
        self._condition = threading.Condition()
        self._waiting = deque()
        self._closing = False
        self._worker = threading.Thread(target=self._run, name="audit-compression", daemon=True)
        self._worker.start()

    def submit(self, path: Path):
        with self._condition:
            if len(self._waiting) < _COMPRESSION_BACKLOG:
                self._waiting.append(path)
                self._condition.notify()
                return
        _warn("compression queue is full")

    def close(self):
        with self._condition:
            self._closing = True
            self._condition.notify()
        self._worker.join(_COMPRESSION_SHUTDOWN_SECONDS)
        if self._worker.is_alive():
            with self._condition:
                self._waiting.clear()
            _warn("compression did not finish before shutdown")

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._waiting or self._closing)
                if not self._waiting:
                    return
                path = self._waiting.popleft()
            try:
                _compress_segment(path)
            except Exception:
                _warn("compression failed")


class RotatingAuditFile:
    """File-like writer serialized by the owning Auditor."""

    def __init__(self, directory: Path, rotate_bytes: int, compress: bool):
        if type(rotate_bytes) is not int or rotate_bytes <= 0:
            raise ValueError("rotate_bytes must be a positive integer")
        if type(compress) is not bool:
            raise ValueError("compress must be a boolean")
        self._directory = directory
        self._rotate_bytes = rotate_bytes
        self._writer_id = uuid4().hex
        self._sequence = 0
        self._size = 0
        self._retry_at = float("-inf")
        self._path, self._file = self._open_next()
        self._compressor = None
        if compress:
            try:
                self._compressor = _Compressor()
            except Exception:
                _warn("compression could not start")

    def _open_next(self):
        self._sequence += 1
        path = self._directory / f"audit.{self._writer_id}.{self._sequence}.jsonl"
        return path, open(path, "xb", buffering=0, opener=_private_file)

    def _retire_current(self, *, compress: bool):
        file = self._file
        self._file = None
        if file is None:
            return
        try:
            file.close()
        except Exception:
            _warn("segment close failed")
            return
        if compress and self._compressor is not None:
            self._compressor.submit(self._path)

    def _prepare_write(self, size: int):
        if self._file is None:
            # A failed write may have left a partial record in the previous file.
            self._path, self._file = self._open_next()
            self._size = 0
            return
        if not self._size or self._size + size <= self._rotate_bytes:
            return
        now = monotonic()
        if now < self._retry_at:
            return
        try:
            path, file = self._open_next()
        except OSError:
            self._retry_at = now + _ROTATION_RETRY_SECONDS
            _warn("rotation failed")
            return
        self._retire_current(compress=True)
        self._path, self._file = path, file
        self._size = 0
        self._retry_at = float("-inf")

    def write(self, line: str):
        encoded_line = line.encode("utf-8")
        self._prepare_write(len(encoded_line))
        try:
            if self._file.write(encoded_line) != len(encoded_line):
                raise OSError("incomplete audit write")
        except Exception:
            self._retire_current(compress=False)
            raise
        self._size += len(encoded_line)

    def flush(self):
        try:
            self._file.flush()
        except Exception:
            self._retire_current(compress=False)
            raise

    def close(self):
        self._retire_current(compress=True)
        if self._compressor is not None:
            try:
                self._compressor.close()
            except Exception:
                _warn("compression shutdown failed")
