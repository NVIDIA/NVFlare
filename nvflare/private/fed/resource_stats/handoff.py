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

"""Publish and read the private terminal handoff for one launch.

Measurements are self-reported. The parent supplies public identity and checks
launch generation to exclude stale attempts. A trusted run-directory handle and
bounded regular-file reads prevent file symlinks from redirecting parent I/O.
"""

from __future__ import annotations

import errno
import json
import os
import secrets
import stat
import time
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, Optional

from .measurements import canonical_json_bytes

MAX_TERMINAL_HANDOFF_BYTES = 1024 * 1024
_OPEN_RETRY_TIMEOUT = 0.25
_OPEN_RETRY_INTERVAL = 0.01

LAUNCH_GENERATION_OPTION = "resource_launch_generation"
SERVER_HANDOFF_GENERATION = "server_resource_launch_generation"
_DIRECTORY_OPEN_FLAGS = (
    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
)
_SECURE_HANDOFF_DIR_FD = (
    hasattr(os, "O_NOFOLLOW")
    and bool(getattr(os, "O_DIRECTORY", 0))
    and os.open in os.supports_dir_fd
    and os.unlink in os.supports_dir_fd
)
_SECURE_HANDOFF_WRITE_DIR_FD = _SECURE_HANDOFF_DIR_FD and os.rename in os.supports_dir_fd


class InvalidTerminalHandoff(ValueError):
    """Raised when the child-to-parent handoff is malformed or oversized."""


def launch_generation_from_options(options: list[str], *, option_name: str = LAUNCH_GENERATION_OPTION) -> str:
    """Capture the parent-owned token before generic option parsing changes its type."""

    prefix = f"{option_name}="
    for option in reversed(options):
        if option.startswith(prefix):
            return option[len(prefix) :]
    return ""


def _check_generation(generation: str) -> None:
    if (
        not isinstance(generation, str)
        or not 1 <= len(generation) <= 128
        or any(not (char.isascii() and (char.isalnum() or char in "_-")) for char in generation)
    ):
        raise InvalidTerminalHandoff("invalid launch generation")


def _handoff_filename(generation: str) -> str:
    _check_generation(generation)
    return f"terminal_handoff.{generation}.json"


def terminal_handoff_path(run_dir: str | Path, *, launch_generation: str) -> Path:
    return Path(run_dir) / _handoff_filename(launch_generation)


def server_handoff_dir(workspace: str | Path, launch_generation: str) -> Path:
    _check_generation(launch_generation)
    return Path(workspace) / f".resource_stats_server_handoff.{launch_generation}"


def _open_handoff_directory(run_dir: str | Path, *, create: bool = False) -> int:
    """Anchor file operations to the assigned run directory without following a symlink."""

    root = Path(run_dir)
    if not _SECURE_HANDOFF_DIR_FD or (create and not _SECURE_HANDOFF_WRITE_DIR_FD):
        raise OSError("resource handoff requires directory-relative filesystem operations")
    if create:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)

    return os.open(root, _DIRECTORY_OPEN_FLAGS)


def _publish_report(directory_fd: int, filename: str, data: bytes, temporary: str, *, sync_file: bool = False) -> None:
    """Publish bytes atomically within the caller's open directory."""
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode=0o600, dir_fd=directory_fd)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
        if sync_file:
            os.fsync(fd)
        os.replace(temporary, filename, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temporary, dir_fd=directory_fd)
        raise
    finally:
        os.close(fd)


def stage_server_handoff(workspace: str, run_dir: str, launch_generation: str) -> None:
    """Move the transferred SJ handoff out of the run before the workspace can be archived."""
    filename = _handoff_filename(launch_generation)
    if not _SECURE_HANDOFF_WRITE_DIR_FD:
        raise OSError("resource handoff requires directory-relative filesystem operations")
    source = _open_handoff_directory(run_dir)
    try:
        target = _open_handoff_directory(server_handoff_dir(workspace, launch_generation))
        try:
            os.replace(filename, filename, src_dir_fd=source, dst_dir_fd=target)
        finally:
            os.close(target)
    finally:
        os.close(source)


def write_terminal_handoff(run_dir: str | Path, handoff: Mapping[str, Any], *, launch_generation: str) -> Path:
    """Atomically write the child handoff under its existing job workspace."""

    filename = _handoff_filename(launch_generation)
    handoff = {**handoff, "launch_generation": launch_generation}
    data = canonical_json_bytes(handoff)
    if len(data) > MAX_TERMINAL_HANDOFF_BYTES:
        raise InvalidTerminalHandoff("terminal handoff exceeds its size limit")
    if not _SECURE_HANDOFF_WRITE_DIR_FD:
        raise OSError("resource handoff requires directory-relative filesystem operations")
    directory_fd = _open_handoff_directory(run_dir)
    try:
        _publish_report(directory_fd, filename, data, f".terminal-{secrets.token_hex(16)}.tmp")
    finally:
        os.close(directory_fd)
    return Path(run_dir) / filename


def read_terminal_handoff(run_dir: str | Path, *, expected_generation: str) -> Optional[dict[str, Any]]:
    """Read only this launch's handoff; return ``None`` if absent or malformed."""

    try:
        filename = _handoff_filename(expected_generation)
    except InvalidTerminalHandoff:
        return None

    directory_fd = None
    fd = None
    try:
        directory_fd = _open_handoff_directory(run_dir)
        # The job process owns this self-report, so treat the path as untrusted:
        # reject a file symlink and do not let a FIFO/device block the parent.
        flags = os.O_RDONLY
        flags |= getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NONBLOCK", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        # NFS can reject a nonblocking open while recalling a write delegation.
        retry_deadline = None
        while True:
            try:
                fd = os.open(filename, flags, dir_fd=directory_fd)
                break
            except OSError as error:
                if error.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                    raise
                now = time.monotonic()
                if retry_deadline is None:
                    retry_deadline = now + _OPEN_RETRY_TIMEOUT
                remaining = retry_deadline - now
                if remaining <= 0:
                    raise
                time.sleep(min(_OPEN_RETRY_INTERVAL, remaining))
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode) or file_stat.st_size > MAX_TERMINAL_HANDOFF_BYTES:
            return None
        with os.fdopen(fd, "rb") as stream:
            fd = None
            data = stream.read(MAX_TERMINAL_HANDOFF_BYTES + 1)
    except OSError:
        return None
    finally:
        if fd is not None:
            os.close(fd)
        if directory_fd is not None:
            os.close(directory_fd)
    if len(data) > MAX_TERMINAL_HANDOFF_BYTES:
        return None

    try:
        value = json.loads(data)
        if not isinstance(value, dict):
            return None
        if value.get("launch_generation") != expected_generation:
            return None
        return value
    except (ValueError, RecursionError):
        return None


def remove_terminal_handoff(run_dir: str | Path, *, expected_generation: str) -> None:
    """Remove only the owned generation; never consume a replacement's report."""

    try:
        filename = _handoff_filename(expected_generation)
    except InvalidTerminalHandoff:
        return

    directory_fd = None
    try:
        directory_fd = _open_handoff_directory(run_dir)
        os.unlink(filename, dir_fd=directory_fd)
    except OSError:
        # Unsafe job-owned paths are left untouched.
        return
    finally:
        if directory_fd is not None:
            os.close(directory_fd)
