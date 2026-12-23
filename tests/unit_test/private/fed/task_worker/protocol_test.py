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

import errno
import os
from contextlib import contextmanager
from dataclasses import replace

import pytest

from nvflare.private.fed.task_worker import ContextProperty, TaskAttemptIdentity, WorkerBootstrap, protocol
from tests.timing_utils import isolate_time


@pytest.fixture
def retry_clock(monkeypatch):
    clock = isolate_time(monkeypatch, protocol)
    now, sleeps = [100.0], []

    def sleep(seconds):
        # A broken retry bound must fail promptly even with this fake clock.
        assert len(sleeps) < 100
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(clock, "monotonic", lambda: now[0])
    monkeypatch.setattr(clock, "sleep", sleep)
    return sleeps


@pytest.mark.parametrize("code", sorted({errno.EAGAIN, errno.EWOULDBLOCK}))
def test_regular_file_open_recovers_from_transient_errors(tmp_path, monkeypatch, retry_clock, code):
    path = tmp_path / "artifact"
    path.write_bytes(b"payload")
    real_open = os.open
    attempts, directory_fds = [], []

    def transient_open(name, flags, **kwargs):
        if name == path.name:
            attempts.append(flags)
            directory_fds.append(kwargs["dir_fd"])
            if len(attempts) <= 3:
                raise BlockingIOError(code, "try again", name)
        return real_open(name, flags, **kwargs)

    monkeypatch.setattr(protocol.os, "open", transient_open)
    with protocol._open_regular(str(path)) as stream:
        assert stream.read() == b"payload"
    assert len(attempts) == 4
    assert all(flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW for flags in attempts)
    assert sum(retry_clock) == pytest.approx(0.03)
    assert len(set(directory_fds)) == 1
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(directory_fds[0])


@pytest.mark.parametrize("code", [errno.EAGAIN, errno.ENOENT, errno.EACCES, errno.EIO, errno.ESTALE, errno.ELOOP])
def test_regular_file_open_bounds_transient_errors_and_preserves_other_errors(tmp_path, monkeypatch, retry_clock, code):
    real_open = os.open
    error = OSError(code, "injected open failure", "artifact")
    directory_fds = []

    def fail_open(name, flags, **kwargs):
        if name == "artifact":
            assert len(directory_fds) < 100
            directory_fds.append(kwargs["dir_fd"])
            raise error
        return real_open(name, flags, **kwargs)

    monkeypatch.setattr(protocol.os, "open", fail_open)
    with pytest.raises(OSError) as raised:
        protocol._open_regular(str(tmp_path / "artifact"))
    assert raised.value is error
    if code == errno.EAGAIN:
        assert len(directory_fds) > 1
        assert sum(retry_clock) == pytest.approx(0.25)
    else:
        assert len(directory_fds) == 1
        assert not retry_clock
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(directory_fds[0])


@pytest.mark.parametrize("replacement", ["fifo", "symlink", "directory"])
def test_regular_file_open_still_rejects_special_files_after_retry(tmp_path, monkeypatch, retry_clock, replacement):
    path = tmp_path / "artifact"
    path.write_bytes(b"payload")
    real_open = os.open
    attempts = []

    def replace_on_open(name, flags, **kwargs):
        if name == path.name:
            # Fail before the real open if a regression would block on a FIFO.
            assert flags & os.O_NONBLOCK and flags & os.O_NOFOLLOW
            attempts.append(name)
            if len(attempts) == 1:
                path.unlink()
                if replacement == "fifo":
                    os.mkfifo(path)
                elif replacement == "symlink":
                    target = tmp_path / "target"
                    target.write_bytes(b"must not read")
                    path.symlink_to(target)
                else:
                    path.mkdir()
                raise BlockingIOError(errno.EAGAIN, "try again", name)
        return real_open(name, flags, **kwargs)

    monkeypatch.setattr(protocol.os, "open", replace_on_open)
    with pytest.raises(OSError if replacement == "symlink" else ValueError):
        protocol._open_regular(str(path))
    assert len(attempts) == 2
    assert sum(retry_clock) == pytest.approx(0.01)


@pytest.fixture
def bootstrap(tmp_path):
    return WorkerBootstrap(
        identity=TaskAttemptIdentity("job", "site", "task", "train", "attempt"),
        artifact_root=str(tmp_path / "artifacts"),
        workspace_root=str(tmp_path / "workspace"),
        executor={"path": "compute.Executor", "args": {}},
        components=({"id": "helper", "path": "compute.Helper"},),
        context_properties={"value": ContextProperty(3, private=False, sticky=True)},
    )


def test_bootstrap_round_trip_is_private_and_immutable(tmp_path, bootstrap):
    path = tmp_path / "attempt" / "bootstrap.json"
    protocol.write_bootstrap(str(path), bootstrap)
    assert protocol.read_bootstrap(str(path)) == bootstrap
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        protocol.write_bootstrap(str(path), replace(bootstrap, executor={}))
    assert protocol.read_bootstrap(str(path)) == bootstrap
    assert list(path.parent.iterdir()) == [path]


def test_resource_reporting_is_a_private_boolean_bootstrap_flag(bootstrap):
    assert not bootstrap.resource_reporting
    enabled = replace(bootstrap, resource_reporting=True)
    assert WorkerBootstrap.from_dict(enabled.to_dict()).resource_reporting
    for invalid in (None, 0, 1, "true"):
        with pytest.raises(TypeError, match="resource_reporting"):
            replace(bootstrap, resource_reporting=invalid)


def test_bootstrap_round_trips_optional_task_input_offload(bootstrap):
    field = "enable_task_input_disk_offload"
    assert field not in bootstrap.to_dict()
    assert not WorkerBootstrap.from_dict(bootstrap.to_dict()).enable_task_input_disk_offload

    enabled = replace(bootstrap, enable_task_input_disk_offload=True)
    assert enabled.to_dict()[field] is True
    assert WorkerBootstrap.from_dict(enabled.to_dict()) == enabled


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_bootstrap_rejects_non_boolean_task_input_offload(bootstrap, value):
    with pytest.raises(TypeError, match="enable_task_input_disk_offload must be bool"):
        WorkerBootstrap.from_dict({**bootstrap.to_dict(), "enable_task_input_disk_offload": value})


@pytest.mark.parametrize("value", [None, [], "identity", {"job_id": "job"}])
def test_identity_requires_exact_mapping(value):
    with pytest.raises((TypeError, ValueError)):
        TaskAttemptIdentity.from_dict(value)


@pytest.mark.parametrize("attempt", [".", "..", "../attempt", "nested/attempt"])
def test_identity_rejects_path_traversal(attempt):
    with pytest.raises(ValueError, match="safe path component"):
        TaskAttemptIdentity("job", "site", "task", "train", attempt)


@pytest.mark.parametrize("value", [None, "", "nul\x00value", "a" * 4097])
def test_identity_rejects_invalid_text(value):
    with pytest.raises(ValueError, match="job_id"):
        TaskAttemptIdentity(value, "site", "task", "train", "attempt")


@pytest.mark.parametrize("value", [None, [], {"value": 3}, {"value": 3, "private": 1, "sticky": False}])
def test_context_property_rejects_malformed_records(value):
    with pytest.raises((TypeError, ValueError)):
        ContextProperty.from_dict(value)


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"identity": {}}, TypeError),
        ({"schema_version": 2}, ValueError),
        ({"artifact_root": "relative"}, ValueError),
        ({"workspace_root": "relative"}, ValueError),
        ({"executor": []}, TypeError),
        ({"components": "invalid"}, TypeError),
        ({"components": [None]}, TypeError),
        ({"components": [{"id": ""}]}, ValueError),
        ({"components": [{"id": "same"}, {"id": "same"}]}, ValueError),
        ({"context_properties": []}, TypeError),
        ({"context_properties": {"value": 3}}, TypeError),
    ],
)
def test_bootstrap_rejects_invalid_fields(bootstrap, changes, error):
    with pytest.raises(error):
        replace(bootstrap, **changes)


@pytest.mark.parametrize("value", [None, [], {}, {"unknown": True}])
def test_bootstrap_requires_exact_top_level_mapping(value):
    with pytest.raises((TypeError, ValueError)):
        WorkerBootstrap.from_dict(value)


def test_bootstrap_rejects_invalid_context_mapping(bootstrap):
    record = bootstrap.to_dict()
    record["context_properties"] = []
    with pytest.raises(TypeError, match="context_properties"):
        WorkerBootstrap.from_dict(record)


def test_bootstrap_rejects_non_json_values_and_oversized_records(tmp_path, bootstrap, monkeypatch):
    path = str(tmp_path / "bootstrap.json")
    with pytest.raises(TypeError, match="WorkerBootstrap"):
        protocol.write_bootstrap(path, {})
    with pytest.raises(ValueError, match="JSON-compatible"):
        protocol.write_bootstrap(path, replace(bootstrap, executor={"value": object()}))
    monkeypatch.setattr(protocol, "_MAX_BOOTSTRAP_BYTES", 32)
    with pytest.raises(ValueError, match="too large"):
        protocol.write_bootstrap(path, bootstrap)
    assert not os.path.exists(path)
    (tmp_path / "bootstrap.json").write_bytes(b" " * 33)
    with pytest.raises(ValueError, match="too large"):
        protocol.read_bootstrap(path)


def test_bootstrap_rejects_non_regular_files(tmp_path):
    with pytest.raises(ValueError, match="regular file"):
        protocol.read_bootstrap(str(tmp_path))


def test_bootstrap_publish_tolerates_temporary_file_disappearing(tmp_path, bootstrap, monkeypatch):
    unlink = protocol.os.unlink

    def already_unlinked(path, **kwargs):
        unlink(path, **kwargs)
        raise FileNotFoundError(path)

    monkeypatch.setattr(protocol.os, "unlink", already_unlinked)
    path = str(tmp_path / "bootstrap.json")
    protocol.write_bootstrap(path, bootstrap)
    assert protocol.read_bootstrap(path) == bootstrap


@pytest.mark.parametrize("boundary", ["writer", "file_fsync", "guard", "link", "directory_fsync"])
def test_publication_cleanup_preserves_primary_failure(tmp_path, monkeypatch, boundary, caplog):
    primary = RuntimeError(f"primary {boundary} failure")
    unlink = protocol.os.unlink
    fsync = protocol.os.fsync
    fsync_calls = 0

    def write(stream):
        if boundary == "writer":
            raise primary
        stream.write(b"payload")

    @contextmanager
    def guard():
        if boundary == "guard":
            raise primary
        yield

    def fail_fsync(fd):
        nonlocal fsync_calls
        fsync_calls += 1
        if (boundary == "file_fsync" and fsync_calls == 1) or (boundary == "directory_fsync" and fsync_calls == 2):
            raise primary
        return fsync(fd)

    def fail_link(*args, **kwargs):
        raise primary

    def fail_cleanup(path, **kwargs):
        unlink(path, **kwargs)
        raise PermissionError("secondary temporary cleanup failure")

    monkeypatch.setattr(protocol.os, "fsync", fail_fsync)
    monkeypatch.setattr(protocol.os, "unlink", fail_cleanup)
    if boundary == "link":
        monkeypatch.setattr(protocol.os, "link", fail_link)
    with pytest.raises(RuntimeError, match=f"primary {boundary} failure") as raised:
        protocol._publish_exclusive(str(tmp_path), "result", write, publication_guard=guard)
    assert raised.value is primary
    assert "secondary temporary cleanup failure" in caplog.text
    assert not list(tmp_path.glob(".result.*"))


def test_publication_cleanup_failure_is_reported_when_publication_succeeded(tmp_path, monkeypatch):
    unlink = protocol.os.unlink

    def fail_cleanup(path, **kwargs):
        unlink(path, **kwargs)
        raise PermissionError("temporary cleanup failure")

    monkeypatch.setattr(protocol.os, "unlink", fail_cleanup)
    with pytest.raises(PermissionError, match="temporary cleanup failure"):
        protocol._publish_exclusive(str(tmp_path), "result", lambda stream: stream.write(b"payload"))
    assert (tmp_path / "result").read_bytes() == b"payload"


@pytest.mark.parametrize("field", ["state_names", "state_revision", "state_records", "script"])
def test_bootstrap_rejects_future_state_and_script_fields(bootstrap, field):
    record = bootstrap.to_dict()
    record[field] = {}
    with pytest.raises(ValueError, match="unknown fields"):
        WorkerBootstrap.from_dict(record)


def test_bootstrap_is_an_immutable_snapshot(bootstrap):
    config = {"path": "compute.Executor", "args": {"options": [1, 2]}}
    snapshot = replace(bootstrap, executor=config)
    config["args"]["options"].append(3)
    assert snapshot.to_dict()["executor"]["args"]["options"] == [1, 2]
    with pytest.raises(TypeError):
        snapshot.executor["args"]["value"] = 3
    copy = snapshot.to_dict()
    copy["executor"]["args"]["options"].append(4)
    assert snapshot.to_dict()["executor"]["args"]["options"] == [1, 2]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), {1: "bad-key"}])
def test_bootstrap_requires_inert_finite_json(bootstrap, value):
    with pytest.raises((ValueError, TypeError)):
        replace(bootstrap, executor={"args": value})


def test_bootstrap_rejects_duplicate_fields_and_excessive_nesting(tmp_path, bootstrap):
    path = tmp_path / "bootstrap.json"
    path.write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(ValueError, match="duplicate"):
        protocol.read_bootstrap(str(path))
    nested = {}
    for _ in range(66):
        nested = {"nested": nested}
    with pytest.raises(ValueError, match="nesting"):
        replace(bootstrap, executor=nested)


def test_bootstrap_accepts_directory_alias_but_rejects_symlinked_file(tmp_path, bootstrap):
    directory = tmp_path / "real"
    directory.mkdir()
    path = directory / "bootstrap.json"
    protocol.write_bootstrap(str(path), bootstrap)
    alias = tmp_path / "alias"
    alias.symlink_to(directory, target_is_directory=True)
    assert protocol.read_bootstrap(str(alias / "bootstrap.json")) == bootstrap
    protocol.write_bootstrap(str(alias / "new.json"), bootstrap)
    assert protocol.read_bootstrap(str(directory / "new.json")) == bootstrap
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(OSError):
        protocol.read_bootstrap(str(link))


def test_bootstrap_traverses_execute_only_parent(tmp_path, bootstrap):
    parent = tmp_path / "search-only"
    target = parent / "artifacts"
    target.mkdir(parents=True)
    parent.chmod(0o311)
    try:
        path = target / "bootstrap.json"
        protocol.write_bootstrap(str(path), bootstrap)
        assert protocol.read_bootstrap(str(path)) == bootstrap
    finally:
        parent.chmod(0o700)


def test_bootstrap_accepts_trusted_directory_alias(tmp_path, bootstrap):
    target = tmp_path / "real"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    path = alias / "bootstrap.json"
    protocol.write_bootstrap(str(path), bootstrap)
    assert protocol.read_bootstrap(str(path)) == bootstrap
    assert (target / "bootstrap.json").exists()


@pytest.mark.parametrize("limit", [None, 64, 14 * 1024**3])
def test_bootstrap_carries_optional_site_payload_policy(tmp_path, bootstrap, limit):
    configured = replace(bootstrap, max_payload_bytes=limit)
    path = str(tmp_path / "bootstrap.json")
    protocol.write_bootstrap(path, configured)
    assert protocol.read_bootstrap(path).max_payload_bytes == limit
    record = configured.to_dict()
    record.pop("max_payload_bytes")
    assert WorkerBootstrap.from_dict(record).max_payload_bytes is None


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "64"])
def test_bootstrap_rejects_invalid_payload_policy(bootstrap, limit):
    with pytest.raises(ValueError, match="max_payload_bytes"):
        replace(bootstrap, max_payload_bytes=limit)


CELL_SESSION = {"connect_url": "tcp://127.0.0.1:1", "worker_fqcn": "site-1.job-1.task_worker_1"}
SECURE_CELL_SESSION = {
    **CELL_SESSION,
    "connect_url": "stcp://localhost:1",
    "connection_security": "mtls",
    "identity": "site-1",
    "credentials": {
        "ca_cert": "/kit/rootCA.pem",
        "client_cert": "/run/job.crt",
        "client_key": "/run/job.key",
        "server_cert": "/run/job.crt",
        "server_key": "/run/job.key",
    },
}


@pytest.mark.parametrize("cell_session", [CELL_SESSION, SECURE_CELL_SESSION], ids=["clear", "secure"])
def test_bootstrap_carries_the_optional_cell_session(tmp_path, bootstrap, cell_session):
    configured = replace(bootstrap, cell_session=cell_session)
    path = str(tmp_path / "bootstrap.json")
    protocol.write_bootstrap(path, configured)
    assert protocol.read_bootstrap(path).cell_session == cell_session
    record = configured.to_dict()
    record.pop("cell_session")
    assert WorkerBootstrap.from_dict(record).cell_session is None


@pytest.mark.parametrize(
    "cell_session",
    [
        {**CELL_SESSION, "connect_url": ""},
        {**CELL_SESSION, "token": "t"},
        {**CELL_SESSION, "cj_fqcn": "x"},
        {**CELL_SESSION, "worker_fqcn": "worker"},
        dict(list(CELL_SESSION.items())[:-1]),
        "tcp://x",
        {**SECURE_CELL_SESSION, "secure": True},
        {**SECURE_CELL_SESSION, "connection_security": ""},
        {**SECURE_CELL_SESSION, "credentials": {"custom_ca_cert": "/kit/customRootCA.pem"}},
        {**SECURE_CELL_SESSION, "credentials": {"client_key": "job.key"}},
    ],
)
def test_bootstrap_rejects_an_invalid_cell_session(bootstrap, cell_session):
    with pytest.raises(ValueError, match="cell_session"):
        replace(bootstrap, cell_session=cell_session)
