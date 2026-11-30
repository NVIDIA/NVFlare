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

import gzip
import json
import threading

import pytest

from nvflare.fuel.sec import audit_rotation
from nvflare.fuel.sec.audit import Auditor, AuditService
from tests.timing_utils import WAIT_TIMEOUT, ThreadGroup


def _segments(directory):
    files = (p for p in directory.iterdir() if audit_rotation.is_audit_segment_name(p.name))
    return sorted(files, key=lambda file: (file.name.split(".")[1], int(file.name.split(".")[2])))


def _records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def _compressed(path):
    return path.with_name(path.name + ".gz")


def test_rotate_before_exceeding_exact_encoded_byte_limit(tmp_path):
    plain_path = tmp_path / "plain.log"
    value = '雪 \\ "line"\nend'
    plain = Auditor(str(plain_path))
    plain.add_event("alice", "submit", msg=value)
    plain.close()
    expected_record_bytes = len(plain_path.read_bytes())

    base = tmp_path / "audit.jsonl"
    auditor = Auditor(str(base), rotate_bytes=2 * expected_record_bytes)
    try:
        first_id = auditor.add_event("alice", "submit", msg=value)
        first_segment = _segments(tmp_path)[0]
        second_id = auditor.add_event("alice", "submit", msg=value)
        assert _segments(tmp_path) == [first_segment]
        assert len(first_segment.read_bytes()) == 2 * expected_record_bytes
        assert first_segment.read_bytes().endswith(b"\n")
        original_bytes = first_segment.read_bytes()
        third_id = auditor.add_event("alice", "submit", msg=value)
    finally:
        auditor.close()

    first, second = _segments(tmp_path)
    assert first == first_segment
    assert first.read_bytes() == original_bytes
    assert len(second.read_bytes()) == expected_record_bytes
    assert second.read_bytes().endswith(b"\n")
    records = _records(first) + _records(second)
    assert [r["event_id"] for r in records] == [first_id, second_id, third_id]
    assert all(r["message"] == value for r in records)
    assert not base.exists()
    assert not list(tmp_path.glob("*.gz"))


def test_oversized_records_keep_their_own_files_and_new_writers_keep_prior_files(tmp_path):
    base = str(tmp_path / "audit.jsonl")
    first_writer = Auditor(base, rotate_bytes=1)
    try:
        first_id = first_writer.add_event("alice", "submit")
        second_id = first_writer.add_job_event("job", ref=first_id)
    finally:
        first_writer.close()
    originals = {file: file.read_bytes() for file in _segments(tmp_path)}

    AuditService.close()
    try:
        AuditService.initialize(base, rotate_bytes=1)
        third_id = AuditService.add_job_event("job", ref=second_id)
    finally:
        AuditService.close()

    assert len(originals) == 2
    for path, original in originals.items():
        assert path.read_bytes() == original
    paths = _segments(tmp_path)
    assert len(paths) == 3
    assert all(len(_records(path)) == 1 for path in paths)
    assert {r["event_id"] for path in paths for r in _records(path)} == {first_id, second_id, third_id}
    newest = (set(paths) - originals.keys()).pop()
    assert _records(newest)[0]["reference"] == second_id


@pytest.fixture
def warning_sink(monkeypatch):
    previous = audit_rotation._warning_worker
    if previous is not None:
        previous.join(WAIT_TIMEOUT)
        assert not previous.is_alive()
    original_os = audit_rotation.os

    class BlockingWarningSink:
        def __init__(self):
            self.entered = threading.Event()
            self.release = threading.Event()
            self.messages = []

        def __getattr__(self, name):
            return getattr(original_os, name)

        def write(self, descriptor, message):
            assert descriptor == 2
            self.messages.append(message)
            self.entered.set()
            self.release.wait()
            return len(message)

    sink = BlockingWarningSink()
    monkeypatch.setattr(audit_rotation, "os", sink)
    monkeypatch.setattr(audit_rotation, "_last_warning", float("-inf"))
    monkeypatch.setattr(audit_rotation, "_warning_worker", None)
    try:
        yield sink
    finally:
        sink.release.set()
        worker = audit_rotation._warning_worker
        if worker is not None:
            worker.join(WAIT_TIMEOUT)
            assert not worker.is_alive()


def test_rotation_open_failure_keeps_writing_and_retries_after_backoff(tmp_path, monkeypatch, warning_sink):
    clock = [100.0]
    monkeypatch.setattr(audit_rotation, "monotonic", lambda: clock[0])
    auditor = Auditor(str(tmp_path / "audit.jsonl"), rotate_bytes=1)
    original_open = auditor.audit_file._open_next
    attempts = []
    written = []

    def fail_first_two_opens():
        attempts.append(clock[0])
        if len(attempts) <= 2:
            raise OSError("private storage path")
        return original_open()

    def write_record(finished):
        written.append(auditor.add_event("alice", "submit"))
        finished.set()

    monkeypatch.setattr(auditor.audit_file, "_open_next", fail_first_two_opens)
    try:
        written.append(auditor.add_event("alice", "submit"))
        original = _segments(tmp_path)[0]
        with ThreadGroup(warning_sink.release) as workers:
            finished = threading.Event()
            workers.start(write_record, finished)
            assert warning_sink.entered.wait(WAIT_TIMEOUT)
            assert finished.wait(WAIT_TIMEOUT), "the event waited for diagnostics"
            worker = audit_rotation._warning_worker
            assert worker is not None and worker.is_alive()
            written.append(auditor.add_event("alice", "submit"))
            assert len(attempts) == 1

            # Even after the rate limit elapses, maintain at most one warning worker.
            clock[0] += audit_rotation._WARNING_INTERVAL_SECONDS
            finished = threading.Event()
            workers.start(write_record, finished)
            assert finished.wait(WAIT_TIMEOUT), "a pending diagnostic stopped a later event"
            assert audit_rotation._warning_worker is worker
            assert _segments(tmp_path) == [original]
            assert len(attempts) == 2
            assert [r["event_id"] for r in _records(original)] == written

            clock[0] += audit_rotation._ROTATION_RETRY_SECONDS
            last_id = auditor.add_event("alice", "submit")
    finally:
        auditor.close()

    assert len(attempts) == 3
    assert len(_segments(tmp_path)) == 2
    assert _records(_segments(tmp_path)[1])[0]["event_id"] == last_id
    assert len(warning_sink.messages) == 1
    diagnostic = warning_sink.messages[0]
    assert b"rotation failed" in diagnostic
    assert b"private storage path" not in diagnostic


@pytest.mark.parametrize("failure", ["write", "flush"])
def test_failed_write_preserves_damaged_file_and_never_replays_record(tmp_path, monkeypatch, failure):
    auditor = Auditor(str(tmp_path / "audit.jsonl"), rotate_bytes=1024, compress=True)
    original = _segments(tmp_path)[0]
    original_file = auditor.audit_file._file

    class DamagedFile:
        def write(self, payload):
            if failure == "write":
                return original_file.write(payload[:7])
            return original_file.write(payload)

        def flush(self):
            raise OSError("file could not be flushed")

        def close(self):
            original_file.close()

    monkeypatch.setattr(auditor.audit_file, "_file", DamagedFile())
    try:
        with pytest.raises(OSError):
            auditor.add_event("alice", "lost")
        damaged_bytes = original.read_bytes()
        kept_id = auditor.add_event("alice", "kept")
    finally:
        auditor.close()

    assert damaged_bytes
    assert original.read_bytes() == damaged_bytes
    assert not _compressed(original).exists()
    _, current = _segments(tmp_path)
    assert [r["event_id"] for r in _records(current)] == [kept_id]
    assert gzip.decompress(_compressed(current).read_bytes()) == current.read_bytes()


def test_gzip_retains_original_and_does_not_overwrite_existing_copy(tmp_path):
    auditor = Auditor(str(tmp_path / "audit.jsonl"), rotate_bytes=1, compress=True)
    try:
        auditor.add_event("alice", "first")
        first = _segments(tmp_path)[0]
        existing_copy = _compressed(first)
        existing_copy.write_bytes(b"preexisting copy")
        original = first.read_bytes()
        auditor.add_event("alice", "second")
    finally:
        auditor.close()

    assert existing_copy.read_bytes() == b"preexisting copy"
    assert first.read_bytes() == original
    _, second = _segments(tmp_path)
    assert gzip.decompress(_compressed(second).read_bytes()) == second.read_bytes()
    assert not list(tmp_path.glob(".audit-compression-*"))
    assert all(path.stat().st_mode & 0o077 == 0 for path in (first, second, _compressed(second)))


@pytest.mark.parametrize("invalid_copy", ["empty", "truncated"])
def test_empty_original_requires_an_actual_complete_gzip_stream(tmp_path, invalid_copy):
    original = tmp_path / "audit.jsonl"
    compressed = _compressed(original)
    original.write_bytes(b"")
    valid_bytes = gzip.compress(b"")
    compressed.write_bytes(b"" if invalid_copy == "empty" else valid_bytes[:-1])

    with pytest.raises(OSError, match="invalid audit gzip stream"):
        audit_rotation.verify_audit_compression(original, compressed)

    compressed.write_bytes(valid_bytes)
    audit_rotation.verify_audit_compression(original, compressed)


def test_failed_gzip_verification_leaves_only_original(tmp_path, monkeypatch):
    def copy_corrupt_contents(_original, target, _chunk_size):
        target.write(b"wrong contents")

    monkeypatch.setattr(audit_rotation.shutil, "copyfileobj", copy_corrupt_contents)
    auditor = Auditor(str(tmp_path / "audit.jsonl"), rotate_bytes=1, compress=True)
    try:
        event_id = auditor.add_event("alice", "submit")
        original = _segments(tmp_path)[0]
        expected = original.read_bytes()
    finally:
        auditor.close()

    assert list(tmp_path.iterdir()) == [original]
    assert original.read_bytes() == expected
    assert _records(original)[0]["event_id"] == event_id


def test_slow_compression_does_not_block_writes_and_backlog_stays_bounded(tmp_path, monkeypatch):
    real_compress = audit_rotation._compress_segment
    release = threading.Event()
    started = threading.Event()

    def slow_compress(path):
        started.set()
        release.wait()
        real_compress(path)

    monkeypatch.setattr(audit_rotation, "_compress_segment", slow_compress)
    monkeypatch.setattr(audit_rotation, "_COMPRESSION_BACKLOG", 1)
    auditor = Auditor(str(tmp_path / "audit.jsonl"), rotate_bytes=1, compress=True)
    written = []

    def write_while_blocked(finished):
        written.append(auditor.add_event("alice", "third"))
        written.append(auditor.add_event("alice", "fourth"))
        finished.set()

    try:
        with ThreadGroup(release) as workers:
            written.append(auditor.add_event("alice", "first"))
            workers.start(auditor.add_event, "alice", "second")
            assert started.wait(WAIT_TIMEOUT)
            finished = threading.Event()
            workers.start(write_while_blocked, finished)
            assert finished.wait(WAIT_TIMEOUT), "a slow compression stopped new records"
            assert not list(tmp_path.glob("*.gz"))
    finally:
        auditor.close()

    originals = _segments(tmp_path)
    assert [r["action"] for path in originals for r in _records(path)] == ["first", "second", "third", "fourth"]
    assert all(written)
    for path in originals[:2]:
        assert gzip.decompress(_compressed(path).read_bytes()) == path.read_bytes()
    assert not _compressed(originals[2]).exists()


def test_close_does_not_wait_for_a_stuck_compressor_or_warning(tmp_path, monkeypatch, warning_sink):
    started = threading.Event()
    release = threading.Event()

    def stuck_compress(_path):
        started.set()
        release.wait()

    monkeypatch.setattr(audit_rotation, "_compress_segment", stuck_compress)
    monkeypatch.setattr(audit_rotation, "_COMPRESSION_SHUTDOWN_SECONDS", 0)
    auditor = Auditor(str(tmp_path / "audit.jsonl"), rotate_bytes=1, compress=True)
    compressor = auditor.audit_file._compressor
    close_finished = threading.Event()

    def close():
        auditor.close()
        close_finished.set()

    try:
        with ThreadGroup(release, warning_sink.release) as workers:
            first_id = auditor.add_event("alice", "first")
            second_id = auditor.add_event("alice", "second")
            assert started.wait(WAIT_TIMEOUT)
            workers.start(close)
            assert warning_sink.entered.wait(WAIT_TIMEOUT)
            assert close_finished.wait(WAIT_TIMEOUT), "the writer waited for compression or diagnostics"
            assert auditor.add_event("alice", "late") == ""
            assert b"compression did not finish before shutdown" in warning_sink.messages[0]
    finally:
        auditor.close()
        compressor._worker.join(WAIT_TIMEOUT)
        assert not compressor._worker.is_alive()

    assert [r["event_id"] for path in _segments(tmp_path) for r in _records(path)] == [first_id, second_id]


def test_existing_original_name_cannot_be_reused(tmp_path, monkeypatch):
    uuid = audit_rotation.uuid4()
    monkeypatch.setattr(audit_rotation, "uuid4", lambda: uuid)
    base = str(tmp_path / "audit.jsonl")
    writer = Auditor(base, rotate_bytes=1)
    try:
        writer.add_event("alice", "submit")
    finally:
        writer.close()
    original = _segments(tmp_path)[0]
    prior = original.read_bytes()

    with pytest.raises(FileExistsError):
        Auditor(base, rotate_bytes=1)

    assert _segments(tmp_path) == [original]
    assert original.read_bytes() == prior
