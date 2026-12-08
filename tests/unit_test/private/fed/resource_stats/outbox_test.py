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
import stat
import threading

import pytest

from nvflare.private.fed.resource_stats import outbox
from nvflare.private.fed.resource_stats.outbox import ReportOutbox
from tests.timing_utils import ThreadGroup, join_thread, wait_for

_GENERATION = "a" * 32


def test_restarted_parent_retries_unchanged_report_until_acknowledged(monkeypatch, tmp_path):
    monkeypatch.setattr(outbox, "_RETRY_INTERVAL", 0.01)
    old_parent = ReportOutbox(tmp_path, lambda *_: False)
    old_parent.stop()  # A terminal report may be staged after shutdown begins.
    assert old_parent.put("job-1", _GENERATION, b"report")
    path = tmp_path / f"job-1.{_GENERATION}.json"
    entered = threading.Event()
    release = threading.Event()
    calls = []

    def deliver(*args):
        calls.append(args)
        if len(calls) == 1:
            entered.set()
            release.wait()
            return False
        return True

    new_parent = ReportOutbox(tmp_path, deliver)
    try:
        new_parent.start()
        worker = new_parent._worker
        assert entered.wait(5)
        assert path.read_bytes() == b"report"
        # An in-flight send does not hold the lock needed to stage another job.
        with ThreadGroup(release) as threads:
            staged = threading.Event()

            def stage():
                assert new_parent.put("job-2", _GENERATION, b"second")
                staged.set()

            threads.start(stage)
            assert staged.wait(5)
            assert path.read_bytes() == b"report"
        wait_for(lambda: not list(tmp_path.glob("*.json")))
        first_job = [call for call in calls if call[0] == "job-1"]
        assert first_job == [("job-1", _GENERATION, b"report")] * 2
        assert ("job-2", _GENERATION, b"second") in calls
    finally:
        release.set()
        new_parent.stop()
        if "worker" in locals() and worker:
            join_thread(worker)


def test_bounded_outbox_keeps_first_record_and_expires_old_entries(monkeypatch, tmp_path):
    monkeypatch.setattr(outbox, "_MAX_BYTES", 6)
    sender = ReportOutbox(tmp_path, lambda *_: False)
    sender.stop()
    assert sender.put("job-1", _GENERATION, b"report")
    path = tmp_path / f"job-1.{_GENERATION}.json"
    assert sender.put("job-1", _GENERATION, b"different")
    assert path.read_bytes() == b"report"
    assert not sender.put("job-2", _GENERATION, b"full")
    os.utime(path, (0, 0))
    assert sender.put("job-2", _GENERATION, b"second")
    assert not path.exists()


def test_staging_syncs_published_entry_before_acknowledging(monkeypatch, tmp_path):
    spool = tmp_path / "spool"
    sender = ReportOutbox(spool, lambda *_: False)
    sender.stop()
    path = spool / f"job-1.{_GENERATION}.json"
    sync = os.fsync
    fail = True
    synced = []

    def sync_report(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode):
            assert path.read_bytes() == b"report"
            if fail:
                raise OSError("directory sync failed")
        synced.append(info.st_ino)
        sync(fd)

    monkeypatch.setattr(outbox.os, "fsync", sync_report)
    for report in (b"report", b"duplicate"):
        with pytest.raises(OSError, match="directory sync failed"):
            sender.put("job-1", _GENERATION, report)
    fail = False
    assert sender.put("job-1", _GENERATION, b"duplicate")
    assert path.read_bytes() == b"report"
    assert synced == [path.stat().st_ino, spool.stat().st_ino, tmp_path.stat().st_ino]


def test_directory_sync_failure_still_starts_delivery(monkeypatch, tmp_path):
    sync = os.fsync
    delivered = threading.Event()

    def sync_report(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "directory sync unsupported")
        sync(fd)

    def deliver(job_id, generation, report):
        assert (job_id, generation, report) == ("job-1", _GENERATION, b"report")
        delivered.set()
        return True

    monkeypatch.setattr(outbox.os, "fsync", sync_report)
    sender = ReportOutbox(tmp_path / "spool", deliver)
    try:
        with pytest.raises(OSError, match="directory sync unsupported"):
            sender.put("job-1", _GENERATION, b"report")
        assert delivered.wait(5)
    finally:
        sender.stop()
        if worker := sender._worker:
            join_thread(worker)


def test_staging_stays_in_open_directory_when_path_is_replaced(monkeypatch, tmp_path):
    spool, original, unrelated = (tmp_path / name for name in ("spool", "original", "unrelated"))
    unrelated.mkdir()
    marker = unrelated / ".pending-keep"
    marker.write_bytes(b"unrelated")
    open_directory = outbox._open_handoff_directory

    def replace_path(path, **kwargs):
        fd = open_directory(path, **kwargs)
        path.rename(original)
        path.symlink_to(unrelated, target_is_directory=True)
        return fd

    monkeypatch.setattr(outbox, "_open_handoff_directory", replace_path)
    sender = ReportOutbox(spool, lambda *_: False)
    sender.stop()
    assert sender.put("job-1", _GENERATION, b"report")
    assert (original / f"job-1.{_GENERATION}.json").read_bytes() == b"report"
    assert list(unrelated.iterdir()) == [marker]
