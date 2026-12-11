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

import threading

import pytest

from nvflare.private.fed.resource_stats import outbox
from nvflare.private.fed.resource_stats.outbox import ReportOutbox
from tests.timing_utils import ThreadGroup, join_thread, wait_for

_GENERATION = "a" * 32


@pytest.mark.parametrize("raises", [False, True])
def test_retries_unchanged_report_without_blocking_other_jobs(monkeypatch, raises):
    monkeypatch.setattr(outbox, "_RETRY_INTERVAL", 0.01)
    entered, release = threading.Event(), threading.Event()
    calls = []

    def deliver(*args):
        calls.append(args)
        if len(calls) == 1:
            entered.set()
            release.wait()
            if raises:
                raise OSError("server temporarily unreachable")
            return False
        return True

    sender = ReportOutbox(deliver)
    worker = None
    try:
        assert sender.put("job-1", _GENERATION, b"report")
        worker = sender._worker
        assert entered.wait(5)

        # A producer must be able to enqueue while delivery is blocked.
        with ThreadGroup(release) as threads:
            queued = threading.Event()

            def stage():
                assert sender.put("job-2", _GENERATION, b"second")
                queued.set()

            threads.start(stage)
            assert queued.wait(5)
        wait_for(lambda: sender._worker is None)
        assert [call for call in calls if call[0] == "job-1"] == [("job-1", _GENERATION, b"report")] * 2
        assert calls.count(("job-2", _GENERATION, b"second")) == 1
    finally:
        sender.stop()
        release.set()
        if worker:
            join_thread(worker)


@pytest.mark.parametrize("limit,value", [("_MAX_BYTES", 6), ("_MAX_REPORTS", 1)])
def test_limits_include_inflight_reports_and_shutdown_discards_queue(monkeypatch, limit, value):
    monkeypatch.setattr(outbox, limit, value)
    entered, release = threading.Event(), threading.Event()

    def deliver(job_id, generation, report):
        assert (job_id, generation, report) == ("job-1", _GENERATION, b"report")
        entered.set()
        release.wait()
        return False

    sender = ReportOutbox(deliver)
    worker = None
    try:
        assert sender.put("job-1", _GENERATION, b"report")
        worker = sender._worker
        assert entered.wait(5)
        assert sender.put("job-1", _GENERATION, b"change")
        assert sender._pending["job-1", _GENERATION] == b"report"
        assert not sender.put("job-2", _GENERATION, b"next")
        sender.stop()
        assert not sender.put("job-3", _GENERATION, b"new")
        assert not sender._pending
    finally:
        sender.stop()
        release.set()
        if worker:
            join_thread(worker)
