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

from .report_reader import MAX_PARTICIPANT_SUMMARY_BYTES

_MAX_BYTES = 64 * 1024 * 1024
_MAX_REPORTS = 1024
_RETRY_INTERVAL = 5.0


class ReportOutbox:
    """Queue reports for retry while the parent is running."""

    def __init__(self, deliver):
        self._deliver = deliver
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending = {}
        self._pending_bytes = 0
        self._stopped = False
        self._worker = None

    def stop(self):
        with self._lock:
            self._stopped = True
            self._pending.clear()
            self._pending_bytes = 0
            self._wake.set()

    def put(self, job_id, generation, report: bytes) -> bool:
        if not 0 < len(report) <= MAX_PARTICIPANT_SUMMARY_BYTES:
            return False
        key = (job_id, generation)
        with self._lock:
            if self._stopped:
                return False
            if key in self._pending:
                return True
            if len(self._pending) >= _MAX_REPORTS or self._pending_bytes + len(report) > _MAX_BYTES:
                return False
            if self._worker is None:
                worker = threading.Thread(target=self._send_pending, daemon=True)
                worker.start()
                self._worker = worker
            self._pending[key] = report
            self._pending_bytes += len(report)
            self._wake.set()
        return True

    def _send_pending(self):
        while True:
            with self._lock:
                if not self._pending:
                    self._worker = None
                    return
                self._wake.clear()
                keys = tuple(self._pending)
            for key in keys:
                with self._lock:
                    report = self._pending.get(key)
                if report is None:  # Shutdown cleared the queue.
                    break
                try:
                    if not self._deliver(*key, report):
                        continue
                except Exception:
                    continue  # The same report is retried after a transport or storage failure.
                with self._lock:
                    if self._pending.pop(key, None) is not None:
                        self._pending_bytes -= len(report)
            self._wake.wait(_RETRY_INTERVAL)
