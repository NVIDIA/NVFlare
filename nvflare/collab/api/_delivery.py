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
from collections import deque
from concurrent.futures import Executor, Future
from threading import Lock, local
from typing import Callable, NamedTuple

_active = local()


def current_delivery():
    return getattr(_active, "delivery", None)


class _DeliveryItem(NamedTuple):
    executor: Executor
    future: Future
    action: Callable
    args: tuple
    wait_key: object


class ObjectDelivery:
    """Run one incoming invocation at a time for a local object."""

    def __init__(self, app, owner):
        self.app = app
        self.owner = owner
        self._lock = Lock()
        self._pending = deque()
        self._scheduled = False
        self._running = False

    def submit(self, executor, action, *args, wait_key=None):
        future = Future()
        item = _DeliveryItem(executor, future, action, args, wait_key)
        with self._lock:
            closed = self.app._delivery_closed.is_set()
            if not closed:
                self._pending.append(item)
        if closed:
            future.cancel()
        else:
            self._schedule()
        return future

    def _schedule(self):
        with self._lock:
            if self._scheduled or self._running or not self._pending:
                return
            self._scheduled = True
            executor = self._pending[0].executor

        try:
            worker = executor.submit(self._run_next)
        except RuntimeError:
            self.cancel_pending()
        else:
            worker.add_done_callback(self._worker_done)

    def _worker_done(self, worker):
        if worker.cancelled():
            self.cancel_pending()

    def cancel_pending(self):
        with self._lock:
            pending = self._pending
            self._pending = deque()
            self._scheduled = False
        for item in pending:
            item.future.cancel()

    def _run_next(self):
        with self._lock:
            self._scheduled = False
            if self.app._delivery_closed.is_set() or self._running or not self._pending:
                return
            self._running = True
            item = self._pending.popleft()
        self._run_turn(item)

    def _run_turn(self, item):
        previous_delivery = current_delivery()
        _active.delivery = self
        try:
            self._execute(item)
        finally:
            _active.delivery = previous_delivery
            with self._lock:
                self._running = False
            self._schedule()

    def run_waited(self, wait_key):
        """Help an idle callback receiver make FIFO progress when the pool is busy."""
        with self._lock:
            if self.app._delivery_closed.is_set() or self._running:
                return False
            if not any(item.wait_key is wait_key for item in self._pending):
                return False
            self._running = True
            item = self._pending.popleft()
        self._run_turn(item)
        return True

    def run_nested(self, wait_key):
        """Run a dependency of this thread's current wait without admitting unrelated work."""
        if current_delivery() is not self:
            return False
        with self._lock:
            if self.app._delivery_closed.is_set():
                return False
            for index, item in enumerate(self._pending):
                if item.wait_key is wait_key:
                    del self._pending[index]
                    break
            else:
                return False
        self._execute(item)
        return True

    @staticmethod
    def _execute(item):
        if item.future.set_running_or_notify_cancel():
            try:
                result = item.action(*item.args)
            except BaseException as ex:
                item.future.set_exception(ex)
            else:
                item.future.set_result(result)
