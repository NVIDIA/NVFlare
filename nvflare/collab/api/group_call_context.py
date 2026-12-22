# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import copy
import queue
import threading
from weakref import WeakMethod

from nvflare.collab.api.call_utils import check_context_support
from nvflare.collab.api.exceptions import CollabCallError, RunAborted, _detached_call_cause
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.security.logging import secure_log_traceback

from ._delivery import current_delivery
from .call_opt import CallOption
from .constants import CollabMethodArgName
from .context import Context, get_call_context, set_call_context

_SHORT_WAIT = 1.0
_FAILURE_MARKER = object()
_RESPONSE_ABORT_REASON = "run is aborted while waiting for remote responses"


def _get_site_name(target_name: str):
    # target_name is either <site_name> or <site_name>.<obj_name>
    return target_name.split(".", 1)[0]


class FrozenResultQueue:
    """Immutable, re-iterable snapshot of completed group-call results."""

    def __init__(self, items, failures, num_successes):
        self._items = tuple(items)
        self.failures = dict(failures)
        self._num_successes = num_successes

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return self._num_successes


class ResultQueue:
    def __init__(
        self, limit: int, retain_history=True, wait_for_nested_result: WeakMethod | None = None, *, abort_signal=None
    ):
        if limit <= 0:
            raise ValueError(f"bad queue limit {limit}: must be > 0")

        self.limit = limit
        self.q = queue.Queue()

        # num_whole_items_received is the number of WHOLE items received.
        # the queue could contain partial results.
        self.num_whole_items_received = 0
        self.num_successes = 0
        self.failures = {}
        self.update_lock = threading.Lock()
        self._items = [] if retain_history else None
        self._frozen_results = None
        self._wait_for_nested_result = wait_for_nested_result
        self._abort_signal = abort_signal
        self._aborted = False

    def append(self, item, is_whole=True):
        """Append an item to the result queue.

        Args:
            item: the item to be appended.
            is_whole: whether the item is whole.

        Returns: whether the queue has received all whole items.
        """
        with self.update_lock:
            if self._aborted:
                return False
            if self.num_whole_items_received < self.limit:
                self.q.put_nowait(item)
                if self._items is not None:
                    self._items.append(item)
                if is_whole:
                    # increment num_whole_items_received only if the item is whole!
                    # note: num_whole_items_received is not the number of all items received.
                    # partial items could be added to the queue but do not count as whole items.
                    self.num_whole_items_received += 1
                    self.num_successes += 1
                return self.num_whole_items_received == self.limit
            else:
                # do not allow any items (partial or whole) to be added to the queue if the queue
                # has already received all expected whole items.
                raise RuntimeError(f"queue is full: {self.limit} whole items are already appended")

    def append_failure(self, site_name: str, error: CollabCallError):
        """Record a terminal failure without yielding it as a successful result."""
        with self.update_lock:
            if self._aborted:
                return False
            if self.num_whole_items_received >= self.limit:
                raise RuntimeError(f"queue is full: {self.limit} whole items are already appended")
            self.failures[site_name] = error
            self.num_whole_items_received += 1
            # Wake an iterator that may be waiting for the final site. The
            # marker is consumed internally and is never yielded to users.
            self.q.put_nowait(_FAILURE_MARKER)
            return self.num_whole_items_received == self.limit

    def __iter__(self):
        return self

    def _discard_on_abort(self):
        # Drop queued references outside the lock. A result can own user objects
        # whose finalizers run when it is discarded.
        discarded = []
        with self.update_lock:
            if self._aborted:
                return
            self._aborted = True
            if self._items is not None:
                discarded.extend(self._items)
                self._items.clear()
            while True:
                try:
                    discarded.append(self.q.get_nowait())
                except queue.Empty:
                    break

    def _observe_abort(self):
        if self._aborted or (self._abort_signal and self._abort_signal.triggered):
            self._discard_on_abort()
            return True
        return False

    def __next__(self):
        while True:
            if self._observe_abort():
                raise RunAborted(_RESPONSE_ABORT_REASON)
            # Check the queue and completion count atomically with append().
            with self.update_lock:
                all_received = self.num_whole_items_received >= self.limit
                try:
                    item = self.q.get_nowait()
                except queue.Empty:
                    item = None

            if item is None and not all_received:
                # Poll the local signal while waiting for a transport outcome.
                wait_for_nested_result = self._wait_for_nested_result() if self._wait_for_nested_result else None
                if wait_for_nested_result and wait_for_nested_result():
                    continue
                try:
                    item = self.q.get(timeout=_SHORT_WAIT if self._abort_signal else None)
                except queue.Empty:
                    continue

            if self._observe_abort():
                # The exception's traceback must not keep the dequeued reply alive.
                del item
                raise RunAborted(_RESPONSE_ABORT_REASON)
            if item is _FAILURE_MARKER:
                continue
            if item is None:
                raise StopIteration
            return item

    def freeze(self):
        """Freeze a completed queue into a re-iterable snapshot."""
        if self._observe_abort():
            raise RunAborted(_RESPONSE_ABORT_REASON)
        with self.update_lock:
            if self.num_whole_items_received < self.limit:
                raise RuntimeError("cannot freeze result queue before all outcomes are received")
            if self._items is None:
                raise RuntimeError("cannot freeze result queue without retained history")
            if self._frozen_results is None:
                self._frozen_results = FrozenResultQueue(self._items, self.failures, self.num_successes)
            return self._frozen_results

    def __len__(self):
        """Return the number of successful whole results received.

        Returns: the number of successful results

        """
        return self.num_successes


class ResultWaiter(threading.Event):

    def __init__(self, sites: list[str], retain_history=True, callback_delivery=None, abort_signal=None):
        super().__init__()
        self.sites = sites
        self._expected_sites = {_get_site_name(site) for site in sites}
        if len(self._expected_sites) != len(sites):
            raise ValueError(f"sites must be unique but got {sites}")
        self._received_sites = set()
        self._result_lock = threading.Lock()
        self.origin_delivery = current_delivery()
        self.callback_delivery = callback_delivery
        self._abort_signal = abort_signal
        self._delivery_progress = threading.Event()
        self.results = ResultQueue(
            len(self._expected_sites),
            retain_history=retain_history,
            wait_for_nested_result=WeakMethod(self._wait_for_next_result),
            abort_signal=abort_signal,
        )
        self.standing_call_count = 0
        self.call_count_decreased = threading.Condition(threading.Lock())
        self.logger = get_obj_logger(self)

    def inc_call_count(self):
        """Increment standing call count by 1.

        Returns: None

        """
        with self.call_count_decreased:
            self.standing_call_count += 1

    def dec_call_count(self):
        """Decrease standing call count by 1, and notify other threads waiting for call count decreased.

        Returns: None

        """
        with self.call_count_decreased:
            self.standing_call_count -= 1
            self.call_count_decreased.notify()
        self.notify_delivery()

    def notify_delivery(self):
        self._delivery_progress.set()

    def _can_deliver_while_waiting(self):
        active = current_delivery()
        return active is not None and (active is self.origin_delivery or self.callback_delivery is not None)

    def _run_waited_delivery(self):
        active = current_delivery()
        if active is not None and (active is self.origin_delivery or active is self.callback_delivery):
            if active.run_nested(self):
                return True
        if self.callback_delivery is not None and self.callback_delivery is not active:
            return self.callback_delivery.run_waited(self)
        return False

    def _check_abort(self, abort_signal, reason):
        if abort_signal and abort_signal.triggered:
            self.results._discard_on_abort()
            raise RunAborted(reason)

    def _wait_with_delivery(self, ready, abort_signal, abort_reason):
        # Clear the wakeup before checking readiness so a racing reply cannot
        # lose a wakeup. Executing a dependency can publish another outcome.
        while True:
            self._delivery_progress.clear()
            self._check_abort(abort_signal, abort_reason)
            if ready():
                self._check_abort(abort_signal, abort_reason)
                return
            if not self._run_waited_delivery():
                self._delivery_progress.wait(_SHORT_WAIT)

    def _wait_for_next_result(self):
        if not self._can_deliver_while_waiting():
            return False
        self._wait_with_delivery(
            lambda: self.is_set() or not self.results.q.empty(),
            self._abort_signal,
            _RESPONSE_ABORT_REASON,
        )
        return True

    def _has_send_slot(self, limit):
        with self.call_count_decreased:
            return self.standing_call_count < limit

    def wait_for_call_permission(self, limit, abort_signal):
        """Wait for the permission to make next call.
        The permission is granted when parallel call count is lower than the specified limit.

        Args:
            limit: to limit to check
            abort_signal: abort signal

        Returns: None

        """
        abort_reason = "run is aborted while waiting for sending availability"
        if self._can_deliver_while_waiting():
            self._wait_with_delivery(lambda: self._has_send_slot(limit), abort_signal, abort_reason)
            return
        while True:
            self._check_abort(abort_signal, abort_reason)
            with self.call_count_decreased:
                if self.standing_call_count < limit:
                    break
                self.call_count_decreased.wait(_SHORT_WAIT)
        self._check_abort(abort_signal, abort_reason)

    def wait_for_responses(self, abort_signal):
        if self._can_deliver_while_waiting():
            self._wait_with_delivery(self.is_set, abort_signal, _RESPONSE_ABORT_REASON)
            return
        while True:
            self._check_abort(abort_signal, _RESPONSE_ABORT_REASON)
            if self.wait(_SHORT_WAIT):
                # Cancellation can race the response that wakes the waiter.
                self._check_abort(abort_signal, _RESPONSE_ABORT_REASON)
                return

    def set_result(self, target_name: str, result):
        return self._set_outcome(target_name, result=result)

    def set_failure(self, target_name: str, error: CollabCallError):
        return self._set_outcome(target_name, error=error)

    def _set_outcome(self, target_name: str, result=None, error: CollabCallError = None):
        if self._abort_signal and self._abort_signal.triggered:
            self.results._discard_on_abort()
            self.set()
            self.notify_delivery()
            return False

        site_name = _get_site_name(target_name)
        with self._result_lock:
            if site_name not in self._expected_sites:
                self.logger.warning(f"ignored result from unexpected site '{site_name}'")
                return False
            if site_name in self._received_sites:
                self.logger.warning(f"ignored duplicate result from site '{site_name}'")
                return False

            if error is not None:
                all_received = self.results.append_failure(site_name, error)
            else:
                all_received = self.results.append((site_name, result))
            self._received_sites.add(site_name)
            if all_received:
                self.set()
        self.notify_delivery()
        return True

    def add_partial_result(self, target_name: str, partial_result):
        site_name = _get_site_name(target_name)
        self.results.append((site_name, partial_result), is_whole=False)
        self.notify_delivery()


class GroupCallContext:

    def __init__(
        self,
        app,
        target_name: str,
        call_opt: CallOption,
        func_name: str,
        process_cb,
        cb_kwargs,
        context: Context,
        waiter: ResultWaiter,
    ):
        """GroupCallContext contains contextual information about a group call to a target.

        Args:
            app: the calling app.
            target_name: name of the target to be called in the remote app.
            call_opt: call options.
            func_name: name of the function to be called in the remote app.
            process_cb: the callback function to be called to process response from the remote app.
            cb_kwargs: kwargs passed to the callback function.
            context: call context.
            waiter: the waiter to wait for result
        """
        self.app = app
        self.call_opt = call_opt
        self.target_name = target_name
        self.func_name = func_name
        self.process_cb = process_cb
        self.cb_kwargs = copy.copy(cb_kwargs) if cb_kwargs else {}
        self.context = context
        self.waiter = waiter
        self.completion_cb = None
        self.completion_cb_kwargs = {}
        self._completed = False
        self._completion_lock = threading.Lock()
        self.logger = get_obj_logger(self)

    def set_completion_cb(self, cb, **cb_kwargs):
        if not callable(cb):
            raise ValueError("completion_cb must be callable")
        self.completion_cb = cb
        self.completion_cb_kwargs = cb_kwargs

    def call_completed(self):
        with self._completion_lock:
            if self._completed:
                return
            self._completed = True
            cb = self.completion_cb
            cb_kwargs = self.completion_cb_kwargs

        if cb:
            cb(**cb_kwargs)

    def complete_result(self, result):
        """Publish a backend result, scheduling any user callback on its owner's queue."""
        delivery = self.waiter.callback_delivery
        if delivery is None or isinstance(result, Exception):
            try:
                self.set_result(result)
            finally:
                self.call_completed()
            return

        future = delivery.submit(self.app._delivery_executor, self.set_result, result, wait_key=self.waiter)
        future.add_done_callback(self._result_delivered)
        self.waiter.notify_delivery()

    def _result_delivered(self, future):
        try:
            future.result()
        except Exception as ex:
            self.set_exception(ex)
        finally:
            self.call_completed()

    def set_result(self, result):
        """This is called by the backend to set the result received from the remote app.
        If process_cb is available, it will be called with the result from the remote app.

        Args:
            result: the result received from the remote app.

        Returns: None

        """
        if isinstance(result, Exception):
            self.set_exception(result)
            return

        try:
            if self.process_cb:
                ctx = copy.copy(self.context)

                # swap caller/callee
                original_caller = ctx.caller
                # The callback observes the remote logical site as its caller.
                # Keep self.target_name fully qualified for routing and diagnostics,
                # but do not expose the target object suffix as caller identity.
                ctx.caller = _get_site_name(self.target_name)
                ctx.callee = original_caller

                previous_ctx = get_call_context()
                set_call_context(ctx)
                try:
                    if ctx.is_aborted():
                        raise RunAborted("run was aborted before callback delivery")
                    callback_kwargs = copy.copy(self.cb_kwargs)
                    callback_kwargs[CollabMethodArgName.CONTEXT] = ctx
                    check_context_support(self.process_cb, callback_kwargs)
                    result = self.process_cb(self, result, **callback_kwargs)
                finally:
                    set_call_context(previous_ctx)
        except BaseException as ex:
            self.waiter.set_failure(self.target_name, self._make_call_error(ex, detach_cause=True))
            try:
                secure_log_traceback(self.logger)
            except Exception:
                self.logger.error("Collab response callback failed with %s", type(ex).__name__)
            if not isinstance(ex, Exception):
                raise
            return

        if isinstance(result, Exception):
            self.waiter.set_failure(self.target_name, self._make_call_error(result, detach_cause=True))
        else:
            self.waiter.set_result(self.target_name, result)

    def set_exception(self, ex):
        """This is called by the backend to set the exception received from the remote app.
        The process_cb will NOT be called.

        Args:
            ex: the exception received from the remote app.

        Returns:

        """
        self.waiter.set_failure(self.target_name, self._make_call_error(ex))

    def _make_call_error(self, ex, *, detach_cause=False) -> CollabCallError:
        # A callback or offloaded decode can leave the reply in its traceback.
        detach_cause = detach_cause or self.call_opt.enable_tensor_disk_offload
        if isinstance(ex, CollabCallError):
            if not detach_cause:
                return ex
            return CollabCallError(
                ex.target_name, ex.func_name, _detached_call_cause(ex.cause), ex.cause_type, ex.remote_traceback
            )
        cause = _detached_call_cause(ex) if detach_cause else ex
        return CollabCallError(self.target_name, self.func_name, cause, type(ex).__name__)

    def add_partial_result(self, partial_result):
        self.waiter.add_partial_result(self.target_name, partial_result)
