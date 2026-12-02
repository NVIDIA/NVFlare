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
import queue
import threading

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.abstract.aggregator import Aggregator
from nvflare.fuel.utils.validation_utils import check_positive_number, check_str
from nvflare.fuel.utils.waiter_utils import WaiterRC, conditional_wait
from nvflare.security.logging import secure_format_exception

_SHORT_WAIT = 0.1


class _AcceptWaitRC(WaiterRC):
    END_RUN = 10


class _Contribution:

    def __init__(self, data: Shareable, fl_ctx: FLContext):
        self.data = data

        # We need to make a copy of the fl_ctx since it could be used for multiple contributions and its
        # content could be overwritten.
        self.fl_ctx = fl_ctx.clone()


class LazyAggregator(Aggregator):

    def __init__(self, aggregator_id: str, accept_timeout: float = 600.0):
        """Constructor of LazyAggregator.
        LazyAggregator is a wrapper for other aggregators to do accept processing in a separate thread.

        During a typical SAG-based training, updates from clients are processed by the aggregator's "accept" method.
        To ensure the integrity of training task, The SAG workflow processes client updates sequentially.
        If the "accept" method is time-consuming and there are many clients, then the update processing will
        become bottleneck.

        Using the LazyAggregator, the updates from clients are simply added to a queue quickly.
        The actual "accept" processing is done in a separate thread that processes the queued updates sequentially.

        After an aggregation wait raises TimeoutError or RuntimeError, this instance cannot be reused.
        Terminate the workflow and discard the instance; do not reset it to resume training. An accept
        already executing in the worker can still finish and mutate the underlying aggregator.

        Args:
            aggregator_id: component ID of the real aggregator
            accept_timeout: max amount of time to wait for queued accepts to finish. Expiry raises
                TimeoutError without aggregating or resetting state; the workflow must terminate.
        """
        Aggregator.__init__(self)
        check_str("aggregator_id", aggregator_id)
        check_positive_number("accept_timeout", accept_timeout)

        self.aggregator_id = aggregator_id
        self.accept_timeout = accept_timeout
        self.aggregator = None
        self.contributions = queue.Queue()
        # Guards the outstanding-accept count together with the "aggregating" flag and "accept_done" event.
        self._q_lock = threading.Lock()
        # Accepts that were queued and have not finished: still in the queue, or executing in the worker.
        self._num_outstanding = 0
        self.aggregating = False
        self.run_ended = False
        # Set exactly while no accept is outstanding. It is a state, not a per-round signal, so a
        # completion observed in one round can never stand in for the work of a later round.
        self.accept_done = threading.Event()
        self.accept_done.set()
        self.register_event_handler(EventType.START_RUN, self._lazy_aggr_start_run)
        self.register_event_handler(EventType.END_RUN, self._lazy_aggr_end_run)

    def _finish_accepts(self, count: int):
        # must be called with self._q_lock held
        self._num_outstanding -= count
        if self._num_outstanding == 0:
            self.accept_done.set()

    def _clear_contributions(self):
        # must be called with self._q_lock held
        q = self.contributions
        num_removed = 0
        while True:
            try:
                q.get(block=False)  # Attempt to get an item without blocking
                q.task_done()  # Mark the task as done (important for JoinableQueue)
                num_removed += 1
            except queue.Empty:
                break  # Break the loop when the queue is empty
        # A contribution already taken by the worker stays outstanding until its accept finishes.
        self._finish_accepts(num_removed)

    def _lazy_aggr_start_run(self, event_type: str, fl_ctx: FLContext):
        engine = fl_ctx.get_engine()
        aggr = engine.get_component(self.aggregator_id)
        if not isinstance(aggr, Aggregator):
            self.system_panic(f"component {self.aggregator_id} must be Aggregator but got {type(aggr)}", fl_ctx)
            return

        if isinstance(aggr, LazyAggregator):
            self.system_panic(f"component {self.aggregator_id} must not be LazyAggregator", fl_ctx)
            return

        self.aggregator = aggr
        accept_thread = threading.Thread(target=self._do_accept, daemon=True)
        accept_thread.start()

    def _lazy_aggr_end_run(self, event_type: str, fl_ctx: FLContext):
        self.run_ended = True

    def accept(self, shareable: Shareable, fl_ctx: FLContext) -> bool:
        # Check "aggregating" and count the accept in one step, so aggregate() either sees this
        # contribution as outstanding or drops it - never queues it uncounted.
        with self._q_lock:
            queued = not self.aggregating
            if queued:
                self._num_outstanding += 1
                self.accept_done.clear()
                self.contributions.put(_Contribution(shareable, fl_ctx))

        if queued:
            self.log_debug(fl_ctx, "added contribution to queue")
        else:
            # when the aggregation is started, we no longer accept new contributions
            self.log_warning(fl_ctx, "dropped contribution while aggregating")
        return queued

    def _do_accept(self):
        # This thread monitors the contribution queue.
        # It takes contributions from the queue and processes them one by one.
        self.logger.debug("Started accept thread")
        while True:
            if self.run_ended:
                # the job is already done or aborted
                self.logger.debug("run ended - exit")
                break

            try:
                # we wait very shortly when trying to get a contribution, so we can check other conditions
                contrib = self.contributions.get(timeout=_SHORT_WAIT)
            except queue.Empty:
                contrib = None

            if contrib:
                assert isinstance(contrib, _Contribution)
                self.log_debug(contrib.fl_ctx, "Accepting contribution")
                try:
                    accepted = self.aggregator.accept(contrib.data, contrib.fl_ctx)
                    self.log_debug(contrib.fl_ctx, f"{type(self.aggregator)} processed contribution: {accepted=}")
                except Exception as ex:
                    self.log_exception(
                        contrib.fl_ctx,
                        f"exception from {type(self.aggregator)} when accept: {secure_format_exception(ex)}",
                    )
                finally:
                    # "accept_done" is set when the last outstanding accept is finished.
                    with self._q_lock:
                        self._finish_accepts(1)

        self.logger.debug("Finished accept thread")

    def aggregate(self, fl_ctx: FLContext) -> Shareable:
        self.log_debug(fl_ctx, "starting to aggregate")
        # Stop taking new contributions. From here the outstanding count can only go down.
        with self._q_lock:
            self.aggregating = True

        # we wait until every queued contribution has been accepted
        rc = conditional_wait(
            waiter=self.accept_done,
            timeout=self.accept_timeout,
            abort_signal=fl_ctx.get_run_abort_signal(),
            condition_cb=self._check_end_run,
        )

        if rc in [_AcceptWaitRC.ABORTED, _AcceptWaitRC.END_RUN]:
            self.log_info(fl_ctx, "skipped aggregation since job is aborted")
            return Shareable()

        # Pending accepts can refill a consumed accumulator. Leave acceptance closed
        # and fail the workflow if the worker has not finished successfully.
        if rc == _AcceptWaitRC.TIMEOUT:
            raise TimeoutError(f"Timed out after {self.accept_timeout} seconds waiting for contribution acceptance")

        if rc != _AcceptWaitRC.IS_SET:
            raise RuntimeError(f"Failed waiting for contribution acceptance: result {rc}")

        # we then call the aggregator to perform actual aggregation
        result = self.aggregator.aggregate(fl_ctx)

        # reset state - some controllers may not call the aggregator's reset method for historical reason
        # we call it here to make sure the aggregator state is reset.
        self._reset(fl_ctx)
        self.log_debug(fl_ctx, "Finished aggregate for one round")
        return result

    def _reset(self, fl_ctx: FLContext):
        with self._q_lock:
            self._clear_contributions()
            self.aggregating = False
        self.aggregator.reset(fl_ctx)

    def _check_end_run(self):
        if self.run_ended:
            return _AcceptWaitRC.END_RUN
        else:
            return _AcceptWaitRC.OK

    def reset(self, fl_ctx: FLContext):
        self._reset(fl_ctx)
