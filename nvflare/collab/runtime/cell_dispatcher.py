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
from concurrent.futures import CancelledError
from contextlib import nullcontext
from math import isfinite
from threading import Lock
from time import monotonic

from nvflare.collab.api._invocation import _InvocationDispatcher
from nvflare.collab.api.call_opt import CallOption
from nvflare.collab.api.constants import FL_CONTEXT_PROP
from nvflare.collab.api.context import get_call_context, set_call_context
from nvflare.collab.api.exceptions import CollabCallError, RunAborted
from nvflare.collab.api.group_call_context import GroupCallContext
from nvflare.collab.runtime.defs import (
    CALL_PROTOCOL_VERSION,
    MSG_CHANNEL,
    MSG_TOPIC,
    CallHeaderKey,
    CallReplyKey,
    ObjectCallKey,
)
from nvflare.collab.runtime.dispatch import _schedule_call_deadline, _submit_app_method, _timeout_reply
from nvflare.collab.runtime.reply_offload import (
    check_tensor_streaming,
    receive_offloaded_reply,
    validate_offloaded_reply,
)
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.f3.cellnet.utils import new_cell_message
from nvflare.fuel.f3.message import Message
from nvflare.fuel.f3.streaming.deadline_scheduler import DeadlineScheduler
from nvflare.fuel.utils.fobs import FOBSContextKey, dumps, loads
from nvflare.security.logging import secure_log_traceback

_local_call_deadlines = DeadlineScheduler()


class CellDispatcher(_InvocationDispatcher):

    def __init__(self, manager, engine, caller, cell, target_fqcn, abort_signal, thread_executor):
        _InvocationDispatcher.__init__(self, abort_signal)
        self.manager = manager
        self.engine = engine
        self.caller = caller
        self.cell = cell
        self.target_fqcn = target_fqcn
        self.thread_executor = thread_executor

    def _check_secure_call_supported(self, call_opt: CallOption):
        if call_opt.secure and not self.cell.core_cell.supports_secure_messages():
            raise RuntimeError("secure Collab call requires a Cell configured with certificates")

    def check_reply_offload_supported(self):
        if self.target_fqcn == self.cell.get_fqcn():
            raise ValueError("enable_tensor_disk_offload requires a streamed call to another site")
        if (
            MSG_CHANNEL in self.cell.decode_pass_through_channels
            or (MSG_CHANNEL, MSG_TOPIC) in self.cell.decode_pass_through_topics
        ):
            raise ValueError("enable_tensor_disk_offload requires the final reply receiver")
        check_tensor_streaming()

    def _make_request(self, target_name, func_name, args, kwargs):
        payload = {
            ObjectCallKey.CALLER: self.caller,
            ObjectCallKey.TARGET_NAME: target_name,
            ObjectCallKey.METHOD_NAME: func_name,
            ObjectCallKey.ARGS: args,
            ObjectCallKey.KWARGS: kwargs,
        }
        return new_cell_message(
            {
                CallHeaderKey.PROTOCOL_VERSION: CALL_PROTOCOL_VERSION,
                CallHeaderKey.TARGET_NAME: target_name,
                CallHeaderKey.METHOD_NAME: func_name,
            },
            payload,
        )

    def _call_target(
        self,
        context,
        target_name: str,
        call_opt: CallOption,
        func_name: str,
        args,
        kwargs,
    ):
        set_call_context(context)

        self._check_secure_call_supported(call_opt)

        request = self._make_request(target_name, func_name, args, kwargs)
        timeout = call_opt.timeout
        if call_opt.expect_result:
            if timeout is not None and isfinite(timeout):
                request.set_header(CallHeaderKey.QUEUE_TIMEOUT, float(timeout))
            self.logger.info(f"send_request from {self.cell.get_fqcn()} to {self.target_fqcn}: {func_name=} {call_opt}")

            receipt = nullcontext()
            if call_opt.enable_tensor_disk_offload:
                job_id = context.app.get_prop(FL_CONTEXT_PROP).get_job_id()
                receipt = receive_offloaded_reply(self.engine, job_id, server=self.caller == FQCN.ROOT_SERVER)
            with receipt as offload_context:
                receive_options = {}
                if offload_context is not None:
                    receive_options["reply_fobs_ctx_props"] = offload_context.get_fobs_props()
                reply = self.cell.send_request(
                    channel=MSG_CHANNEL,
                    target=self.target_fqcn,
                    topic=MSG_TOPIC,
                    request=request,
                    timeout=timeout,
                    secure=call_opt.secure,
                    optional=call_opt.optional,
                    abort_signal=self.abort_signal,
                    **receive_options,
                )
                result = self._read_reply(reply, target_name, func_name, timeout)
                if offload_context is not None:
                    if self.abort_signal and self.abort_signal.triggered:
                        raise RunAborted("run was aborted before reply delivery")
                    validate_offloaded_reply(result, offload_context)
                return result
        else:
            # fire and forget
            self.logger.info(f"fire_and_forget from {self.cell.get_fqcn()} to {self.target_fqcn}")
            self.cell.fire_and_forget(
                channel=MSG_CHANNEL,
                topic=MSG_TOPIC,
                targets=self.target_fqcn,
                message=request,
                secure=call_opt.secure,
                optional=call_opt.optional,
            )
            return None

    def _read_reply(self, reply, target_name, func_name, timeout):
        if not isinstance(reply, Message):
            self.logger.error(f"cell message reply must be Message but got {type(reply)}")
            raise RuntimeError(f"function {func_name} failed with internal error")

        rc = reply.get_header(MessageHeaderKey.RETURN_CODE, ReturnCode.OK)
        if rc == ReturnCode.TIMEOUT:
            cause = TimeoutError(f"function {func_name} timed out after {timeout} seconds")
            raise CollabCallError(target_name, func_name, cause)
        elif rc != ReturnCode.OK:
            error = None
            error_type = None
            error_traceback = None
            if isinstance(reply.payload, dict):
                error = reply.payload.get(CallReplyKey.ERROR)
                error_type = reply.payload.get(CallReplyKey.ERROR_TYPE)
                error_traceback = reply.payload.get(CallReplyKey.ERROR_TRACEBACK)
            error = error or reply.get_header(MessageHeaderKey.ERROR)
            cause = error or f"remote call returned {rc=}"
            raise CollabCallError(
                target_name,
                func_name,
                cause,
                cause_type=error_type,
                remote_traceback=error_traceback,
            )

        if not isinstance(reply.payload, dict):
            raise RuntimeError(f"function {func_name} failed: reply must be dict but got {type(reply.payload)}")

        error = reply.payload.get(CallReplyKey.ERROR)
        if error:
            raise CollabCallError(
                target_name,
                func_name,
                error,
                cause_type=reply.payload.get(CallReplyKey.ERROR_TYPE),
                remote_traceback=reply.payload.get(CallReplyKey.ERROR_TRACEBACK),
            )

        self.logger.info(f"got result from {self.target_fqcn} {func_name=}")
        return reply.payload.get(CallReplyKey.RESULT)

    def call_target_in_group(self, gcc: GroupCallContext, func_name: str, *args, **kwargs):
        # Validate local preconditions before handing work to the executor. In
        # particular, fire-and-forget calls return before worker failures can
        # be observed, so an invalid secure configuration must fail here.
        self._check_secure_call_supported(gcc.call_opt)
        if self._submit_reentrant_call(gcc, func_name, args, kwargs):
            return
        future = self.thread_executor.submit(self._run_func, gcc, func_name, args, kwargs)
        future.add_done_callback(lambda done: self._group_call_done(done, gcc, func_name))

    def _submit_reentrant_call(self, gcc, func_name, args, kwargs):
        app = gcc.app
        origin = gcc.waiter.origin_delivery
        if (
            not gcc.call_opt.expect_result
            or origin is None
            or origin.app is not app
            or self.target_fqcn != self.cell.get_fqcn()
            or self.caller != app.name
        ):
            return False
        # Only a locally constructed call to the exact job cell and active
        # object may take this path. Deliver it with the same validation and
        # reply handling as a Cell-delivered call.
        request = self._make_request(gcc.target_name, func_name, args, kwargs)
        request.set_header(CallHeaderKey.AUTHENTICATED_CALLER, app.name)
        timeout = gcc.call_opt.timeout
        deadline = None if timeout is None else monotonic() + timeout
        pending = _submit_app_method(
            request,
            app,
            self.logger,
            app._delivery_executor,
            wait_key=gcc.waiter,
            deadline=deadline,
            copy_value=self._copy_local_value,
        )
        if pending is None:
            return False
        if isinstance(pending, Message):
            self._complete_local_call(gcc, func_name, pending)
        else:
            self._watch_local_call(gcc, func_name, pending, deadline)
            gcc.waiter.notify_delivery()
        return True

    def _watch_local_call(self, gcc, func_name, pending, deadline):
        if deadline is None or not isfinite(deadline):
            pending.add_done_callback(lambda done: self._complete_local_call(gcc, func_name, done))
            return

        outcome_lock = Lock()
        settled = False

        def claim_outcome():
            nonlocal settled
            with outcome_lock:
                if settled:
                    return False
                settled = True
                return True

        def expire():
            # Publish the timeout even when the running invocation cannot be cancelled.
            if claim_outcome():
                pending.cancel()
                self._complete_local_call(gcc, func_name, _timeout_reply())

        timer = _schedule_call_deadline(_local_call_deadlines, max(0, deadline - monotonic()), expire, self.logger)

        def completed(done):
            if timer is not None:
                timer.cancel()
            if claim_outcome():
                self._complete_local_call(gcc, func_name, done, deadline)

        pending.add_done_callback(completed)

    def _copy_local_value(self, value):
        # Snapshot arguments and results as Cell would. Keep tensors in-band
        # so the invocation cannot wait on a new transfer to its own job cell.
        context = self.cell.get_fobs_context({FOBSContextKey.ABORT_SIGNAL: self.abort_signal})
        return loads(dumps(value, fobs_ctx={**context, "native": True}), fobs_ctx=context)

    def _complete_local_call(self, gcc, func_name, pending, deadline=None):
        try:
            if isinstance(pending, Message):
                reply = pending
            elif pending.cancelled() and deadline is not None and monotonic() >= deadline:
                reply = _timeout_reply()
            else:
                reply = pending.result()
            result = self._read_reply(reply, gcc.target_name, func_name, gcc.call_opt.timeout)
        except Exception as ex:
            try:
                gcc.set_exception(ex)
            finally:
                gcc.call_completed()
        else:
            gcc.complete_result(result)

    @staticmethod
    def _group_call_done(future, gcc: GroupCallContext, func_name: str):
        if future.cancelled():
            gcc.set_exception(CancelledError(f"function {func_name} was cancelled before execution"))
            gcc.call_completed()

    def _run_func(self, gcc: GroupCallContext, func_name: str, args, kwargs):
        previous_ctx = get_call_context()
        try:
            result = self._call_target(
                context=gcc.context,
                target_name=gcc.target_name,
                call_opt=gcc.call_opt,
                func_name=func_name,
                args=args,
                kwargs=kwargs,
            )
        except Exception as ex:
            try:
                gcc.set_exception(ex)
            finally:
                gcc.call_completed()
        else:
            gcc.complete_result(result)
        finally:
            set_call_context(previous_ctx)

    def handle_exception(self, exception: Exception):
        fl_ctx = self.engine.new_context()
        secure_log_traceback(self.logger)
        self.manager.system_panic(f"exception occurred: {exception}", fl_ctx)
