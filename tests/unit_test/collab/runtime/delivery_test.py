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

import gc
import threading
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from unittest.mock import MagicMock
from weakref import ref

import pytest

from nvflare.apis.signal import Signal
from nvflare.collab import collab
from nvflare.collab.api.app import ClientApp
from nvflare.collab.api.call_opt import CallOption
from nvflare.collab.api.exceptions import CollabCallError
from nvflare.collab.api.group import Group
from nvflare.collab.api.group_call_context import GroupCallContext, ResultWaiter
from nvflare.collab.api.proxy import Proxy
from nvflare.collab.runtime import cell_dispatcher, dispatch
from nvflare.collab.runtime.cell_dispatcher import CellDispatcher
from nvflare.collab.runtime.defs import CallHeaderKey, CallReplyKey, ObjectCallKey
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.utils import encode_payload, new_cell_message
from nvflare.fuel.f3.message import Message
from nvflare.fuel.f3.streaming.stream_const import StreamHeaderKey
from tests.timing_utils import WAIT_TIMEOUT, ManualClock, wait_for


class _Runtime:
    """Run the real Collab dispatchers with an in-process Cell replacement."""

    def __init__(self, inbound, outbound, abort):
        self.inbound = inbound
        self.outbound = outbound
        self.abort = abort
        self.sites = {}
        self.sent = []

    def add_site(self, name, obj):
        app = ClientApp(obj)
        app.name = name
        app._abort_signal = self.abort
        cell = MagicMock()
        cell.get_fqcn.return_value = f"{name}.job"
        cell.get_fobs_context.return_value = {}
        cell.send_request.side_effect = lambda target, request, **kw: self._send(app.name, target, request)
        dispatch.prepare_for_remote_call(cell, app, MagicMock(), self.inbound, {})
        self.sites[cell.get_fqcn()] = app, cell
        return app

    def proxy(self, sender, receiver, alias="client"):
        sender_cell = self.sites[f"{sender.name}.job"][1]
        target_fqcn = f"{receiver.name}.job"
        backend = CellDispatcher(
            manager=MagicMock(),
            engine=MagicMock(),
            caller=sender.name,
            cell=sender_cell,
            target_fqcn=target_fqcn,
            abort_signal=self.abort,
            thread_executor=self.outbound,
        )
        proxy = Proxy(sender, receiver.name, receiver.name, backend, None)
        obj = Proxy(
            sender,
            f"{receiver.name}.{alias}",
            "",
            backend,
            receiver.get_target_object_publish_interface(alias),
        )
        proxy.add_child(alias, obj)
        return proxy

    def _send(self, caller, target, request):
        self.sent.append((caller, target))
        app, _ = self.sites[target]
        request.set_header(CallHeaderKey.AUTHENTICATED_CALLER, caller)
        pending = dispatch._submit_app_method(request, app, MagicMock(), self.inbound)
        return pending if isinstance(pending, Message) else pending.result(timeout=WAIT_TIMEOUT)

    def submit(self, app, method, alias="client", **kwargs):
        target = f"{app.name}.{alias}"
        request = new_cell_message(
            {
                CallHeaderKey.AUTHENTICATED_CALLER: "server",
                CallHeaderKey.TARGET_NAME: target,
                CallHeaderKey.METHOD_NAME: method,
            },
            {ObjectCallKey.KWARGS: kwargs},
        )
        return dispatch._submit_app_method(request, app, MagicMock(), self.inbound)


@pytest.fixture
def runtime(request):
    abort = Signal()
    with ThreadPoolExecutor(max_workers=getattr(request, "param", 2)) as inbound:
        with ThreadPoolExecutor(max_workers=2) as outbound:
            instance = _Runtime(inbound, outbound, abort)
            try:
                yield instance
            finally:
                abort.trigger(True)
                for app, _ in instance.sites.values():
                    app._close_delivery()


def _result(future):
    reply = future.result(timeout=WAIT_TIMEOUT)
    assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK, reply.payload
    return reply.payload[CallReplyKey.RESULT]


class _Accumulator:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.updates = []

    @collab.publish
    def first(self):
        self.updates.append("first")
        self.entered.set()
        self.release.wait()
        return "finished"

    @collab.publish
    def record(self, value):
        self.updates.append(value)
        return value

    def accept(self, gcc, value):
        self.updates.append(value)
        if value == "bad reply":
            raise ValueError("callback failed")
        return value

    __call__ = accept


@pytest.mark.parametrize("callable_instance", [False, True])
def test_methods_and_callbacks_share_fifo_across_aliases(runtime, callable_instance):
    counter = _Accumulator()
    other = _Accumulator()
    app = runtime.add_site("site-1", other)
    app.add_collab_object("counter", counter)

    class Alias:
        pass

    alias = Alias()
    # A published bound method exposed by a second registered object still
    # updates the original receiver.
    alias.record = other.record
    app.add_collab_object("alias", alias)
    alias.record = counter.record
    callback = counter if callable_instance else counter.accept
    delivery = app._callback_delivery(callback)
    assert delivery is app._callback_delivery(counter.__call__)
    waiter = ResultWaiter(["site-2"], callback_delivery=delivery)
    gcc = GroupCallContext(
        app,
        "site-2.client",
        CallOption(),
        "train",
        callback,
        {},
        app.new_context("site-1", "site-2", set_call_ctx=False),
        waiter,
    )
    callback_completed = threading.Event()
    gcc.set_completion_cb(callback_completed.set)

    try:
        first = runtime.submit(app, "first", alias="counter")
        assert counter.entered.wait(WAIT_TIMEOUT)
        named = runtime.submit(app, "record", alias="alias", value="alias")
        gcc.complete_result("bad reply")
        last = runtime.submit(app, "record", alias="counter", value="last")
        assert _result(runtime.submit(app, "record", value="parallel")) == "parallel"
        assert counter.updates == ["first"]
        assert not callback_completed.is_set()
    finally:
        counter.release.set()

    assert _result(first) == "finished"
    assert _result(named) == "alias"
    assert callback_completed.wait(WAIT_TIMEOUT)
    assert waiter.results.failures["site-2"].cause_type == "ValueError"
    assert _result(last) == "last"
    assert counter.updates == ["first", "alias", "bad reply", "last"]


def test_completed_group_releases_result_buffer_without_cycle_collection(runtime):
    class ModelBuffer:
        pass

    def build_result(gcc, result):
        return ModelBuffer()

    sender = runtime.add_site("sender", _Accumulator())
    receiver = runtime.add_site("receiver", _Accumulator())
    proxy = runtime.proxy(sender, receiver)
    result_group = Group(sender, runtime.abort, [proxy], process_resp_cb=build_result)

    gc_enabled = gc.isenabled()
    gc.disable()
    try:
        results = result_group.record("model")
        buffer_ref = ref(next(iter(results))[1])
        assert buffer_ref() is not None
        runtime.outbound.shutdown()
        runtime.inbound.shutdown()
        del results
        assert buffer_ref() is None
    finally:
        if gc_enabled:
            gc.enable()


@pytest.mark.parametrize("blocking", [True, False])
def test_memory_cleanup_preserves_pending_and_retained_results(runtime, monkeypatch, blocking):
    sender = runtime.add_site("sender", _Accumulator())
    receiver_obj = _Accumulator()
    receiver = runtime.add_site("receiver", receiver_obj)
    proxy = runtime.proxy(sender, receiver)
    group = Group(sender, runtime.abort, [proxy], CallOption(blocking=blocking))
    reply_ready = threading.Event()
    deliver_reply = threading.Event()
    send = runtime._send

    def delay_reply(caller, target, request):
        reply = send(caller, target, request)
        reply_ready.set()
        deliver_reply.wait()
        return reply

    monkeypatch.setattr(runtime, "_send", delay_reply)
    payload = {"weights": [1, 2]}
    try:
        pending = runtime.inbound.submit(group.record, payload)
        if not blocking:
            pending.result(timeout=WAIT_TIMEOUT)
        assert reply_ready.wait(WAIT_TIMEOUT)
        runtime.inbound.submit(collab.cleanup_memory).result(timeout=WAIT_TIMEOUT)
        assert receiver_obj.updates == [payload]
    finally:
        deliver_reply.set()

    results = pending.result(timeout=WAIT_TIMEOUT)
    del pending
    wait_for(lambda: len(results) or results.failures, message="delayed reply did not reach the consumer")
    assert not results.failures
    assert list(results) == [("receiver", payload)]
    collab.cleanup_memory()
    assert list(results) == ([("receiver", payload)] if blocking else [])
    del results
    collab.cleanup_memory()
    assert receiver_obj.updates == [payload]


class _SwarmMember:
    def __init__(self):
        self.calls = []
        self.ready = threading.Event()
        self.start_broadcast = threading.Event()

    @collab.publish
    def unrelated(self):
        self.calls.append(("unrelated", threading.get_ident()))

    @collab.publish
    def accept_model(self, model):
        self.calls.append((collab.caller, threading.get_ident()))
        return model

    def accept_response(self, gcc, result):
        self.calls.append((collab.caller, threading.get_ident()))
        return result + 1

    @collab.publish
    def broadcast_model(self, blocking, parallel):
        thread_id = threading.get_ident()
        self.ready.set()
        self.start_broadcast.wait()
        results = collab.clients(
            blocking=blocking, parallel=parallel, process_resp_cb=self.accept_response
        ).accept_model(8)
        results_by_site = {site: result for site, result in results}
        return results_by_site, results.failures, thread_id, collab.caller


@pytest.mark.parametrize("blocking,parallel", [(True, 0), (True, 1), (False, 1)])
def test_group_can_deliver_to_self_and_process_its_callbacks_while_waiting(runtime, blocking, parallel):
    local = _SwarmMember()
    remote = _SwarmMember()
    app = runtime.add_site("site-1", local)
    peer = runtime.add_site("site-2", remote)
    app._client_proxies = [runtime.proxy(app, app), runtime.proxy(app, peer)]

    try:
        broadcast = runtime.submit(app, "broadcast_model", blocking=blocking, parallel=parallel)
        assert local.ready.wait(WAIT_TIMEOUT)
        unrelated = runtime.submit(app, "unrelated")
    finally:
        local.start_broadcast.set()

    values, failures, thread_id, caller = _result(broadcast)
    _result(unrelated)
    assert values == {"site-1": 9, "site-2": 9}
    assert not failures
    assert caller == "server"
    assert local.calls[0] == ("site-1", thread_id)
    assert sorted(local.calls[1:-1]) == [("site-1", thread_id), ("site-2", thread_id)]
    assert local.calls[-1][0] == "unrelated"
    assert remote.calls[0][0] == "site-1"
    assert remote.calls[0][1] != thread_id
    assert runtime.sent == [("site-1", "site-2.job")]


class _DelegatingWorker:
    def __init__(self, receiver):
        self.receiver = receiver
        self.ready = threading.Event()
        self.proceed = threading.Event()

    @collab.publish
    def run(self):
        self.ready.set()
        self.proceed.wait()
        return list(collab.clients(process_resp_cb=self.receiver.accept).record("reply"))


@pytest.mark.parametrize("runtime", [1], indirect=True)
def test_waiting_worker_can_deliver_to_an_idle_callback_receiver(runtime):
    receiver = _Accumulator()
    worker = _DelegatingWorker(receiver)
    app = runtime.add_site("site-1", worker)
    peer = runtime.add_site("site-2", _Accumulator())
    app.add_collab_object("receiver", receiver)
    _, cell = runtime.sites["site-1.job"]
    cell.send_request.side_effect = None
    cell.send_request.return_value = new_cell_message(
        {MessageHeaderKey.RETURN_CODE: ReturnCode.OK}, {CallReplyKey.RESULT: "reply"}
    )
    app._client_proxies = [runtime.proxy(app, peer)]

    try:
        invocation = runtime.submit(app, "run")
        assert worker.ready.wait(WAIT_TIMEOUT)
        prior = runtime.submit(app, "record", alias="receiver", value="earlier")
    finally:
        worker.proceed.set()

    assert _result(invocation) == [("site-2", "reply")]
    assert _result(prior) == "earlier"
    assert receiver.updates == ["earlier", "reply"]


class _SelfCaller:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.round_state = []

    @collab.publish
    def run(self, timeout):
        try:
            collab.clients[0](timeout=timeout).update()
        except CollabCallError as error:
            return error.cause_type, collab.caller

    @collab.publish
    def update(self):
        self.entered.set()
        self.release.wait()
        raise ValueError("updated")

    @collab.publish
    def invoke_with_model(self):
        original = [1]
        returned = collab.clients[0].change_model(original)
        returned.append(3)
        return original, self.round_state

    @collab.publish
    def change_model(self, model):
        model.append(2)
        self.round_state = model
        return model


@pytest.mark.parametrize(
    "timeout,expire_during_call,cause_type",
    [(0, False, "TimeoutError"), (5, False, "ValueError"), (5, True, "TimeoutError")],
)
def test_direct_self_call_preserves_timeout_and_error(runtime, monkeypatch, timeout, expire_during_call, cause_type):
    clock = ManualClock()
    monkeypatch.setattr(dispatch, "monotonic", clock.monotonic)
    monkeypatch.setattr(cell_dispatcher, "monotonic", clock.monotonic)
    target = _SelfCaller()
    app = runtime.add_site("site-1", target)
    app.add_collab_object("alias", target)
    app._client_proxies = [runtime.proxy(app, app, alias="alias")]

    try:
        invocation = runtime.submit(app, "run", timeout=timeout)
        if timeout:
            assert target.entered.wait(WAIT_TIMEOUT)
        if expire_during_call:
            clock.advance(timeout + 1)
    finally:
        target.release.set()

    assert _result(invocation) == (cause_type, "server")
    assert target.entered.is_set() == bool(timeout)
    assert not runtime.sent


def test_direct_self_call_keeps_arguments_and_results_isolated(runtime):
    target = _SelfCaller()
    app = runtime.add_site("site-1", target)
    app._client_proxies = [runtime.proxy(app, app)]

    assert _result(runtime.submit(app, "invoke_with_model")) == ([1], [1, 2])
    assert not runtime.sent


class _AsyncSelfCaller(_SelfCaller):
    def __init__(self, timeout=5):
        super().__init__()
        self.ready = threading.Event()
        self.model = [1]
        self.timeout = timeout

    @collab.publish
    def start(self):
        self.results = collab.clients(blocking=False, timeout=self.timeout).change_model(self.model)
        self.ready.set()
        self.release.wait()


def test_queued_self_call_uses_arguments_from_admission(runtime, monkeypatch):
    target = _AsyncSelfCaller(timeout=None)
    app = runtime.add_site("site-1", target)
    app._client_proxies = [runtime.proxy(app, app)]
    queued = threading.Event()
    submit = cell_dispatcher._submit_app_method

    def observe_submission(*args, **kwargs):
        future = submit(*args, **kwargs)
        if isinstance(future, Future):
            queued.set()
        return future

    monkeypatch.setattr(cell_dispatcher, "_submit_app_method", observe_submission)

    try:
        invocation = runtime.submit(app, "start")
        assert target.ready.wait(WAIT_TIMEOUT)
        assert queued.wait(WAIT_TIMEOUT)
        assert not target.round_state
        target.model.append(3)
    finally:
        target.release.set()

    _result(invocation)
    assert runtime.outbound.submit(list, target.results).result(timeout=WAIT_TIMEOUT) == [("site-1", [1, 2])]
    assert target.model == [1, 3]
    assert target.round_state == [1, 2]


def test_unstarted_self_call_times_out_while_object_is_busy(runtime, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(dispatch, "monotonic", clock.monotonic)
    monkeypatch.setattr(cell_dispatcher, "monotonic", clock.monotonic)
    scheduler = MagicMock()
    scheduled = threading.Event()
    scheduler.schedule.side_effect = lambda *args: scheduled.set()
    monkeypatch.setattr(cell_dispatcher, "_local_call_deadlines", scheduler)
    snapshots = []

    class ModelSnapshot(list):
        pass

    def snapshot_value(_, value):
        model = ModelSnapshot(value["model"])
        snapshots.append(ref(model))
        return {"model": model}

    monkeypatch.setattr(CellDispatcher, "_copy_local_value", snapshot_value)
    target = _AsyncSelfCaller()
    app = runtime.add_site("site-1", target)
    app._client_proxies = [runtime.proxy(app, app)]

    try:
        invocation = runtime.submit(app, "start")
        assert target.ready.wait(WAIT_TIMEOUT)
        assert scheduled.wait(WAIT_TIMEOUT)
        interval, expire = scheduler.schedule.call_args.args
        assert interval == 5
        assert len(snapshots) == 1 and snapshots[0]() is not None
        clock.advance(interval)
        expire()
        assert runtime.outbound.submit(list, target.results).result(timeout=WAIT_TIMEOUT) == []
        assert target.results.failures["site-1"].cause_type == "TimeoutError"
        assert snapshots[0]() is None
        assert not invocation.done()
    finally:
        target.release.set()

    _result(invocation)
    assert not target.round_state


def test_running_self_call_times_out_for_an_independent_consumer(runtime, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(dispatch, "monotonic", clock.monotonic)
    monkeypatch.setattr(cell_dispatcher, "monotonic", clock.monotonic)
    scheduler = MagicMock()
    monkeypatch.setattr(cell_dispatcher, "_local_call_deadlines", scheduler)
    callback = MagicMock()
    observed_results = []
    complete_result = GroupCallContext.complete_result

    def observe_result(gcc, result):
        observed_results.append(result)
        complete_result(gcc, result)

    monkeypatch.setattr(GroupCallContext, "complete_result", observe_result)

    class Target(_SelfCaller):
        @collab.publish
        def start(self):
            self.results = collab.clients(blocking=False, timeout=5, process_resp_cb=callback).update()

        @collab.publish
        def update(self):
            self.entered.set()
            self.release.wait()
            return "late result"

    target = Target()
    app = runtime.add_site("site-1", target)
    app._client_proxies = [runtime.proxy(app, app)]
    try:
        _result(runtime.submit(app, "start"))
        assert target.entered.wait(WAIT_TIMEOUT)
        interval, expire = scheduler.schedule.call_args.args
        assert interval == 5
        consumer = runtime.outbound.submit(list, target.results)
        clock.advance(interval)
        expire()
        assert consumer.result(timeout=WAIT_TIMEOUT) == []
        assert target.results.failures["site-1"].cause_type == "TimeoutError"
        assert not target.release.is_set()
    finally:
        target.release.set()

    # A subsequent delivery runs only after the timed-out method and its
    # completion callback have returned.
    assert _result(runtime.submit(app, "change_model", model=[])) == [2]
    assert observed_results == []
    callback.assert_not_called()


@pytest.mark.parametrize("timeout,expires", [(5, True), (10, False), (None, False)])
def test_cell_call_timeout_budgets_time_in_receiver_queue(runtime, monkeypatch, timeout, expires):
    clock = ManualClock()
    monkeypatch.setattr(dispatch, "monotonic", clock.monotonic)
    sender = runtime.add_site("sender", _Accumulator())
    counter = _Accumulator()
    app = runtime.add_site("receiver", counter)
    proxy = runtime.proxy(sender, app)
    queued = threading.Event()
    submit = dispatch._submit_app_method

    def observe_submission(request, *args, **kwargs):
        pending = submit(request, *args, **kwargs)
        if request.get_header(CallHeaderKey.METHOD_NAME) == "record":
            assert request.get_header(CallHeaderKey.QUEUE_TIMEOUT) == timeout
            queued.set()
        return pending

    monkeypatch.setattr(dispatch, "_submit_app_method", observe_submission)
    try:
        first = runtime.submit(app, "first")
        assert counter.entered.wait(WAIT_TIMEOUT)
        outcome = runtime.outbound.submit(proxy(timeout=timeout).record, "queued")
        assert queued.wait(WAIT_TIMEOUT)
        clock.advance(5)
    finally:
        counter.release.set()

    assert _result(first) == "finished"
    if expires:
        with pytest.raises(CollabCallError) as exc:
            outcome.result(timeout=WAIT_TIMEOUT)
        assert exc.value.cause_type == "TimeoutError"
        assert counter.updates == ["first"]
    else:
        assert outcome.result(timeout=WAIT_TIMEOUT) == "queued"
        assert counter.updates == ["first", "queued"]


@pytest.mark.parametrize("runtime", [1], indirect=True)
def test_expired_remote_calls_release_decoded_payloads_while_worker_is_busy(runtime, monkeypatch):
    clock = ManualClock()
    monkeypatch.setattr(dispatch, "monotonic", clock.monotonic)
    scheduler = MagicMock()
    monkeypatch.setattr(dispatch, "_queue_call_deadlines", scheduler)

    class ModelBuffer:
        pass

    def queue_call():
        model = ModelBuffer()
        request = new_cell_message(
            {
                CallHeaderKey.AUTHENTICATED_CALLER: "server",
                CallHeaderKey.TARGET_NAME: "site-1.client",
                CallHeaderKey.METHOD_NAME: "record",
                CallHeaderKey.QUEUE_TIMEOUT: 5,
            },
            {ObjectCallKey.KWARGS: {"value": model}},
        )
        return dispatch._submit_app_method(request, app, MagicMock(), runtime.inbound), ref(model)

    target = _Accumulator()
    app = runtime.add_site("site-1", target)
    try:
        first = runtime.submit(app, "first")
        assert target.entered.wait(WAIT_TIMEOUT)
        calls = [queue_call() for _ in range(4)]
        assert all(buffer() is not None for _, buffer in calls)
        assert scheduler.schedule.call_count == len(calls)
        clock.advance(5)
        for call in scheduler.schedule.call_args_list:
            interval, expire = call.args
            assert interval == 5
            expire()
        assert all(buffer() is None for _, buffer in calls)
        assert not first.done()
    finally:
        target.release.set()

    assert _result(first) == "finished"
    for outcome, _ in calls:
        reply = outcome.result(timeout=WAIT_TIMEOUT)
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.TIMEOUT
    assert target.updates == ["first"]


@pytest.mark.parametrize("expire", [False, True])
def test_remote_call_replies_once_when_deadline_worker_cannot_start(runtime, monkeypatch, expire):
    clock = ManualClock()
    monkeypatch.setattr(dispatch, "monotonic", clock.monotonic)
    scheduler = MagicMock()
    scheduler.schedule.side_effect = RuntimeError("could not start new thread")
    monkeypatch.setattr(dispatch, "_queue_call_deadlines", scheduler)
    target = _Accumulator()
    app = runtime.add_site("site-1", target)
    _, cell = runtime.sites["site-1.job"]
    adapter = dispatch.Adapter(dispatch._submit_app_method, cell.core_cell.my_info, cell)
    replies = []
    replied = threading.Event()

    def record_reply(message, *args):
        replies.append(message)
        replied.set()

    monkeypatch.setattr(adapter, "_send_response", record_reply)
    request = new_cell_message(
        {
            MessageHeaderKey.ORIGIN: "server.job",
            StreamHeaderKey.STREAM_REQ_ID: "request-1",
            CallHeaderKey.AUTHENTICATED_CALLER: "server",
            CallHeaderKey.TARGET_NAME: "site-1.client",
            CallHeaderKey.METHOD_NAME: "record",
            CallHeaderKey.QUEUE_TIMEOUT: 5,
        },
        {ObjectCallKey.KWARGS: {"value": "queued"}},
    )
    encode_payload(request, StreamHeaderKey.PAYLOAD_ENCODING)
    stream = MagicMock(headers=request.headers)
    stream.result.return_value = request.payload

    try:
        first = runtime.submit(app, "first")
        assert target.entered.wait(WAIT_TIMEOUT)
        adapter.call(stream, app=app, logger=MagicMock(), executor=runtime.inbound)
        scheduler.schedule.assert_called_once()
        assert not replied.is_set()
        if expire:
            clock.advance(5)
    finally:
        target.release.set()

    assert _result(first) == "finished"
    assert replied.wait(WAIT_TIMEOUT)
    runtime.inbound.shutdown()
    assert len(replies) == 1
    if expire:
        assert replies[0].get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.TIMEOUT
        assert target.updates == ["first"]
    else:
        assert replies[0].get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.OK
        assert replies[0].payload[CallReplyKey.RESULT] == "queued"
        assert target.updates == ["first", "queued"]


def test_local_call_keeps_completion_when_deadline_worker_cannot_start(runtime, monkeypatch):
    scheduler = MagicMock()
    scheduler.schedule.side_effect = RuntimeError("could not start new thread")
    monkeypatch.setattr(cell_dispatcher, "_local_call_deadlines", scheduler)
    target = _AsyncSelfCaller(timeout=60)
    app = runtime.add_site("site-1", target)
    app._client_proxies = [runtime.proxy(app, app)]

    try:
        first = runtime.submit(app, "start")
        assert target.ready.wait(WAIT_TIMEOUT)
    finally:
        target.release.set()

    _result(first)
    assert runtime.outbound.submit(list, target.results).result(timeout=WAIT_TIMEOUT) == [("site-1", [1, 2])]
    scheduler.schedule.assert_called_once()


def test_queued_method_checks_abort_before_updating_state(runtime):
    counter = _Accumulator()
    app = runtime.add_site("site-1", counter)
    try:
        first = runtime.submit(app, "first")
        assert counter.entered.wait(WAIT_TIMEOUT)
        queued = runtime.submit(app, "record", value="skip")
        runtime.abort.trigger(True)
    finally:
        counter.release.set()

    assert _result(first) == "finished"
    reply = queued.result(timeout=WAIT_TIMEOUT)
    assert reply.payload[CallReplyKey.ERROR_TYPE] == "RunAborted"
    assert counter.updates == ["first"]


class _ShutdownCaller(_SelfCaller):
    def __init__(self):
        super().__init__()
        self.ready = threading.Event()
        self.proceed = threading.Event()

    @collab.publish
    def run(self, timeout):
        self.ready.set()
        self.proceed.wait()
        return super().run(timeout)


def test_running_invocation_cannot_reenter_after_shutdown(runtime):
    target = _ShutdownCaller()
    app = runtime.add_site("site-1", target)
    app._client_proxies = [runtime.proxy(app, app)]

    try:
        invocation = runtime.submit(app, "run", timeout=60)
        assert target.ready.wait(WAIT_TIMEOUT)
        app._close_delivery()
        runtime.inbound.shutdown(wait=False, cancel_futures=True)
    finally:
        target.release.set()
        target.proceed.set()

    assert _result(invocation) == ("RuntimeError", "server")
    assert not target.entered.is_set()
    assert not runtime.sent


def test_shutting_down_executor_cancels_pending_deliveries(runtime):
    counter = _Accumulator()
    app = runtime.add_site("site-1", counter)
    try:
        first = runtime.submit(app, "first")
        assert counter.entered.wait(WAIT_TIMEOUT)
        queued = runtime.submit(app, "record", value="skip")
        app._close_delivery()
        runtime.inbound.shutdown(wait=False, cancel_futures=True)
        reply = runtime.submit(app, "record", value="also skip")
        assert reply.get_header(MessageHeaderKey.RETURN_CODE) == ReturnCode.PROCESS_EXCEPTION
    finally:
        counter.release.set()

    assert _result(first) == "finished"
    with pytest.raises(CancelledError):
        queued.result(timeout=WAIT_TIMEOUT)
    assert counter.updates == ["first"]
