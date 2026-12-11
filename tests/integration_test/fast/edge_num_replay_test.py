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

"""Real numeric updater/assessor workflows, on CPU with no transport or workers."""

import pytest

from nvflare.apis.dxo import DXO, from_shareable
from nvflare.apis.fl_constant import ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import ReturnCode
from nvflare.edge.aggregators.num_dxo_factory import NumDXOAggrFactory
from nvflare.edge.assessors import async_num, num
from nvflare.edge.constants import CookieKey, EdgeApiStatus, EdgeTaskHeaderKey
from nvflare.edge.executors.edge_model_executor import EdgeModelExecutor
from nvflare.edge.executors.hug import TaskInfo
from nvflare.edge.mud import BaseState, Device, StateUpdateReply, StateUpdateReport
from nvflare.edge.updaters.emd import EdgeModelUpdater
from nvflare.edge.utils import process_update_from_child
from nvflare.edge.web.models.device_info import DeviceInfo
from nvflare.edge.web.models.result_report import ResultReport
from nvflare.edge.web.models.task_request import TaskRequest
from tests.edge_num_test_utils import forward, make_workflow, numeric_update, quiet, report


@pytest.mark.parametrize("replay", [False, True])
def test_consecutive_reports_preserve_fresh_b_and_finish_model(replay):
    assessor, updater, ctx = make_workflow()
    a = numeric_update(1, ["A"], 10)
    updater.process_child_update(report(a), ctx)
    assert forward(updater, assessor, ctx)[0]
    selected, cookie = updater.current_state.is_device_selected("B", 0)
    assert selected

    if replay:
        updater.process_child_update(report(a), ctx)
    updater.process_child_update(report(numeric_update(1, ["B"], 1)), ctx)
    # B cannot be asked to retrain with the consumed selection cookie.
    assert not updater.current_state.is_device_selected("B", cookie)[0]
    accepted, sent = forward(updater, assessor, ctx)
    assert sent.model_updates[1].devices == {"B": 1.0}
    assert from_shareable(sent.model_updates[1].update).data == {"value": 1, "count": 1}
    assert accepted
    assert assessor.current_model_version == 2
    assert assessor.current_model.data["value"] == 5.5
    assert updater.current_state.model_version == 2
    assert StateUpdateReport.from_shareable(updater.prepare_update_for_parent(ctx)).model_updates is None


def test_replay_before_first_flush_is_not_aggregated_twice():
    assessor, updater, ctx = make_workflow()
    for device, value in [("A", 10), ("A", 10), ("B", 1)]:
        updater.process_child_update(report(numeric_update(1, [device], value)), ctx)
    accepted, sent = forward(updater, assessor, ctx)
    assert accepted
    assert from_shareable(sent.model_updates[1].update).data == {"value": 11, "count": 2}
    assert assessor.current_model.data["value"] == 5.5


@pytest.mark.parametrize("history", [None, 1])
def test_replay_after_updater_pruning_preserves_fresh_late_contribution(history):
    assessor, updater, ctx = make_workflow(history)
    a = numeric_update(1, ["A"], 10)
    updater.process_child_update(report(a), ctx)
    forward(updater, assessor, ctx)
    # The server retains V1, while this updater has no pending V1 devices and
    # prunes its aggregator (both inactive-selection and age-based cases).
    assessor._generate_new_model(ctx)
    assessor._generate_new_model(ctx)
    selection = {"B": 3} if history is None else {"B": 1}
    updater.process_parent_update_reply(StateUpdateReply(3, assessor.current_model, 3, selection).to_shareable(), ctx)
    assert 1 not in updater.aggr_states
    assert 1 in assessor.updates
    updater.process_child_update(report(a), ctx)
    updater.process_child_update(report(numeric_update(1, ["B"], 1)), ctx)
    accepted, sent = forward(updater, assessor, ctx)
    assert sent.model_updates[1].devices == {"B": 1.0}
    assert accepted
    assert assessor.updates[1].aggregator.value == 11
    assert assessor.updates[1].aggregator.count == 2


def test_disjoint_batches_and_same_device_on_multiple_versions():
    assessor, updater, ctx = make_workflow()
    updater.process_child_update(report(numeric_update(1, ["A", "B"], 30, 3)), ctx)
    assert forward(updater, assessor, ctx)[0]
    assert assessor.current_model.data["value"] == 10
    updater.process_child_update(report(numeric_update(1, ["C", "D"], 10, 2), numeric_update(2, ["A", "B"], 6, 2)), ctx)
    accepted, sent = forward(updater, assessor, ctx)
    assert accepted
    assert set(sent.model_updates) == {1, 2}
    assert from_shareable(sent.model_updates[1].update).data == {"value": 10, "count": 2}
    assert assessor.current_model_version == 3
    assert assessor.current_model.data["value"] == 7  # (40 / 5) / 2 + (6 / 2)


@pytest.mark.parametrize("kind,count,error", [("weights", 1, ValueError), ("number", "bad", TypeError)])
def test_updater_rejected_payload_allows_valid_retry(kind, count, error):
    assessor, updater, ctx = make_workflow()
    with pytest.raises(error):
        updater.process_child_update(report(numeric_update(1, ["A"], 99, count, kind=kind)), ctx)
    for device, value in [("A", 10), ("B", 1)]:
        updater.process_child_update(report(numeric_update(1, [device], value)), ctx)
    assert forward(updater, assessor, ctx)[0]
    assert assessor.current_model.data["value"] == 5.5


def test_updater_partial_overlap_rejects_without_poisoning_fresh_retry():
    assessor, updater, ctx = make_workflow()
    updater.process_child_update(report(numeric_update(1, ["A"], 10)), ctx)
    forward(updater, assessor, ctx)
    accepted, reply = updater.process_child_update(report(numeric_update(1, ["A", "B"], 11, 2)), ctx)
    assert not accepted
    assert StateUpdateReply.from_shareable(reply).model_version == 1
    updater.log_warning.assert_any_call(
        ctx, "partial overlap in model V1: cannot separate already accepted devices from a preaggregated update"
    )
    updater.process_child_update(report(numeric_update(1, ["B"], 1)), ctx)
    assert forward(updater, assessor, ctx)[0]
    assert assessor.current_model.data["value"] == 5.5


@pytest.mark.parametrize("replay_first", [True, False])
def test_updater_reports_any_rejection_but_keeps_other_versions(replay_first):
    assessor, updater, ctx = make_workflow()
    old = numeric_update(1, ["A"], 10)
    updater.process_child_update(report(old), ctx)
    forward(updater, assessor, ctx)
    fresh = numeric_update(2, ["A"], 2)
    updates = (old, fresh) if replay_first else (fresh, old)
    accepted, _ = updater.process_child_update(report(*updates), ctx)
    assert not accepted
    sent = StateUpdateReport.from_shareable(updater.prepare_update_for_parent(ctx))
    assert set(sent.model_updates) == {2}
    assert from_shareable(sent.model_updates[2].update).data == {"value": 2, "count": 1}


def test_new_task_can_accept_same_device_and_version():
    assessor, updater, ctx = make_workflow()
    a = numeric_update(1, ["A"], 10)
    updater.process_child_update(report(a), ctx)
    forward(updater, assessor, ctx)
    updater.end_task(ctx)
    updater.start_task(assessor.start_task(ctx), ctx)
    accepted, _ = updater.process_child_update(report(a), ctx)
    assert accepted
    sent = StateUpdateReport.from_shareable(updater.prepare_update_for_parent(ctx))
    assert from_shareable(sent.model_updates[1].update).data == {"value": 10, "count": 1}


@pytest.mark.parametrize("overlap_first", [True, False])
def test_updater_partial_overlap_rejects_only_that_version(overlap_first):
    assessor, updater, ctx = make_workflow()
    assert updater.process_child_update(report(numeric_update(1, ["A"], 10)), ctx)[0]
    assert forward(updater, assessor, ctx)[0]
    overlap = numeric_update(1, ["A", "B"], 11, 2)
    fresh = numeric_update(2, ["A"], 2)
    updates = (overlap, fresh) if overlap_first else (fresh, overlap)

    accepted, reply = updater.process_child_update(report(*updates), ctx)
    assert not accepted
    assert StateUpdateReply.from_shareable(reply).model_version == 1
    assert updater._seen_devices == {1: {"A"}, 2: {"A"}}
    assert not updater.aggr_states[1].devices
    sent = StateUpdateReport.from_shareable(updater.prepare_update_for_parent(ctx))
    assert set(sent.model_updates) == {2}
    assert from_shareable(sent.model_updates[2].update).data == {"value": 2, "count": 1}
    # A separately supplied contribution from the fresh device remains valid.
    assert updater.process_child_update(report(numeric_update(1, ["B"], 1)), ctx)[0]
    accepted, sent = forward(updater, assessor, ctx)
    assert accepted
    assert set(sent.model_updates) == {1}
    assert assessor.current_model_version == 2
    assert assessor.current_model.data["value"] == 5.5


def test_reuse_waits_for_distinct_devices_and_recovers_from_empty_selection():
    assessor, updater, ctx = make_workflow(threshold=3)
    assert updater.process_child_update(report(numeric_update(1, ["A"], 10)), ctx)[0]
    assert forward(updater, assessor, ctx)[0]
    assert assessor.current_selection == {"B": 1}
    assert updater.current_state.device_selection == {"B": 1}
    assert not updater.current_state.is_device_selected("A", 0)[0]

    # The previously accepted device cannot increase the aggregate on replay.
    assert not updater.process_child_update(report(numeric_update(1, ["A"], 20)), ctx)[0]
    selection_version = assessor.current_selection_version
    assert not assessor.process_child_update(report(numeric_update(1, ["A"], 20)), ctx)[0]
    assert assessor.current_selection_version == selection_version
    assert assessor.updates[1].aggregator.value == 10

    assert updater.process_child_update(report(numeric_update(1, ["B"], 1)), ctx)[0]
    assert forward(updater, assessor, ctx)[0]
    assert assessor.current_model_version == 1
    assert assessor.current_selection == {}
    assert updater.current_state.device_selection == {}
    assert assessor.used_devices == {}
    restored = BaseState.from_shareable(assessor.start_task(ctx))
    assert restored.device_selection == {}
    assert not restored.is_device_selected("A", 0)[0]

    # A newly available device can fill the empty pool without a model update.
    availability = StateUpdateReport(
        1, updater.current_state.device_selection_version, None, {"C": Device("C", "site", 1.0)}
    )
    assert updater.process_child_update(availability.to_shareable(), ctx)[0]
    accepted, sent = forward(updater, assessor, ctx)
    assert accepted and sent.model_updates is None
    assert assessor.current_selection == {"C": 1}
    assert updater.current_state.device_selection == {"C": 1}
    assert updater.process_child_update(report(numeric_update(1, ["C"], 4)), ctx)[0]
    assert forward(updater, assessor, ctx)[0]
    assert assessor.current_model_version == 2
    assert assessor.current_model.data["value"] == 5
    assert assessor.updates[1].aggregator.count == 3
    assert len(assessor.current_selection) == 2
    assert set(assessor.current_selection.values()) == {2}
    device = next(iter(assessor.current_selection))
    assert updater.current_state.is_device_selected(device, 1) == (True, 2)
    assert updater.process_child_update(report(numeric_update(2, [device], 7)), ctx)[0]
    assert forward(updater, assessor, ctx)[0]
    assert assessor.updates[2].devices == {device: 1.0}
    assert not updater.process_child_update(report(numeric_update(1, [device], 99)), ctx)[0]
    assert assessor.updates[1].aggregator.value == 15


def test_sync_reuse_uses_contributed_model_not_original_selection(monkeypatch):
    # Keep A's V1 selection when B and C advance the model, independently
    # of set iteration order. A will request its task only after V2 exists.
    monkeypatch.setattr(num.random, "choice", max)
    ctx = FLContext()
    assessor = quiet(num.NumAssessor(2, 10, 3, 3, device_reuse=True))
    updater = quiet(EdgeModelUpdater(NumDXOAggrFactory(), None))
    task = TaskInfo(assessor.start_task(ctx))
    task.id = "numeric-test"
    task.name = "train"
    task.round = 0
    task.task = updater.start_task(task.task, ctx)
    executor = quiet(EdgeModelExecutor("numeric"))
    executor._updater = updater
    executor._pending_task = task

    def sync():
        accepted, sent = forward(updater, assessor, ctx)
        assert accepted
        task.task = updater.current_state
        return sent

    def request(device, cookie=None):
        return executor.process_edge_task_request(TaskRequest(DeviceInfo(device), None, "job", cookie or {}), task, ctx)

    def complete(device, response, value):
        assert response.status == EdgeApiStatus.OK
        reply = executor.process_edge_result_report(
            ResultReport(
                DeviceInfo(device),
                None,
                "job",
                task.id,
                task.name,
                result=DXO("number", {"value": value, "count": 1}).to_dict(),
                cookie=response.cookie,
            ),
            task,
            ctx,
        )
        assert reply.status == EdgeApiStatus.OK

    for device in ("A", "B", "C"):
        assert request(device).status == EdgeApiStatus.RETRY
    sync()
    assert assessor.current_model_version == 1
    assert assessor.current_selection == {"A": 1, "B": 1, "C": 1}
    for device, value in (("B", 2), ("C", 4)):
        response = request(device)
        assert response.cookie[CookieKey.MODEL_VERSION] == 1
        complete(device, response, value)
    sync()
    assert assessor.current_model_version == 2
    assert assessor.current_selection["A"] == 1
    assert assessor.used_devices["A"] == 1

    a = request("A")
    assert a.cookie[CookieKey.MODEL_VERSION] == 2
    assert a.cookie[CookieKey.DEVICE_SELECTION_ID] == 1
    complete("A", a, 10)
    sync()
    assert assessor.updates[2].aggregator.value == 10
    assert "A" not in assessor.current_selection
    assert request("A", a.cookie).status == EdgeApiStatus.RETRY
    selection_version = assessor.current_selection_version
    accepted, _ = assessor.process_child_update(report(numeric_update(2, ["A"], 99)), ctx)
    assert not accepted
    assert assessor.current_selection_version == selection_version
    assert assessor.updates[2].aggregator.value == 10

    # A report of availability alone must refill the hole, without
    # requiring another result from an already selected device.
    assert request("D").status == EdgeApiStatus.RETRY
    assert sync().model_updates is None
    d = request("D")
    assert d.cookie[CookieKey.MODEL_VERSION] == 2
    complete("D", d, 6)
    sync()
    assert assessor.current_model_version == 3
    assert assessor.updates[2].aggregator.value == 16
    assert assessor.updates[2].aggregator.count == 2
    assert assessor.current_model.data["value"] == 9.5


def test_sync_consumed_selection_is_published_below_refill_threshold():
    ctx = FLContext()
    assessor = quiet(num.NumAssessor(3, 10, 3, 2, min_hole_to_fill=2, device_reuse=True))
    devices = {d: Device(d, "site", 1.0) for d in ("A", "B")}
    assessor.process_child_update(StateUpdateReport(0, 0, None, devices).to_shareable(), ctx)
    selection_version = assessor.current_selection_version
    accepted, reply = assessor.process_child_update(report(numeric_update(1, ["A"], 10)), ctx)
    assert accepted
    state = StateUpdateReply.from_shareable(reply)
    assert state.device_selection == {"B": 1}
    assert state.device_selection_version > selection_version


@pytest.mark.parametrize("assessor_class", [num.NumAssessor, async_num.AsyncNumAssessor])
@pytest.mark.parametrize("retry", [True, False])
def test_rejected_cross_child_batch_can_retry_or_release_selection(assessor_class, retry):
    ctx = FLContext()
    ctx.set_peer_context(FLContext())
    assessor = quiet(assessor_class(2, 10, 3, 1, device_reuse=True))
    devices = {"A": Device("A", "site", 1.0)}
    assessor.process_child_update(StateUpdateReport(0, 0, None, devices).to_shareable(), ctx)
    children = [quiet(EdgeModelUpdater(NumDXOAggrFactory(), None)) for _ in range(2)]
    for child in children:
        child.start_task(assessor.start_task(ctx), ctx)

    def submit(child):
        update = child.prepare_update_for_parent(ctx)
        update.set_header(EdgeTaskHeaderKey.TASK_SEQ, 1)
        update.set_header(EdgeTaskHeaderKey.HAS_UPDATE_DATA, True)
        accepted, reply = process_update_from_child(assessor, update, 1, ctx, assessor.process_child_update)
        assert reply.get_return_code() == ReturnCode.OK
        child.process_parent_update_reply(reply, ctx)
        return accepted, StateUpdateReport.from_shareable(update)

    a, b = children
    assert a.process_child_update(report(numeric_update(1, ["A"], 10)), ctx)[0]
    assert submit(a)[0]
    availability = StateUpdateReport(1, 1, None, {"B": Device("B", "site", 1.0)})
    assert b.process_child_update(availability.to_shareable(), ctx)[0]
    assert submit(b)[0]
    assert set(assessor.current_selection) == {"B"}

    assert b.process_child_update(report(numeric_update(1, ["A"], 10)), ctx)[0]
    assert b.process_child_update(report(numeric_update(1, ["B"], 2)), ctx)[0]
    accepted, sent = submit(b)
    assert not accepted
    assert set(sent.model_updates[1].devices) == {"A", "B"}
    assert assessor.updates[1].aggregator.count == 1
    assert assessor.updates[1].aggregator.value == 10

    if retry:
        assert not b.process_child_update(report(numeric_update(1, ["A"], 10)), ctx)[0]
        assert b.process_child_update(report(numeric_update(1, ["B"], 2)), ctx)[0]
        accepted, sent = submit(b)
        assert accepted
        assert set(sent.model_updates[1].devices) == {"B"}
        assert assessor.current_model.data["value"] == 6
    else:
        assert assessor.current_selection == {}
        availability = StateUpdateReport(1, 1, None, {"C": Device("C", "site", 1.0)})
        assert b.process_child_update(availability.to_shareable(), ctx)[0]
        accepted, sent = submit(b)
        assert accepted and sent.model_updates is None
        assert set(assessor.current_selection) == {"C"}
        assert b.process_child_update(report(numeric_update(1, ["C"], 4)), ctx)[0]
        assert submit(b)[0]
        assert assessor.current_model.data["value"] == 7
    assert assessor.current_model_version == 2
    assert assessor.updates[1].aggregator.count == 2


@pytest.mark.parametrize("assessor_class", [num.NumAssessor, async_num.AsyncNumAssessor])
@pytest.mark.parametrize("relay_count", [0, 1, 2])
def test_leaf_result_recovers_automatically_through_relays(assessor_class, relay_count):
    ctx = FLContext()
    assessor = quiet(assessor_class(2, 10, 3, 1, device_reuse=True))
    availability = StateUpdateReport(0, 0, None, {"A": Device("A", "site-a", 1.0)})
    assessor.process_child_update(availability.to_shareable(), ctx)
    a, b, *relays = [quiet(EdgeModelUpdater(NumDXOAggrFactory(), None)) for _ in range(2 + relay_count)]
    for node in [a, b, *relays]:
        node.start_task(assessor.start_task(ctx), ctx)

    def submit(child, parent, name):
        update = child.prepare_update_for_parent(ctx)
        update.set_header(EdgeTaskHeaderKey.TASK_SEQ, 1)
        update.set_header(EdgeTaskHeaderKey.HAS_UPDATE_DATA, True)
        peer = FLContext()
        peer.put(ReservedKey.IDENTITY_NAME, name, private=False, sticky=False)
        ctx.set_peer_context(peer)
        accepted, reply = process_update_from_child(parent, update, 1, ctx, parent.process_child_update)
        assert reply.get_return_code() == ReturnCode.OK
        child.process_parent_update_reply(reply, ctx)
        return accepted, StateUpdateReport.from_shareable(update)

    def local_result(child, device, value):
        task = TaskInfo(child.current_state.to_shareable())
        task.id, task.name, task.round = "numeric-test", "train", 0
        task.task = child.current_state
        executor = quiet(EdgeModelExecutor("numeric"))
        executor._updater = child
        executor._pending_task = task
        result = ResultReport(
            DeviceInfo(device),
            None,
            "job",
            task.id,
            task.name,
            result=DXO("number", {"value": value, "count": 1}).to_dict(),
            cookie={CookieKey.MODEL_VERSION: 1, CookieKey.DEVICE_SELECTION_ID: 1},
        )
        assert executor.process_edge_result_report(result, task, ctx).status == EdgeApiStatus.OK

    local_result(a, "A", 10)
    assert submit(a, assessor, "a")[0]
    chain = [b, *relays, assessor]
    availability = StateUpdateReport(0, 0, None, {"B": Device("B", "site-b", 1.0)})
    assert b.process_child_update(availability.to_shareable(), ctx)[0]
    for i in range(len(chain) - 1):
        assert submit(chain[i], chain[i + 1], f"branch-{i}")[0]
    assert set(assessor.current_selection) == {"B"}

    local_result(b, "A", 10)
    local_result(b, "B", 2)
    for i in range(len(chain) - 1):
        accepted, sent = submit(chain[i], chain[i + 1], f"branch-{i}")
        assert set(sent.model_updates[1].devices) == {"A", "B"}
        assert accepted == (i < len(chain) - 2)
    assert assessor.current_model_version == 1
    assert assessor.updates[1].aggregator.count == 1

    # The leaf can poll before its relay learns about the rejection.
    if relay_count > 1:
        accepted, sent = submit(b, relays[0], "branch-0")
        assert accepted and sent.model_updates is None
    # No device resubmits. Only the originating child receives a queued retry.
    for i in reversed(range(len(chain) - 2)):
        sibling = quiet(EdgeModelUpdater(NumDXOAggrFactory(), None))
        sibling.start_task(chain[i + 1].current_state.to_shareable(), ctx)
        accepted, sent = submit(sibling, chain[i + 1], f"unrelated-{i}")
        assert accepted and sent.model_updates is None
        accepted, sent = submit(chain[i], chain[i + 1], f"branch-{i}")
        assert accepted and sent.model_updates is None
    for i in range(len(chain) - 1):
        accepted, sent = submit(chain[i], chain[i + 1], f"branch-{i}")
        assert accepted and set(sent.model_updates[1].devices) == {"B"}
        assert from_shareable(sent.model_updates[1].update).data == {"value": 2, "count": 1}
    assert assessor.current_model_version == 2
    assert assessor.current_model.data["value"] == 6
    assert assessor.updates[1].aggregator.count == 2
    assert not b.process_child_update(report(numeric_update(1, ["B"], 2)), ctx)[0]


@pytest.mark.parametrize("assessor_class", [num.NumAssessor, async_num.AsyncNumAssessor])
def test_accepted_old_retry_keeps_newer_selection(assessor_class, monkeypatch):
    monkeypatch.setattr(num.random, "choice", lambda ids: "B" if "B" in ids else sorted(ids)[0])
    ctx = FLContext()
    assessor = quiet(assessor_class(2, 10, 3, 1, device_reuse=True))
    availability = StateUpdateReport(0, 0, None, {"A": Device("A", "site", 1.0)})
    assessor.process_child_update(availability.to_shareable(), ctx)
    assert assessor.process_child_update(report(numeric_update(1, ["A"], 10)), ctx)[0]
    availability = StateUpdateReport(1, 1, None, {"D": Device("D", "site", 1.0)})
    assessor.process_child_update(availability.to_shareable(), ctx)
    assert set(assessor.current_selection) == {"D"}
    update = StateUpdateReport(1, 1, {1: numeric_update(1, ["D"], 4)}, {"B": Device("B", "site", 1.0)})
    assert assessor.process_child_update(update.to_shareable(), ctx)[0]
    assert assessor.current_model_version == 2
    assert set(assessor.current_selection) == {"B"}
    selection = assessor.current_selection.copy()
    selection_version = assessor.current_selection_version
    assert not assessor.process_child_update(report(numeric_update(1, ["A", "B"], 12, 2)), ctx)[0]
    assert assessor.current_selection == selection
    assert assessor.process_child_update(report(numeric_update(1, ["B"], 2)), ctx)[0]
    assert assessor.updates[1].aggregator.count == 3
    assert assessor.current_selection == selection
    assert assessor.current_selection_version == selection_version
    assert assessor.process_child_update(report(numeric_update(2, ["B"], 7)), ctx)[0]
    assert assessor.updates[2].devices == {"B": 1.0}
