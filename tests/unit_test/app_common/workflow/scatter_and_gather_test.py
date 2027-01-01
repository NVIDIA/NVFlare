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

import copy
from threading import Event, RLock
from unittest.mock import Mock

import numpy as np
import pytest

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, Task, TaskCompletionStatus
from nvflare.apis.dxo import DXO, DataKind, MetaKey, from_shareable
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ReservedKey, ReturnCode
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.impl.wf_comm_server import WFCommServer
from nvflare.apis.server_engine_spec import ServerEngineSpec
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.aggregator import Aggregator
from nvflare.app_common.abstract.learnable_persistor import LearnablePersistor
from nvflare.app_common.abstract.model import ModelLearnableKey, make_model_learnable
from nvflare.app_common.aggregators.collect_and_assemble_aggregator import CollectAndAssembleAggregator
from nvflare.app_common.aggregators.intime_accumulate_model_aggregator import InTimeAccumulateWeightedAggregator
from nvflare.app_common.aggregators.lazy import LazyAggregator
from nvflare.app_common.aggregators.weighted_aggregation_helper import AggregationStatsKey
from nvflare.app_common.app_constant import AlgorithmConstants, AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.shareablegenerators.full_model_shareable_generator import FullModelShareableGenerator
from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather
from nvflare.app_common.workflows.scatter_and_gather_scaffold import ScatterAndGatherScaffold
from nvflare.fuel.utils.waiter_utils import WaiterRC
from tests.timing_utils import ObservedLock, ThreadGroup, join_thread


class _MeanAggregator(Aggregator):
    """A custom aggregator that leaves round validation to the workflow."""

    def __init__(self):
        super().__init__()
        self.results = {}

    def accept(self, result, fl_ctx):
        name = result.get_peer_prop(ReservedKey.IDENTITY_NAME, "?")
        if name in self.results:
            return False
        self.results[name] = from_shareable(result).data
        return True

    def aggregate(self, fl_ctx):
        weights = {
            key: np.mean([data[key] for data in self.results.values()], axis=0)
            for key in next(iter(self.results.values()))
        }
        self.results.clear()
        return DXO(DataKind.WEIGHTS, weights).to_shareable()


@pytest.mark.parametrize("controller_type", [ScatterAndGather, ScatterAndGatherScaffold])
@pytest.mark.parametrize("pause_at", ["accept", "before_contribution", "after_contribution"])
@pytest.mark.parametrize("exit_path", ["abort_in_broadcast", "abort_in_aggregation", "stop", "exception"])
def test_stalled_accept_does_not_block_workflow_exit(monkeypatch, controller_type, pause_at, exit_path):
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = [Client("site-1", "token")]
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    controller = controller_type(min_clients=1, num_rounds=1)
    controller._engine = engine
    controller._global_weights = make_model_learnable({"w": np.zeros(1)}, {})
    controller._global_ctrl_weights = {"w": np.zeros(1)}
    controller.shareable_gen = FullModelShareableGenerator()
    controller.aggregator = Mock(spec=Aggregator)
    controller.persistor = Mock(spec=LearnablePersistor)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    lock = ObservedLock(RLock())
    monkeypatch.setattr(controller, "_train_result_lock", lock)
    entered, release, broadcast_release, done, stopped, late_done = (Event() for _ in range(6))
    signal = Signal()
    result = DXO(DataKind.WEIGHTS, {"w": np.ones(1)}).to_shareable()
    result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
    client_task = ClientTask(Client("site-1", "token"), Task("train", result))
    client_task.result = result
    late_accepted = []

    def pause():
        entered.set()
        release.wait()

    def accept(*args):
        if pause_at == "accept":
            pause()
        return True

    def event(event_type, ctx):
        if (pause_at == "before_contribution" and event_type == AppEventType.BEFORE_CONTRIBUTION_ACCEPT) or (
            pause_at == "after_contribution" and event_type == AppEventType.AFTER_CONTRIBUTION_ACCEPT
        ):
            pause()

    controller.aggregator.accept.side_effect = accept
    engine.fire_event.side_effect = event

    with ThreadGroup(release, broadcast_release) as workers:

        def broadcast(**kwargs):
            workers.start(controller._process_train_result, client_task, fl_ctx)
            assert entered.wait(5), "acceptance did not reach the blocked operation"
            if exit_path == "abort_in_broadcast":
                broadcast_release.wait()
            elif exit_path == "exception":
                raise RuntimeError("broadcast failed")

        def run():
            try:
                controller.control_flow(signal, fl_ctx)
            finally:
                done.set()

        def stop():
            controller.stop_controller(fl_ctx)
            stopped.set()

        def late():
            late_accepted.append(controller._accept_train_result("site-2", result, fl_ctx, is_unknown_task=True))
            late_done.set()

        monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
        workers.start(run)
        assert entered.wait(5), "acceptance never started"
        if exit_path in ("abort_in_aggregation", "stop"):
            assert lock.blocked.wait(5), "aggregation did not wait for the active acceptance"
        if exit_path.startswith("abort"):
            signal.trigger(True)
            broadcast_release.set()
        elif exit_path == "stop":
            workers.start(stop)
            assert stopped.wait(5), "stop waited for the stalled acceptance"

        assert done.wait(5), "workflow exit waited for the stalled acceptance"
        assert not release.is_set(), "test released acceptance before observing workflow exit"
        controller.aggregator.aggregate.assert_not_called()
        controller.persistor.save.assert_not_called()
        workers.start(late)
        assert late_done.wait(5), "a closed-round result waited for the stalled acceptance"
        assert late_accepted == [False]

    assert panic.call_count == (1 if exit_path == "exception" else 0)
    if pause_at == "before_contribution":
        controller.aggregator.accept.assert_not_called()


@pytest.mark.parametrize("controller_type", [ScatterAndGather, ScatterAndGatherScaffold])
@pytest.mark.parametrize("timed_out", [False, True])
def test_lazy_aggregation_requires_completed_acceptance(monkeypatch, controller_type, timed_out):
    from nvflare.app_common.aggregators import lazy as lazy_module

    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = [Client("site-1", "token-1"), Client("site-2", "token-2")]
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    scaffold = controller_type is ScatterAndGatherScaffold
    kinds = (
        {AppConstants.MODEL_WEIGHTS: DataKind.WEIGHTS, AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DataKind.WEIGHT_DIFF}
        if scaffold
        else DataKind.WEIGHTS
    )
    underlying = InTimeAccumulateWeightedAggregator(expected_data_kind=kinds)
    underlying.handle_event(EventType.START_RUN, fl_ctx)
    lazy = LazyAggregator("underlying")
    lazy.aggregator = underlying
    persistor = Mock(spec=LearnablePersistor)
    persistor.load.return_value = make_model_learnable({"w": np.zeros(1)}, {})
    components = {"aggregator": lazy, "persistor": persistor, "shareable_generator": FullModelShareableGenerator()}
    engine.get_component.side_effect = components.get
    controller = controller_type(min_clients=1, num_rounds=2, persistor_id="persistor", snapshot_every_n_rounds=0)
    controller._memory_gc_rounds = 0
    controller.initialize(fl_ctx)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    first_done, blocked, release, late_done = Event(), Event(), Event(), Event()
    original_accept = underlying.accept
    worker_errors, saved = [], []
    persistor.save.side_effect = lambda model, ctx: saved.append(model[ModelLearnableKey.WEIGHTS]["w"].copy())

    def accept(result, ctx):
        site = result.get_peer_prop(ReservedKey.IDENTITY_NAME, "?")
        round_number = result.get_cookie(AppConstants.CONTRIBUTION_ROUND)
        late = site == "site-2" and round_number == 0
        if late:
            blocked.set()
            release.wait()
        try:
            return original_accept(result, ctx)
        except BaseException as error:
            worker_errors.append(error)
            raise
        finally:
            if site == "site-1" and round_number == 0:
                first_done.set()
            if late:
                late_done.set()

    waits = []

    def wait(**kwargs):
        waits.append(kwargs)
        if len(waits) == 1:
            assert blocked.is_set() and not late_done.is_set(), "timeout requires an in-flight queued acceptance"
            if timed_out:
                return WaiterRC.TIMEOUT
            release.set()
        assert kwargs["waiter"].wait(5), "queued contribution acceptance did not finish"
        return WaiterRC.IS_SET

    def contribution(site, round_number, value):
        dxo = DXO(DataKind.WEIGHTS, {"w": np.array([value])})
        if scaffold:
            dxo = DXO(
                DataKind.COLLECTION,
                {
                    AppConstants.MODEL_WEIGHTS: dxo,
                    AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DXO(DataKind.WEIGHT_DIFF, {"w": np.zeros(1)}),
                },
            )
        result = dxo.to_shareable()
        result.set_peer_props({ReservedKey.IDENTITY_NAME: site})
        result.add_cookie(AppConstants.CONTRIBUTION_ROUND, round_number)
        return result

    def broadcast(**kwargs):
        round_number = controller._current_round
        assert controller._accept_train_result(
            "site-1", contribution("site-1", round_number, 1.0 if round_number == 0 else 5.0), fl_ctx
        )
        assert first_done.wait(5), "first queued contribution was not accepted"
        assert controller._accept_train_result(
            "site-2", contribution("site-2", round_number, 3.0 if round_number == 0 else 5.0), fl_ctx
        )
        assert blocked.wait(5), "late queued contribution did not enter acceptance"

    def event(event_type, ctx):
        if event_type == AppEventType.AFTER_AGGREGATION and controller._current_round == 0:
            release.set()
            assert late_done.wait(5), "late queued contribution did not finish"

    monkeypatch.setattr(underlying, "accept", accept)
    monkeypatch.setattr(lazy_module, "conditional_wait", wait)
    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    engine.fire_event.side_effect = event

    with ThreadGroup(release) as workers:
        workers.start(lazy._do_accept)
        try:
            controller.control_flow(Signal(), fl_ctx)
        finally:
            lazy.run_ended = True

    assert not worker_errors
    if timed_out:
        assert panic.call_count == 1, f"acceptance timeout completed the job and persisted {saved}"
        assert "TimeoutError" in panic.call_args.args[0]
        persistor.save.assert_not_called()
        assert controller._current_round == 0
        assert lazy.aggregating
    else:
        panic.assert_not_called()
        np.testing.assert_allclose(np.array(saved).reshape(2), [2.0, 5.0])
        assert controller._current_round == 2
        assert not lazy.aggregating


@pytest.mark.parametrize("aggregator_kind", ["intime", "custom", "kmeans"])
@pytest.mark.parametrize(
    "late_event", [AppEventType.BEFORE_AGGREGATION, AppEventType.AFTER_AGGREGATION, AppEventType.ROUND_DONE]
)
def test_late_result_after_aggregation_does_not_contaminate_next_round(monkeypatch, aggregator_kind, late_event):
    clients = [Client(f"site-{i}", f"token-{i}") for i in range(1, 3)]
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = clients
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    engine.new_context.side_effect = lambda: fl_ctx
    weight_key = "w"
    if aggregator_kind == "intime":
        aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHTS)
    elif aggregator_kind == "custom":
        aggregator = _MeanAggregator()
    else:
        from nvflare.app_opt.sklearn.kmeans_assembler import KMeansAssembler

        aggregator = CollectAndAssembleAggregator("assembler")
        aggregator.assembler = KMeansAssembler()
        weight_key = "center"
    aggregator.handle_event(EventType.START_RUN, fl_ctx)
    persistor = Mock(spec=LearnablePersistor)
    persistor.load.return_value = make_model_learnable({weight_key: np.zeros(1)}, {})
    components = {
        "aggregator": aggregator,
        "persistor": persistor,
        "shareable_generator": FullModelShareableGenerator(),
    }
    engine.get_component.side_effect = components.get
    controller = ScatterAndGather(
        min_clients=1,
        num_rounds=2,
        wait_time_after_min_received=0,
        persistor_id="persistor",
        snapshot_every_n_rounds=0,
        memory_gc_rounds=0,
    )
    comm = WFCommServer()
    comm._engine = engine
    controller.set_communicator(comm)
    controller.initialize(fl_ctx)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    accepted, late_submission, saved_weights = [], [], []
    persistor.save.side_effect = lambda model, ctx: saved_weights.append(
        model[ModelLearnableKey.WEIGHTS][weight_key].copy()
    )

    def submit(client, assignment, value):
        task_name, task_id, task_data = assignment
        data = {weight_key: np.array([value])}
        if aggregator_kind == "kmeans":
            data = {"center": np.array([[value]]), "count": np.ones(1)}
        result = DXO(DataKind.WEIGHTS, data).to_shareable()
        result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
        result.set_cookie_jar(dict(task_data.get_cookie_jar()))
        fl_ctx.set_peer_context(FLContextManager(engine, client.name, "job", {}, {}).new_context())
        comm.process_submission(client, task_name, task_id, result, fl_ctx)
        accepted.append(fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED))

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, **kwargs):
        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        assignments = [comm.process_task_request(client, fl_ctx) for client in clients]
        if controller._current_round == 0:
            submit(clients[0], assignments[0], 1.0)
            late_submission.append((clients[1], assignments[1], 3.0))
        else:
            for client, assignment in zip(clients, assignments):
                submit(client, assignment, 5.0)
        comm.check_tasks()
        assert task.completion_status == TaskCompletionStatus.OK

    def after_aggregation(event_type, ctx):
        if event_type == late_event and controller._current_round == 0:
            submit(*late_submission.pop())

    engine.fire_event.side_effect = after_aggregation
    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    np.testing.assert_allclose(np.array(saved_weights).reshape(2), [1.0, 5.0])
    assert accepted == [True, False, True, True]
    if aggregator_kind == "intime":
        stats = fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
        assert stats[AggregationStatsKey.CONTRIBUTORS] == ["site-1", "site-2"]
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 2
    assert controller._phase == AppConstants.PHASE_FINISHED
    assert controller._current_round == 2


@pytest.mark.parametrize("pause_at", ["accept", "after_contribution"])
def test_aggregation_waits_for_in_flight_result_callback(monkeypatch, pause_at):
    engine = Mock(spec=ServerEngineSpec)
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    controller = ScatterAndGather()
    controller._phase = AppConstants.PHASE_TRAIN
    controller._current_round = 0
    aggregator = _MeanAggregator()
    controller.aggregator = aggregator
    lock = ObservedLock(RLock())
    monkeypatch.setattr(controller, "_train_result_lock", lock)
    entered, release = Event(), Event()
    original_accept = aggregator.accept

    def accept(result, ctx):
        if pause_at == "accept":
            entered.set()
            release.wait()
        return original_accept(result, ctx)

    def event(event_type, ctx):
        if pause_at == "after_contribution" and event_type == AppEventType.AFTER_CONTRIBUTION_ACCEPT:
            entered.set()
            release.wait()

    monkeypatch.setattr(aggregator, "accept", accept)
    engine.fire_event.side_effect = event
    task = Task(name="train", data=DXO(DataKind.WEIGHTS, {"w": np.zeros(1)}).to_shareable())
    client_task = ClientTask(Client("site-1", "token"), task)
    result = DXO(DataKind.WEIGHTS, {"w": np.array([5.0])}).to_shareable()
    result.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
    result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
    client_task.result = result
    aggregated = []

    with ThreadGroup(release) as workers:
        workers.start(controller._process_train_result, client_task, fl_ctx)
        assert entered.wait(5), "result callback did not reach the gated operation"
        worker = workers.start(lambda: aggregated.append(controller._aggregate_train_results(fl_ctx)))
        assert lock.blocked.wait(5), "aggregation did not wait for the result callback"
        assert not aggregated
        release.set()
        join_thread(worker)

    np.testing.assert_allclose(from_shareable(aggregated[0]).data["w"], [5.0])
    assert client_task.result is None
    assert controller._accept_train_result("site-1", result, fl_ctx, is_unknown_task=True) is False
    assert not aggregator.results


@pytest.mark.parametrize("result_round", [0, 2, None, "1"])
@pytest.mark.parametrize("unknown", [False, True])
def test_open_round_leaves_round_policy_to_the_aggregator(result_round, unknown):
    engine = Mock(spec=ServerEngineSpec)
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    controller = ScatterAndGather()
    controller._phase = AppConstants.PHASE_TRAIN
    controller._current_round = 1
    controller.aggregator = Mock(spec=Aggregator)
    controller.aggregator.accept.return_value = True
    result = DXO(DataKind.WEIGHTS, {"w": np.ones(1)}).to_shareable()
    result.add_cookie(AppConstants.CONTRIBUTION_ROUND, result_round)

    assert controller._accept_train_result("site-1", result, fl_ctx, is_unknown_task=unknown)
    controller.aggregator.accept.assert_called_once_with(result, fl_ctx)
    assert controller._current_num_rejected == 0

    builtin = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHTS)
    builtin.handle_event(EventType.START_RUN, fl_ctx)
    controller.aggregator = builtin
    assert not controller._accept_train_result("site-1", result, fl_ctx, is_unknown_task=unknown)
    assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is False


@pytest.mark.parametrize("controller_type", [ScatterAndGather, ScatterAndGatherScaffold])
@pytest.mark.parametrize("result_round", [None, 0])
@pytest.mark.parametrize("unknown", [False, True])
def test_no_result_is_accepted_before_first_round_is_assigned(controller_type, result_round, unknown):
    engine = Mock(spec=ServerEngineSpec)
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    controller = controller_type()
    controller._phase = AppConstants.PHASE_TRAIN
    controller.aggregator = Mock(spec=Aggregator)
    result = DXO(DataKind.WEIGHTS, {"w": np.ones(1)}).to_shareable()
    if result_round is not None:
        result.add_cookie(AppConstants.CONTRIBUTION_ROUND, result_round)

    assert controller._current_round is None
    assert not controller._accept_train_result("site-1", result, fl_ctx, is_unknown_task=unknown)
    controller.aggregator.accept.assert_not_called()
    assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is False


@pytest.mark.parametrize("controller_type", [ScatterAndGather, ScatterAndGatherScaffold])
@pytest.mark.parametrize("restored_round", [None, 1])
def test_stale_result_at_training_start_does_not_displace_first_round_result(
    monkeypatch, controller_type, restored_round
):
    scaffold = controller_type is ScatterAndGatherScaffold
    client = Client("site-1", "token")
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = [client]
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    expected_data_kind = DataKind.WEIGHTS
    if scaffold:
        expected_data_kind = {
            AppConstants.MODEL_WEIGHTS: DataKind.WEIGHTS,
            AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DataKind.WEIGHT_DIFF,
        }
    aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=expected_data_kind)
    aggregator.handle_event(EventType.START_RUN, fl_ctx)
    persistor = Mock(spec=LearnablePersistor)
    persistor.load.return_value = make_model_learnable({"w": np.zeros(1)}, {})
    components = {
        "aggregator": aggregator,
        "persistor": persistor,
        "shareable_generator": FullModelShareableGenerator(),
    }
    engine.get_component.side_effect = components.get
    controller = controller_type(min_clients=1, num_rounds=1, persistor_id="persistor", snapshot_every_n_rounds=0)
    controller._memory_gc_rounds = 0
    controller.initialize(fl_ctx)
    if restored_round is not None:
        restored_state = {
            "current_round": restored_round,
            "start_round": 0,
            "num_rounds": restored_round + 1,
            "global_weights": controller._global_weights,
        }
        controller.restore(restored_state, fl_ctx)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    saved, stale_delivered = [], []
    persistor.save.side_effect = lambda model, ctx: saved.append(model[ModelLearnableKey.WEIGHTS]["w"].copy())

    def contribution(value, round_number):
        dxo = DXO(DataKind.WEIGHTS, {"w": np.array([value])})
        if scaffold:
            ctrl_diff = DXO(DataKind.WEIGHT_DIFF, {"w": np.zeros(1)})
            dxo = DXO(
                DataKind.COLLECTION,
                {AppConstants.MODEL_WEIGHTS: dxo, AlgorithmConstants.SCAFFOLD_CTRL_DIFF: ctrl_diff},
            )
        result = dxo.to_shareable()
        result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
        if round_number is not None:
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, round_number)
        return result

    def event(event_type, ctx):
        if event_type == AppEventType.TRAINING_STARTED:
            stale = contribution(3.0, restored_round)
            controller.process_result_of_unknown_task(client, "train", "stale-task", stale, ctx)
            stale_delivered.append(ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED))

    def broadcast(**kwargs):
        assert controller._accept_train_result(client.name, contribution(5.0, controller._current_round), fl_ctx)

    engine.fire_event.side_effect = event
    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert stale_delivered == [False]
    np.testing.assert_allclose(np.array(saved).reshape(1), [5.0])


def test_closed_round_stays_closed_until_next_round_opens():
    engine = Mock(spec=ServerEngineSpec)
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    controller = ScatterAndGather()
    controller._phase = AppConstants.PHASE_TRAIN
    controller._current_round = 0
    controller.aggregator = Mock(spec=Aggregator)
    controller._aggregate_train_results(fl_ctx)
    controller._current_round = 1
    result = DXO(DataKind.WEIGHTS, {"w": np.ones(1)}).to_shareable()
    result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 1)

    assert not controller._accept_train_result("site-1", result, fl_ctx, is_unknown_task=True)
    controller.aggregator.accept.assert_not_called()
    controller._open_round()
    controller.aggregator.accept.return_value = True
    assert controller._accept_train_result("site-1", result, fl_ctx, is_unknown_task=True)


@pytest.mark.parametrize("outcome", ["abort", "exception"])
@pytest.mark.parametrize("controller_type", [ScatterAndGather, ScatterAndGatherScaffold])
def test_control_flow_failure_closes_result_acceptance(monkeypatch, outcome, controller_type):
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = [Client("site-1", "token")]
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    controller = controller_type(min_clients=1, num_rounds=1)
    controller._engine = engine
    controller._global_weights = make_model_learnable({"w": np.zeros(1)}, {})
    controller._global_ctrl_weights = {"w": np.zeros(1)}
    controller.shareable_gen = FullModelShareableGenerator()
    controller.aggregator = Mock(spec=Aggregator)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    signal = Signal()

    def broadcast(**kwargs):
        if outcome == "abort":
            signal.trigger(True)
        else:
            raise RuntimeError("delivery failed")

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(signal, fl_ctx)

    assert panic.call_count == (1 if outcome == "exception" else 0)
    controller.aggregator.aggregate.assert_not_called()
    result = DXO(DataKind.WEIGHTS, {"w": np.ones(1)}).to_shareable()
    result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
    assert not controller._accept_train_result("site-1", result, fl_ctx, is_unknown_task=True)
    controller.aggregator.accept.assert_not_called()


@pytest.mark.parametrize("controller_type", [ScatterAndGather, ScatterAndGatherScaffold])
def test_simulator_aborts_training_when_untimed_quorum_is_unreachable(monkeypatch, controller_type):
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = [Client("site-1", "token-1"), Client("site-2", "token-2")]
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    fl_ctx.set_prop(FLContextKey.SIMULATE_MODE, True)
    controller = controller_type(min_clients=2, num_rounds=1, train_timeout=0)
    controller._engine = engine
    controller._global_weights = make_model_learnable({"w": np.zeros(1)}, {})
    if controller_type is ScatterAndGatherScaffold:
        controller._global_ctrl_weights = {"w": np.zeros(1)}
    controller.persistor = Mock()
    controller.shareable_gen = FullModelShareableGenerator()
    controller.aggregator = Mock(spec=Aggregator)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)

    def broadcast(task, **kwargs):
        task.completion_status = TaskCompletionStatus.CLIENT_DEAD

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_called_once_with("Aborting job: response minimum unreachable for train", fl_ctx)
    controller.aggregator.aggregate.assert_not_called()

    controller.persistor.save.assert_not_called()


@pytest.mark.parametrize("return_code", [ReturnCode.OK, ReturnCode.EXECUTION_EXCEPTION])
@pytest.mark.parametrize("unknown", [False, True])
def test_closed_round_ignores_results_and_errors(monkeypatch, return_code, unknown):
    engine = Mock(spec=ServerEngineSpec)
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    controller = ScatterAndGather(ignore_result_error=False)
    controller._phase = AppConstants.PHASE_TRAIN
    controller._current_round = 0
    controller.aggregator = Mock(spec=Aggregator)
    controller._aggregate_train_results(fl_ctx)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    result = DXO(DataKind.WEIGHTS, {"w": np.ones(1)}).to_shareable()
    result.set_return_code(return_code)
    result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)

    assert not controller._accept_train_result("site-1", result, fl_ctx, is_unknown_task=unknown)
    controller.aggregator.accept.assert_not_called()
    panic.assert_not_called()
    assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is False


def test_scaffold_closes_round_before_aggregation(monkeypatch):
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = [Client("site-1", "token-1"), Client("site-2", "token-2")]
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    persistor = Mock(spec=LearnablePersistor)
    persistor.load.return_value = make_model_learnable({"w": np.zeros(1)}, {})
    aggregator = InTimeAccumulateWeightedAggregator(
        expected_data_kind={
            AppConstants.MODEL_WEIGHTS: DataKind.WEIGHTS,
            AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DataKind.WEIGHT_DIFF,
        }
    )
    aggregator.handle_event(EventType.START_RUN, fl_ctx)
    accept = Mock(wraps=aggregator.accept)
    monkeypatch.setattr(aggregator, "accept", accept)
    components = {
        "aggregator": aggregator,
        "persistor": persistor,
        "shareable_generator": FullModelShareableGenerator(),
    }
    engine.get_component.side_effect = components.get
    controller = ScatterAndGatherScaffold(
        min_clients=1, num_rounds=2, persistor_id="persistor", snapshot_every_n_rounds=0
    )
    controller.initialize(fl_ctx)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    late_accepted, saved = [], []
    persistor.save.side_effect = lambda model, ctx: saved.append(model[ModelLearnableKey.WEIGHTS]["w"].copy())

    def contribution(site, round_number, value):
        result = DXO(
            DataKind.COLLECTION,
            {
                AppConstants.MODEL_WEIGHTS: DXO(DataKind.WEIGHTS, {"w": np.array([value])}),
                AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DXO(DataKind.WEIGHT_DIFF, {"w": np.zeros(1)}),
            },
        ).to_shareable()
        result.set_peer_props({ReservedKey.IDENTITY_NAME: site})
        result.add_cookie(AppConstants.CONTRIBUTION_ROUND, round_number)
        return result

    def broadcast(**kwargs):
        round_number = controller._current_round
        assert controller._accept_train_result(
            "site-1", contribution("site-1", round_number, 1.0 if round_number == 0 else 5.0), fl_ctx
        )
        if round_number == 1:
            assert controller._accept_train_result("site-2", contribution("site-2", 1, 5.0), fl_ctx)

    def event(event_type, ctx):
        if event_type == AppEventType.BEFORE_AGGREGATION and controller._current_round == 0:
            late_accepted.append(
                controller._accept_train_result("site-2", contribution("site-2", 0, 3.0), ctx, is_unknown_task=True)
            )

    engine.fire_event.side_effect = event
    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert late_accepted == [False]
    assert accept.call_count == 3
    np.testing.assert_allclose(np.array(saved).reshape(2), [1.0, 5.0])
    assert controller._phase == AppConstants.PHASE_FINISHED


def test_scaffold_resets_rejected_results_and_failed_clients_each_round(monkeypatch):
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = [Client("site-1", "token-1"), Client("site-2", "token-2")]
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    persistor = Mock(spec=LearnablePersistor)
    persistor.load.return_value = make_model_learnable({"w": np.zeros(1)}, {})
    aggregator = InTimeAccumulateWeightedAggregator(
        expected_data_kind={
            AppConstants.MODEL_WEIGHTS: DataKind.WEIGHTS,
            AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DataKind.WEIGHT_DIFF,
        }
    )
    aggregator.handle_event(EventType.START_RUN, fl_ctx)
    components = {
        "aggregator": aggregator,
        "persistor": persistor,
        "shareable_generator": FullModelShareableGenerator(),
    }
    engine.get_component.side_effect = components.get
    controller = ScatterAndGatherScaffold(
        min_clients=1, num_rounds=2, persistor_id="persistor", snapshot_every_n_rounds=0
    )
    controller.initialize(fl_ctx)
    controller._current_num_targets = 2
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    rejected, failed = [], []

    def broadcast(**kwargs):
        current = controller._current_round
        if current == 0:
            error = DXO(DataKind.WEIGHTS, {"w": np.ones(1)}).to_shareable()
            error.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
            assert not controller._accept_train_result("site-2", error, fl_ctx)
        result = DXO(
            DataKind.COLLECTION,
            {
                AppConstants.MODEL_WEIGHTS: DXO(DataKind.WEIGHTS, {"w": np.ones(1)}),
                AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DXO(DataKind.WEIGHT_DIFF, {"w": np.zeros(1)}),
            },
        ).to_shareable()
        result.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
        result.add_cookie(AppConstants.CONTRIBUTION_ROUND, current)
        assert controller._accept_train_result("site-1", result, fl_ctx)

    def event(event_type, ctx):
        if event_type == AppEventType.BEFORE_AGGREGATION:
            rejected.append(ctx.get_prop(AppConstants.NUM_REJECTED_RESULTS))
            failed.append(set(controller._current_failed_clients))

    engine.fire_event.side_effect = event
    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert rejected == [1, 0]
    assert failed == [{"site-2"}, set()]
    assert controller._current_num_targets == 2
    assert persistor.save.call_count == 2


def test_shape_rejection_keeps_broadcast_open_for_later_valid_result(monkeypatch):
    clients = [Client(f"site-{i}", f"token-{i}") for i in range(1, 4)]
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = clients
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    engine.new_context.side_effect = lambda: fl_ctx
    aggregator = InTimeAccumulateWeightedAggregator()
    aggregator.handle_event(EventType.START_RUN, fl_ctx)
    persistor = Mock(spec=LearnablePersistor)
    persistor.load.return_value = make_model_learnable({"early": np.zeros(2), "w": np.zeros(2)}, {})
    components = {
        "aggregator": aggregator,
        "persistor": persistor,
        "shareable_generator": FullModelShareableGenerator(),
    }
    engine.get_component.side_effect = components.get
    controller = ScatterAndGather(
        min_clients=3, num_rounds=1, persistor_id="persistor", snapshot_every_n_rounds=0, memory_gc_rounds=0
    )
    comm = WFCommServer()
    comm._engine = engine
    controller.set_communicator(comm)
    controller.initialize(fl_ctx)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    accepted, statuses, tasks = [], [], []

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, **kwargs):
        tasks.append(task)
        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        assignments = [comm.process_task_request(client, fl_ctx) for client in clients]
        contributions = [
            ({"early": np.array([2.0, 4.0]), "w": np.array([1.0, 2.0])}, 1),
            ({"early": np.array([100.0, 200.0]), "w": np.array([10.0])}, 4),
            ({"early": np.array([6.0, 8.0]), "w": np.array([5.0, 6.0])}, 3),
        ]
        for client, (task_name, task_id, task_data), (data, steps) in zip(clients, assignments, contributions):
            result = DXO(DataKind.WEIGHT_DIFF, data, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: steps}).to_shareable()
            result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
            result.set_cookie_jar(dict(task_data.get_cookie_jar()))
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            comm.process_submission(client, task_name, task_id, result, fl_ctx)
            accepted.append(fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED))
            statuses.append(task.completion_status)
        comm.check_tasks()

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert accepted == [True, False, True]
    assert statuses == [None, None, None]
    assert tasks[0].completion_status == TaskCompletionStatus.OK
    stats = fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
    assert stats[AggregationStatsKey.CONTRIBUTORS] == ["site-1", "site-3"]
    assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 2
    persistor.save.assert_called_once()
    saved_weights = persistor.save.call_args.args[0][ModelLearnableKey.WEIGHTS]
    np.testing.assert_allclose(saved_weights["early"], [5.0, 7.0])
    np.testing.assert_allclose(saved_weights["w"], [4.0, 5.0])
    assert controller._current_round == 1


def _setup_sag_controller(
    monkeypatch,
    expected_data_kind=DataKind.WEIGHT_DIFF,
    num_rounds=1,
    ignore_result_error=False,
    min_clients=2,
    **options,
):
    clients = [Client(f"site-{i}", f"token-{i}") for i in range(1, 3)]
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = clients
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    engine.new_context.side_effect = lambda: fl_ctx
    aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=expected_data_kind)
    aggregator.handle_event(EventType.START_RUN, fl_ctx)
    persistor = Mock(spec=LearnablePersistor)
    persistor.load.return_value = make_model_learnable({"w": np.array([10.0, 20.0])}, {})
    components = {
        "aggregator": aggregator,
        "persistor": persistor,
        "shareable_generator": FullModelShareableGenerator(),
    }
    engine.get_component.side_effect = components.get
    controller = ScatterAndGather(
        min_clients=min_clients,
        num_rounds=num_rounds,
        persistor_id="persistor",
        persist_every_n_rounds=1,
        snapshot_every_n_rounds=0,
        memory_gc_rounds=0,
        ignore_result_error=ignore_result_error,
        **options,
    )
    comm = WFCommServer()
    comm._engine = engine
    controller.set_communicator(comm)
    controller.initialize(fl_ctx)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    return clients, fl_ctx, aggregator, persistor, controller, comm, panic


@pytest.mark.parametrize("data_kind", [DataKind.WEIGHTS, DataKind.WEIGHT_DIFF])
def test_multi_round_sag_with_zero_step_round(monkeypatch, data_kind):
    clients, fl_ctx, _, persistor, controller, comm, panic = _setup_sag_controller(
        monkeypatch, expected_data_kind=data_kind, num_rounds=3
    )
    saved_rounds = []

    def record_save(learnable, ctx):
        saved_rounds.append(
            (
                copy.deepcopy(learnable[ModelLearnableKey.WEIGHTS]),
                dict(ctx.get_prop(AppConstants.AGGREGATION_STATS)),
            )
        )

    persistor.save.side_effect = record_save

    round_inputs = [
        [(np.array([2.0, 4.0]), 5), (np.array([99.0, 99.0]), 0)],
        [(np.array([50.0, 60.0]), 0), (np.array([70.0, 80.0]), 0)],
        [(np.array([4.0, 8.0]), 3), (np.array([8.0, 12.0]), 1)],
    ]

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, **kwargs):
        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        assignments = [comm.process_task_request(client, fl_ctx) for client in clients]
        round_idx = controller._current_round
        for client, (task_name, task_id, task_data), (values, steps) in zip(
            clients, assignments, round_inputs[round_idx]
        ):
            result = DXO(data_kind, {"w": values}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: steps}).to_shareable()
            result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
            result.set_cookie_jar(dict(task_data.get_cookie_jar()))
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, round_idx)
            comm.process_submission(client, task_name, task_id, result, fl_ctx)
        comm.check_tasks()

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    log_warning = Mock(wraps=controller.log_warning)
    monkeypatch.setattr(controller, "log_warning", log_warning)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert controller._current_round == 3
    assert len(saved_rounds) == 3
    all_zero_warnings = [
        call.args[1]
        for call in log_warning.call_args_list
        if "skipped the model update because all accepted replies had zero weight" in call.args[1]
    ]
    assert all_zero_warnings == [
        "Round 1 skipped the model update because all accepted replies had zero weight. Keeping the current global model."
    ]

    if data_kind == DataKind.WEIGHTS:
        expected_weights = [
            np.array([2.0, 4.0]),
            np.array([2.0, 4.0]),
            np.array([5.0, 9.0]),
        ]
    else:
        expected_weights = [
            np.array([12.0, 24.0]),
            np.array([12.0, 24.0]),
            np.array([17.0, 33.0]),
        ]

    expected_accepted = [1, 0, 2]
    for round_idx, (weights, stats) in enumerate(saved_rounds):
        np.testing.assert_allclose(weights["w"], expected_weights[round_idx])
        assert stats[AggregationStatsKey.ROUND] == round_idx
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == expected_accepted[round_idx]


@pytest.mark.parametrize(
    "rejection_source",
    ["tolerated_error", "non_dxo", "wrong_data_kind", "wrong_round"],
)
def test_mixed_rejected_and_zero_step_round_preserves_model(monkeypatch, rejection_source):
    clients, fl_ctx, aggregator, persistor, controller, comm, panic = _setup_sag_controller(
        monkeypatch, expected_data_kind=DataKind.WEIGHT_DIFF, num_rounds=1, ignore_result_error=True
    )
    saved = []
    persistor.save.side_effect = lambda learnable, ctx: saved.append(
        copy.deepcopy(learnable[ModelLearnableKey.WEIGHTS])
    )

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, **kwargs):
        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        assignments = [comm.process_task_request(client, fl_ctx) for client in clients]

        for idx, (client, (task_name, task_id, task_data)) in enumerate(zip(clients, assignments)):
            if idx == 0:
                if rejection_source == "tolerated_error":
                    result = Shareable()
                    result.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
                elif rejection_source == "non_dxo":
                    result = Shareable()
                elif rejection_source == "wrong_data_kind":
                    result = DXO(
                        DataKind.METRICS, {"w": np.array([1.0, 2.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}
                    ).to_shareable()
                else:
                    result = DXO(
                        DataKind.WEIGHT_DIFF, {"w": np.array([1.0, 2.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1}
                    ).to_shareable()
            else:
                result = DXO(
                    DataKind.WEIGHT_DIFF, {"w": np.array([1.0, 2.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}
                ).to_shareable()

            result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
            result.set_cookie_jar(dict(task_data.get_cookie_jar()))
            contrib_round = 99 if idx == 0 and rejection_source == "wrong_round" else 0
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, contrib_round)
            comm.process_submission(client, task_name, task_id, result, fl_ctx)
        comm.check_tasks()

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert len(saved) == 1
    np.testing.assert_allclose(saved[0]["w"], [10.0, 20.0])


def test_late_reply_from_retired_task_does_not_fail_all_zero_round(monkeypatch):
    clients, fl_ctx, _, persistor, controller, comm, panic = _setup_sag_controller(
        monkeypatch, expected_data_kind=DataKind.WEIGHT_DIFF, num_rounds=2
    )
    controller._min_clients = 1
    saved_rounds = []

    def record_save(learnable, ctx):
        saved_rounds.append(copy.deepcopy(learnable[ModelLearnableKey.WEIGHTS]))

    persistor.save.side_effect = record_save
    retired_assignment = None

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, **kwargs):
        nonlocal retired_assignment
        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        assignments = [comm.process_task_request(client, fl_ctx) for client in clients]
        round_idx = controller._current_round
        if round_idx == 0:
            task_name, task_id, task_data = assignments[0]
            result = DXO(
                DataKind.WEIGHT_DIFF, {"w": np.array([2.0, 4.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}
            ).to_shareable()
            result.set_peer_props({ReservedKey.IDENTITY_NAME: clients[0].name})
            result.set_cookie_jar(dict(task_data.get_cookie_jar()))
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            comm.process_submission(clients[0], task_name, task_id, result, fl_ctx)
            retired_assignment = assignments[1]
            comm.check_tasks()
            return

        late_name, late_id, late_data = retired_assignment
        late_result = DXO(
            DataKind.WEIGHT_DIFF, {"w": np.array([99.0, 99.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 3}
        ).to_shareable()
        late_result.set_peer_props({ReservedKey.IDENTITY_NAME: clients[1].name})
        late_result.set_cookie_jar(dict(late_data.get_cookie_jar()))
        late_result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
        controller.process_result_of_unknown_task(clients[1], late_name, late_id, late_result, fl_ctx)

        for client, (task_name, task_id, task_data) in zip(clients, assignments):
            result = DXO(
                DataKind.WEIGHT_DIFF, {"w": np.array([50.0, 60.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}
            ).to_shareable()
            result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
            result.set_cookie_jar(dict(task_data.get_cookie_jar()))
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, round_idx)
            comm.process_submission(client, task_name, task_id, result, fl_ctx)
        comm.check_tasks()

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert controller._current_round == 2
    assert len(saved_rounds) == 2
    np.testing.assert_allclose(saved_rounds[0]["w"], [12.0, 24.0])
    np.testing.assert_allclose(saved_rounds[1]["w"], [12.0, 24.0])


def test_all_error_round_with_ignore_result_error_keeps_model(monkeypatch):
    clients, fl_ctx, _, persistor, controller, comm, panic = _setup_sag_controller(
        monkeypatch, expected_data_kind=DataKind.WEIGHT_DIFF, num_rounds=1, ignore_result_error=True
    )
    saved_rounds = []

    def record_save(learnable, ctx):
        saved_rounds.append(copy.deepcopy(learnable[ModelLearnableKey.WEIGHTS]))

    persistor.save.side_effect = record_save

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, **kwargs):
        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        assignments = [comm.process_task_request(client, fl_ctx) for client in clients]
        for client, (task_name, task_id, task_data) in zip(clients, assignments):
            result = Shareable()
            result.set_return_code(ReturnCode.EXECUTION_EXCEPTION)
            result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
            result.set_cookie_jar(dict(task_data.get_cookie_jar()))
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            comm.process_submission(client, task_name, task_id, result, fl_ctx)
        comm.check_tasks()

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert controller._current_round == 1
    assert len(saved_rounds) == 1
    np.testing.assert_allclose(saved_rounds[0]["w"], [10.0, 20.0])


def test_all_zero_round_preserves_metadata_with_full_model_shareable_generator(monkeypatch):
    clients, fl_ctx, _, persistor, controller, comm, panic = _setup_sag_controller(
        monkeypatch, expected_data_kind=DataKind.WEIGHT_DIFF, num_rounds=1
    )
    controller._global_weights = make_model_learnable({"w": np.array([10.0, 20.0])}, {"custom_meta": "keep-me"})
    saved = []
    persistor.save.side_effect = lambda learnable, ctx: saved.append(copy.deepcopy(learnable))

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, **kwargs):
        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        assignments = [comm.process_task_request(client, fl_ctx) for client in clients]
        for client, (task_name, task_id, task_data) in zip(clients, assignments):
            result = DXO(
                DataKind.WEIGHT_DIFF, {"w": np.array([1.0, 2.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}
            ).to_shareable()
            result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
            result.set_cookie_jar(dict(task_data.get_cookie_jar()))
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            comm.process_submission(client, task_name, task_id, result, fl_ctx)
        comm.check_tasks()

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert len(saved) == 1
    np.testing.assert_allclose(saved[0][ModelLearnableKey.WEIGHTS]["w"], [10.0, 20.0])
    assert saved[0][ModelLearnableKey.META] == {"custom_meta": "keep-me"}


def test_all_zero_round_bypasses_fedopt_shareable_generator(monkeypatch):
    torch = pytest.importorskip("torch")
    from nvflare.app_opt.pt.fedopt import PTFedOptModelShareableGenerator

    clients = [Client(f"site-{i}", f"token-{i}") for i in range(1, 3)]
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = clients
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    engine.new_context.side_effect = lambda: fl_ctx
    aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHT_DIFF)
    aggregator.handle_event(EventType.START_RUN, fl_ctx)

    model = torch.nn.BatchNorm1d(2)
    initial_state = {
        "weight": np.array([1.0, 1.0], dtype=np.float32),
        "bias": np.array([0.0, 0.0], dtype=np.float32),
        "running_mean": np.array([4.0, 6.0], dtype=np.float32),
        "running_var": np.array([1.0, 1.0], dtype=np.float32),
        "num_batches_tracked": np.array(5),
    }
    persistor = Mock(spec=LearnablePersistor)
    persistor.load.return_value = make_model_learnable(copy.deepcopy(initial_state), {"custom_meta": "keep-me"})

    optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    shareable_gen = PTFedOptModelShareableGenerator(source_model=model, device="cpu")
    shareable_gen.model = model
    shareable_gen.optimizer = optimizer
    shareable_gen.lr_scheduler = scheduler

    components = {
        "aggregator": aggregator,
        "persistor": persistor,
        "shareable_generator": shareable_gen,
    }
    engine.get_component.side_effect = components.get
    controller = ScatterAndGather(
        min_clients=2,
        num_rounds=1,
        persistor_id="persistor",
        persist_every_n_rounds=1,
        snapshot_every_n_rounds=0,
        memory_gc_rounds=0,
    )
    comm = WFCommServer()
    comm._engine = engine
    controller.set_communicator(comm)
    controller.initialize(fl_ctx)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    saved = []
    persistor.save.side_effect = lambda learnable, ctx: saved.append(copy.deepcopy(learnable))

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, **kwargs):
        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        assignments = [comm.process_task_request(client, fl_ctx) for client in clients]
        for client, (task_name, task_id, task_data) in zip(clients, assignments):
            result = DXO(
                DataKind.WEIGHT_DIFF,
                {"weight": np.array([1.0, 1.0], dtype=np.float32)},
                meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0},
            ).to_shareable()
            result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
            result.set_cookie_jar(dict(task_data.get_cookie_jar()))
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            comm.process_submission(client, task_name, task_id, result, fl_ctx)
        comm.check_tasks()

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert len(saved) == 1
    np.testing.assert_allclose(saved[0][ModelLearnableKey.WEIGHTS]["running_mean"], [4.0, 6.0])
    assert saved[0][ModelLearnableKey.META] == {"custom_meta": "keep-me"}
    assert optimizer.param_groups[0]["lr"] == 0.5


@pytest.mark.parametrize("ctrl_meta", [None, {MetaKey.NUM_STEPS_CURRENT_ROUND: 1}])
def test_scaffold_all_zero_round_preserves_model_metadata_and_global_controls(monkeypatch, ctrl_meta):
    clients = [Client("site-1", "token-1"), Client("site-2", "token-2")]
    engine = Mock(spec=ServerEngineSpec)
    engine.get_clients.return_value = clients
    fl_ctx = FLContextManager(engine, "server", "job", {}, {}).new_context()
    engine.new_context.side_effect = lambda: fl_ctx
    persistor = Mock(spec=LearnablePersistor)
    persistor.load.return_value = make_model_learnable({"w": np.array([3.0])}, {"custom_meta": "keep-me"})
    aggregator = InTimeAccumulateWeightedAggregator(
        expected_data_kind={
            AppConstants.MODEL_WEIGHTS: DataKind.WEIGHTS,
            AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DataKind.WEIGHT_DIFF,
        }
    )
    aggregator.handle_event(EventType.START_RUN, fl_ctx)
    components = {
        "aggregator": aggregator,
        "persistor": persistor,
        "shareable_generator": FullModelShareableGenerator(),
    }
    engine.get_component.side_effect = components.get
    controller = ScatterAndGatherScaffold(
        min_clients=2, num_rounds=1, persistor_id="persistor", snapshot_every_n_rounds=0
    )
    comm = WFCommServer()
    comm._engine = engine
    controller.set_communicator(comm)
    controller.initialize(fl_ctx)
    panic = Mock()
    monkeypatch.setattr(controller, "system_panic", panic)
    saved = []
    persistor.save.side_effect = lambda learnable, ctx: saved.append(copy.deepcopy(learnable))

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, **kwargs):
        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        assignments = [comm.process_task_request(client, fl_ctx) for client in clients]
        for client, (task_name, task_id, task_data) in zip(clients, assignments):
            result = DXO(
                DataKind.COLLECTION,
                {
                    AppConstants.MODEL_WEIGHTS: DXO(
                        DataKind.WEIGHTS, {"w": np.array([9.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}
                    ),
                    AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DXO(
                        DataKind.WEIGHT_DIFF, {"w": np.array([2.0])}, meta=ctrl_meta
                    ),
                },
            ).to_shareable()
            result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
            result.set_cookie_jar(dict(task_data.get_cookie_jar()))
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            comm.process_submission(client, task_name, task_id, result, fl_ctx)
        comm.check_tasks()

    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    log_warning = Mock(wraps=controller.log_warning)
    monkeypatch.setattr(controller, "log_warning", log_warning)
    controller.control_flow(Signal(), fl_ctx)

    panic.assert_not_called()
    assert len(saved) == 1
    np.testing.assert_allclose(saved[0][ModelLearnableKey.WEIGHTS]["w"], [3.0])
    assert saved[0][ModelLearnableKey.META] == {"custom_meta": "keep-me"}
    np.testing.assert_allclose(controller._global_ctrl_weights["w"], [0.0])
    all_zero_warnings = [
        call.args[1]
        for call in log_warning.call_args_list
        if "skipped the model update because all accepted replies had zero weight" in call.args[1]
    ]
    assert all_zero_warnings == [
        "Round 0 skipped the model update because all accepted replies had zero weight. Keeping the current global model."
    ]


@pytest.mark.parametrize("outcome", ["complete", "missing", "all_zero", "aborted", "disabled"])
def test_sag_final_validation_uses_training_targets_and_updated_weights(monkeypatch, outcome):
    clients, ctx, _, persistor, controller, comm, panic = _setup_sag_controller(
        monkeypatch,
        min_clients=1,
        num_rounds=2,
        evaluate_final_model=outcome != "disabled",
        final_evaluation_timeout=17,
    )
    tasks = []
    signal = Signal()

    def broadcast(task, fl_ctx, min_responses, wait_time_after_min_received, targets=None, **kwargs):
        tasks.append(task.name)
        if task.name == "validate":
            assert targets == ["site-1", "site-2"] and min_responses == 2
            assert task.timeout == 17
            assert task.data.get_header(AppConstants.CURRENT_ROUND) == 2
            assert task.data.get_header(AppConstants.NUM_ROUNDS) == 2
            assert task.data.get_cookie(AppConstants.CONTRIBUTION_ROUND) is None
            assert fl_ctx.get_prop(AppConstants.CURRENT_ROUND) == 1
            assert fl_ctx.get_prop(AppConstants.PHASE) == AppConstants.PHASE_MODEL_VALIDATION
            assert controller._is_round_closed()
            assert persistor.save.call_count == 2
            dxo = from_shareable(task.data)
            assert dxo.data_kind == DataKind.WEIGHTS
            np.testing.assert_allclose(dxo.data["w"], [11.0, 22.0])
            for client in clients[:1] if outcome == "missing" else clients:
                reply = ClientTask(client, task)
                reply.result = DXO(DataKind.METRICS, {"accuracy": 0.9}).to_shareable()
                task.result_received_cb(reply, fl_ctx)
            return

        comm.broadcast(task, fl_ctx, min_responses=min_responses, wait_time_after_min_received=0)
        current = controller._current_round
        # The second round keeps the previous update. All-zero jobs have no model to evaluate.
        steps = int(current == 0 and outcome != "all_zero")
        # One response can complete training, but both targets must validate.
        assert min_responses == 1
        for client in clients if current == 0 else clients[:1]:
            name, task_id, data = comm.process_task_request(client, fl_ctx)
            result = DXO(
                DataKind.WEIGHT_DIFF, {"w": np.array([1.0, 2.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: steps}
            ).to_shareable()
            result.set_peer_props({ReservedKey.IDENTITY_NAME: client.name})
            result.set_cookie_jar(dict(data.get_cookie_jar()))
            comm.process_submission(client, name, task_id, result, fl_ctx)
        comm.check_tasks()
        assert task.completion_status == TaskCompletionStatus.OK

    def round_done(event, fl_ctx):
        if event == AppEventType.ROUND_DONE and controller._current_round == 1:
            # A different roster after dispatch must not shrink the evaluation cohort.
            comm._engine.get_clients.return_value = clients[:1]
            if outcome == "aborted":
                signal.trigger(True)

    ctx.get_engine().fire_event.side_effect = round_done
    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    controller.control_flow(signal, ctx)
    panic.assert_not_called()
    assert tasks == ["train", "train"] + (["validate"] if outcome in ("complete", "missing") else [])
    evaluation = ctx.get_prop(AppConstants.FINAL_MODEL_EVALUATION)
    if outcome == "complete":
        assert evaluation["model_round"] == 2
        assert [site["name"] for site in evaluation["sites"]] == ["site-1", "site-2"]
    else:
        assert evaluation is None


def test_sag_final_validation_isolates_in_place_serialization(monkeypatch):
    clients, ctx, _, _, controller, _, _ = _setup_sag_controller(monkeypatch, evaluate_final_model=True)
    processing = {MetaKey.PROCESSED_ALGORITHM: "custom", MetaKey.PROCESSED_KEYS: {"w": True}}
    scores = {MetaKey.INITIAL_METRICS: {"accuracy": 0.2}, AppConstants.PROGRESS_METRICS: {"loss": 1.0}}
    original = make_model_learnable({"w": 42}, {**processing, **scores})
    controller._global_weights = original
    controller._current_round = 1
    ctx.set_prop(AppConstants.GLOBAL_MODEL, original)

    def serialize(model, fl_ctx):
        model[ModelLearnableKey.WEIGHTS]["w"] = b"encoded"
        return FullModelShareableGenerator().learnable_to_shareable(model, fl_ctx)

    def broadcast(task, fl_ctx, **kwargs):
        dxo = from_shareable(task.data)
        assert dxo.meta == processing
        assert dxo.data == {"w": b"encoded"}
        for client in clients:
            reply = ClientTask(client, task)
            reply.result = DXO(DataKind.METRICS, {"accuracy": 0.9}).to_shareable()
            task.result_received_cb(reply, fl_ctx)

    selected = []

    def capture(event, fl_ctx):
        if event == AppEventType.FINAL_MODEL_EVALUATION_COMPLETED:
            selected.append(fl_ctx.get_prop(AppConstants.GLOBAL_MODEL))

    monkeypatch.setattr(controller.shareable_gen, "learnable_to_shareable", serialize)
    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast)
    monkeypatch.setattr(controller, "fire_event", capture)
    controller._evaluate_final_model([client.name for client in clients], ctx, Signal())

    assert selected == [make_model_learnable({"w": b"encoded"}, processing)]
    assert ctx.get_prop(AppConstants.GLOBAL_MODEL) is original
    assert original == make_model_learnable({"w": 42}, {**processing, **scores})
