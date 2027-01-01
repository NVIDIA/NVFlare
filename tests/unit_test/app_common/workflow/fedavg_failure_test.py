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

import math
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, current_thread
from unittest.mock import Mock

import numpy as np
import pytest

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, TaskCompletionStatus
from nvflare.apis.dxo import DXO, DataKind
from nvflare.apis.fl_constant import FLContextKey, TaskResultReceipt
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.wf_comm_server import WFCommServer
from nvflare.apis.shareable import ReservedHeaderKey
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.aggregators.model_aggregator import ModelAggregator
from nvflare.app_common.aggregators.weighted_aggregation_helper import AggregationShapeError, WeightedAggregationHelper
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.app_common.workflows import fedavg as fedavg_module
from nvflare.app_common.workflows.fedavg import FedAvg
from tests.timing_utils import isolate_time


def deliver(controller, task, params, name="site", metrics=None):
    client_task = ClientTask(Client(name, "test-token"), task)
    task.before_task_sent_cb(client_task, controller.fl_ctx)
    metrics = {"loss": 1.0} if metrics is None else metrics
    client_task.result = FLModelUtils.to_shareable(FLModel(params=params, metrics=metrics))
    task.result_received_cb(client_task, controller.fl_ctx)
    return controller.fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED)


def prepare_controller(monkeypatch, model, rounds=1, custom=False, **fedavg_kwargs):
    aggregator = None
    if custom:
        helper = WeightedAggregationHelper()
        aggregator = Mock(spec=ModelAggregator, fl_ctx=None)
        aggregator.reset_stats.side_effect = helper.reset_stats
        aggregator.accept_model.side_effect = lambda result: helper.add(result.params, 1.0, "site", 0)
        aggregator.aggregate_model.side_effect = lambda: FLModel(params=helper.get_result())
    controller = FedAvg(num_clients=2, num_rounds=rounds, model=model, aggregator=aggregator, **fedavg_kwargs)
    controller.fl_ctx = FLContext()
    controller.abort_signal = Signal()
    monkeypatch.setattr(controller, "sample_clients", lambda _: ["good", "bad"])
    monkeypatch.setattr(controller, "event", lambda event: None)
    monkeypatch.setattr(controller, "get_num_standing_tasks", lambda: 0)
    return controller


@pytest.mark.parametrize(
    "fault,outstanding", [("missing", False), ("missing", True), ("metrics", False), (None, False)]
)
@pytest.mark.parametrize("good_first", [True, False])
def test_failed_round_preserves_checkpoint(tmp_path, monkeypatch, fault, outstanding, good_first):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor
    from nvflare.app_opt.pt.lazy_tensor_dict import LazyTensorDict

    initial = {"a": torch.tensor([0.0]), "b": torch.tensor([0.0])}
    controller = prepare_controller(monkeypatch, FLModel(params=initial))
    controller.fl_ctx.set_prop(FLContextKey.APP_ROOT, str(tmp_path))
    checkpoint = tmp_path / "initial.pt"
    torch.save(initial, checkpoint)
    persistor = PTFileModelPersistor(source_ckpt_file_full_name=str(checkpoint), allow_numpy_conversion=False)
    persistor._initialize(controller.fl_ctx)
    persistor.load(controller.fl_ctx)
    controller.persistor = persistor
    controller.save_model(FLModel(params=initial))
    saved_path = tmp_path / persistor.global_model_file_name
    before = saved_path.read_bytes()
    update = Mock(wraps=controller.update_model)
    monkeypatch.setattr(controller, "update_model", update)
    offload = tmp_path / "offload"
    offload.mkdir()
    first, second = offload / "a.safetensors", offload / "b.safetensors"
    save_file({"a": torch.tensor([100.0])}, str(first))
    save_file({"b": torch.tensor([200.0])}, str(second))
    lazy = LazyTensorDict({"a": (str(first), "a"), "b": (str(second), "b")}, str(offload))
    if fault == "missing":
        second.unlink()
    accepted = []

    def broadcast(task, **kwargs):
        if good_first:
            accepted.append(deliver(controller, task, {"a": torch.tensor([2.0]), "b": torch.tensor([4.0])}, "good"))
        if fault == "metrics":
            monkeypatch.setattr(
                controller._aggr_metrics_helper, "prepare_add", Mock(side_effect=ValueError("metric failure"))
            )
        accepted.append(deliver(controller, task, {k: lazy.make_lazy_ref(k) for k in lazy.keys()}, "bad"))

    monkeypatch.setattr(controller, "broadcast", broadcast)
    cancel = Mock()
    if outstanding:
        monkeypatch.setattr(controller, "get_num_standing_tasks", lambda: 1)
        monkeypatch.setattr(controller, "cancel_all_tasks", cancel)
        monkeypatch.setattr(fedavg_module.time, "sleep", Mock(side_effect=AssertionError("waiting after failure")))
    if fault:
        with pytest.raises(RuntimeError, match="refusing to update or save"):
            controller.run()
        assert accepted == ([True, False] if good_first else [False])
        update.assert_not_called()
        assert saved_path.read_bytes() == before
        if outstanding:
            cancel.assert_called_once_with(TaskCompletionStatus.ERROR)
    else:
        controller.run()
        actual = torch.load(saved_path, weights_only=True)["model"]
        expected = (51.0, 102.0) if good_first else (100.0, 200.0)
        assert (actual["a"].item(), actual["b"].item()) == expected


@pytest.mark.parametrize("abort", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_defensive_finalization_waits_for_failed_callback(monkeypatch, abort, custom):
    """Force early closure to test the guard, not normal communicator retirement ordering."""
    controller = prepare_controller(monkeypatch, FLModel(params={"a": 0.0, "b": 0.0}), custom=custom)
    if abort:
        controller.abort_signal.trigger(True)
        monkeypatch.setattr(controller, "get_num_standing_tasks", lambda: 1)
    entered, release, finalizing = Event(), Event(), Event()
    update, save = Mock(), Mock()
    monkeypatch.setattr(controller, "update_model", update)
    monkeypatch.setattr(controller, "save_model", save)
    original_get = controller._get_aggregated_result

    def get_result():
        # Deliberately request finalization while a callback is still blocked.
        finalizing.set()
        return original_get()

    monkeypatch.setattr(controller, "_get_aggregated_result", get_result)

    class ObservedLock:
        def __init__(self):
            self.lock = Lock()

        def __enter__(self):
            if current_thread().name.startswith("finalizer"):
                finalizing.set()
            self.lock.acquire()

        def __exit__(self, *args):
            self.lock.release()

    monkeypatch.setattr(fedavg_module, "Lock", ObservedLock, raising=False)

    class FailingTensor:
        def materialize(self):
            entered.set()
            assert release.wait(5), "test did not release callback"
            raise OSError("controlled late file failure")

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="consumer") as consumers:
        callbacks = []

        def broadcast(task, **kwargs):
            callbacks.append(task.get_prop(AppConstants.TASK_PROP_CALLBACK))
            consumers.submit(deliver, controller, task, {"a": 10.0, "b": FailingTensor()})
            assert entered.wait(5)

        monkeypatch.setattr(controller, "broadcast", broadcast)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="finalizer") as finalizers:
            future = finalizers.submit(controller.run)
            future.add_done_callback(lambda _: finalizing.set())
            try:
                assert finalizing.wait(5), "finalization never started"
                returned_before_release = future.done()
            finally:
                release.set()
            if abort:
                assert future.result(timeout=5) is None
                assert not returned_before_release, "abort returned while a callback was still running"
            else:
                with pytest.raises(RuntimeError, match="refusing to update or save"):
                    future.result(timeout=5)
        update.assert_not_called()
        save.assert_not_called()
        assert callbacks[0](FLModel(params={"a": 999.0})) is False


@pytest.mark.parametrize("custom", [False, True])
def test_closed_round_callback_cannot_change_next_round(monkeypatch, custom):
    controller = prepare_controller(monkeypatch, FLModel(params={"a": 0.0}), rounds=2, custom=custom)
    callbacks, saved = [], []
    monkeypatch.setattr(controller, "save_model", lambda model: saved.append(dict(model.params)))

    def broadcast(task, **kwargs):
        if callbacks:
            assert callbacks[0](FLModel(params={"a": 999.0})) is False
        callbacks.append(task.get_prop(AppConstants.TASK_PROP_CALLBACK))
        assert deliver(controller, task, {}) is False  # deliberate skip does not fail the round
        assert deliver(controller, task, {"a": 2.0}) is True

    monkeypatch.setattr(controller, "broadcast", broadcast)
    controller.run()
    assert saved == [{"a": 2.0}, {"a": 2.0}]


@pytest.mark.parametrize("error_type", [RuntimeError, AggregationShapeError])
def test_custom_callback_failure_through_communicator_prevents_publication(monkeypatch, error_type):
    controller = prepare_controller(monkeypatch, FLModel(params={"a": 0.0}), custom=True)
    comm = WFCommServer()
    comm.controller = controller
    comm._engine = Mock()
    comm._engine.new_context.side_effect = lambda: controller.fl_ctx
    monkeypatch.setattr(controller, "get_num_standing_tasks", comm.get_num_standing_tasks)
    monkeypatch.setattr(controller, "cancel_all_tasks", comm.cancel_all_tasks)
    update, save = Mock(), Mock()
    monkeypatch.setattr(controller, "update_model", update)
    monkeypatch.setattr(controller, "save_model", save)
    accept = controller.aggregator.accept_model.side_effect

    def fail_after_mutation(result):
        accept(result)
        if result.meta["client_name"] == "bad":
            raise error_type("aggregator failed after changing its state")

    controller.aggregator.accept_model.side_effect = fail_after_mutation

    def broadcast(task, **kwargs):
        comm.broadcast(task, controller.fl_ctx, targets=["good", "bad"])
        for name, value in (("good", 1.0), ("bad", 9.0)):
            client = Client(name, name)
            task_name, task_id, task_data = comm.process_task_request(client, controller.fl_ctx)
            result = FLModelUtils.to_shareable(FLModel(params={"a": value}))
            result.set_header(ReservedHeaderKey.TASK_ATTEMPT_ID, task_data.get_task_attempt_id())
            comm.process_submission(client, task_name, task_id, result, controller.fl_ctx)
            assert controller.fl_ctx.get_prop(FLContextKey.TASK_RESULT_RECEIPT) == TaskResultReceipt.RECEIVED
        # Actual task retirement follows callback completion under the communicator lock.
        comm.check_tasks()
        assert comm.get_num_standing_tasks() == 0

    monkeypatch.setattr(controller, "broadcast", broadcast)
    with pytest.raises(RuntimeError, match="refusing to update or save"):
        controller.run()
    assert controller.aggregator.aggregate_model.side_effect().params == {"a": 5.0}
    controller.aggregator.aggregate_model.assert_not_called()
    update.assert_not_called()
    save.assert_not_called()


def run_metric_rounds(monkeypatch, round_metrics, rounds=5, patience=2, bad_accepted=True, **fedavg_kwargs):
    """Run FedAvg's built-in aggregation and controller loop; round_metrics(i) gives (good, bad) client metrics.

    bad_accepted is whether the "bad" client's results are accepted (False for a zero configured weight).
    Returns the rounds played, the saved accuracies and every warning message.
    """
    controller = prepare_controller(
        monkeypatch,
        FLModel(params={"a": 0.0}),
        rounds=rounds,
        stop_cond="accuracy >= 0.99",
        patience=patience,
        **fedavg_kwargs,
    )
    saved, played = [], []
    monkeypatch.setattr(controller, "save_model", lambda model: saved.append(model.metrics["accuracy"]))
    warning = Mock()
    monkeypatch.setattr(controller, "warning", warning)

    def broadcast(task, **kwargs):
        good, bad = round_metrics(len(played))
        played.append(controller.current_round)
        assert deliver(controller, task, {"a": 1.0}, "good", good) is True
        assert deliver(controller, task, {"a": 1.0}, "bad", bad) is bad_accepted

    monkeypatch.setattr(controller, "broadcast", broadcast)
    controller.run()
    return played, saved, [c.args[0] for c in warning.call_args_list]


def no_checkpoint_warnings(warnings):
    expected = (
        "No training round produced a finite aggregated value of 'accuracy', "
        "so stop_cond did not select a best model to save."
    )
    return [w for w in warnings if w == expected]


@pytest.mark.parametrize(
    "later",
    [
        pytest.param(({"accuracy": math.nan}, {"accuracy": math.nan}), id="nan-only-metric"),
        pytest.param(
            ({"accuracy": math.nan, "loss": 1.0}, {"accuracy": -math.inf, "loss": 2.0}), id="with-finite-loss"
        ),
        pytest.param(({"accuracy": math.nan, "loss": 1.0}, {"loss": 2.0}), id="mixed-nan-and-omitted"),
        pytest.param(({"accuracy": np.array([np.inf])}, {"accuracy": np.array([np.inf])}), id="single-element-arrays"),
    ],
)
def test_rounds_with_only_non_finite_target_count_toward_patience(monkeypatch, later):
    """After a finite best, rounds where every reported target value is non-finite exhaust patience."""
    played, saved, warnings = run_metric_rounds(
        monkeypatch, lambda i: ({"accuracy": 0.5}, {"accuracy": 0.5}) if i == 0 else later
    )
    assert played == [0, 1, 2]  # one finite best round, then patience=2 non-finite rounds
    assert saved == [0.5]
    assert no_checkpoint_warnings(warnings) == []


def test_rounds_without_target_do_not_count_toward_patience(monkeypatch):
    """A target genuinely omitted by every client keeps the existing behavior: the run reaches num_rounds."""
    played, saved, _ = run_metric_rounds(
        monkeypatch, lambda i: ({"accuracy": 0.5}, {"accuracy": 0.5}) if i == 0 else ({"loss": 1.0}, {"loss": 2.0})
    )
    assert played == [0, 1, 2, 3, 4]
    assert saved == [0.5]


def test_non_finite_target_round_does_not_carry_into_later_rounds(monkeypatch):
    """Only the NaN round counts toward patience=2; later rounds omitting the target do not inherit its keys."""
    by_round = [{"accuracy": 0.5}, {"accuracy": math.nan}, {"loss": 1.0}, {"loss": 1.0}, {"accuracy": 0.98}]
    played, saved, _ = run_metric_rounds(monkeypatch, lambda i: (by_round[i], by_round[i]))
    assert played == [0, 1, 2, 3, 4]
    assert saved == [0.5, 0.98]


@pytest.mark.parametrize(
    "metrics",
    [
        pytest.param({"accuracy": math.nan, "loss": 1.0}, id="never-finite"),
        pytest.param({"loss": 1.0}, id="never-reported"),
    ],
)
def test_no_checkpoint_reported_when_target_never_finite(monkeypatch, metrics):
    played, saved, warnings = run_metric_rounds(monkeypatch, lambda i: (metrics, metrics), rounds=2, patience=None)
    assert played == [0, 1]
    assert saved == []
    assert len(no_checkpoint_warnings(warnings)) == 1


@pytest.mark.parametrize(
    "accuracy, site_weight, final_evaluations, no_checkpoint_count, saved_accuracies",
    [
        pytest.param(math.nan, 1.0, 1, 1, [], id="aggregates-with-non-finite-target"),
        pytest.param(math.nan, 0.0, 0, 1, [], id="no-aggregate"),
        pytest.param(0.5, 1.0, 1, 0, [0.5, 0.5], id="finite-target"),
    ],
)
def test_final_evaluation_and_no_checkpoint_warning_are_independent(
    monkeypatch, accuracy, site_weight, final_evaluations, no_checkpoint_count, saved_accuracies
):
    """An aggregate triggers final evaluation; a target that was never finite triggers the warning."""
    controller = prepare_controller(
        monkeypatch,
        FLModel(params={"a": 0.0}),
        rounds=2,
        stop_cond="accuracy >= 0.99",
        aggregation_weights={"good": site_weight, "bad": site_weight},
        evaluate_final_model=True,
    )
    saved, played, evaluated, events = [], [], [], []
    monkeypatch.setattr(controller, "save_model", lambda model: saved.append(model.metrics["accuracy"]))
    warning = Mock()
    monkeypatch.setattr(controller, "warning", warning)
    monkeypatch.setattr(controller, "fire_event", lambda event, fl_ctx: events.append(event))

    def broadcast(task, **kwargs):
        played.append(controller.current_round)
        for name in ("good", "bad"):
            accepted = deliver(controller, task, {"a": 1.0}, name, {"accuracy": accuracy, "loss": 1.0})
            assert accepted is (site_weight > 0)

    def broadcast_and_wait(task, targets, **kwargs):
        evaluated.append((task.name, FLModelUtils.from_shareable(task.data).params, targets))
        for name in targets:
            client_task = ClientTask(Client(name, "test-token"), task)
            client_task.result = DXO(DataKind.METRICS, {"accuracy": 0.6}).to_shareable()
            task.result_received_cb(client_task, controller.fl_ctx)

    monkeypatch.setattr(controller, "broadcast", broadcast)
    monkeypatch.setattr(controller, "broadcast_and_wait", broadcast_and_wait)
    controller.run()

    assert played == [0, 1]
    assert saved == saved_accuracies
    assert evaluated == [(AppConstants.TASK_VALIDATION, {"a": 1.0}, ["good", "bad"])] * final_evaluations
    assert events.count(AppEventType.FINAL_MODEL_EVALUATION_COMPLETED) == final_evaluations
    assert len(no_checkpoint_warnings([c.args[0] for c in warning.call_args_list])) == no_checkpoint_count


@pytest.mark.parametrize(
    "good_round_1, bad_round_1, played_rounds, saved_accuracies",
    [
        # Reviewer scenario: only the skipped zero-weight client reports the target, as NaN; the round does not count.
        pytest.param({"loss": 1.0}, {"accuracy": math.nan, "loss": 1.0}, [0, 1, 2], [0.5, 0.98], id="muted-nan"),
        pytest.param({"loss": 1.0}, {"loss": 1.0}, [0, 1, 2], [0.5, 0.98], id="muted-omits"),
        # Control: a positive-weight NaN target still counts toward patience=1 and stops before round 2.
        pytest.param({"accuracy": math.nan, "loss": 1.0}, {"loss": 1.0}, [0, 1], [0.5], id="positive-nan"),
        pytest.param(
            {"accuracy": math.nan, "loss": 1.0}, {"accuracy": math.nan, "loss": 1.0}, [0, 1], [0.5], id="both-nan"
        ),
    ],
)
def test_zero_weight_client_non_finite_target_does_not_count_toward_patience(
    monkeypatch, good_round_1, bad_round_1, played_rounds, saved_accuracies
):
    """aggregation_weights={"bad": 0.0}, patience=1: the zero-weight client is skipped, so its NaN never counts."""

    def round_metrics(i):
        if i == 1:
            return good_round_1, bad_round_1
        # The zero-weight client's finite accuracy never changes the aggregated value.
        return {"accuracy": (0.5, None, 0.98)[i], "loss": 1.0}, {"accuracy": 0.25, "loss": 1.0}

    played, saved, warnings = run_metric_rounds(
        monkeypatch, round_metrics, rounds=3, patience=1, bad_accepted=False, aggregation_weights={"bad": 0.0}
    )
    assert played == played_rounds
    assert saved == saved_accuracies
    # The skipped zero-weight client's NaN is never read; only the accepted client's NaN is warned about.
    expected = []
    if "accuracy" in good_round_1:
        expected.append("Skipping non-finite value of metric 'accuracy' from client 'good'.")
    assert [w for w in warnings if w.startswith("Skipping non-finite")] == expected


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.app_common.workflows.fedavg",
    )


def test_simulator_broadcast_below_required_replies_keeps_model(monkeypatch):
    model = FLModel(params={"a": 0.0, "b": 0.0})
    controller = prepare_controller(monkeypatch, model)
    controller.fl_ctx.set_prop(FLContextKey.SIMULATE_MODE, True)
    save = Mock()
    update = Mock()
    monkeypatch.setattr(controller, "save_model", save)
    monkeypatch.setattr(controller, "update_model", update)

    def broadcast(task, **kwargs):
        assert deliver(controller, task, {"a": 2.0, "b": 4.0}, "good")
        task.completion_status = TaskCompletionStatus.CLIENT_DEAD

    monkeypatch.setattr(controller, "broadcast", broadcast)
    with pytest.raises(RuntimeError, match="response minimum unreachable"):
        controller.run()

    update.assert_not_called()
    save.assert_not_called()
    assert model.params == {"a": 0.0, "b": 0.0}
