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

from types import SimpleNamespace

import pytest

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, TaskCompletionStatus
from nvflare.apis.dxo import DXO, DataKind
from nvflare.apis.fl_context import FLContext
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.abstract.model import make_model_learnable
from nvflare.app_common.app_constant import AlgorithmConstants, AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.shareablegenerators import FullModelShareableGenerator
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.app_common.widgets.intime_model_selector import IntimeModelSelector
from nvflare.app_common.workflows.cyclic import Cyclic
from nvflare.app_common.workflows.cyclic_ctl import CyclicController
from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.app_common.workflows.scaffold import Scaffold


def test_final_broadcast_uses_last_weights_without_training_or_changing_round_counters():
    model = FLModel(params={"weight": [9.0]}, metrics={"accuracy": 0.1}, current_round=2, total_rounds=3)
    ctx = FLContext()
    events = []
    calls = []

    def broadcast(**kwargs):
        calls.append(kwargs)
        task = kwargs["task"]
        request = FLModelUtils.from_shareable(task.data)
        assert task.name == "validate"
        assert task.timeout == 60
        assert request.params == {"weight": [9.0]}
        assert request.current_round == 3
        assert request.total_rounds == 3
        assert request.metrics is None
        assert kwargs["min_responses"] == 2
        for name, score in [("site-1", 0.8), ("site-2", 0.9)]:
            reply = ClientTask(Client(name, "token"), task)
            reply.result = DXO(DataKind.METRICS, {"accuracy": score}).to_shareable()
            task.result_received_cb(reply, ctx)
            assert reply.result is None

    controller = FedAvg(evaluate_final_model=True, final_evaluation_timeout=60)
    controller.current_round = 2
    controller.fl_ctx = ctx
    controller.abort_signal = Signal()
    controller.broadcast_and_wait = broadcast
    controller.fire_event = lambda event, ctx: events.append(event)
    controller.evaluate_final_global_model(model, ["site-1", "site-2"])
    assert len(calls) == 1
    assert events == [AppEventType.FINAL_MODEL_EVALUATION_COMPLETED]
    assert controller.current_round == 2
    assert model.current_round == 2
    assert model.params == {"weight": [9.0]}
    assert ctx.get_prop(AppConstants.FINAL_MODEL_EVALUATION)["model_round"] == 3


@pytest.mark.parametrize("kind", ["missing", "weights", "stale", "empty"])
def test_failed_final_evaluation_does_not_publish_results(kind):
    ctx = FLContext()
    events = []
    warnings = []
    retained = []
    controller = Cyclic(evaluate_final_model=True)
    controller.fl_ctx = ctx
    controller.abort_signal = Signal()
    controller.log_warning = lambda ctx, msg: warnings.append(msg)
    controller.fire_event = lambda event, ctx: events.append(event)

    def broadcast(**kwargs):
        task = kwargs["task"]
        retained.append(task)
        if kind == "missing":
            return
        client_task = ClientTask(Client("site-1", "token"), task)
        client_task.result = DXO(
            DataKind.WEIGHTS if kind == "weights" else DataKind.METRICS,
            {} if kind == "empty" else {"accuracy": 0.9},
        ).to_shareable()
        if kind == "stale":
            client_task.result.set_header(AppConstants.CURRENT_ROUND, 0)
        task.result_received_cb(client_task, ctx)

    controller.broadcast_and_wait = broadcast
    controller.evaluate_final_global_model(FLModel(params={"weight": [1.0]}, current_round=0), ["site-1"])
    assert len(warnings) == 1
    assert "0/1 clients" in warnings[0]
    assert "site-1" in warnings[0]
    assert events == []
    assert ctx.get_prop(AppConstants.FINAL_MODEL_EVALUATION) is None
    # A late result cannot publish a partial score after the evaluation has closed.
    late = ClientTask(Client("site-1", "token"), retained[0])
    late.result = DXO(DataKind.METRICS, {"accuracy": 0.99}).to_shareable()
    retained[0].result_received_cb(late, ctx)
    assert events == []


def test_aborted_final_evaluation_does_not_broadcast():
    signal = Signal()
    signal.trigger(True)
    controller = Cyclic(evaluate_final_model=True)
    controller.abort_signal = signal
    controller.evaluate_final_global_model(FLModel(params={"weight": [1.0]}, current_round=0), ["site-1"])


@pytest.mark.parametrize(
    "mode,best,final,expect_update",
    [
        ("max", None, 0.8, True),
        ("max", 0.9, 0.8, False),
        ("max", 0.7, 0.8, True),
        ("min", 0.9, 0.8, True),
        ("min", 0.7, 0.8, False),
    ],
)
def test_final_metrics_select_the_final_model_even_after_one_training_round(mode, best, final, expect_update):
    selector = IntimeModelSelector(key_metric="score", negate_key_metric=mode == "min")
    if best is not None:
        selector.best_val_metric = -best if mode == "min" else best
        selector.best_raw_val_metric = best
    events = []
    selector.fire_event = lambda event, ctx: events.append(event)
    messages = []
    selector.log_info = lambda ctx, msg, **kwargs: messages.append(msg)
    ctx = FLContext()
    ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    ctx.set_prop(AppConstants.GLOBAL_MODEL, {"weights": {"weight": [9.0]}, "meta": {}}, private=True, sticky=True)
    ctx.set_prop(
        AppConstants.FINAL_MODEL_EVALUATION,
        {
            "model_round": 1,
            "sites": [{"name": "site-1", "metrics": {"score": final}, "meta": {}}],
        },
        private=True,
        sticky=False,
    )
    selector.handle_event(AppEventType.FINAL_MODEL_EVALUATION_COMPLETED, ctx)
    assert events == ([AppEventType.GLOBAL_BEST_MODEL_AVAILABLE] if expect_update else [])
    if expect_update:
        selection = ctx.get_prop(AppConstants.METRICS_SELECTION_INFO)
        assert selection["best_round"] == 1
        assert selection["metric_source"] == "final_model_evaluation"
        assert selection["best_metrics"]["score"] == final
        assert any("new best validation metric at round 1:" in m for m in messages)


def test_final_selection_honors_client_weights_and_rejects_partial_key_metrics():
    selector = IntimeModelSelector(key_metric="score", aggregation_weights={"site-1": 3.0, "site-2": 1.0})
    selector.fire_event = lambda *args, **kwargs: None
    ctx = FLContext()
    ctx.set_prop(
        AppConstants.FINAL_MODEL_EVALUATION,
        {
            "model_round": 2,
            "sites": [
                {"name": "site-1", "metrics": {"score": 0.8}},
                {"name": "site-2", "metrics": {"score": 0.4}},
            ],
        },
        private=True,
        sticky=False,
    )
    selector.handle_event(AppEventType.FINAL_MODEL_EVALUATION_COMPLETED, ctx)
    assert selector.best_raw_val_metric == pytest.approx(0.7)
    ctx.set_prop(
        AppConstants.FINAL_MODEL_EVALUATION,
        {
            "model_round": 2,
            "sites": [
                {"name": "site-1", "metrics": {"score": 1.0}},
                {"name": "site-2", "metrics": {"other": 0.4}},
            ],
        },
        private=True,
        sticky=False,
    )
    selector.handle_event(AppEventType.FINAL_MODEL_EVALUATION_COMPLETED, ctx)
    assert selector.best_raw_val_metric == pytest.approx(0.7)


@pytest.mark.parametrize("steps", [-1, float("nan"), float("inf"), "bad", True])
def test_final_selection_rejects_invalid_step_counts(steps):
    selector = IntimeModelSelector(key_metric="score", weigh_by_local_iter=True)
    selector.best_val_metric = selector.best_raw_val_metric = 0.9
    events, warnings = [], []
    selector.fire_event = lambda event, ctx: events.append(event)
    selector.log_warning = lambda ctx, msg, **kwargs: warnings.append(msg)
    ctx = FLContext()
    sites = [
        {"name": "site-1", "metrics": {"score": 0.8}, "meta": {"NUM_STEPS_CURRENT_ROUND": 2}},
        {"name": "site-2", "metrics": {"score": 0.2}, "meta": {"NUM_STEPS_CURRENT_ROUND": steps}},
    ]
    ctx.set_prop(AppConstants.FINAL_MODEL_EVALUATION, {"model_round": 2, "sites": sites}, private=True, sticky=False)
    selector.handle_event(AppEventType.FINAL_MODEL_EVALUATION_COMPLETED, ctx)
    assert events == []
    assert selector.best_raw_val_metric == 0.9
    assert len(warnings) == 1 and "site-2" in warnings[0] and "Step count" in warnings[0]


@pytest.mark.parametrize(
    "negate,scores,best",
    [
        (False, (80.0, 20.0), 90.0),  # The weighted score overflows.
        (True, (0.5, 0.5), 0.1),  # Only the total weight overflows, giving a perfect loss of zero.
    ],
)
def test_final_selection_rejects_overflowing_weights(negate, scores, best):
    selector = IntimeModelSelector(key_metric="score", weigh_by_local_iter=True, negate_key_metric=negate)
    selector.best_val_metric = -best if negate else best
    selector.best_raw_val_metric = best
    events, warnings = [], []
    selector.fire_event = lambda event, ctx: events.append(event)
    selector.log_warning = lambda ctx, msg, **kwargs: warnings.append(msg)
    ctx = FLContext()
    sites = [
        {"name": f"site-{i}", "metrics": {"score": score}, "meta": {"NUM_STEPS_CURRENT_ROUND": 1e308}}
        for i, score in enumerate(scores)
    ]
    ctx.set_prop(AppConstants.FINAL_MODEL_EVALUATION, {"model_round": 2, "sites": sites}, private=True, sticky=False)
    selector.handle_event(AppEventType.FINAL_MODEL_EVALUATION_COMPLETED, ctx)
    assert events == []
    assert selector.best_raw_val_metric == best
    assert len(warnings) == 1 and "not finite" in warnings[0]


def test_final_selection_weighs_valid_step_counts():
    selector = IntimeModelSelector(key_metric="score", weigh_by_local_iter=True)
    selector.fire_event = lambda *args, **kwargs: None
    ctx = FLContext()
    sites = [
        {"name": "site-1", "metrics": {"score": 0.8}, "meta": {"NUM_STEPS_CURRENT_ROUND": 3}},
        {"name": "site-2", "metrics": {"score": 0.4}, "meta": {}},
        {"name": "site-3", "metrics": {"score": 0.1}, "meta": {"NUM_STEPS_CURRENT_ROUND": 0}},
    ]
    ctx.set_prop(AppConstants.FINAL_MODEL_EVALUATION, {"model_round": 2, "sites": sites}, private=True, sticky=False)
    selector.handle_event(AppEventType.FINAL_MODEL_EVALUATION_COMPLETED, ctx)
    assert selector.best_raw_val_metric == pytest.approx(0.7)


@pytest.mark.parametrize("rounds,final_score,expected_best", [(1, 0.8, 1), (3, 0.8, 3), (3, 0.1, 1)])
def test_training_then_one_final_evaluation_saves_matching_best_checkpoint(
    tmp_path, rounds, final_score, expected_best
):
    import numpy as np
    import torch

    from nvflare.apis.event_type import EventType
    from nvflare.apis.fl_constant import FLContextKey, FLMetaKey, ReservedKey
    from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor

    ctx = FLContext()
    ctx.put(ReservedKey.RUN_NUM, "test", private=False, sticky=True)
    ctx.set_prop(FLContextKey.APP_ROOT, str(tmp_path), private=True, sticky=True)
    persistor = PTFileModelPersistor(load_device="cpu")
    selector = IntimeModelSelector(key_metric="accuracy")
    broadcasts = []

    def dispatch(event_type, fl_ctx):
        selector.handle_event(event_type, fl_ctx)
        persistor.handle_event(event_type, fl_ctx)

    selector.fire_event = dispatch
    persistor.fire_event = dispatch
    controller = FedAvg(num_clients=2, num_rounds=rounds, model={"w": np.array([0.0])}, evaluate_final_model=True)
    controller.engine = SimpleNamespace()
    controller.fl_ctx = ctx
    controller.abort_signal = Signal()
    controller.persistor = persistor
    controller.event = lambda event: dispatch(event, ctx)
    controller.fire_event = dispatch
    controller.sample_clients = lambda count: ["site-1", "site-2"]
    controller.get_num_standing_tasks = lambda: 0
    dispatch(EventType.START_RUN, ctx)

    def train(**kwargs):
        broadcasts.append("train")
        assert kwargs["task_name"] == "train"
        for name in ["site-1", "site-2"]:
            if controller.current_round > 0:
                selector._accumulate_metric({"accuracy": 0.2}, name, 1.0, ctx)
            kwargs["callback"](
                FLModel(
                    params={"w": np.array([controller.current_round + 1.0])},
                    metrics={"accuracy": 0.2},
                    meta={"client_name": name, FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
                )
            )

    def evaluate(**kwargs):
        broadcasts.append("validate")
        task = kwargs["task"]
        assert FLModelUtils.from_shareable(task.data).params["w"].item() == rounds
        for name in ["site-1", "site-2"]:
            reply = ClientTask(Client(name, "token"), task)
            reply.result = DXO(DataKind.METRICS, {"accuracy": final_score}).to_shareable()
            task.result_received_cb(reply, ctx)

    controller.send_model = train
    controller.broadcast_and_wait = evaluate
    controller.run()
    assert broadcasts == ["train"] * rounds + ["validate"]
    assert torch.load(tmp_path / "FL_global_model.pt", weights_only=True)["model"]["w"].item() == rounds
    assert torch.load(tmp_path / "best_FL_global_model.pt", weights_only=True)["model"]["w"].item() == expected_best


@pytest.mark.parametrize("all_skipped", [False, True])
def test_final_phase_runs_after_early_stop_but_not_when_all_updates_are_skipped(all_skipped):
    from nvflare.app_common.workflows.base_fedavg import _make_unchanged_model_result

    controller = FedAvg(
        num_clients=1,
        num_rounds=3,
        model={"w": 0.0},
        evaluate_final_model=True,
        stop_cond="accuracy >= 0.1",
    )
    controller.engine = SimpleNamespace()
    controller.fl_ctx = FLContext()
    controller.abort_signal = Signal()
    controller.event = lambda *args: None
    controller.fire_event = lambda *args, **kwargs: None
    controller.sample_clients = lambda count: ["site-1"]
    controller.get_num_standing_tasks = lambda: 0
    controller.save_model = lambda model: None
    tasks = []

    def train(**kwargs):
        tasks.append("train")
        if not all_skipped:
            kwargs["callback"](FLModel(params={"w": 1.0}, metrics={"accuracy": 0.2}, meta={"client_name": "site-1"}))

    def evaluate(**kwargs):
        tasks.append("validate")
        task = kwargs["task"]
        reply = ClientTask(Client("site-1", "token"), task)
        reply.result = DXO(DataKind.METRICS, {"accuracy": 0.8}).to_shareable()
        task.result_received_cb(reply, controller.fl_ctx)

    controller.send_model = train
    controller.broadcast_and_wait = evaluate
    if all_skipped:
        controller._get_aggregated_result = lambda: _make_unchanged_model_result(controller.current_round)
    controller.run()
    assert tasks == (["train"] * 3 if all_skipped else ["train", "validate"])


def test_client_lost_during_final_evaluation_does_not_fail_completed_training():
    controller = FedAvg(num_clients=2, num_rounds=1, model={"w": 0.0}, evaluate_final_model=True)
    controller.engine = SimpleNamespace()
    events = []
    saved = []
    panics = []
    controller.event = events.append
    controller.fire_event = lambda *args, **kwargs: None
    controller.sample_clients = lambda count: ["site-1", "site-2"]
    controller.get_num_standing_tasks = lambda: 0
    controller.save_model = lambda model: saved.append(model.params["w"])
    controller.panic = panics.append

    def train(**kwargs):
        for name in ["site-1", "site-2"]:
            kwargs["callback"](FLModel(params={"w": 1.0}, metrics={"accuracy": 0.2}, meta={"client_name": name}))

    def evaluate(**kwargs):
        # site-2 never replies.
        task = kwargs["task"]
        reply = ClientTask(Client("site-1", "token"), task)
        reply.result = DXO(DataKind.METRICS, {"accuracy": 0.9}).to_shareable()
        task.result_received_cb(reply, controller.fl_ctx)

    controller.send_model = train
    controller.broadcast_and_wait = evaluate
    controller.control_flow(Signal(), FLContext())
    assert saved == [1.0]
    assert panics == []
    assert AppEventType.FINAL_MODEL_EVALUATION_COMPLETED not in events


@pytest.mark.parametrize("enabled", [False, True])
def test_cyclic_model_controller_publishes_the_last_clients_weights_only_when_enabled(enabled):
    controller = Cyclic(num_rounds=1, evaluate_final_model=enabled)
    ctx = FLContext()
    ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable({"w": 0}, {}), private=True, sticky=True)
    controller.fl_ctx = ctx
    controller.abort_signal = Signal()
    controller.load_model = lambda: FLModel(params={"w": 0})
    controller.sample_clients = lambda count: ["a", "b"]
    controller.send_model_and_wait = lambda targets, data: [FLModel(params={"w": data.params["w"] + 1})]
    saved, events = [], []
    controller.save_model = lambda model: saved.append(model.params["w"])
    controller.fire_event = lambda event, ctx: events.append(event)

    def evaluate(task, targets, **kwargs):
        assert enabled and saved == [2]
        assert targets == ["a", "b"]
        assert FLModelUtils.from_shareable(task.data).params == {"w": 2}
        for name in targets:
            reply = ClientTask(Client(name, name), task)
            reply.result = DXO(DataKind.METRICS, {"accuracy": 0.7}).to_shareable()
            task.result_received_cb(reply, ctx)

    controller.broadcast_and_wait = evaluate
    controller.run()
    assert saved == [2]
    assert events == ([AppEventType.FINAL_MODEL_EVALUATION_COMPLETED] if enabled else [])
    assert ctx.get_prop(AppConstants.GLOBAL_MODEL)["weights"]["w"] == (2 if enabled else 0)


@pytest.mark.parametrize("status", [TaskCompletionStatus.OK, TaskCompletionStatus.TIMEOUT])
def test_cyclic_evaluates_last_completed_relay_once_per_site(status):
    ctx = FLContext()
    controller = CyclicController(
        num_rounds=2,
        order=["a", "b", "a"],
        persist_every_n_rounds=0,
        snapshot_every_n_rounds=0,
        memory_gc_rounds=0,
        evaluate_final_model=True,
        final_evaluation_timeout=17,
    )
    controller.shareable_generator = FullModelShareableGenerator()
    controller._last_learnable = make_model_learnable({"w": 0}, {})
    controller._participating_clients = [Client(name, name) for name in ("a", "b", "c")]
    controller.get_client_disconnect_time = lambda name: None
    controller.system_panic = lambda reason, ctx: pytest.fail(reason)
    events, requests = [], []
    controller.fire_event = lambda event, ctx: events.append(event)

    def relay(task, targets, **kwargs):
        for client in targets:
            previous = FLModelUtils.from_shareable(task.data)
            reply = ClientTask(client, task)
            reply.result = FLModelUtils.to_shareable(
                FLModel(params={"w": previous.params["w"] + 1}, metrics={"accuracy": 0.4})
            )
            task.result_received_cb(reply, ctx)
        task.completion_status = status

    def evaluate(task, targets, **kwargs):
        assert targets == ["a", "b"]
        assert task.name == "validate" and task.timeout == 17
        requests.append(FLModelUtils.from_shareable(task.data))
        for name in targets:
            reply = ClientTask(Client(name, name), task)
            reply.result = DXO(DataKind.METRICS, {"accuracy": 0.7}).to_shareable()
            task.result_received_cb(reply, ctx)

    controller.relay_and_wait = relay
    controller.broadcast_and_wait = evaluate
    controller.control_flow(Signal(), ctx)
    if status == TaskCompletionStatus.TIMEOUT:
        assert not requests
        assert AppEventType.FINAL_MODEL_EVALUATION_COMPLETED not in events
        return
    assert len(requests) == 1
    request = requests[0]
    assert request.params == {"w": 6}
    assert request.metrics is None
    assert request.current_round == request.total_rounds == 2
    assert ctx.get_prop(AppConstants.CURRENT_ROUND) == 1
    assert ctx.get_prop(AppConstants.GLOBAL_MODEL)["weights"] == request.params
    assert events[-2:] == [AppEventType.ROUND_DONE, AppEventType.FINAL_MODEL_EVALUATION_COMPLETED]


@pytest.mark.parametrize("steps", [0, 1])
def test_scaffold_only_validates_updated_weights_without_controls(steps):
    import numpy as np

    from nvflare.apis.fl_constant import FLMetaKey

    controller = Scaffold(num_clients=1, num_rounds=2, evaluate_final_model=True)
    controller.fl_ctx = FLContext()
    controller.abort_signal = Signal()
    controller.model = FLModel(params={"w": np.array([0.0])}, total_rounds=2)
    controller._global_ctrl_weights = {"w": np.array([0.0])}
    controller.sample_clients = lambda count: [f"site-{controller.current_round}"]
    controller.fire_event = lambda *args, **kwargs: None
    controller.save_model = lambda model: None
    requests = []

    def train(targets, data):
        assert AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL in data.meta
        return [
            FLModel(
                params={"w": data.params["w"] + 1},
                meta={
                    "client_name": targets[0],
                    FLMetaKey.NUM_STEPS_CURRENT_ROUND: steps,
                    AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"w": np.array([0.5])},
                },
            )
        ]

    def evaluate(task, targets, **kwargs):
        assert targets == ["site-1"]
        requests.append(FLModelUtils.from_shareable(task.data))
        reply = ClientTask(Client(targets[0], "token"), task)
        reply.result = DXO(DataKind.METRICS, {"accuracy": 0.9}).to_shareable()
        task.result_received_cb(reply, controller.fl_ctx)

    controller.send_model_and_wait = train
    controller.broadcast_and_wait = evaluate
    controller._run_rounds()
    assert len(requests) == steps
    if steps:
        assert requests[0].params["w"].item() == 2
        assert not requests[0].meta
        assert controller._global_ctrl_weights["w"].item() == 1.0
