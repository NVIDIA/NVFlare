# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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

import logging

import numpy as np
import pytest

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, Task
from nvflare.apis.dxo import DXO, DataKind, MetaKey
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ReservedKey, ReturnCode
from nvflare.apis.fl_context import FLContext, FLContextManager
from nvflare.apis.shareable import Shareable
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.widgets.intime_model_selector import IntimeModelSelector


class MockSimpleEngine:
    def __init__(self, job_id="unit_test"):
        self.fl_ctx_mgr = FLContextManager(
            engine=self,
            identity_name="__mock_simple_engine",
            job_id=job_id,
            public_stickers={},
            private_stickers={},
        )
        self.last_event = None

    def get_clients(self):
        return [Client("client1", "token")]

    def new_context(self):
        return self.fl_ctx_mgr.new_context()

    def fire_event(self, event_type: str, fl_ctx: FLContext):
        if event_type == AppEventType.GLOBAL_BEST_MODEL_AVAILABLE:
            self.last_event = event_type
        return True


class TestInTimeModelSelector:
    @pytest.mark.parametrize(
        "initial,received,expected",
        [
            (
                1,
                {
                    "client1": {"weight": 0.5, "iter_number": 1, "metric": 10},
                },
                True,
            ),
            (
                1,
                {
                    "client1": {"weight": 0.5, "iter_number": 1, "metric": 1},
                    "client2": {"weight": 0.5, "iter_number": 1, "metric": 0.2},
                },
                False,
            ),
        ],
    )
    def test_model_selection(self, initial, received, expected):
        aggregation_weights = {k: v["weight"] for k, v in received.items()}
        handler = IntimeModelSelector(aggregation_weights=aggregation_weights, validation_clients=list(received))
        handler.best_val_metric = initial
        engine = MockSimpleEngine()
        fl_ctx = engine.fl_ctx_mgr.new_context()
        for k, v in received.items():
            peer_ctx = FLContext()
            peer_ctx.set_prop(ReservedKey.IDENTITY_NAME, k, private=False)
            dxo = DXO(
                DataKind.WEIGHT_DIFF,
                data=dict(),
                meta={
                    MetaKey.INITIAL_METRICS: v["metric"],
                    MetaKey.NUM_STEPS_CURRENT_ROUND: v["iter_number"],
                    AppConstants.CURRENT_ROUND: 10,
                },
            )

            shareable = dxo.to_shareable()
            shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, 10)
            peer_ctx.set_prop(FLContextKey.SHAREABLE, shareable, private=True)
            fl_ctx = engine.fl_ctx_mgr.new_context()
            fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 10, private=True, sticky=False)
            fl_ctx.set_peer_context(peer_ctx)

            handler.handle_event(AppEventType.BEFORE_CONTRIBUTION_ACCEPT, fl_ctx)
        handler.handle_event(AppEventType.BEFORE_AGGREGATION, fl_ctx)
        assert (engine.last_event == AppEventType.GLOBAL_BEST_MODEL_AVAILABLE) == expected

    @pytest.mark.parametrize(
        "key_metric,negate_key_metric,expect_warning",
        [
            ("val_loss", False, True),
            ("error_rate", False, True),
            ("val_mse", False, True),
            ("rmse", False, True),
            ("val_ce", False, True),
            ("perplexity", False, True),
            ("val_loss", True, False),
            ("val_accuracy", False, False),
            ("dice", False, False),
            # A client-negated metric is higher-is-better. "neg_<key_metric>" is the exact
            # remedy this warning recommends, so following the advice must silence it
            # rather than repeat it and suggest "neg_neg_val_loss".
            ("neg_loss", False, False),
            ("neg_val_loss", False, False),
            ("eval_neg_loss", False, False),
            ("neg_wer", False, False),
            ("neg_error_rate", False, False),
            # "negative" is not a "neg" token, so genuinely lower-is-better names that
            # merely begin with those letters are still caught.
            ("negative_class_loss", False, True),
        ],
    )
    def test_loss_like_key_metric_warning(self, caplog, key_metric, negate_key_metric, expect_warning):
        logger_name = f"{IntimeModelSelector.__module__}.{IntimeModelSelector.__qualname__}"
        with caplog.at_level(logging.WARNING, logger=logger_name):
            IntimeModelSelector(key_metric=key_metric, negate_key_metric=negate_key_metric)
        warned = any("looks like a lower-is-better metric" in record.getMessage() for record in caplog.records)
        assert warned == expect_warning

    def test_loss_like_key_metric_warning_recommends_configuration_api(self, caplog):
        logger_name = f"{IntimeModelSelector.__module__}.{IntimeModelSelector.__qualname__}"
        with caplog.at_level(logging.WARNING, logger=logger_name):
            IntimeModelSelector(key_metric="val_loss")

        message = next(
            record.getMessage()
            for record in caplog.records
            if "looks like a lower-is-better metric" in record.getMessage()
        )
        assert "key_metric_mode='min' when using the Recipe API" in message
        assert "negate_key_metric=True when configuring IntimeModelSelector directly" in message

    def test_model_selection_publishes_metrics_selection_info(self):
        handler = IntimeModelSelector(key_metric="loss", negate_key_metric=True)
        engine = MockSimpleEngine()
        peer_ctx = FLContext()
        peer_ctx.set_prop(ReservedKey.IDENTITY_NAME, "client1", private=False)
        dxo = DXO(
            DataKind.WEIGHT_DIFF,
            data=dict(),
            meta={
                MetaKey.INITIAL_METRICS: {"loss": 0.2},
                MetaKey.NUM_STEPS_CURRENT_ROUND: 1,
            },
        )
        shareable = dxo.to_shareable()
        shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, 1)
        peer_ctx.set_prop(FLContextKey.SHAREABLE, shareable, private=True)
        fl_ctx = engine.fl_ctx_mgr.new_context()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 1, private=True, sticky=False)
        fl_ctx.set_peer_context(peer_ctx)

        handler.handle_event(AppEventType.BEFORE_CONTRIBUTION_ACCEPT, fl_ctx)
        handler.handle_event(AppEventType.BEFORE_AGGREGATION, fl_ctx)

        assert engine.last_event == AppEventType.GLOBAL_BEST_MODEL_AVAILABLE
        assert fl_ctx.get_prop(AppConstants.VALIDATION_RESULT) == -0.2
        assert fl_ctx.get_prop(AppConstants.METRICS_SELECTION_INFO) == {
            "source": "IntimeModelSelector",
            "metric_source": MetaKey.INITIAL_METRICS,
            "key_metric": {
                "name": "loss",
                "mode": "min",
                "mode_source": "IntimeModelSelector.negate_key_metric",
            },
            "best_round": 1,
            "best_metrics": {"loss": 0.2},
        }

    def test_numpy_metric_is_coerced_to_float(self):
        handler = IntimeModelSelector(key_metric="loss", negate_key_metric=True)
        engine = MockSimpleEngine()
        peer_ctx = FLContext()
        peer_ctx.set_prop(ReservedKey.IDENTITY_NAME, "client1", private=False)
        dxo = DXO(
            DataKind.WEIGHT_DIFF,
            data=dict(),
            meta={MetaKey.INITIAL_METRICS: {"loss": np.float32(0.2)}},
        )
        shareable = dxo.to_shareable()
        shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, 1)
        peer_ctx.set_prop(FLContextKey.SHAREABLE, shareable, private=True)
        fl_ctx = engine.fl_ctx_mgr.new_context()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 1, private=True, sticky=False)
        fl_ctx.set_peer_context(peer_ctx)

        handler.handle_event(AppEventType.BEFORE_CONTRIBUTION_ACCEPT, fl_ctx)
        handler.handle_event(AppEventType.BEFORE_AGGREGATION, fl_ctx)

        assert type(handler.val_metric) is float
        assert handler.val_metric == pytest.approx(-0.2)
        assert type(handler.raw_val_metric) is float
        assert handler.raw_val_metric == pytest.approx(0.2)
        assert type(fl_ctx.get_prop(AppConstants.VALIDATION_RESULT)) is float

    @pytest.mark.parametrize("metric", ([0.5, 0.6], "N/A", None))
    def test_non_numeric_metric_is_skipped(self, caplog, metric):
        handler = IntimeModelSelector(key_metric="loss")
        engine = MockSimpleEngine()
        peer_ctx = FLContext()
        peer_ctx.set_prop(ReservedKey.IDENTITY_NAME, "client1", private=False)
        dxo = DXO(DataKind.WEIGHT_DIFF, data=dict(), meta={MetaKey.INITIAL_METRICS: {"loss": metric}})
        shareable = dxo.to_shareable()
        shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, 1)
        peer_ctx.set_prop(FLContextKey.SHAREABLE, shareable, private=True)
        fl_ctx = engine.fl_ctx_mgr.new_context()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 1, private=True, sticky=False)
        fl_ctx.set_peer_context(peer_ctx)

        assert handler._before_accept(fl_ctx) is False
        assert handler.validation_metric_sum_of_weights == 0
        assert "is not a number; skipping" in caplog.text

    @pytest.mark.parametrize("metric", (float("nan"), float("inf"), float("-inf")))
    def test_non_finite_metric_is_skipped(self, caplog, metric):
        handler = IntimeModelSelector(key_metric="loss")
        engine = MockSimpleEngine()
        peer_ctx = FLContext()
        peer_ctx.set_prop(ReservedKey.IDENTITY_NAME, "client1", private=False)
        dxo = DXO(DataKind.WEIGHT_DIFF, data=dict(), meta={MetaKey.INITIAL_METRICS: {"loss": metric}})
        shareable = dxo.to_shareable()
        shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, 1)
        peer_ctx.set_prop(FLContextKey.SHAREABLE, shareable, private=True)
        fl_ctx = engine.fl_ctx_mgr.new_context()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 1, private=True, sticky=False)
        fl_ctx.set_peer_context(peer_ctx)

        assert handler._before_accept(fl_ctx) is False
        assert handler.validation_metric_sum_of_weights == 0
        assert "is not finite; skipping" in caplog.text


class TestFixedValidationCohort:
    @staticmethod
    def run_round(handler, engine, round_number, metrics):
        ctx = engine.new_context()
        ctx.set_prop(AppConstants.CURRENT_ROUND, round_number, private=True, sticky=False)
        handler.handle_event(AppEventType.ROUND_STARTED, ctx)
        engine.last_event = None
        for name, metric, steps in metrics:
            peer = FLContext()
            peer.set_prop(ReservedKey.IDENTITY_NAME, name, private=False)
            shareable = DXO(
                DataKind.WEIGHT_DIFF,
                {},
                meta={MetaKey.INITIAL_METRICS: metric, MetaKey.NUM_STEPS_CURRENT_ROUND: steps},
            ).to_shareable()
            shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, round_number)
            peer.set_prop(FLContextKey.SHAREABLE, shareable, private=True)
            ctx.set_peer_context(peer)
            handler.handle_event(AppEventType.BEFORE_CONTRIBUTION_ACCEPT, ctx)
        handler.handle_event(AppEventType.BEFORE_AGGREGATION, ctx)
        return engine.last_event

    def test_changing_participation_never_promotes_partial_cohort(self, caplog):
        handler = IntimeModelSelector(validation_clients=["site-1", "site-2", "site-3"])
        engine = MockSimpleEngine()
        # Both rounds from #6174 are incomplete, even though their means increase.
        assert self.run_round(handler, engine, 1, [("site-1", 0.40, 1), ("site-2", 0.40, 1)]) is None
        assert self.run_round(handler, engine, 2, [("site-2", 0.39, 1), ("site-3", 0.98, 1)]) is None
        assert handler.best_raw_val_metric is None
        assert "Training continues" in caplog.text
        complete = [("site-1", 0.4, 1), ("site-2", 0.4, 1), ("site-3", 0.99, 1)]
        assert self.run_round(handler, engine, 3, complete) == AppEventType.GLOBAL_BEST_MODEL_AVAILABLE
        best = handler.best_raw_val_metric
        assert self.run_round(handler, engine, 4, [("site-3", 1.0, 1)]) is None
        assert handler.best_raw_val_metric == best
        assert self.run_round(handler, engine, 5, [(n, m + 0.001, w) for n, m, w in complete]) == (
            AppEventType.GLOBAL_BEST_MODEL_AVAILABLE
        )

    @pytest.mark.parametrize("negate", [False, True])
    def test_changing_weights_cannot_promote_worse_model(self, negate):
        handler = IntimeModelSelector(
            validation_clients=["site-1", "site-2"],
            weigh_by_local_iter=True,
            aggregation_weights={"site-1": 100, "site-2": 1},
            negate_key_metric=negate,
        )
        engine = MockSimpleEngine()
        first = [("site-1", 0.4, 100), ("site-2", 0.9, 1)]
        assert self.run_round(handler, engine, 1, first) == AppEventType.GLOBAL_BEST_MODEL_AVAILABLE
        assert handler.best_raw_val_metric == pytest.approx(0.65)
        worse = 0.01 if negate else -0.01
        second = [("site-1", 0.4 + worse, 1), ("site-2", 0.9 + worse, 100)]
        assert self.run_round(handler, engine, 2, second) is None
        assert handler.best_raw_val_metric == pytest.approx(0.65)
        better = [(n, m - worse, w) for n, m, w in first]
        assert self.run_round(handler, engine, 3, better) == AppEventType.GLOBAL_BEST_MODEL_AVAILABLE

    @pytest.mark.parametrize("metric", [None, {}, {"other": 1}, "bad", float("nan"), float("inf")])
    def test_invalid_required_metric_does_not_count_as_a_reply(self, metric):
        handler = IntimeModelSelector(validation_clients=["site-1", "site-2"])
        engine = MockSimpleEngine()
        assert self.run_round(handler, engine, 1, [("site-1", 0.5, 1), ("site-2", metric, 1)]) is None
        assert handler.best_raw_val_metric is None
        assert self.run_round(handler, engine, 2, [("site-1", 0.5, 1), ("site-2", 0.7, 1)]) == (
            AppEventType.GLOBAL_BEST_MODEL_AVAILABLE
        )

    def test_duplicates_and_non_cohort_clients_cannot_change_mean(self):
        handler = IntimeModelSelector(validation_clients=["site-1", "site-2"])
        engine = MockSimpleEngine()
        metrics = [("site-1", 0.2, 1), ("site-1", 1.0, 1), ("outsider", 1.0, 1), ("site-2", 0.4, 1)]
        assert self.run_round(handler, engine, 1, metrics) == AppEventType.GLOBAL_BEST_MODEL_AVAILABLE
        assert handler.best_raw_val_metric == pytest.approx(0.3)

    def test_default_cohort_is_frozen_at_start_run(self):
        engine = MockSimpleEngine()
        clients = [Client("site-1", "1"), Client("site-2", "2")]
        engine.get_clients = lambda: clients
        handler = IntimeModelSelector()
        handler.handle_event(EventType.START_RUN, engine.new_context())
        clients.pop()
        assert self.run_round(handler, engine, 1, [("site-1", 0.9, 1)]) is None
        assert self.run_round(handler, engine, 2, [("site-1", 0.5, 1), ("site-2", 0.7, 1)]) == (
            AppEventType.GLOBAL_BEST_MODEL_AVAILABLE
        )
        assert handler.best_raw_val_metric == pytest.approx(0.6)

    def test_unknown_cohort_does_not_infer_membership_from_replies(self):
        handler = IntimeModelSelector()
        engine = MockSimpleEngine()
        engine.get_clients = lambda: []
        assert self.run_round(handler, engine, 1, [("site-1", 0.9, 1)]) is None
        assert handler.best_raw_val_metric is None

    @pytest.mark.parametrize("clients", [[], [""], [1], ["site-1", "site-1"]])
    def test_invalid_cohort_is_rejected(self, clients):
        with pytest.raises(ValueError, match="validation_clients"):
            IntimeModelSelector(validation_clients=clients)

    def test_bare_client_name_is_rejected(self):
        with pytest.raises(TypeError, match="validation_clients"):
            IntimeModelSelector(validation_clients="site-1")


@pytest.mark.parametrize("failure_code", [ReturnCode.EXECUTION_EXCEPTION, ReturnCode.TASK_ABORTED])
def test_failed_controller_reply_does_not_complete_validation_cohort(failure_code):
    from nvflare.app_common.workflows.fedavg import FedAvg

    selector = IntimeModelSelector(key_metric="accuracy", validation_clients=["site-1", "site-2"])
    selector.best_val_metric = selector.best_raw_val_metric = 0.6
    engine = MockSimpleEngine()
    events = []

    def dispatch(event_type, fl_ctx):
        events.append(event_type)
        selector.handle_event(event_type, fl_ctx)

    engine.fire_event = dispatch
    ctx = engine.new_context()
    controller = FedAvg(ignore_result_error=True)
    controller.fl_ctx = ctx

    for round_number, second_code, expected_best in [(1, failure_code, 0.6), (2, ReturnCode.OK, 0.7)]:
        controller.event(AppEventType.ROUND_STARTED)
        events.clear()
        request = Shareable()
        request.set_header(AppConstants.CURRENT_ROUND, round_number)
        task = Task(name=AppConstants.TASK_TRAIN, data=request, props={AppConstants.META_DATA: {}})
        accepted = []
        for name, score, code in [("site-1", 0.4, ReturnCode.OK), ("site-2", 1.0, second_code)]:
            reply = DXO(
                DataKind.WEIGHTS, {"w": np.array([1.0])}, meta={MetaKey.INITIAL_METRICS: {"accuracy": score}}
            ).to_shareable()
            reply.add_cookie(AppConstants.CONTRIBUTION_ROUND, round_number)
            reply.set_return_code(code)
            peer = FLContextManager(identity_name=name).new_context()
            peer.set_prop(FLContextKey.SHAREABLE, reply, private=True)
            ctx.set_peer_context(peer)
            client_task = ClientTask(Client(name, name), task)
            client_task.result = reply
            controller._process_result(client_task, ctx)
            accepted.append(ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED))
            assert client_task.result is None

        assert accepted == [True, second_code == ReturnCode.OK]
        controller.event(AppEventType.BEFORE_AGGREGATION)
        assert selector.best_raw_val_metric == pytest.approx(expected_best)
        assert events.count(AppEventType.GLOBAL_BEST_MODEL_AVAILABLE) == (round_number == 2)
