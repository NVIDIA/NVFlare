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
import math
import os
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import nvflare.app_common.utils.tensor_disk_offload_context as tensor_disk_offload_context_module
from nvflare.apis.client import Client
from nvflare.apis.controller_spec import ClientTask, Task
from nvflare.apis.fl_constant import FLMetaKey, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.aggregators.model_aggregator import ModelAggregator
from nvflare.app_common.aggregators.weighted_aggregation_helper import AggregationStatsKey
from nvflare.app_common.app_constant import AlgorithmConstants, AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.app_common.utils.tensor_disk_offload_context import (
    _TENSOR_DISK_OFFLOAD_ROOT_DIR,
    cleanup_tensor_disk_offload,
    setup_tensor_disk_offload,
)
from nvflare.app_common.workflows.base_fedavg import BaseFedAvg
from nvflare.app_common.workflows.fedavg import FedAvg

# (stop_cond, metric key, non-finite value) cases that would compare as better or meet the threshold if not guarded
NON_FINITE_STOP_CASES = [
    pytest.param("accuracy >= 0.99", "accuracy", math.inf, id="ge-float-inf"),
    pytest.param("accuracy >= 0.99", "accuracy", np.float64("inf"), id="ge-float64-inf"),
    pytest.param("accuracy >= 0.99", "accuracy", np.float32("inf"), id="ge-float32-inf"),
    pytest.param("accuracy >= 0.99", "accuracy", math.nan, id="ge-float-nan"),
    pytest.param("loss <= 0.1", "loss", -math.inf, id="le-float-neg-inf"),
    pytest.param("loss <= 0.1", "loss", np.float64("-inf"), id="le-float64-neg-inf"),
    pytest.param("loss <= 0.1", "loss", np.float32("-inf"), id="le-float32-neg-inf"),
    pytest.param("loss <= 0.1", "loss", math.nan, id="le-float-nan"),
    pytest.param("accuracy >= 0.99", "accuracy", np.array(np.inf), id="ge-ndarray-0d-inf"),
    pytest.param("accuracy >= 0.99", "accuracy", np.array([np.inf]), id="ge-ndarray-1-inf"),
    pytest.param("loss <= 0.1", "loss", np.array([-np.inf], dtype=np.float32), id="le-ndarray-1-neg-inf"),
]

# One-element metrics of different dtypes that combine on main: 0.5 and 0.75 at equal weight average to 0.625
ONE_ELEMENT_DTYPE_PAIRS = [
    pytest.param(np.array([0.5]), np.array([0.75], dtype=np.longdouble), id="f64-then-longdouble"),
    pytest.param(np.array([0.75], dtype=np.longdouble), np.array([0.5]), id="longdouble-then-f64"),
    pytest.param(np.array([0.5]), np.array([0.75 + 0j]), id="f64-then-complex"),
    pytest.param(np.array([0.75 + 0j]), np.array([0.5]), id="complex-then-f64"),
]


class MockModelAggregator(ModelAggregator):
    """Mock aggregator for testing custom aggregator support."""

    def __init__(self):
        super().__init__()
        self.models = []
        self.reset_count = 0

    def accept_model(self, model: FLModel):
        self.models.append(model)

    def aggregate_model(self) -> FLModel:
        if not self.models:
            return FLModel(params={})

        # Simple average for testing
        result_params = {}
        for key in self.models[0].params.keys():
            values = [m.params[key] for m in self.models]
            result_params[key] = sum(values) / len(values)

        return FLModel(params=result_params, params_type=self.models[0].params_type)

    def reset_stats(self):
        self.models = []
        self.reset_count += 1


class _TestBaseFedAvg(BaseFedAvg):
    def run(self):
        pass


class _FakeTempRef:
    def __init__(self):
        self.cleaned = False

    def cleanup(self):
        self.cleaned = True


class _FakeLazyRef:
    def __init__(self, value, temp_ref: _FakeTempRef):
        self._value = value
        self._temp_ref = temp_ref
        self.materialize_calls = 0

    def materialize(self):
        self.materialize_calls += 1
        return self._value


class _MockCell:
    def __init__(self, enable_tensor_disk_offload: bool):
        self.ctx = {"enable_tensor_disk_offload": enable_tensor_disk_offload}

    def get_fobs_context(self):
        return dict(self.ctx)

    def update_fobs_context(self, props: dict):
        self.ctx.update(props)


class _MockEngine:
    def __init__(self, cell):
        self.cell = cell

    def get_cell(self):
        return self.cell


class TestFedAvgInit:
    """Test FedAvg controller initialization."""

    def test_default_initialization(self):
        """Test FedAvg with default parameters."""
        controller = FedAvg()

        assert controller.num_clients == 3  # default
        assert controller.num_rounds == 5  # default
        assert controller.model is None
        assert controller.aggregator is None
        assert controller.stop_cond is None
        assert controller.patience is None
        assert controller.task_name == "train"
        assert controller.save_filename == "FL_global_model.pt"
        assert controller.exclude_vars is None
        assert controller.aggregation_weights == {}
        assert controller.fedprox_mu is None

    def test_custom_initialization(self):
        """Test FedAvg with custom parameters."""
        model = {"layer1": [1.0, 2.0, 3.0]}
        aggregator = MockModelAggregator()

        controller = FedAvg(
            num_clients=5,
            num_rounds=10,
            model=model,
            aggregator=aggregator,
            stop_cond="accuracy >= 80",
            patience=3,
            task_name="validate",
            save_filename="best_model.pt",
            exclude_vars="bn.*",
            aggregation_weights={"site-1": 2.0, "site-2": 1.0},
        )

        assert controller.num_clients == 5
        assert controller.num_rounds == 10
        assert controller.model == model
        assert controller.aggregator is aggregator
        assert controller.stop_cond == "accuracy >= 80"
        assert controller.patience == 3
        assert controller.task_name == "validate"
        assert controller.save_filename == "best_model.pt"
        assert controller.exclude_vars == "bn.*"
        assert controller.aggregation_weights == {"site-1": 2.0, "site-2": 1.0}

    @pytest.mark.parametrize("fedprox_mu", [None, 0.0, 0])
    def test_fedprox_disabled_values(self, fedprox_mu):
        assert FedAvg(fedprox_mu=fedprox_mu).fedprox_mu is None

    @pytest.mark.parametrize("fedprox_mu", [-0.1, float("inf"), float("-inf"), float("nan")])
    def test_invalid_fedprox_numeric_values(self, fedprox_mu):
        with pytest.raises(ValueError, match="finite non-negative number"):
            FedAvg(fedprox_mu=fedprox_mu)

    @pytest.mark.parametrize("fedprox_mu", [True, False, "0.1", object()])
    def test_invalid_fedprox_types(self, fedprox_mu):
        with pytest.raises(TypeError, match="finite non-negative number"):
            FedAvg(fedprox_mu=fedprox_mu)


class TestBaseFedAvgMetricsAggregationInfo:
    def test_aggregate_adds_key_metric_info_from_existing_stop_condition(self):
        controller = _TestBaseFedAvg()
        controller.fl_ctx = FLContext()
        controller.event = lambda _: None
        controller.fire_event_with_data = lambda *args, **kwargs: None
        controller.current_round = 1
        controller.stop_cond = "score <= 0.2"
        controller.stop_condition = ("score", 0.2, None)

        aggr_result = controller.aggregate(
            [
                FLModel(
                    params={"w": 1.0},
                    current_round=1,
                    metrics={"score": 0.1},
                    meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
                ),
                FLModel(
                    params={"w": 3.0},
                    current_round=1,
                    metrics={"score": 0.3},
                    meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
                ),
            ]
        )

        metrics_info = aggr_result.meta[AppConstants.METRICS_AGGREGATION_INFO]
        assert metrics_info["key_metric"] == {
            "name": "score",
            "mode": "min",
            "mode_source": "derived_from_stop_condition",
        }

    def test_aggregate_publishes_aggregation_stats(self):
        """BaseFedAvg.aggregate (Scaffold/LR FedAvg path) must publish AGGREGATION_STATS."""
        controller = _TestBaseFedAvg()
        controller.fl_ctx = FLContext()
        controller.event = lambda _: None
        controller.fire_event_with_data = lambda *args, **kwargs: None
        controller.current_round = 2

        controller.aggregate(
            [
                FLModel(
                    params={"w1": 1.0, "w2": 2.0},
                    current_round=2,
                    meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
                ),
                FLModel(
                    params={"w1": 3.0},
                    current_round=2,
                    meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
                ),
            ]
        )

        stats = controller.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
        assert stats is not None
        assert stats[AggregationStatsKey.ROUND] == 2
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 2
        assert stats[AggregationStatsKey.CONTRIBUTORS] == ["site-1", "site-2"]
        assert stats[AggregationStatsKey.KEYS_AGGREGATED] == 2
        assert stats[AggregationStatsKey.FULLY_MATCHED_KEYS] == 1
        assert stats[AggregationStatsKey.PARTIALLY_MATCHED_KEYS] == 1
        assert stats[AggregationStatsKey.SKIPPED_KEYS] == 0

    def test_aggregate_with_non_dict_params_does_not_crash(self):
        """Key stats are reporting only: ndarray params with a custom aggregate_fn must not break aggregate()."""
        controller = _TestBaseFedAvg()
        controller.fl_ctx = FLContext()
        controller.fl_ctx.set_prop(
            AppConstants.AGGREGATION_STATS,
            {AggregationStatsKey.ROUND: 0, AggregationStatsKey.ACCEPTED_CONTRIBUTIONS: 99},
            private=True,
            sticky=False,
        )
        controller.event = lambda _: None
        controller.fire_event_with_data = lambda *args, **kwargs: None
        controller.current_round = 1

        results = [
            FLModel(params=np.array([1.0]), current_round=1, meta={"client_name": "site-1"}),
            FLModel(params=np.array([3.0]), current_round=1, meta={"client_name": "site-2"}),
        ]

        def custom_aggregate_fn(models):
            return FLModel(params=np.mean([m.params for m in models], axis=0))

        aggr_result = controller.aggregate(results, aggregate_fn=custom_aggregate_fn)

        np.testing.assert_allclose(aggr_result.params, np.array([2.0]))
        # no dict params -> no key stats published, and the previous round's value is cleared
        assert controller.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS) is None

    def test_stop_condition_parsing(self):
        """Test that stop condition is correctly parsed."""
        controller = FedAvg(stop_cond="accuracy >= 80")
        assert controller.stop_condition is not None
        key, target, op_fn = controller.stop_condition
        assert key == "accuracy"
        assert target == 80
        assert op_fn(85, 80) is True  # 85 >= 80
        assert op_fn(75, 80) is False  # 75 >= 80

    def test_no_stop_condition(self):
        """Test that no stop condition means stop_condition is None."""
        controller = FedAvg()
        assert controller.stop_condition is None


class TestFedAvgEarlyStopping:
    """Test FedAvg early stopping logic."""

    def test_should_stop_no_condition(self):
        """Test should_stop returns False when no stop condition."""
        controller = FedAvg()
        assert controller.should_stop({"accuracy": 90}) is False

    def test_should_stop_condition_met(self):
        """Test should_stop returns True when condition is met."""
        controller = FedAvg(stop_cond="accuracy >= 80")
        assert controller.should_stop({"accuracy": 85}) is True

    def test_should_stop_condition_not_met(self):
        """Test should_stop returns False when condition is not met."""
        controller = FedAvg(stop_cond="accuracy >= 80")
        assert controller.should_stop({"accuracy": 75}) is False

    def test_should_stop_patience_exceeded(self):
        """Test should_stop returns True when patience is exceeded."""
        controller = FedAvg(stop_cond="accuracy >= 80", patience=2)
        controller.num_fl_rounds_without_improvement = 3
        assert controller.should_stop({"accuracy": 75}) is True

    def test_should_stop_missing_metric(self):
        """Test should_stop returns False when metric is missing."""
        controller = FedAvg(stop_cond="accuracy >= 80")
        assert controller.should_stop({"loss": 0.5}) is False

    @pytest.mark.parametrize("rounds_without_improvement, expected", [(1, False), (2, True), (3, True)])
    def test_should_stop_checks_patience_when_metrics_none(self, rounds_without_improvement, expected):
        """Test patience still stops a round whose aggregated metrics are all dropped."""
        controller = FedAvg(stop_cond="accuracy >= 80", patience=2)
        controller.num_fl_rounds_without_improvement = rounds_without_improvement
        assert controller.should_stop(None) is expected

    @pytest.mark.parametrize("stop_cond, key, value", NON_FINITE_STOP_CASES)
    def test_should_stop_non_finite_metric_never_meets_condition(self, stop_cond, key, value):
        """Test a non-finite metric never satisfies the stop condition."""
        controller = FedAvg(stop_cond=stop_cond)
        assert controller.should_stop({key: value}) is False

    @pytest.mark.parametrize(
        "stop_cond, key, value",
        [
            pytest.param("accuracy >= 0.99", "accuracy", 0.995, id="ge-float"),
            pytest.param("loss <= 0.1", "loss", np.float32(0.05), id="le-float32"),
        ],
    )
    def test_should_stop_finite_metric_meets_condition(self, stop_cond, key, value):
        """Test a finite metric that meets the stop condition still stops."""
        controller = FedAvg(stop_cond=stop_cond)
        assert controller.should_stop({key: value}) is True


class TestFedAvgModelSelection:
    """Test FedAvg model selection logic."""

    def test_is_curr_model_better_no_condition(self):
        """Test is_curr_model_better returns True when no stop condition."""
        controller = FedAvg()
        model = FLModel(params={}, metrics={"accuracy": 90})
        assert controller.is_curr_model_better(model) is True

    def test_is_curr_model_better_first_model(self):
        """Test first model is always considered better."""
        controller = FedAvg(stop_cond="accuracy >= 80")
        model = FLModel(params={}, metrics={"accuracy": 50})
        assert controller.is_curr_model_better(model) is True
        assert controller.best_target_metric_value == 50

    def test_is_curr_model_better_improvement(self):
        """Test model with better metric is selected."""
        controller = FedAvg(stop_cond="accuracy >= 80")
        controller.best_target_metric_value = 50

        model = FLModel(params={}, metrics={"accuracy": 60})
        assert controller.is_curr_model_better(model) is True
        assert controller.best_target_metric_value == 60

    def test_is_curr_model_worse(self):
        """Test model with worse metric is not selected."""
        controller = FedAvg(stop_cond="accuracy >= 80")
        controller.best_target_metric_value = 60

        model = FLModel(params={}, metrics={"accuracy": 50})
        assert controller.is_curr_model_better(model) is False
        assert controller.num_fl_rounds_without_improvement == 1

    def test_equal_metric_with_patience_is_not_improvement(self):
        """Test equal metric values with patience count as no improvement (stagnation).

        This is intentional behavior: if accuracy stays at 85% for multiple rounds,
        that's stagnation, not improvement. Early stopping should trigger.
        """
        controller = FedAvg(stop_cond="accuracy >= 80", patience=3)
        controller.best_target_metric_value = 85

        # Same accuracy as best - should NOT be considered improvement
        model = FLModel(params={}, metrics={"accuracy": 85})
        result = controller.is_curr_model_better(model)

        assert result is False
        assert controller.num_fl_rounds_without_improvement == 1
        assert controller.best_target_metric_value == 85  # Not updated

    def test_equal_metric_without_patience_is_improvement(self):
        """Test equal metric values without patience count as improvement.

        Without patience tracking, we just update the best model.
        """
        controller = FedAvg(stop_cond="accuracy >= 80")  # No patience
        controller.best_target_metric_value = 85

        model = FLModel(params={}, metrics={"accuracy": 85})
        result = controller.is_curr_model_better(model)

        assert result is True
        assert controller.num_fl_rounds_without_improvement == 0
        assert controller.best_target_metric_value == 85

    def test_better_metric_with_patience_resets_counter(self):
        """Test that truly better metric resets the patience counter."""
        controller = FedAvg(stop_cond="accuracy >= 80", patience=3)
        controller.best_target_metric_value = 80
        controller.num_fl_rounds_without_improvement = 2

        # Better accuracy - should reset counter
        model = FLModel(params={}, metrics={"accuracy": 85})
        result = controller.is_curr_model_better(model)

        assert result is True
        assert controller.num_fl_rounds_without_improvement == 0
        assert controller.best_target_metric_value == 85

    def test_stagnation_triggers_early_stop(self):
        """Test that repeated stagnation leads to early stopping via patience.

        Note: should_stop returns True when EITHER:
        1. stop_cond is met (accuracy >= target), OR
        2. patience is exceeded (patience <= num_rounds_without_improvement)

        This test focuses on patience-based stopping with metrics below target.
        """
        controller = FedAvg(stop_cond="accuracy >= 90", patience=3)
        controller.best_target_metric_value = 75

        # Round 1: same accuracy (below target)
        model = FLModel(params={}, metrics={"accuracy": 75})
        controller.is_curr_model_better(model)
        assert controller.num_fl_rounds_without_improvement == 1
        assert controller.should_stop({"accuracy": 75}) is False  # 3 > 1

        # Round 2: same accuracy again
        controller.is_curr_model_better(model)
        assert controller.num_fl_rounds_without_improvement == 2
        assert controller.should_stop({"accuracy": 75}) is False  # 3 > 2

        # Round 3: same accuracy - patience met
        controller.is_curr_model_better(model)
        assert controller.num_fl_rounds_without_improvement == 3
        assert controller.should_stop({"accuracy": 75}) is True  # 3 <= 3, patience exceeded!

    def test_missing_metrics_not_improvement(self):
        """Test model with missing metrics is not considered better."""
        controller = FedAvg(stop_cond="accuracy >= 80", patience=3)
        controller.best_target_metric_value = 80

        model = FLModel(params={}, metrics=None)
        assert controller.is_curr_model_better(model) is False

        model2 = FLModel(params={}, metrics={"loss": 0.5})  # Wrong metric
        assert controller.is_curr_model_better(model2) is False
        assert controller.num_fl_rounds_without_improvement == 0

    @pytest.mark.parametrize("metrics", [None, {"loss": 0.5}])
    def test_target_reported_only_non_finite_counts_once(self, metrics):
        """Test a target whose values were all dropped counts as one round without improvement."""
        controller = FedAvg(stop_cond="accuracy >= 80", patience=3)
        controller.best_target_metric_value = 80
        meta = {AppConstants.NON_FINITE_METRIC_KEYS: ["accuracy"]}

        assert controller.is_curr_model_better(FLModel(params={}, metrics=metrics, meta=meta)) is False
        assert controller.num_fl_rounds_without_improvement == 1
        assert controller.best_target_metric_value == 80
        assert controller.should_stop(metrics) is False
        assert controller.num_fl_rounds_without_improvement == 1

    def test_other_non_finite_key_does_not_count(self):
        """Test only the target key in the non-finite meta counts toward patience."""
        controller = FedAvg(stop_cond="accuracy >= 80", patience=3)
        model = FLModel(params={}, metrics={"loss": 0.5}, meta={AppConstants.NON_FINITE_METRIC_KEYS: ["auc"]})
        assert controller.is_curr_model_better(model) is False
        assert controller.num_fl_rounds_without_improvement == 0

    @pytest.mark.parametrize("stop_cond, key, value", NON_FINITE_STOP_CASES)
    def test_non_finite_metric_never_becomes_best(self, stop_cond, key, value):
        """Test a non-finite metric is not better, neither as first value nor against a finite best."""
        controller = FedAvg(stop_cond=stop_cond, patience=3)
        assert controller.is_curr_model_better(FLModel(params={}, metrics={key: value})) is False
        assert controller.best_target_metric_value is None
        assert controller.num_fl_rounds_without_improvement == 1

        controller.best_target_metric_value = 0.5
        assert controller.is_curr_model_better(FLModel(params={}, metrics={key: value})) is False
        assert controller.best_target_metric_value == 0.5
        assert controller.num_fl_rounds_without_improvement == 2

    @pytest.mark.parametrize(
        "stop_cond, key, first, better, best",
        [
            pytest.param("accuracy >= 0.99", "accuracy", math.nan, 0.7, 0.8, id="ge-nan-first"),
            pytest.param("loss <= 0.1", "loss", -math.inf, 0.5, 0.3, id="le-neg-inf-first"),
        ],
    )
    def test_non_finite_first_round_then_finite_improvement_is_saved(self, stop_cond, key, first, better, best):
        """Test later finite improvements are saved and reset patience after a non-finite first round."""
        controller = FedAvg(stop_cond=stop_cond, patience=2)

        assert controller.is_curr_model_better(FLModel(params={}, metrics={key: first})) is False
        assert controller.best_target_metric_value is None
        assert controller.num_fl_rounds_without_improvement == 1

        for value in (better, best):
            assert controller.is_curr_model_better(FLModel(params={}, metrics={key: value})) is True
            assert controller.best_target_metric_value == value
            assert controller.num_fl_rounds_without_improvement == 0
            assert controller.should_stop({key: value}) is False


class TestFedAvgAggregation:
    """Test FedAvg aggregation logic."""

    def test_aggregate_one_result_builtin(self):
        """Test built-in aggregation accumulates results."""
        controller = FedAvg(num_clients=2)

        # Simulate round setup
        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        # Simulate client result 1
        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 10},
        )
        controller._aggregate_one_result(result1)
        assert controller._received_count == 1

        # Simulate client result 2
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 10},
        )
        controller._aggregate_one_result(result2)
        assert controller._received_count == 2

        # Get aggregated result
        aggr_result = controller._get_aggregated_result()
        assert aggr_result.params["w"] == 2.0  # (1+3)/2

    def test_aggregate_one_result_filters_non_aggregatable_metrics(self):
        """Test built-in aggregation filters non-aggregatable metrics."""
        controller = FedAvg(num_clients=2)

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.2, "meta": {"client": "site-1"}, "tags": ["a", "b"], "name": "run-1"},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6, "meta": {"client": "site-2"}, "tags": ["c"], "name": "run-2"},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        assert aggr_result.metrics is not None
        assert aggr_result.metrics["loss"] == 0.4
        assert "meta" not in aggr_result.metrics
        assert "tags" not in aggr_result.metrics
        assert "name" not in aggr_result.metrics

    def test_aggregate_one_result_returns_none_when_all_metrics_filtered(self):
        """Test InTime aggregation returns None when all metrics are non-aggregatable."""
        controller = FedAvg(num_clients=2)

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"meta": {"client": "site-1"}, "tags": ["a"]},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"meta": {"client": "site-2"}, "tags": ["b"]},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        assert aggr_result.metrics is None

    def test_aggregate_one_result_none_metrics_disables_round_metrics(self):
        """Test missing metrics (`None`) from any client disables round metrics aggregation."""
        controller = FedAvg(num_clients=2)

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics=None,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        assert controller._all_metrics is False
        aggr_result = controller._get_aggregated_result()
        assert aggr_result.metrics is None

    def test_aggregate_one_result_empty_metrics_keep_round_enabled(self):
        """Test empty dict metrics still count as present and keep round metrics enabled."""
        controller = FedAvg(num_clients=2)

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

        controller._aggregate_one_result(result1)
        assert controller._all_metrics is True
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        assert aggr_result.metrics is not None
        assert aggr_result.metrics["loss"] == 0.6

    def test_aggregate_one_result_nonaggregatable_metrics_keep_round_enabled(self):
        """Test non-empty non-aggregatable metrics keep round metrics collection enabled."""
        controller = FedAvg(num_clients=2)

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"meta": {"client": "site-1"}},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

        controller._aggregate_one_result(result1)
        assert controller._all_metrics is True
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        assert aggr_result.metrics is not None
        assert aggr_result.metrics["loss"] == 0.6
        assert "meta" not in aggr_result.metrics

    def test_aggregate_one_result_bool_metrics_aggregate_as_rate(self):
        """Test bool metrics are aggregated as binary values (True=1, False=0)."""
        controller = FedAvg(num_clients=2)

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"is_good": True},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"is_good": False},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        assert aggr_result.metrics is not None
        assert aggr_result.metrics["is_good"] == 0.5

    def test_aggregate_one_result_warns_once_per_skipped_metric_key(self):
        """Test repeated skipped metric keys only emit one warning."""
        from unittest.mock import patch

        controller = FedAvg(num_clients=2)

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.2, "meta": {"a": 1}},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6, "meta": {"b": 2}},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

        with patch.object(controller, "warning") as mock_warning:
            controller._aggregate_one_result(result1)
            controller._aggregate_one_result(result2)

        assert mock_warning.call_count == 1
        assert mock_warning.call_args_list[0].args[0] == "Metric 'meta' (dict) skipped for aggregation."

    @staticmethod
    def _start_builtin_round(controller, current_round):
        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper(aggregate_metrics=True)
        controller._all_metrics = True
        controller._non_finite_metric_keys = set()
        controller._received_count = 0
        controller._expected_count = 2
        controller._reply_count = 2
        controller._zero_weight_count = 0
        controller._params_type = None
        controller.current_round = current_round

    @staticmethod
    def _client_result(client, metrics):
        return FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics=metrics,
            meta={"client_name": client, FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

    @pytest.mark.parametrize(
        "metrics_1, metrics_2, expected",
        [
            pytest.param({"accuracy": math.nan}, {"accuracy": np.float32("inf")}, ["accuracy"], id="all-non-finite"),
            pytest.param({"accuracy": math.nan, "loss": 0.2}, {"loss": 0.4}, ["accuracy"], id="mixed-omitted"),
            pytest.param({"accuracy": math.nan}, {"accuracy": 0.5}, None, id="one-finite"),
            pytest.param({"accuracy": 0.4}, {"accuracy": 0.5}, None, id="all-finite"),
            pytest.param({"accuracy": math.nan}, None, None, id="round-metrics-disabled"),
        ],
    )
    def test_builtin_aggregation_marks_keys_without_finite_value(self, metrics_1, metrics_2, expected):
        """Test the aggregated meta lists keys reported only with non-finite values, and only those."""
        controller = FedAvg(num_clients=2, stop_cond="accuracy >= 0.9")
        self._start_builtin_round(controller, 0)
        controller._aggregate_one_result(self._client_result("site-1", metrics_1))
        controller._aggregate_one_result(self._client_result("site-2", metrics_2))

        aggr_result = controller._get_aggregated_result()
        assert aggr_result.meta.get(AppConstants.NON_FINITE_METRIC_KEYS) == expected

    def test_builtin_aggregation_warns_once_per_client_and_non_finite_key(self):
        """Test a skipped non-finite value warns with client and key, once per client and key across rounds."""
        controller = FedAvg(num_clients=2)
        with patch.object(controller, "warning") as mock_warning:
            for current_round in range(2):
                self._start_builtin_round(controller, current_round)
                controller._aggregate_one_result(self._client_result("site-1", {"accuracy": math.nan, "loss": 0.2}))
                controller._aggregate_one_result(
                    self._client_result("site-2", {"accuracy": math.inf, "loss": np.array([math.nan])})
                )

        assert sorted(c.args[0] for c in mock_warning.call_args_list) == [
            "Skipping non-finite value of metric 'accuracy' from client 'site-1'.",
            "Skipping non-finite value of metric 'accuracy' from client 'site-2'.",
            "Skipping non-finite value of metric 'loss' from client 'site-2'.",
        ]

    @pytest.mark.parametrize(
        "muted_metrics, active_metrics, expected_metrics",
        [
            pytest.param({"accuracy": 0.8}, {"accuracy": math.nan}, None, id="reviewer-case"),
            pytest.param(
                {"accuracy": 0.8, "loss": 0.5}, {"accuracy": math.nan, "loss": 0.25}, {"loss": 0.25}, id="other-key"
            ),
        ],
    )
    def test_builtin_metric_with_only_zero_weight_finite_values_is_omitted(
        self, muted_metrics, active_metrics, expected_metrics
    ):
        """Test a key whose only finite values come from a skipped zero-weight client counts as non-finite."""
        controller = FedAvg(num_clients=2, aggregation_weights={"muted": 0.0}, stop_cond="accuracy >= 0.9", patience=1)
        self._start_builtin_round(controller, 0)
        for client, w, metrics, accepted in (
            ("muted", 10.0, muted_metrics, False),  # a zero configured weight skips the whole result
            ("active", 2.0, active_metrics, True),
        ):
            result = FLModel(
                params={"w": w},
                params_type=ParamsType.FULL,
                metrics=metrics,
                meta={"client_name": client, FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
            )
            assert controller._aggregate_one_result(result) is accepted

        aggr_result = controller._get_aggregated_result()

        assert aggr_result.params == {"w": 2.0}
        assert aggr_result.metrics == expected_metrics
        assert aggr_result.meta[AppConstants.NON_FINITE_METRIC_KEYS] == ["accuracy"]
        controller.best_target_metric_value = 0.5
        model = FLModel(params={"w": 2.0}, metrics=aggr_result.metrics, meta=aggr_result.meta)
        assert controller.is_curr_model_better(model) is False
        assert controller.num_fl_rounds_without_improvement == 1
        assert controller.should_stop(model.metrics) is True

    @pytest.mark.parametrize(
        "clients, accepted, metrics, non_finite",
        [
            # A plain Python number has no shape, so it aggregates with a multi-element value as on main.
            pytest.param(
                [("a", None, 0.25), ("b", None, np.array([0.75, 1.0]))],
                [True, True],
                {"acc": np.array([0.5, 0.625])},
                None,
                id="float-plus-array",
            ),
            pytest.param(
                [("a", None, np.array([0.75, 1.0])), ("b", None, 0.25)],
                [True, True],
                {"acc": np.array([0.5, 0.625])},
                None,
                id="array-plus-float",
            ),
            # A NumPy scalar keeps its shape (), so the multi-element update is rejected as on main.
            pytest.param(
                [("a", None, np.float64(0.25)), ("b", None, np.array([0.75, 1.0]))],
                [True, False],
                {"acc": 0.25},
                None,
                id="numpy-scalar-plus-array",
            ),
            # A negative site weight rejects the result and a zero one skips it, so neither affects the metrics.
            pytest.param([("a", -0.5, 0.1), ("b", 1.0, 0.9)], [False, True], {"acc": 0.9}, None, id="w-0.5"),
            pytest.param([("a", -2.0, 0.1), ("b", 1.0, 0.9)], [False, True], {"acc": 0.9}, None, id="negative-total"),
            pytest.param(
                [("a", 0.0, np.array([0.1, 0.2])), ("b", 1.0, 0.5)],
                [False, True],
                {"acc": 0.5},
                None,
                id="w0-array-plus-float",
            ),
            # A rejected or skipped client's NaN cannot mark the key; an accepted client's NaN does.
            pytest.param([("a", -0.5, math.nan), ("b", 1.0, None)], [False, True], None, None, id="w-0.5-nan"),
            pytest.param([("a", 0.0, math.nan), ("b", 1.0, None)], [False, True], None, None, id="w0-nan"),
            pytest.param([("a", 1.0, math.nan), ("b", 1.0, None)], [True, True], None, ["acc"], id="w1-nan"),
        ],
    )
    def test_builtin_metric_aggregation_matches_main_except_reviewed_changes(
        self, clients, accepted, metrics, non_finite
    ):
        """Test shape checks and weight validation follow main; only non_finite_metric_keys is added."""
        controller = FedAvg(num_clients=2, aggregation_weights={c: w for c, w, _ in clients if w is not None})
        self._start_builtin_round(controller, 0)
        with patch.object(controller, "warning"):
            results = [
                controller._aggregate_one_result(
                    FLModel(
                        params={"w": 1.0},
                        params_type=ParamsType.FULL,
                        metrics={} if acc is None else {"acc": acc},
                        meta={"client_name": client, FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
                    )
                )
                for client, _, acc in clients
            ]
            aggr_result = controller._get_aggregated_result()
        assert results == accepted
        if metrics is None:
            assert aggr_result.metrics is None
        else:
            assert aggr_result.metrics.keys() == metrics.keys()
            for key, expected in metrics.items():
                assert np.all(aggr_result.metrics[key] == expected)
        assert aggr_result.meta.get(AppConstants.NON_FINITE_METRIC_KEYS) == non_finite

    @pytest.mark.parametrize("first, second", ONE_ELEMENT_DTYPE_PAIRS)
    def test_builtin_one_element_metrics_of_any_dtype_combine(self, first, second):
        """Test a one-element float64 metric combines with a one-element np.longdouble or complex one, as on main."""
        controller = FedAvg(num_clients=2)
        self._start_builtin_round(controller, 0)
        for client, value in (("site-1", first), ("site-2", second)):
            assert controller._aggregate_one_result(self._client_result(client, {"accuracy": value})) is True
        assert np.asarray(controller._get_aggregated_result().metrics["accuracy"]).item() == pytest.approx(0.625)

    @pytest.mark.parametrize("first, second", ONE_ELEMENT_DTYPE_PAIRS)
    def test_aggregate_fn_one_element_metrics_of_any_dtype_combine(self, first, second):
        """Test BaseFedAvg.aggregate_fn combines a one-element float64 metric with an np.longdouble or complex one."""
        results = [self._client_result(c, {"accuracy": v}) for c, v in (("site-1", first), ("site-2", second))]
        assert np.asarray(BaseFedAvg.aggregate_fn(results).metrics["accuracy"]).item() == pytest.approx(0.625)

    @pytest.mark.parametrize("dtype_name", ["float16", "bfloat16"])
    def test_builtin_low_precision_metric_at_many_steps_aggregates_in_scalar_precision(self, dtype_name):
        """Test FP16/BF16 loss 10.0 at 5,000 steps per site aggregates to 10.0, not inf or a rounded value."""
        torch = pytest.importorskip("torch")
        controller = FedAvg(num_clients=2)
        self._start_builtin_round(controller, 0)
        for client in ("site-1", "site-2"):
            result = FLModel(
                params={"w": 1.0},
                params_type=ParamsType.FULL,
                metrics={"loss": torch.tensor(10.0, dtype=getattr(torch, dtype_name))},
                meta={"client_name": client, FLMetaKey.NUM_STEPS_CURRENT_ROUND: 5000},
            )
            controller._aggregate_one_result(result)
        loss = controller._get_aggregated_result().metrics["loss"]
        assert (loss.shape, loss.dtype) == (torch.Size([]), torch.float32)
        assert loss.item() == 10.0

    def test_base_fedavg_aggregate_fn_filters_non_aggregatable_metrics(self):
        """Test BaseFedAvg.aggregate_fn skips unsupported metrics without failing."""
        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.2, "meta": {"client": "site-1"}},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6, "meta": {"client": "site-2"}},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result1.current_round = 0
        result2.current_round = 0

        aggr_result = BaseFedAvg.aggregate_fn([result1, result2])
        assert aggr_result.metrics is not None
        assert aggr_result.metrics["loss"] == 0.4
        assert "meta" not in aggr_result.metrics

    def test_base_fedavg_aggregate_fn_none_metrics_disable_round_metrics(self):
        """Test BaseFedAvg.aggregate_fn returns None when any client has metrics=None."""
        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics=None,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result1.current_round = 0
        result2.current_round = 0

        aggr_result = BaseFedAvg.aggregate_fn([result1, result2])
        assert aggr_result.metrics is None

    def test_base_fedavg_aggregate_fn_empty_metrics_keep_round_enabled(self):
        """Test BaseFedAvg.aggregate_fn keeps metrics aggregation when a client has metrics={}."""
        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result1.current_round = 0
        result2.current_round = 0

        aggr_result = BaseFedAvg.aggregate_fn([result1, result2])
        assert aggr_result.metrics is not None
        assert aggr_result.metrics["loss"] == 0.6

    def test_aggregate_fl_model_metrics_empty_metrics_keep_round_enabled(self):
        """Test the shared metric helper treats empty metrics as present."""
        from nvflare.app_common.workflows.base_fedavg import _aggregate_fl_model_metrics

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 4},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 6},
        )
        result1.current_round = 0
        result2.current_round = 0

        aggr_metrics = _aggregate_fl_model_metrics([result1, result2])

        assert aggr_metrics == {"loss": pytest.approx(0.6)}

    @pytest.mark.parametrize(
        "values",
        [
            pytest.param((math.nan, math.nan), id="all-nan"),
            pytest.param((math.inf, math.inf), id="all-inf"),
            pytest.param((math.nan, math.inf), id="nan-and-inf"),
            pytest.param((np.array([math.nan]), np.array([math.nan])), id="all-nan-arrays"),
        ],
    )
    def test_aggregate_fn_drops_key_reported_only_as_non_finite(self, values):
        """aggregate_fn leaves out a key that no client reported with a finite value and lists it in the meta."""
        results = [self._client_result(c, {"accuracy": v, "loss": 0.5}) for c, v in zip(("site-1", "site-2"), values)]
        aggr_result = BaseFedAvg.aggregate_fn(results)
        assert aggr_result.metrics == {"loss": 0.5}
        assert aggr_result.meta[AppConstants.NON_FINITE_METRIC_KEYS] == ["accuracy"]

    @pytest.mark.parametrize(
        "metrics_1, metrics_2, expected_metrics, expected_keys",
        [
            pytest.param({"accuracy": math.inf}, {"accuracy": math.nan}, None, ["accuracy"], id="no-metric-left"),
            pytest.param({"accuracy": math.inf}, {"accuracy": 0.5}, {"accuracy": 0.5}, None, id="finite-elsewhere"),
            pytest.param({"accuracy": math.inf}, None, None, None, id="metrics-disabled-by-other-client"),
        ],
    )
    def test_aggregate_fn_lists_only_keys_without_finite_value(
        self, metrics_1, metrics_2, expected_metrics, expected_keys
    ):
        """As in FedAvg, the meta is set only when metrics were aggregated and a key has no finite value."""
        results = [self._client_result("site-1", metrics_1), self._client_result("site-2", metrics_2)]
        aggr_result = BaseFedAvg.aggregate_fn(results)
        assert aggr_result.metrics == expected_metrics
        assert aggr_result.meta.get(AppConstants.NON_FINITE_METRIC_KEYS) == expected_keys

    def test_non_finite_keys_of_different_types_are_recorded(self):
        """Metric keys may mix types, such as an overall score and per-class scores keyed by class index."""
        metrics = {"acc": math.nan, 0: math.nan, "loss": 0.5}
        aggr_result = BaseFedAvg.aggregate_fn([self._client_result("site-1", metrics)])
        assert aggr_result.metrics == {"loss": 0.5}
        assert aggr_result.meta[AppConstants.NON_FINITE_METRIC_KEYS] == [0, "acc"]

    def test_aggregate_fl_model_metrics_warns_about_skipped_non_finite_values(self, caplog):
        """Test the shared metric helper used by aggregate_fn, Scaffold and LR FedAvg warns when it skips NaN/inf."""
        from nvflare.app_common.workflows.base_fedavg import _aggregate_fl_model_metrics

        results = [
            FLModel(params={"w": 1.0}, metrics={"loss": value, "acc": 0.5, "auc": math.nan}, meta={"client_name": c})
            for c, value in (("site-1", math.nan), ("site-2", math.inf), ("site-3", 0.3))
        ]
        with caplog.at_level("WARNING", logger="nvflare.app_common.workflows.base_fedavg"):
            aggregated = _aggregate_fl_model_metrics(results)
        assert aggregated == {"acc": 0.5, "loss": 0.3}
        assert [r.getMessage() for r in caplog.records if r.name == "nvflare.app_common.workflows.base_fedavg"] == [
            "Skipping non-finite value of metric 'auc' from client 'site-1'.",
            "Skipping non-finite value of metric 'loss' from client 'site-1'.",
            "Skipping non-finite value of metric 'auc' from client 'site-2'.",
            "Skipping non-finite value of metric 'loss' from client 'site-2'.",
            "Skipping non-finite value of metric 'auc' from client 'site-3'.",
        ]

    @pytest.mark.parametrize("first, second", [(0.5, np.ones(2)), (np.ones(2), 0.5)])
    def test_aggregate_fl_model_metrics_plain_number_mixes_with_multi_element_as_on_main(self, first, second):
        """Test a plain Python number is not shape-checked, so it aggregates with a multi-element metric as on main."""
        from nvflare.app_common.workflows.base_fedavg import _aggregate_fl_model_metrics

        results = [
            FLModel(params={"w": 1.0}, metrics={"accuracy": value}, meta={"client_name": client})
            for client, value in (("site-1", first), ("site-2", second))
        ]
        assert np.array_equal(_aggregate_fl_model_metrics(results)["accuracy"], np.full(2, 0.75))

    @pytest.mark.parametrize(
        "first, second",
        [
            (np.array([0.5]), np.ones(2)),
            (np.ones(2), np.array([0.5])),
            (np.float64(0.5), np.ones(2)),
            (np.array([0.5], dtype=np.longdouble), np.ones(2)),
            (np.ones(2), np.array([[0.5 + 0j]])),
        ],
    )
    def test_aggregate_fl_model_metrics_rejects_one_element_mixed_with_multi_element(self, first, second):
        """Test a one-element metric cannot mix with a multi-element metric."""
        from nvflare.app_common.aggregators.weighted_aggregation_helper import AggregationShapeError
        from nvflare.app_common.workflows.base_fedavg import _aggregate_fl_model_metrics

        results = [
            FLModel(params={"w": 1.0}, metrics={"accuracy": value}, meta={"client_name": client})
            for client, value in (("site-1", first), ("site-2", second))
        ]
        with pytest.raises(AggregationShapeError, match="accuracy"):
            _aggregate_fl_model_metrics(results)

    def test_aggregate_fl_model_metrics_uses_per_key_denominators(self):
        """Test missing metric keys do not dilute keys contributed by other clients."""
        from nvflare.app_common.workflows.base_fedavg import _aggregate_fl_model_metrics

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.2},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 2},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"accuracy": 0.9},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 6},
        )
        result3 = FLModel(
            params={"w": 5.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6, "accuracy": 0.3},
            meta={"client_name": "site-3", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 2},
        )
        result1.current_round = 0
        result2.current_round = 0
        result3.current_round = 0

        aggr_metrics = _aggregate_fl_model_metrics([result1, result2, result3])

        assert aggr_metrics == {
            "loss": pytest.approx(0.4),
            "accuracy": pytest.approx(0.75),
        }

    def test_aggregate_fl_model_metrics_sanitizes_invalid_num_steps(self):
        """Test invalid client step counts do not become negative or non-finite metric weights."""
        from nvflare.app_common.workflows.base_fedavg import _aggregate_fl_model_metrics

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.2},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: -100},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: float("inf")},
        )
        result3 = FLModel(
            params={"w": 5.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 1.0},
            meta={"client_name": "site-3", FLMetaKey.NUM_STEPS_CURRENT_ROUND: "bad"},
        )
        result1.current_round = 0
        result2.current_round = 0
        result3.current_round = 0

        aggr_metrics = _aggregate_fl_model_metrics([result1, result2, result3])

        assert aggr_metrics == {"loss": pytest.approx(0.6)}

    def test_aggregate_fl_model_metrics_handles_none_meta(self):
        """Test metrics aggregation falls back safely when client result meta is absent."""
        from nvflare.app_common.workflows.base_fedavg import _aggregate_fl_model_metrics

        result = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.2},
            meta=None,
        )
        result.current_round = 0

        aggr_metrics = _aggregate_fl_model_metrics([result])

        assert aggr_metrics == {"loss": pytest.approx(0.2)}

    def test_base_fedavg_aggregate_fn_returns_none_when_all_metrics_filtered(self):
        """Test BaseFedAvg.aggregate_fn returns None when all metrics are non-aggregatable."""
        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"meta": {"client": "site-1"}, "tags": ["a"]},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"meta": {"client": "site-2"}, "tags": ["b"]},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result1.current_round = 0
        result2.current_round = 0

        aggr_result = BaseFedAvg.aggregate_fn([result1, result2])
        assert aggr_result.metrics is None

    @pytest.mark.parametrize("shape", [(1,), ()], ids=["one-element", "0d"])
    def test_aggregate_fn_keeps_one_element_sparse_tensor_metric(self, shape):
        """A sparse COO metric must not abort the round or change layout."""
        torch = pytest.importorskip("torch")
        indices = torch.zeros((len(shape), 1), dtype=torch.long)
        sparse = torch.sparse_coo_tensor(indices, torch.tensor([0.8]), size=shape)
        first = self._client_result("site-1", {"accuracy": 0.8, "sparse": sparse})
        second = self._client_result("site-2", {"accuracy": 0.9})
        second.params = {"w": 3.0}

        aggr_result = BaseFedAvg.aggregate_fn([first, second])

        assert aggr_result.params == {"w": 2.0}
        assert aggr_result.metrics["accuracy"] == pytest.approx(0.85)
        result = aggr_result.metrics["sparse"]
        assert (result.layout, result.dtype, tuple(result.shape)) == (torch.sparse_coo, torch.float32, shape)
        assert result.to_dense().item() == pytest.approx(0.8)

    @pytest.mark.parametrize("path", ["builtin", "aggregate_fn"])
    def test_dense_then_sparse_one_element_metric_keeps_both_clients(self, path):
        """Test a dense (1,) metric and a sparse COO (1,) one of the same key aggregate, as on main."""
        torch = pytest.importorskip("torch")
        first = self._client_result("site-1", {"m": torch.tensor([0.8]), "accuracy": 0.8})
        second = self._client_result("site-2", {"m": torch.sparse_coo_tensor([[0]], [0.9], (1,)), "accuracy": 0.9})
        first.params, second.params = {"w": torch.tensor([1.0])}, {"w": torch.tensor([3.0])}
        if path == "builtin":
            controller = FedAvg(num_clients=2)
            self._start_builtin_round(controller, 0)
            assert [controller._aggregate_one_result(result) for result in (first, second)] == [True, True]
            aggr_result = controller._get_aggregated_result()
        else:
            aggr_result = BaseFedAvg.aggregate_fn([first, second])

        assert aggr_result.meta["nr_aggregated"] == 2
        assert aggr_result.params["w"].tolist() == [2.0]
        assert aggr_result.metrics["accuracy"] == pytest.approx(0.85)
        assert (aggr_result.metrics["m"].shape, aggr_result.metrics["m"].item()) == ((1,), pytest.approx(0.85))

    def test_base_fedavg_aggregate_fn_keeps_single_element_jagged_tensor_metric(self):
        """A one-element jagged tensor (no .item() support) must not abort aggregation of other metrics."""
        torch = pytest.importorskip("torch")
        try:
            jagged = torch.nested.nested_tensor([torch.tensor([0.5])], layout=torch.jagged)
        except (AttributeError, TypeError, RuntimeError) as e:
            pytest.skip(f"this torch build cannot create a jagged nested tensor: {e}")
        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            metrics={"accuracy": 0.8, "jagged": jagged},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            metrics={"accuracy": 0.9},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        result1.current_round = 0
        result2.current_round = 0

        aggr_result = BaseFedAvg.aggregate_fn([result1, result2])

        assert aggr_result.metrics["accuracy"] == pytest.approx(0.85)
        aggr_jagged = aggr_result.metrics["jagged"]
        assert aggr_jagged.is_nested
        assert torch.equal(aggr_jagged.values(), torch.tensor([0.5]))

    def test_aggregate_with_custom_aggregator(self):
        """Test custom aggregator is used when provided."""
        aggregator = MockModelAggregator()
        controller = FedAvg(num_clients=2, aggregator=aggregator)

        # Simulate round setup
        aggregator.reset_stats()
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        # Simulate client results
        result1 = FLModel(
            params={"w": 2.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-1"},
        )
        result2 = FLModel(
            params={"w": 4.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-2"},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        # Verify custom aggregator was used
        assert len(aggregator.models) == 2

        # Get aggregated result
        aggr_result = controller._get_aggregated_result()
        assert aggr_result.params["w"] == 3.0  # (2+4)/2

    def test_aggregate_empty_result_skipped(self):
        """Test empty results are skipped."""
        controller = FedAvg(num_clients=2)

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        # Empty result
        empty_result = FLModel(params=None, meta={"client_name": "site-1"})
        accepted = controller._aggregate_one_result(empty_result)
        assert accepted is False
        assert controller._received_count == 0  # Not counted


class TestFedAvgLazyCompatibility:
    def test_custom_aggregator_keeps_lazy_payload_in_tensor_disk_offload_mode(self):
        aggregator = MockModelAggregator()
        controller = FedAvg(num_clients=1, aggregator=aggregator, enable_tensor_disk_offload=True)
        controller._received_count = 0
        controller._expected_count = 1
        controller.current_round = 0
        controller._params_type = None

        temp_ref = _FakeTempRef()
        lazy_ref = _FakeLazyRef(value=2.5, temp_ref=temp_ref)
        result = FLModel(
            params={"w": lazy_ref},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

        controller._aggregate_one_result(result)

        accepted_model = aggregator.models[0]
        assert accepted_model.params["w"] is lazy_ref
        assert temp_ref.cleaned is False
        assert lazy_ref.materialize_calls == 0


class TestFedAvgDownloadToDiskContext:
    def test_set_enable_tensor_disk_offload(self, tmp_path, monkeypatch):
        cell = _MockCell(enable_tensor_disk_offload=False)
        root_dir = tmp_path / "nvflare_tensor_offload_root"

        def fake_mkdtemp(prefix, dir=None):
            root_dir.mkdir()
            return str(root_dir)

        monkeypatch.setattr(tensor_disk_offload_context_module.tempfile, "mkdtemp", fake_mkdtemp)

        context = setup_tensor_disk_offload(engine=_MockEngine(cell), enabled=True, job_id="job")
        assert context.applied is True
        assert cell.ctx["enable_tensor_disk_offload"] is True
        assert cell.ctx[_TENSOR_DISK_OFFLOAD_ROOT_DIR] == str(root_dir)

        cleanup_tensor_disk_offload(engine=_MockEngine(cell), context=context)
        assert cell.ctx["enable_tensor_disk_offload"] is False
        assert cell.ctx[_TENSOR_DISK_OFFLOAD_ROOT_DIR] is None
        assert not root_dir.exists()

    def test_set_enable_tensor_disk_offload_without_cell(self):
        context = setup_tensor_disk_offload(engine=_MockEngine(cell=None), enabled=True)
        assert context.applied is False
        assert context.root_dir is None

    def test_run_restores_enable_tensor_disk_offload(self):
        controller = FedAvg(num_clients=1, num_rounds=1, model={"w": 1.0}, enable_tensor_disk_offload=True)
        cell = _MockCell(enable_tensor_disk_offload=False)
        controller.engine = _MockEngine(cell)
        controller.fl_ctx = FLContext()
        controller.abort_signal = Signal()
        controller.sample_clients = lambda _: ["site-1"]
        controller.send_model = lambda **kwargs: None
        controller.get_num_standing_tasks = lambda: 0
        controller._get_aggregated_result = lambda: FLModel(params={"w": 1.0})
        controller.update_model = lambda model, aggr_result: model
        controller.save_model = lambda model: None

        controller.run()
        assert cell.ctx["enable_tensor_disk_offload"] is False

    def test_run_cleans_tensor_disk_offload_root_dir(self, tmp_path, monkeypatch):
        controller = FedAvg(num_clients=1, num_rounds=1, model={"w": 1.0}, enable_tensor_disk_offload=True)
        cell = _MockCell(enable_tensor_disk_offload=False)
        controller.engine = _MockEngine(cell)
        controller.fl_ctx = FLContext()
        controller.abort_signal = Signal()
        controller.sample_clients = lambda _: ["site-1"]
        root_dir = tmp_path / "nvflare_tensor_offload_root"

        def fake_mkdtemp(prefix, dir=None):
            root_dir.mkdir()
            return str(root_dir)

        def fake_send_model(**kwargs):
            assert cell.ctx[_TENSOR_DISK_OFFLOAD_ROOT_DIR] == str(root_dir)
            retained_dir = root_dir / "nvflare_tensors_retained"
            retained_dir.mkdir()
            (retained_dir / "chunk_0.safetensors").write_bytes(b"retained")

        monkeypatch.setattr(tensor_disk_offload_context_module.tempfile, "mkdtemp", fake_mkdtemp)
        controller.send_model = fake_send_model
        controller.get_num_standing_tasks = lambda: 0
        controller._get_aggregated_result = lambda: FLModel(params={"w": 1.0})
        controller.update_model = lambda model, aggr_result: model
        controller.save_model = lambda model: None

        controller.run()

        assert cell.ctx["enable_tensor_disk_offload"] is False
        assert cell.ctx[_TENSOR_DISK_OFFLOAD_ROOT_DIR] is None
        assert not root_dir.exists()


class TestScatterAndGatherDownloadToDiskContext:
    def test_control_flow_restores_enable_tensor_disk_offload_on_abort(self, tmp_path, monkeypatch):
        from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather

        controller = ScatterAndGather(enable_tensor_disk_offload=True)
        cell = _MockCell(enable_tensor_disk_offload=False)
        controller._engine = _MockEngine(cell)
        root_dir = tmp_path / "nvflare_tensor_offload_root"
        observed = {}

        def fake_mkdtemp(prefix, dir=None):
            root_dir.mkdir()
            return str(root_dir)

        def fake_check_abort_signal(fl_ctx, abort_signal):
            observed["enable_tensor_disk_offload"] = cell.ctx["enable_tensor_disk_offload"]
            observed["root_dir"] = cell.ctx[_TENSOR_DISK_OFFLOAD_ROOT_DIR]
            return True

        monkeypatch.setattr(tensor_disk_offload_context_module.tempfile, "mkdtemp", fake_mkdtemp)
        monkeypatch.setattr(controller, "_check_abort_signal", fake_check_abort_signal)
        monkeypatch.setattr(controller, "fire_event", lambda *args, **kwargs: None)

        controller.control_flow(Signal(), FLContext())

        assert observed["enable_tensor_disk_offload"] is True
        assert observed["root_dir"] == str(root_dir)
        assert cell.ctx["enable_tensor_disk_offload"] is False
        assert cell.ctx[_TENSOR_DISK_OFFLOAD_ROOT_DIR] is None
        assert not root_dir.exists()


class TestScatterAndGatherResultAdmission:
    @pytest.mark.parametrize("accepted", [False, True])
    def test_process_train_result_keeps_aggregator_decision_server_local_after_cleanup(self, accepted):
        from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather

        controller = ScatterAndGather()
        controller._current_round = 0
        controller.aggregator = MagicMock()
        controller.aggregator.accept.return_value = accepted
        controller.fire_event = MagicMock()
        fl_ctx = FLContext()
        task = Task(name=AppConstants.TASK_TRAIN, data=Shareable())
        client_task = ClientTask(client=Client("site-1", "token"), task=task)
        result = Shareable({"model": "unchanged"})
        client_task.result = result

        assert controller._process_train_result(client_task, fl_ctx) is None

        controller.aggregator.accept.assert_called_once_with(result, fl_ctx)
        assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is accepted
        assert [call.args[0] for call in controller.fire_event.call_args_list] == [
            AppEventType.BEFORE_CONTRIBUTION_ACCEPT,
            AppEventType.AFTER_CONTRIBUTION_ACCEPT,
        ]
        assert client_task.result is None
        assert result.get_return_code(default=None) is None
        assert task.completion_status is None


class TestScaffoldDownloadToDiskContext:
    def test_run_restores_context_and_cleans_root_dir(self, tmp_path, monkeypatch):
        from nvflare.app_common.app_constant import AlgorithmConstants
        from nvflare.app_common.workflows.scaffold import Scaffold

        controller = Scaffold(num_clients=1, num_rounds=1, enable_tensor_disk_offload=True)
        cell = _MockCell(enable_tensor_disk_offload=False)
        controller.engine = _MockEngine(cell)
        controller.fl_ctx = FLContext()
        controller.model = FLModel(params={"w": 1.0})
        controller._global_ctrl_weights = {"w": 0.0}
        controller.sample_clients = lambda _: ["site-1"]
        root_dir = tmp_path / "nvflare_tensor_offload_root"
        observed = {}

        def fake_mkdtemp(prefix, dir=None):
            root_dir.mkdir()
            return str(root_dir)

        def fake_send_model_and_wait(targets, data):
            observed["enable_tensor_disk_offload"] = cell.ctx["enable_tensor_disk_offload"]
            observed["root_dir"] = cell.ctx[_TENSOR_DISK_OFFLOAD_ROOT_DIR]
            return []

        monkeypatch.setattr(tensor_disk_offload_context_module.tempfile, "mkdtemp", fake_mkdtemp)
        controller.send_model_and_wait = fake_send_model_and_wait
        controller.aggregate = lambda results, aggregate_fn=None: FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            meta={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"w": 1.0}},
        )
        controller.update_model = lambda model, aggr_result: model
        controller.save_model = lambda model: None

        controller.run()

        assert observed["enable_tensor_disk_offload"] is True
        assert observed["root_dir"] == str(root_dir)
        assert controller._global_ctrl_weights == {"w": 1.0}
        assert cell.ctx["enable_tensor_disk_offload"] is False
        assert cell.ctx[_TENSOR_DISK_OFFLOAD_ROOT_DIR] is None
        assert not root_dir.exists()


class TestScaffoldControlValues:
    @staticmethod
    def _initialize_scaffold(params):
        from nvflare.app_common.workflows.scaffold import Scaffold

        controller = Scaffold(num_clients=1, num_rounds=1)
        controller.load_model = lambda: FLModel(params=params)
        controller.warning = lambda _: None
        engine = MagicMock()
        engine.get_component.return_value = None
        fl_ctx = FLContext()
        fl_ctx.put(ReservedKey.ENGINE, engine, private=True, sticky=False)
        controller.initialize(fl_ctx)
        return controller

    @staticmethod
    def _run_control_round(control, client_delta):
        from nvflare.app_common.app_constant import AlgorithmConstants
        from nvflare.app_common.workflows.scaffold import Scaffold

        controller = Scaffold(num_clients=1, num_rounds=1)
        controller.fl_ctx = FLContext()
        controller.model = FLModel(params={"w": copy.deepcopy(control)})
        controller._global_ctrl_weights = {"w": control}
        controller.sample_clients = lambda _: ["site-1"]
        sent = {}

        def send_model_and_wait(targets, data):
            sent["control"] = data.meta[AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL]["w"]
            return []

        controller.send_model_and_wait = send_model_and_wait
        controller.aggregate = lambda results, aggregate_fn=None: FLModel(
            params={"w": copy.deepcopy(control)},
            meta={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"w": client_delta}},
        )
        controller.update_model = lambda model, aggr_result: model
        controller.save_model = lambda model: None
        controller.run()
        return controller, sent

    def test_initialize_keeps_numpy_control_values_as_arrays(self):
        params = {"w": np.array([1.0, np.nan], dtype=np.float32)}

        controller = self._initialize_scaffold(params)

        control = controller._global_ctrl_weights["w"]
        assert isinstance(control, np.ndarray)
        assert control.dtype == np.float32
        np.testing.assert_array_equal(control, np.zeros_like(params["w"]))
        assert np.isnan(params["w"][1])

    def test_initialize_keeps_cpu_float32_control_values_as_tensors(self):
        torch = pytest.importorskip("torch")
        params = {"w": torch.tensor([1.0, float("nan")], dtype=torch.float32)}

        controller = self._initialize_scaffold(params)

        control = controller._global_ctrl_weights["w"]
        assert isinstance(control, torch.Tensor)
        assert control.dtype == torch.float32
        assert control.device.type == "cpu"
        assert torch.equal(control, torch.zeros_like(params["w"]))
        assert torch.isnan(params["w"][1])

    def test_initialize_keeps_cpu_bfloat16_control_values_as_tensors(self):
        torch = pytest.importorskip("torch")
        params = {"w": torch.tensor([1.0, float("nan")], dtype=torch.bfloat16)}

        controller = self._initialize_scaffold(params)

        control = controller._global_ctrl_weights["w"]
        assert isinstance(control, torch.Tensor)
        assert control.dtype == torch.bfloat16
        assert control.device.type == "cpu"
        assert torch.equal(control, torch.zeros_like(params["w"]))
        assert torch.isnan(params["w"][1])

    def test_initialize_keeps_cuda_control_values_as_tensors(self):
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available")
        params = {"w": torch.tensor([1.0, float("nan")], dtype=torch.float32, device="cuda")}

        controller = self._initialize_scaffold(params)

        control = controller._global_ctrl_weights["w"]
        assert isinstance(control, torch.Tensor)
        assert control.dtype == torch.float32
        assert control.device == params["w"].device
        assert torch.equal(control, torch.zeros_like(params["w"]))
        assert torch.isnan(params["w"][1])

    @pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
    def test_round_keeps_cpu_tensor_controls_when_client_delta_is_numpy(self, dtype_name):
        torch = pytest.importorskip("torch")
        dtype = getattr(torch, dtype_name)
        control = torch.zeros(2, dtype=dtype)

        controller, sent = self._run_control_round(control, np.ones(2, dtype=np.float32))

        assert sent["control"] is control
        assert sent["control"].dtype == dtype
        assert sent["control"].device.type == "cpu"
        assert controller._global_ctrl_weights["w"] is control
        assert torch.equal(control, torch.ones_like(control))

    def test_round_keeps_numpy_float32_controls_when_client_delta_is_numpy(self):
        control = np.zeros(2, dtype=np.float32)

        controller, sent = self._run_control_round(control, np.ones(2, dtype=np.float32))

        assert sent["control"] is control
        assert sent["control"].dtype == np.float32
        assert controller._global_ctrl_weights["w"] is control
        np.testing.assert_array_equal(control, np.ones_like(control))

    def test_round_accepts_parameter_only_delta_and_leaves_numpy_integer_buffer_control_unchanged(self):
        from nvflare.app_common.app_constant import AlgorithmConstants
        from nvflare.app_common.workflows.scaffold import Scaffold

        weight_control = np.zeros(2, dtype=np.float32)
        buffer_control = np.zeros((), dtype=np.int64)
        controller = Scaffold(num_clients=1, num_rounds=1)
        controller.fl_ctx = FLContext()
        controller.model = FLModel(
            params={"weight": np.ones(2, dtype=np.float32), "num_batches_tracked": np.ones((), dtype=np.int64)}
        )
        controller._global_ctrl_weights = {
            "weight": weight_control,
            "num_batches_tracked": buffer_control,
        }
        controller.sample_clients = lambda _: ["site-1"]
        controller.send_model_and_wait = lambda targets, data: []
        controller.aggregate = lambda results, aggregate_fn=None: FLModel(
            params=controller.model.params,
            meta={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"weight": np.ones(2, dtype=np.float32)}},
        )
        controller.update_model = lambda model, aggr_result: model
        controller.save_model = lambda model: None

        controller.run()

        np.testing.assert_array_equal(controller._global_ctrl_weights["weight"], np.ones_like(weight_control))
        assert controller._global_ctrl_weights["num_batches_tracked"] is buffer_control
        assert buffer_control.dtype == np.int64
        assert buffer_control == 0

    def test_round_initializes_control_for_newly_aggregated_parameter(self):
        from nvflare.app_common.app_constant import AlgorithmConstants
        from nvflare.app_common.workflows.scaffold import Scaffold

        controller = Scaffold(num_clients=1, num_rounds=1)
        controller.fl_ctx = FLContext()
        controller.model = FLModel(params={"weight": np.zeros(2, dtype=np.float32)})
        controller._global_ctrl_weights = {"weight": np.zeros(2, dtype=np.float32)}
        controller.sample_clients = lambda _: ["site-1"]
        controller.send_model_and_wait = lambda targets, data: []
        controller.aggregate = lambda results, aggregate_fn=None: FLModel(
            params={
                "weight": np.ones(2, dtype=np.float32),
                "head": np.ones(1, dtype=np.float32),
            },
            meta={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"head": np.array([0.5], dtype=np.float32)}},
        )
        controller.update_model = lambda model, aggr_result: aggr_result
        controller.save_model = lambda model: None

        controller.run()

        np.testing.assert_array_equal(controller._global_ctrl_weights["head"], np.array([0.5], dtype=np.float32))

    def test_round_rejects_control_delta_for_unknown_model_parameter(self):
        from nvflare.app_common.app_constant import AlgorithmConstants
        from nvflare.app_common.workflows.scaffold import Scaffold

        controller = Scaffold(num_clients=1, num_rounds=1)
        controller.fl_ctx = FLContext()
        controller.model = FLModel(params={"weight": np.zeros(2, dtype=np.float32)})
        controller._global_ctrl_weights = {"weight": np.zeros(2, dtype=np.float32)}
        controller.sample_clients = lambda _: ["site-1"]
        controller.send_model_and_wait = lambda targets, data: []
        controller.aggregate = lambda results, aggregate_fn=None: FLModel(
            params={"weight": np.ones(2, dtype=np.float32)},
            meta={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"unknown": np.ones(1, dtype=np.float32)}},
        )
        controller.update_model = lambda model, aggr_result: aggr_result
        controller.save_model = lambda model: None

        with pytest.raises(RuntimeError, match="unknown model parameter 'unknown'"):
            controller.run()

    def test_round_keeps_cuda_tensor_controls_when_client_delta_is_numpy(self):
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA is not available")
        control = torch.zeros(2, dtype=torch.float32, device="cuda")

        controller, sent = self._run_control_round(control, np.ones(2, dtype=np.float32))

        assert sent["control"] is control
        assert sent["control"].dtype == torch.float32
        assert sent["control"].device == control.device
        assert controller._global_ctrl_weights["w"] is control
        assert torch.equal(control, torch.ones_like(control))


class TestFedAvgWorkflowEvents:
    @pytest.mark.parametrize(
        ("fedprox_mu", "expected"),
        [(None, None), (0.0, None), (0.25, 0.25)],
    )
    def test_fedprox_metadata_is_set_or_omitted_on_every_training_round(self, fedprox_mu, expected):
        initial_model = FLModel(
            params={"w": 1.0},
            meta={AlgorithmConstants.FEDPROX_MU: 99.0},
        )
        controller = FedAvg(num_clients=1, num_rounds=2, model=initial_model, fedprox_mu=fedprox_mu)
        controller.fl_ctx = FLContext()
        controller.abort_signal = Signal()
        controller.sample_clients = lambda _: ["site-1"]
        sent_metadata = []
        controller.send_model = lambda **kwargs: sent_metadata.append(dict(kwargs["data"].meta))
        controller.get_num_standing_tasks = lambda: 0
        controller._get_aggregated_result = lambda: FLModel(params={"w": 1.0})
        controller.update_model = lambda model, aggr_result: model
        controller.save_model = lambda model: None

        controller.run()

        assert len(sent_metadata) == 2
        for metadata in sent_metadata:
            if expected is None:
                assert AlgorithmConstants.FEDPROX_MU not in metadata
            else:
                assert metadata[AlgorithmConstants.FEDPROX_MU] == expected

    def test_run_fires_round_started_and_before_aggregation_once_per_round(self):
        controller = FedAvg(num_clients=1, num_rounds=2, model={"w": 1.0})
        controller.fl_ctx = FLContext()
        controller.abort_signal = Signal()
        controller.sample_clients = lambda _: ["site-1"]
        controller.send_model = lambda **kwargs: None
        controller.get_num_standing_tasks = lambda: 0
        controller._get_aggregated_result = lambda: FLModel(params={"w": 1.0})
        controller.update_model = lambda model, aggr_result: model
        controller.save_model = lambda model: None

        with patch.object(controller, "event") as mock_event:
            controller.run()

        round_started_calls = [c for c in mock_event.call_args_list if c.args[0] == AppEventType.ROUND_STARTED]
        before_aggr_calls = [c for c in mock_event.call_args_list if c.args[0] == AppEventType.BEFORE_AGGREGATION]

        assert len(round_started_calls) == 2
        assert len(before_aggr_calls) == 2

    def test_process_result_sets_current_round_on_fl_ctx(self):
        controller = FedAvg(num_clients=1)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 1, private=True, sticky=True)

        task_data = Shareable()
        task_data.set_header(AppConstants.CURRENT_ROUND, 3)
        result = FLModelUtils.to_shareable(FLModel(params={"w": 1.0}))
        result.set_header(AppConstants.CURRENT_ROUND, 3)

        task = Task(
            name=AppConstants.TASK_TRAIN,
            data=task_data,
            props={AppConstants.META_DATA: {}},
        )
        client_task = ClientTask(client=Client("site-1", "token"), task=task)
        client_task.result = result

        with patch.object(controller, "event"):
            controller._process_result(client_task, fl_ctx)

        assert fl_ctx.get_prop(AppConstants.CURRENT_ROUND) == 3
        detail = fl_ctx.get_prop_detail(AppConstants.CURRENT_ROUND)
        assert detail["private"] is True
        assert detail["sticky"] is True

    def test_process_result_preserves_non_sticky_current_round_on_fl_ctx(self):
        controller = FedAvg(num_clients=1)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 1, private=True, sticky=False)

        task_data = Shareable()
        task_data.set_header(AppConstants.CURRENT_ROUND, 3)
        result = FLModelUtils.to_shareable(FLModel(params={"w": 1.0}))
        result.set_header(AppConstants.CURRENT_ROUND, 3)

        task = Task(
            name=AppConstants.TASK_TRAIN,
            data=task_data,
            props={AppConstants.META_DATA: {}},
        )
        client_task = ClientTask(client=Client("site-1", "token"), task=task)
        client_task.result = result

        with (
            patch.object(controller, "event"),
            patch.object(fl_ctx.logger, "warning") as mock_warning,
        ):
            controller._process_result(client_task, fl_ctx)

        assert fl_ctx.get_prop(AppConstants.CURRENT_ROUND) == 3
        detail = fl_ctx.get_prop_detail(AppConstants.CURRENT_ROUND)
        assert detail["private"] is True
        assert detail["sticky"] is False
        mock_warning.assert_not_called()

    def test_process_result_clears_training_result_after_accept_events(self):
        controller = FedAvg(num_clients=1)
        fl_ctx = FLContext()

        task_data = Shareable()
        result = FLModelUtils.to_shareable(FLModel(params={"w": 1.0}))
        task = Task(
            name=AppConstants.TASK_TRAIN,
            data=task_data,
            props={AppConstants.META_DATA: {}},
        )
        client_task = ClientTask(client=Client("site-1", "token"), task=task)
        client_task.result = result

        training_results_seen = []
        accepted_flags_seen = []

        def record_training_result(event_type):
            if event_type == AppEventType.AFTER_CONTRIBUTION_ACCEPT:
                training_results_seen.append(fl_ctx.get_prop(AppConstants.TRAINING_RESULT))
                accepted_flags_seen.append(fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED))

        with patch.object(controller, "event", side_effect=record_training_result):
            controller._process_result(client_task, fl_ctx)

        assert training_results_seen == [result]
        assert accepted_flags_seen == [True]
        assert fl_ctx.get_prop(AppConstants.TRAINING_RESULT) is None
        detail = fl_ctx.get_prop_detail(AppConstants.TRAINING_RESULT)
        assert detail["private"] is True
        assert detail["sticky"] is False

    def test_process_result_publishes_rejected_contribution(self):
        controller = FedAvg(num_clients=1)
        fl_ctx = FLContext()
        task = Task(name=AppConstants.TASK_TRAIN, data=Shareable(), props={AppConstants.META_DATA: {}})
        client_task = ClientTask(client=Client("site-1", "token"), task=task)
        client_task.result = Shareable()
        accepted_flags_seen = []

        def record_acceptance(event_type):
            if event_type == AppEventType.AFTER_CONTRIBUTION_ACCEPT:
                accepted_flags_seen.append(fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED))

        with (
            patch.object(controller, "_accept_train_result", return_value=False),
            patch.object(controller, "event", side_effect=record_acceptance),
        ):
            controller._process_result(client_task, fl_ctx)

        assert accepted_flags_seen == [False]

    def test_process_result_publishes_callback_skip_as_rejected(self):
        controller = FedAvg(num_clients=1)
        fl_ctx = FLContext()
        result = FLModelUtils.to_shareable(FLModel(params={"w": 1.0}))
        task = Task(
            name=AppConstants.TASK_TRAIN,
            data=Shareable(),
            props={AppConstants.META_DATA: {}, AppConstants.TASK_PROP_CALLBACK: lambda _: False},
        )
        client_task = ClientTask(client=Client("site-1", "token"), task=task)
        client_task.result = result
        accepted_flags_seen = []

        def record_acceptance(event_type):
            if event_type == AppEventType.AFTER_CONTRIBUTION_ACCEPT:
                accepted_flags_seen.append(fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED))

        with patch.object(controller, "event", side_effect=record_acceptance):
            controller._process_result(client_task, fl_ctx)

        assert accepted_flags_seen == [False]
        assert controller._results == []
        assert client_task.result is None

    def test_process_result_publishes_conversion_failure_as_rejected(self):
        controller = FedAvg(num_clients=1)
        fl_ctx = FLContext()
        task = Task(name=AppConstants.TASK_TRAIN, data=Shareable(), props={AppConstants.META_DATA: {}})
        client_task = ClientTask(client=Client("site-1", "token"), task=task)
        client_task.result = Shareable()
        accepted_flags_seen = []

        def record_acceptance(event_type):
            if event_type == AppEventType.AFTER_CONTRIBUTION_ACCEPT:
                accepted_flags_seen.append(fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED))

        with (
            patch.object(controller, "_accept_train_result", return_value=True),
            patch.object(FLModelUtils, "from_shareable", side_effect=ValueError("bad model")),
            patch.object(controller, "event", side_effect=record_acceptance),
        ):
            controller._process_result(client_task, fl_ctx)

        assert accepted_flags_seen == [False]
        assert controller._results == []
        assert client_task.result is None

    def test_process_result_returns_rejection_for_handled_callback_failure(self):
        controller = FedAvg(num_clients=1)
        fl_ctx = FLContext()
        callback = MagicMock(side_effect=RuntimeError("aggregator callback failed"))
        task = Task(
            name=AppConstants.TASK_TRAIN,
            data=Shareable(),
            props={AppConstants.META_DATA: {}, AppConstants.TASK_PROP_CALLBACK: callback},
        )
        client_task = ClientTask(client=Client("site-1", "token"), task=task)
        result = FLModelUtils.to_shareable(FLModel(params={"w": 1.0}))
        client_task.result = result

        with patch.object(controller, "event"), patch.object(controller, "error") as log_error:
            controller._process_result(client_task, fl_ctx)

        callback.assert_called_once()
        log_error.assert_called_once()
        assert fl_ctx.get_prop(AppConstants.AGGREGATION_ACCEPTED) is False
        assert fl_ctx.get_prop(AppConstants.TRAINING_RESULT) is None
        assert client_task.result is None
        assert task.completion_status is None

    def test_process_result_releases_raw_in_memory_training_result(self):
        import gc
        import weakref

        import torch

        controller = FedAvg(num_clients=1)
        fl_ctx = FLContext()

        tensor = torch.ones((1,), dtype=torch.float32)
        tensor_ref = weakref.ref(tensor)
        result = FLModelUtils.to_shareable(FLModel(params={"w": tensor}))

        task_data = Shareable()
        task = Task(
            name=AppConstants.TASK_TRAIN,
            data=task_data,
            props={AppConstants.META_DATA: {}, AppConstants.TASK_PROP_CALLBACK: lambda _: None},
        )
        client_task = ClientTask(client=Client("site-1", "token"), task=task)
        client_task.result = result

        tensor = None
        result = None

        with patch.object(controller, "event"):
            controller._process_result(client_task, fl_ctx)

        assert client_task.result is None
        gc.collect()

        assert fl_ctx.get_prop(AppConstants.TRAINING_RESULT) is None
        assert tensor_ref() is None

    def test_broadcast_model_does_not_fire_round_started(self):
        controller = FedAvg(num_clients=1)
        controller.fl_ctx = FLContext()
        mock_engine = MagicMock()
        mock_engine.get_clients.return_value = ["site-1"]
        controller.engine = mock_engine
        model = FLModel(params={"w": 1.0}, current_round=2)

        with (
            patch.object(controller, "broadcast") as mock_broadcast,
            patch.object(controller, "fire_event") as mock_fire,
        ):
            controller.broadcast_model(data=model, blocking=False, callback=lambda _: None)

        round_started_calls = [c for c in mock_fire.call_args_list if c.args[0] == AppEventType.ROUND_STARTED]
        assert len(round_started_calls) == 0
        mock_broadcast.assert_called_once()

    def test_run_sets_num_rounds_sticky_consistently(self):
        controller = FedAvg(num_clients=1, num_rounds=1, model={"w": 1.0})
        controller.fl_ctx = FLContext()
        controller.abort_signal = Signal()
        controller.sample_clients = lambda _: ["site-1"]
        controller.send_model = lambda **kwargs: None
        controller.get_num_standing_tasks = lambda: 0
        controller._get_aggregated_result = lambda: FLModel(params={"w": 1.0})
        controller.update_model = lambda model, aggr_result: model
        controller.save_model = lambda model: None

        with patch.object(controller.fl_ctx, "set_prop", wraps=controller.fl_ctx.set_prop) as mock_set_prop:
            controller.run()

        num_round_calls = [c for c in mock_set_prop.call_args_list if c.args and c.args[0] == AppConstants.NUM_ROUNDS]
        assert len(num_round_calls) > 0
        assert all(c.kwargs.get("sticky") is False for c in num_round_calls)


class TestScaffoldAggregation:
    """Test Scaffold aggregation behavior."""

    @staticmethod
    def _scaffold_result(client_name, params, ctrl_diff, metrics, num_steps):
        from nvflare.app_common.app_constant import AlgorithmConstants

        return FLModel(
            params=params,
            params_type=ParamsType.FULL,
            metrics=metrics,
            current_round=0,
            meta={
                "client_name": client_name,
                FLMetaKey.NUM_STEPS_CURRENT_ROUND: num_steps,
                AlgorithmConstants.SCAFFOLD_CTRL_DIFF: ctrl_diff,
            },
        )

    def test_missing_scaffold_ctrl_diff_raises_clear_error(self):
        """Test missing scaffold control diff raises a clear, framework-neutral error."""
        import re

        import pytest

        from nvflare.app_common.app_constant import AlgorithmConstants
        from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

        result = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            current_round=0,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        assert AlgorithmConstants.SCAFFOLD_CTRL_DIFF not in result.meta

        expected_msg = (
            f"Client 'site-1' did not return required "
            f"FLModel.meta['{AlgorithmConstants.SCAFFOLD_CTRL_DIFF}'] for Scaffold aggregation."
        )

        with pytest.raises(ValueError, match=re.escape(expected_msg)):
            scaffold_aggregate_fn([result])

    def test_scaffold_aggregate_fn_success_path(self):
        """Test scaffold_aggregate_fn aggregates model params and control diffs when present."""
        from nvflare.app_common.app_constant import AlgorithmConstants
        from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            current_round=0,
            meta={
                "client_name": "site-1",
                FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1,
                AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"w": 2.0},
            },
        )
        result2 = FLModel(
            params={"w": 3.0},
            params_type=ParamsType.FULL,
            current_round=0,
            meta={
                "client_name": "site-2",
                FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1,
                AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"w": 4.0},
            },
        )

        aggr_result = scaffold_aggregate_fn([result1, result2])

        assert aggr_result.params["w"] == 2.0
        assert aggr_result.meta[AlgorithmConstants.SCAFFOLD_CTRL_DIFF]["w"] == 3.0
        assert aggr_result.meta["nr_aggregated"] == 2
        assert aggr_result.meta["current_round"] == 0
        metrics_info = aggr_result.meta[AppConstants.METRICS_AGGREGATION_INFO]
        assert metrics_info["metric_source"] == "client_reported_flmodel_metrics"
        assert metrics_info["aggregation"]["method"] == "weighted_average"

    def test_scaffold_bfloat16_means_preserve_model_and_control_updates(self):
        torch = pytest.importorskip("torch")
        from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

        control = AlgorithmConstants.SCAFFOLD_CTRL_DIFF
        results = [
            FLModel(
                params={"w": torch.tensor([1.0], dtype=torch.bfloat16)},
                meta={
                    "client_name": f"site-{i}",
                    FLMetaKey.NUM_STEPS_CURRENT_ROUND: steps,
                    control: {"w": torch.tensor([-2.0], dtype=torch.bfloat16)},
                },
            )
            for i, steps in enumerate((256, 1, 1))
        ]
        result = scaffold_aggregate_fn(results)
        for value, expected in [(result.params["w"], 1.0), (result.meta[control]["w"], -2.0)]:
            assert value.dtype == torch.bfloat16
            assert value.item() == expected

    def test_scaffold_aggregate_fn_aggregates_generic_numeric_metrics_with_step_weights(self):
        """Test Scaffold aggregates metric keys generically with client local-step weights."""
        from nvflare.app_common.app_constant import AlgorithmConstants
        from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

        result1 = self._scaffold_result(
            client_name="site-1",
            params={"w": 1.0},
            ctrl_diff={"w": 2.0},
            metrics={"loss": 0.2, "accuracy": 0.8},
            num_steps=2,
        )
        result2 = self._scaffold_result(
            client_name="site-2",
            params={"w": 5.0},
            ctrl_diff={"w": 6.0},
            metrics={"loss": 0.8, "accuracy": 0.2},
            num_steps=6,
        )

        aggr_result = scaffold_aggregate_fn([result1, result2])

        assert aggr_result.params["w"] == pytest.approx(4.0)
        assert aggr_result.meta[AlgorithmConstants.SCAFFOLD_CTRL_DIFF]["w"] == pytest.approx(5.0)
        assert aggr_result.metrics == {
            "loss": pytest.approx(0.65),
            "accuracy": pytest.approx(0.35),
        }

    def test_scaffold_aggregate_fn_filters_non_aggregatable_metrics(self):
        """Test Scaffold skips unsupported metric values while preserving numeric metrics."""
        from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

        result1 = self._scaffold_result(
            client_name="site-1",
            params={"w": 1.0},
            ctrl_diff={"w": 2.0},
            metrics={"loss": 0.2, "meta": {"site": "site-1"}, "tags": ["a"], "run_name": "r1"},
            num_steps=1,
        )
        result2 = self._scaffold_result(
            client_name="site-2",
            params={"w": 3.0},
            ctrl_diff={"w": 4.0},
            metrics={"loss": 0.6, "meta": {"site": "site-2"}, "tags": ["b"], "run_name": "r2"},
            num_steps=1,
        )

        aggr_result = scaffold_aggregate_fn([result1, result2])

        assert aggr_result.metrics is not None
        assert aggr_result.metrics["loss"] == pytest.approx(0.4)
        assert "meta" not in aggr_result.metrics
        assert "tags" not in aggr_result.metrics
        assert "run_name" not in aggr_result.metrics

    def test_scaffold_aggregate_fn_none_metrics_disable_round_metrics(self):
        """Test Scaffold matches BaseFedAvg when any client returns metrics=None."""
        from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

        result1 = self._scaffold_result(
            client_name="site-1",
            params={"w": 1.0},
            ctrl_diff={"w": 2.0},
            metrics=None,
            num_steps=1,
        )
        result2 = self._scaffold_result(
            client_name="site-2",
            params={"w": 3.0},
            ctrl_diff={"w": 4.0},
            metrics={"loss": 0.6},
            num_steps=1,
        )

        aggr_result = scaffold_aggregate_fn([result1, result2])

        assert aggr_result.metrics is None


class TestFedAvgAggregationWeights:
    """Test FedAvg aggregation weights."""

    def test_aggregation_weights_applied(self):
        """Test per-client aggregation weights are applied."""
        controller = FedAvg(
            num_clients=2,
            aggregation_weights={"site-1": 2.0, "site-2": 1.0},
        )

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        # Result from site-1 with weight 2.0
        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
        # Result from site-2 with weight 1.0
        result2 = FLModel(
            params={"w": 4.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        # Weighted average: (1.0*2.0 + 4.0*1.0) / (2.0 + 1.0) = 6.0/3.0 = 2.0
        assert aggr_result.params["w"] == 2.0

    def test_aggregation_weights_combined_with_num_steps(self):
        """Test aggregation_weights combined with NUM_STEPS_CURRENT_ROUND.

        Weight formula: weight = aggregation_weight * n_iter
        """
        controller = FedAvg(
            num_clients=2,
            aggregation_weights={"site-1": 2.0, "site-2": 1.0},
        )

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        # site-1: weight=2.0, n_iter=10 -> total_weight = 20
        result1 = FLModel(
            params={"w": 1.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 10},
        )
        # site-2: weight=1.0, n_iter=30 -> total_weight = 30
        result2 = FLModel(
            params={"w": 6.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 30},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        # Weighted average: (1.0*20 + 6.0*30) / (20 + 30) = (20 + 180) / 50 = 200/50 = 4.0
        assert aggr_result.params["w"] == 4.0

    def test_aggregation_weights_with_different_num_steps(self):
        """Test aggregation without explicit weights uses NUM_STEPS_CURRENT_ROUND only."""
        controller = FedAvg(num_clients=2)  # No aggregation_weights

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        # site-1: n_iter=100
        result1 = FLModel(
            params={"w": 2.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 100},
        )
        # site-2: n_iter=300
        result2 = FLModel(
            params={"w": 6.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 300},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        # Weighted average: (2.0*100 + 6.0*300) / (100 + 300) = (200 + 1800) / 400 = 2000/400 = 5.0
        assert aggr_result.params["w"] == 5.0

    def test_streaming_aggregation_sanitizes_invalid_num_steps(self):
        """Test invalid client step counts cannot become negative streaming aggregation weights."""
        controller = FedAvg(num_clients=2)

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller._site_metric_weights = {}
        controller.current_round = 0

        result1 = FLModel(
            params={"w": 2.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.2},
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: -100},
        )
        result2 = FLModel(
            params={"w": 6.0},
            params_type=ParamsType.FULL,
            metrics={"loss": 0.6},
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 3},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        assert aggr_result.params["w"] == pytest.approx(5.0)
        assert aggr_result.metrics == {"loss": pytest.approx(0.5)}
        site_weights = aggr_result.meta[AppConstants.METRICS_AGGREGATION_INFO]["site_weights"]
        assert site_weights == [
            {"name": "site-1", "weight": 1.0, "weight_key": "effective_fedavg_metric_weight"},
            {"name": "site-2", "weight": 3.0, "weight_key": "effective_fedavg_metric_weight"},
        ]

    def test_aggregation_with_multi_value_state_dict(self):
        """Test aggregation with state dict containing multiple parameters."""
        controller = FedAvg(
            num_clients=2,
            aggregation_weights={"site-1": 1.0, "site-2": 3.0},
        )

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 2
        controller._params_type = None
        controller.current_round = 0

        # site-1: multiple params, weight=1, n_iter=10 -> total=10
        result1 = FLModel(
            params={"layer1.weight": 1.0, "layer1.bias": 0.5, "layer2.weight": 2.0, "layer2.bias": 0.1},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 10},
        )
        # site-2: weight=3, n_iter=10 -> total=30
        result2 = FLModel(
            params={"layer1.weight": 5.0, "layer1.bias": 2.5, "layer2.weight": 6.0, "layer2.bias": 0.5},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 10},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)

        aggr_result = controller._get_aggregated_result()
        # Total weights: 10 + 30 = 40
        # layer1.weight: (1.0*10 + 5.0*30) / 40 = 160/40 = 4.0
        assert aggr_result.params["layer1.weight"] == 4.0
        # layer1.bias: (0.5*10 + 2.5*30) / 40 = 80/40 = 2.0
        assert aggr_result.params["layer1.bias"] == 2.0
        # layer2.weight: (2.0*10 + 6.0*30) / 40 = 200/40 = 5.0
        assert aggr_result.params["layer2.weight"] == 5.0
        # layer2.bias: (0.1*10 + 0.5*30) / 40 = 16/40 = 0.4
        assert aggr_result.params["layer2.bias"] == 0.4

    def test_aggregation_three_clients_varied_weights_and_steps(self):
        """Test aggregation with 3 clients having different weights and num_steps."""
        controller = FedAvg(
            num_clients=3,
            aggregation_weights={"site-1": 1.0, "site-2": 2.0, "site-3": 0.5},
        )

        from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

        controller._aggr_helper = WeightedAggregationHelper()
        controller._aggr_metrics_helper = WeightedAggregationHelper()
        controller._all_metrics = True
        controller._received_count = 0
        controller._expected_count = 3
        controller._params_type = None
        controller.current_round = 0

        # site-1: weight=1.0, n_iter=100 -> total=100
        result1 = FLModel(
            params={"w": 10.0, "b": 1.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 100},
        )
        # site-2: weight=2.0, n_iter=50 -> total=100
        result2 = FLModel(
            params={"w": 20.0, "b": 2.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-2", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 50},
        )
        # site-3: weight=0.5, n_iter=200 -> total=100
        result3 = FLModel(
            params={"w": 30.0, "b": 3.0},
            params_type=ParamsType.FULL,
            meta={"client_name": "site-3", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 200},
        )

        controller._aggregate_one_result(result1)
        controller._aggregate_one_result(result2)
        controller._aggregate_one_result(result3)

        aggr_result = controller._get_aggregated_result()
        # Total weights: 100 + 100 + 100 = 300
        # w: (10*100 + 20*100 + 30*100) / 300 = 6000/300 = 20.0
        assert aggr_result.params["w"] == 20.0
        # b: (1*100 + 2*100 + 3*100) / 300 = 600/300 = 2.0
        assert aggr_result.params["b"] == 2.0


class TestFedAvgLoadSaveModel:
    """Test FedAvg load_model and save_model overrides."""

    @pytest.mark.parametrize("filename", ["models/global.fobs", "../outside.fobs"])
    def test_file_paths_stay_under_run_dir(self, tmp_path, filename):
        run_dir = tmp_path / "job"
        (run_dir / "models").mkdir(parents=True)
        controller = FedAvg(persistor_id="", save_filename=filename)
        controller.get_run_dir = MagicMock(return_value=str(run_dir))
        model = FLModel(params={"w": 2.0})

        if filename.startswith("../"):
            with pytest.raises(ValueError, match="must stay inside"):
                controller.save_model(model)
            with pytest.raises(ValueError, match="must stay inside"):
                controller.load_model()
            assert not (tmp_path / "outside.fobs").exists()
        else:
            controller.save_model(model)
            assert (run_dir / filename).is_file()
            assert controller.load_model().params == model.params

    def test_load_model_with_persistor(self):
        """Test load_model delegates to parent when persistor is available."""
        controller = FedAvg()
        # When persistor is set, it should use parent's load_model
        # We can't fully test this without mocking, but we verify the logic exists
        assert hasattr(controller, "load_model")
        assert hasattr(controller, "save_model")

    def test_load_model_returns_empty_flmodel_when_no_config(self):
        """Test load_model returns empty FLModel when no persistor or save_filename."""
        controller = FedAvg()
        controller.persistor = None
        controller.save_filename = None

        result = controller.load_model()

        assert isinstance(result, FLModel)
        assert result.params == {}

    def test_save_model_file_and_load_model_file_defaults(self):
        """Test default save_model_file and load_model_file use FOBS."""
        controller = FedAvg()
        # Verify methods exist
        assert hasattr(controller, "save_model_file")
        assert hasattr(controller, "load_model_file")

    @pytest.mark.parametrize("save_filename", ["{outside}", "../outside.pt"])
    @pytest.mark.parametrize("operation", ["load", "save"])
    def test_rejects_model_paths_outside_run_dir(self, tmp_path, save_filename, operation):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        outside = str(tmp_path / "outside.pt")
        controller = FedAvg(save_filename=save_filename.format(outside=outside))
        controller.persistor = None
        controller.get_run_dir = MagicMock(return_value=str(run_dir))

        with pytest.raises(ValueError, match="save_filename"):
            if operation == "load":
                controller.load_model()
            else:
                controller.save_model(FLModel(params={}))

    def test_accepts_model_path_under_run_dir(self, tmp_path):
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        controller = FedAvg(save_filename="models/model.pt")
        controller.persistor = None
        controller.get_run_dir = MagicMock(return_value=str(run_dir))
        controller.save_model_file = MagicMock()
        model = FLModel(params={})

        controller.save_model(model)

        controller.save_model_file.assert_called_once_with(model, str(run_dir / "models" / "model.pt"))


class TestPTFedAvgModel:
    """Test PTFedAvg model type handling."""

    def test_model_with_nn_module(self):
        """Test model with torch.nn.Module extracts state_dict."""
        import torch.nn as nn

        class SimpleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(10, 5)

        from nvflare.app_opt.pt.fedavg import PTFedAvg

        model = SimpleModel()
        controller = PTFedAvg(model=model)

        # model should be converted to state_dict (OrderedDict)
        assert controller.model is not None
        assert isinstance(controller.model, dict)
        assert "linear.weight" in controller.model
        assert "linear.bias" in controller.model

    def test_model_with_dict(self):
        """Test model with dict is passed through."""
        from nvflare.app_opt.pt.fedavg import PTFedAvg

        model_dict = {"layer1.weight": [1.0, 2.0, 3.0]}
        controller = PTFedAvg(model=model_dict)

        assert controller.model == model_dict

    def test_model_with_flmodel(self):
        """Test model with FLModel is passed through."""
        from nvflare.app_opt.pt.fedavg import PTFedAvg

        fl_model = FLModel(params={"w": 1.0})
        controller = PTFedAvg(model=fl_model)

        assert controller.model is fl_model

    def test_model_with_none(self):
        """Test model with None is allowed."""
        from nvflare.app_opt.pt.fedavg import PTFedAvg

        controller = PTFedAvg(model=None)

        assert controller.model is None

    def test_model_with_invalid_type_raises_error(self):
        """Test model with invalid type raises TypeError."""
        import pytest

        from nvflare.app_opt.pt.fedavg import PTFedAvg

        with pytest.raises(TypeError, match="model must be"):
            PTFedAvg(model="invalid_string")  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="model must be"):
            PTFedAvg(model=12345)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="model must be"):
            PTFedAvg(model=[1, 2, 3])  # type: ignore[arg-type]

    def test_task_name_parameter(self):
        """Test task_name parameter is passed correctly."""
        from nvflare.app_opt.pt.fedavg import PTFedAvg

        controller = PTFedAvg(task_name="validate")
        assert controller.task_name == "validate"

        controller2 = PTFedAvg()
        assert controller2.task_name == "train"  # default

    def test_backward_compatibility_alias(self):
        """Test PTFedAvgEarlyStopping alias still works for backward compatibility."""
        from nvflare.app_opt.pt.fedavg import PTFedAvg, PTFedAvgEarlyStopping

        # Verify alias points to same class
        assert PTFedAvgEarlyStopping is PTFedAvg

        # Verify can instantiate with old name
        controller = PTFedAvgEarlyStopping(num_clients=2, num_rounds=3)
        assert isinstance(controller, PTFedAvg)
        assert controller.num_clients == 2
        assert controller.num_rounds == 3


class TestPTFedAvgModelPersistence:
    """Test PTFedAvg save_model_file and load_model_file methods."""

    def test_save_and_load_model_file_roundtrip(self, tmp_path):
        """Test save_model_file and load_model_file work correctly with PyTorch."""
        import torch

        from nvflare.app_opt.pt.fedavg import PTFedAvg

        controller = PTFedAvg()

        # Create model with PyTorch tensors
        model = FLModel(
            params={"weight": torch.tensor([1.0, 2.0, 3.0]), "bias": torch.tensor([0.5])},
            metrics={"accuracy": 0.85},
        )
        filepath = str(tmp_path / "test_model.pt")
        controller.get_run_dir = MagicMock(return_value=str(tmp_path))

        # Save and load
        controller.save_model_file(model, filepath)
        loaded = controller.load_model_file(filepath)

        # Verify params
        assert torch.equal(loaded.params["weight"], model.params["weight"])
        assert torch.equal(loaded.params["bias"], model.params["bias"])
        # Verify metadata
        assert loaded.metrics == model.metrics

    def test_load_model_file_without_metadata(self, tmp_path):
        """Test load_model_file works when metadata file doesn't exist."""
        import torch

        from nvflare.app_opt.pt.fedavg import PTFedAvg

        controller = PTFedAvg()

        # Create a model file without metadata
        params = {"weight": torch.tensor([1.0, 2.0])}
        filepath = str(tmp_path / "model_no_metadata.pt")
        torch.save(params, filepath)
        controller.get_run_dir = MagicMock(return_value=str(tmp_path))

        # Load without metadata file
        loaded = controller.load_model_file(filepath)

        assert torch.equal(loaded.params["weight"], params["weight"])
        assert loaded.metrics is None  # No metadata

    @pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlink support required")
    @pytest.mark.parametrize("operation", ["load", "save"])
    def test_rejects_metadata_sidecar_symlink_escape(self, tmp_path, operation):
        import torch

        from nvflare.app_opt.pt.fedavg import PTFedAvg

        filepath = tmp_path / "model.pt"
        torch.save({"weight": torch.tensor([1.0])}, filepath)
        outside = tmp_path.parent / f"{tmp_path.name}-outside.metadata"
        outside.write_bytes(b"outside must remain unchanged")
        metadata = tmp_path / "model.pt.metadata"
        metadata.symlink_to(outside)
        controller = PTFedAvg()
        controller.get_run_dir = MagicMock(return_value=str(tmp_path))

        with pytest.raises(ValueError, match="model metadata path"):
            if operation == "load":
                controller.load_model_file(str(filepath))
            else:
                controller.save_model_file(FLModel(params={"weight": torch.tensor([2.0])}), str(filepath))
        assert outside.read_bytes() == b"outside must remain unchanged"

    @pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlink support required")
    def test_allows_metadata_sidecar_symlink_within_run_directory(self, tmp_path):
        import torch

        from nvflare.app_opt.pt.fedavg import PTFedAvg

        models = tmp_path / "models"
        metadata = tmp_path / "metadata"
        models.mkdir()
        metadata.mkdir()
        filepath = models / "current.pt"
        sidecar = models / "current.pt.metadata"
        sidecar.symlink_to("../metadata/current.metadata")
        controller = PTFedAvg()
        controller.get_run_dir = MagicMock(return_value=str(tmp_path))
        model = FLModel(params={"weight": torch.tensor([1.0])}, metrics={"accuracy": 0.95})

        controller.save_model_file(model, str(filepath))
        loaded = controller.load_model_file(str(filepath))

        assert loaded.metrics == {"accuracy": 0.95}
        assert (metadata / "current.metadata").is_file()

    @pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlink support required")
    def test_checkpoint_alias_preserves_its_metadata_sidecar(self, tmp_path):
        import torch

        from nvflare.app_opt.pt.fedavg import PTFedAvg

        target = tmp_path / "target.pt"
        alias = tmp_path / "current.pt"
        alias.symlink_to(target)
        controller = PTFedAvg(save_filename=alias.name)
        controller.persistor = None
        controller.get_run_dir = MagicMock(return_value=str(tmp_path))
        model = FLModel(params={"weight": torch.tensor([1.0])}, metrics={"accuracy": 0.95})

        controller.save_model(model)
        loaded = controller.load_model()

        assert loaded.metrics == {"accuracy": 0.95}
        assert (tmp_path / "current.pt.metadata").is_file()
        assert not (tmp_path / "target.pt.metadata").exists()

    @pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlink support required")
    @pytest.mark.parametrize("metadata_layout", ["target", "both", "neither", "escaping_target"])
    def test_load_checkpoint_alias_with_legacy_metadata(self, tmp_path, metadata_layout):
        import torch

        from nvflare.app_opt.pt.fedavg import PTFedAvg

        run_dir = tmp_path / "run"
        run_dir.mkdir()
        target = run_dir / "target.pt"
        alias = run_dir / "current.pt"
        alias.symlink_to(target.name)
        controller = PTFedAvg(persistor_id="", save_filename=alias.name)
        controller.get_run_dir = MagicMock(return_value=str(run_dir))
        model = FLModel(params={"weight": torch.tensor([1.0])}, metrics={"accuracy": 0.85})
        # Reproduce the old layout: weights and metadata named after the target.
        controller.save_model_file(model, str(target))
        target_metadata = run_dir / "target.pt.metadata"
        if metadata_layout == "both":
            model.metrics = {"accuracy": 0.95}
            controller.save_model(model)
        elif metadata_layout in {"neither", "escaping_target"}:
            target_metadata.unlink()
        if metadata_layout == "escaping_target":
            outside = tmp_path / "outside.metadata"
            outside.write_bytes(b"outside must not be deserialized")
            target_metadata.symlink_to(outside)
            with patch("nvflare.app_opt.pt.fedavg.fobs.loadf") as load_metadata:
                with pytest.raises(ValueError, match="model metadata path"):
                    controller.load_model()
                load_metadata.assert_not_called()
            return

        loaded = controller.load_model()

        assert torch.equal(loaded.params["weight"], model.params["weight"])
        assert loaded.metrics == (None if metadata_layout == "neither" else model.metrics)

    def test_run_registers_tensor_decomposer(self):
        """Test that run() registers TensorDecomposer."""
        from nvflare.app_opt.pt.fedavg import PTFedAvg

        controller = PTFedAvg()

        # Verify run method exists and can be inspected
        assert hasattr(controller, "run")
        # The actual registration happens when run() is called, which requires
        # a full FL context. We just verify the method exists.


class TestBaseFedAvgMemoryManagement:
    """Test memory management in BaseFedAvg."""

    def test_memory_gc_rounds_default(self):
        """Test memory_gc_rounds defaults to 0 (disabled)."""
        controller = FedAvg()
        assert controller.memory_gc_rounds == 0

    def test_memory_gc_rounds_custom(self):
        """Test memory_gc_rounds can be set to custom value."""
        controller = FedAvg(memory_gc_rounds=5)
        assert controller.memory_gc_rounds == 5

    def test_maybe_cleanup_memory_disabled(self):
        """Test _maybe_cleanup_memory does nothing when memory_gc_rounds=0."""
        from unittest.mock import patch

        controller = FedAvg(memory_gc_rounds=0)
        controller.current_round = 0

        with patch("nvflare.app_common.workflows.base_fedavg.cleanup_memory") as mock_cleanup:
            controller._maybe_cleanup_memory()
            mock_cleanup.assert_not_called()

    def test_maybe_cleanup_memory_called_on_interval(self):
        """Test _maybe_cleanup_memory calls cleanup at correct intervals."""
        from unittest.mock import patch

        controller = FedAvg(memory_gc_rounds=5)

        with patch("nvflare.app_common.workflows.base_fedavg.cleanup_memory") as mock_cleanup:
            # Round 0-3: should not trigger (round+1 not divisible by 5)
            for r in range(4):
                controller.current_round = r
                controller._maybe_cleanup_memory()
            assert mock_cleanup.call_count == 0

            # Round 4: (4+1) % 5 == 0, should trigger
            controller.current_round = 4
            controller._maybe_cleanup_memory()
            assert mock_cleanup.call_count == 1

            # Round 5-8: should not trigger
            for r in range(5, 9):
                controller.current_round = r
                controller._maybe_cleanup_memory()
            assert mock_cleanup.call_count == 1

            # Round 9: (9+1) % 5 == 0, should trigger again
            controller.current_round = 9
            controller._maybe_cleanup_memory()
            assert mock_cleanup.call_count == 2

    def test_maybe_cleanup_memory_every_round(self):
        """Test _maybe_cleanup_memory with memory_gc_rounds=1 (every round)."""
        from unittest.mock import patch

        controller = FedAvg(memory_gc_rounds=1)

        with patch("nvflare.app_common.workflows.base_fedavg.cleanup_memory") as mock_cleanup:
            for r in range(5):
                controller.current_round = r
                controller._maybe_cleanup_memory()
            assert mock_cleanup.call_count == 5

    def test_memory_gc_rounds_inherited_by_scaffold(self):
        """Test Scaffold inherits memory_gc_rounds from BaseFedAvg."""
        from nvflare.app_common.workflows.scaffold import Scaffold

        controller = Scaffold(memory_gc_rounds=3)
        assert controller.memory_gc_rounds == 3

    def test_memory_gc_rounds_in_cyclic(self):
        """Test Cyclic has memory_gc_rounds parameter."""
        from nvflare.app_common.workflows.cyclic import Cyclic

        controller = Cyclic(memory_gc_rounds=2)
        assert controller.memory_gc_rounds == 2

    def test_memory_gc_rounds_in_scatter_and_gather(self):
        """Test ScatterAndGather has memory_gc_rounds parameter with default=1."""
        from nvflare.app_common.workflows.scatter_and_gather import ScatterAndGather

        # Default is 1 (every round) for backward compatibility
        controller = ScatterAndGather()
        assert controller._memory_gc_rounds == 1

        # Can be customized
        controller2 = ScatterAndGather(memory_gc_rounds=5)
        assert controller2._memory_gc_rounds == 5

        # Can be disabled
        controller3 = ScatterAndGather(memory_gc_rounds=0)
        assert controller3._memory_gc_rounds == 0

    def test_memory_gc_rounds_in_cyclic_controller(self):
        """Test CyclicController has memory_gc_rounds parameter with default=1."""
        from nvflare.app_common.workflows.cyclic_ctl import CyclicController

        # Default is 1 (every round) for backward compatibility
        controller = CyclicController()
        assert controller._memory_gc_rounds == 1

        # Can be customized
        controller2 = CyclicController(memory_gc_rounds=3)
        assert controller2._memory_gc_rounds == 3


def _steps_result(client, w, steps, ctrl_diff=None):
    meta = {"client_name": client}
    if steps is not None:
        meta[FLMetaKey.NUM_STEPS_CURRENT_ROUND] = steps
    if ctrl_diff is not None:
        meta[AlgorithmConstants.SCAFFOLD_CTRL_DIFF] = {"w": np.array([ctrl_diff])}
    return FLModel(params={"w": np.array([w])}, params_type=ParamsType.FULL, current_round=0, meta=meta)


def _streaming_fedavg():
    from nvflare.app_common.aggregators.weighted_aggregation_helper import WeightedAggregationHelper

    controller = FedAvg(num_clients=2)
    controller._aggr_helper = WeightedAggregationHelper()
    controller._aggr_metrics_helper = WeightedAggregationHelper()
    controller.current_round = 0
    controller.warning = MagicMock()
    aggregate_one_result = controller._aggregate_one_result

    def receive_reply(result):
        controller._reply_count += 1
        return aggregate_one_result(result)

    controller._aggregate_one_result = receive_reply
    return controller


def _base_fedavg():
    controller = _TestBaseFedAvg()
    controller.fl_ctx = FLContext()
    controller.event = lambda _: None
    controller.fire_event_with_data = lambda *args, **kwargs: None
    controller.current_round = 0
    controller.warning = MagicMock()
    return controller


class TestZeroStepResults:
    def test_streaming_skips_zero_step_site(self):
        controller = _streaming_fedavg()

        assert controller._aggregate_one_result(_steps_result("site-1", 1.0, 0)) is False
        assert controller._aggregate_one_result(_steps_result("site-2", 3.0, 10)) is True

        assert controller._get_aggregated_result().params["w"] == pytest.approx([3.0])
        controller.warning.assert_called_once()
        assert "site-1" in controller.warning.call_args.args[0]
        assert "round 0" in controller.warning.call_args.args[0]

    def test_streaming_all_zero_steps_keeps_model(self):
        controller = _streaming_fedavg()
        controller._aggregate_one_result(_steps_result("site-1", 1.0, 0))
        controller._aggregate_one_result(_steps_result("site-2", 3.0, 0.0))

        assert controller._all_results_zero_step()
        aggr_result = controller._get_aggregated_result()
        model = FLModel(params={"w": np.array([5.0])}, params_type=ParamsType.FULL, meta={})
        assert FLModelUtils.update_model(model, aggr_result).params["w"] == pytest.approx([5.0])

    @pytest.mark.parametrize("second_weight", [0.0, 1.0])
    def test_streaming_skips_zero_configured_site_weight(self, second_weight):
        controller = _streaming_fedavg()
        controller.aggregation_weights = {"site-1": 0.0, "site-2": second_weight}
        assert controller._aggregate_one_result(_steps_result("site-1", 100.0, 1)) is False
        assert controller._aggregate_one_result(_steps_result("site-2", 2.0, 1)) is bool(second_weight)
        result = controller._get_aggregated_result()

        if second_weight:
            assert result.params["w"] == pytest.approx([2.0])
            assert result.meta["nr_aggregated"] == 1
        else:
            initial = FLModel(params={"w": np.array([5.0])})
            assert FLModelUtils.update_model(initial, result).params["w"] == pytest.approx([5.0])
            assert result.meta["nr_aggregated"] == 0

    def test_streaming_missing_steps_keeps_weight_one(self):
        controller = _streaming_fedavg()
        controller._aggregate_one_result(_steps_result("site-1", 1.0, None))
        controller._aggregate_one_result(_steps_result("site-2", 3.0, -5))

        assert controller._get_aggregated_result().params["w"] == pytest.approx([2.0])
        controller.warning.assert_not_called()

    def test_base_aggregate_skips_zero_step_site(self):
        controller = _base_fedavg()

        aggr_result = controller.aggregate([_steps_result("site-1", 1.0, 0), _steps_result("site-2", 3.0, 2)])

        assert aggr_result.params["w"] == pytest.approx([3.0])
        assert aggr_result.meta["nr_aggregated"] == 1
        controller.warning.assert_called_once()

    def test_base_aggregate_all_zero_steps_keeps_model(self):
        controller = _base_fedavg()

        aggr_result = controller.aggregate([_steps_result("site-1", 1.0, 0), _steps_result("site-2", 3.0, 0)])

        model = FLModel(params={"w": np.array([5.0])}, params_type=ParamsType.FULL, meta={})
        assert FLModelUtils.update_model(model, aggr_result).params["w"] == pytest.approx([5.0])
        assert controller.warning.call_count == 3

    def test_scaffold_zero_step_site_does_not_change_control_variates(self):
        from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

        controller = _base_fedavg()
        aggr_result = controller.aggregate(
            [_steps_result("site-1", 1.0, 0, ctrl_diff=100.0), _steps_result("site-2", 3.0, 2, ctrl_diff=0.5)],
            aggregate_fn=scaffold_aggregate_fn,
        )

        assert aggr_result.meta[AlgorithmConstants.SCAFFOLD_CTRL_DIFF]["w"] == pytest.approx([0.5])

    def test_scaffold_all_zero_steps_has_no_control_delta(self):
        from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

        controller = _base_fedavg()
        aggr_result = controller.aggregate(
            [_steps_result("site-1", 1.0, 0, ctrl_diff=100.0)], aggregate_fn=scaffold_aggregate_fn
        )

        assert aggr_result.meta.get(AlgorithmConstants.SCAFFOLD_CTRL_DIFF, {}) == {}

    def test_base_aggregate_empty_results_keeps_error_path(self):
        controller = _base_fedavg()
        controller.exception = MagicMock()
        controller.panic = MagicMock()

        aggr_result = controller.aggregate([])

        controller.panic.assert_called_once()
        assert aggr_result.params is None
        controller.warning.assert_not_called()

    def test_base_aggregate_all_zero_steps_publishes_zero_contribution_stats(self):
        controller = _base_fedavg()
        controller.current_round = 3

        controller.aggregate([_steps_result("site-1", 1.0, 0)])

        stats = controller.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
        assert stats[AggregationStatsKey.ROUND] == 3
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 0
        assert stats[AggregationStatsKey.CONTRIBUTORS] == []

    def test_streaming_all_zero_steps_replaces_previous_round_stats(self):
        controller = _streaming_fedavg()
        controller.fl_ctx = FLContext()
        controller.fl_ctx.set_prop(
            AppConstants.AGGREGATION_STATS, {AggregationStatsKey.ROUND: 0}, private=True, sticky=False
        )
        controller.current_round = 1
        controller._aggregate_one_result(_steps_result("site-1", 1.0, 0))

        controller._get_aggregated_result()

        stats = controller.fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
        assert stats[AggregationStatsKey.ROUND] == 1
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 0
        assert stats[AggregationStatsKey.CONTRIBUTORS] == []

    @pytest.mark.parametrize(
        "meta, expected",
        [({}, 1.0), ({FLMetaKey.NUM_STEPS_CURRENT_ROUND: None}, 1.0), ({FLMetaKey.NUM_STEPS_CURRENT_ROUND: 0}, 0.0)]
        + [({FLMetaKey.NUM_STEPS_CURRENT_ROUND: 7}, 7.0)],
    )
    def test_num_steps_weight_contract(self, meta, expected):
        from nvflare.app_common.workflows.base_fedavg import _get_num_steps_weight

        assert _get_num_steps_weight(FLModel(params={"w": 1.0}, meta=meta)) == expected

    def test_base_aggregate_omitted_and_none_steps_weight_one(self):
        controller = _base_fedavg()
        explicit_none = _steps_result("site-2", 3.0, None)
        explicit_none.meta[FLMetaKey.NUM_STEPS_CURRENT_ROUND] = None

        aggr_result = controller.aggregate(
            [_steps_result("site-1", 1.0, None), explicit_none, _steps_result("site-3", 5.0, 0)]
        )

        assert aggr_result.params["w"] == pytest.approx([2.0])
        assert aggr_result.meta["nr_aggregated"] == 2

    def test_streaming_all_empty_zero_step_results_keep_model(self):
        controller = _streaming_fedavg()
        for client in ("site-1", "site-2"):
            result = _steps_result(client, 1.0, 0)
            result.params = {}
            assert controller._aggregate_one_result(result) is False

        assert controller._all_results_zero_step()
        assert controller._get_aggregated_result().params == {}

    def test_streaming_mixed_zero_step_and_rejected_result_fails_round(self):
        controller = _streaming_fedavg()
        rejected = _steps_result("site-2", 3.0, 5)
        rejected.params = {}
        controller._aggregate_one_result(_steps_result("site-1", 1.0, 0))
        controller._aggregate_one_result(rejected)

        assert not controller._all_results_zero_step()
        with pytest.raises(RuntimeError, match="no accepted contributions"):
            controller._get_aggregated_result()

    def test_aggregate_fn_skips_zero_step_site_with_disjoint_keys(self):
        trained = FLModel(params={"a": np.array([2.0])}, current_round=0, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 4})
        skipped = FLModel(params={"b": np.array([9.0])}, current_round=0, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 0})

        aggr_result = BaseFedAvg.aggregate_fn([skipped, trained])

        assert set(aggr_result.params) == {"a"}
        assert aggr_result.params["a"] == pytest.approx([2.0])

    def test_aggregate_fn_all_zero_steps_keeps_model(self):
        aggr_result = BaseFedAvg.aggregate_fn([_steps_result("site-1", 1.0, 0)])

        model = FLModel(params={"w": np.array([5.0])}, params_type=ParamsType.FULL, meta={})
        assert FLModelUtils.update_model(model, aggr_result).params["w"] == pytest.approx([5.0])

    def test_scaffold_aggregate_fn_all_zero_steps_keeps_model(self):
        from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

        aggr_result = scaffold_aggregate_fn([_steps_result("site-1", 1.0, 0, ctrl_diff=1.0)])

        assert aggr_result.params == {}
        assert aggr_result.meta.get(AlgorithmConstants.SCAFFOLD_CTRL_DIFF, {}) == {}


def _process_reply(controller, shareable, client="site-1"):
    task = Task("train", Shareable())
    task.set_prop(AppConstants.TASK_PROP_CALLBACK, controller._aggregate_one_result)
    task.set_prop(AppConstants.META_DATA, {})
    client_task = ClientTask(Client(client, client), task)
    client_task.result = shareable
    controller._process_result(client_task, controller.fl_ctx)


def _process_ready_fedavg(**kwargs):
    controller = _streaming_fedavg()
    del controller._aggregate_one_result
    controller.fl_ctx = FLContext()
    controller.event = lambda _: None
    controller.info = MagicMock()
    controller._accept_train_result = lambda **_: True
    for key, value in kwargs.items():
        setattr(controller, key, value)
    return controller


class TestZeroStepReviewFollowUps:
    def test_reply_failing_conversion_is_not_a_zero_step_skip(self):
        from nvflare.apis.dxo import MetaKey, from_shareable

        controller = _process_ready_fedavg()
        _process_reply(controller, FLModelUtils.to_shareable(_steps_result("site-1", 1.0, 0)))
        dxo = from_shareable(FLModelUtils.to_shareable(_steps_result("site-2", 3.0, 5)))
        dxo.meta[MetaKey.INITIAL_METRICS] = 0.8
        _process_reply(controller, dxo.to_shareable(), client="site-2")

        assert not controller._all_results_zero_step()
        with pytest.raises(RuntimeError, match="no accepted contributions"):
            controller._get_aggregated_result()

    def test_reply_rejected_by_return_code_is_not_a_zero_step_skip(self):
        controller = _process_ready_fedavg()
        _process_reply(controller, FLModelUtils.to_shareable(_steps_result("site-1", 1.0, 0)))
        controller._accept_train_result = lambda **_: False
        _process_reply(controller, Shareable(), client="site-2")

        assert not controller._all_results_zero_step()

    def test_streaming_zero_step_result_releases_lazy_refs(self):
        controller = _streaming_fedavg()
        ref = MagicMock()
        result = _steps_result("site-1", 1.0, 0)
        result.params = {"w": ref}

        controller._aggregate_one_result(result)

        ref.release.assert_called_once()

    def test_base_aggregate_zero_step_result_releases_lazy_refs(self):
        controller = _base_fedavg()
        ref = MagicMock()
        skipped = _steps_result("site-1", 1.0, 0)
        skipped.params = {"w": ref}

        controller.aggregate([skipped, _steps_result("site-2", 3.0, 2)])

        ref.release.assert_called_once()

    def test_update_model_keeps_meta_and_metrics_on_unchanged_result(self):
        from nvflare.app_common.workflows.base_fedavg import _make_unchanged_model_result

        controller = _base_fedavg()
        model = FLModel(params={"w": np.array([5.0])}, params_type=ParamsType.FULL, metrics={"acc": 0.9}, meta={"k": 1})

        updated = controller.update_model(model, _make_unchanged_model_result(0))

        assert updated.metrics == {"acc": 0.9}
        assert updated.meta["k"] == 1
        assert updated.params["w"] == pytest.approx([5.0])


def test_zero_step_array_params_result_is_skipped():
    controller = _base_fedavg()
    skipped = FLModel(params=np.array([1.0]), meta={"client_name": "site-1", FLMetaKey.NUM_STEPS_CURRENT_ROUND: 0})

    kept = controller._drop_zero_step_results([skipped, _steps_result("site-2", 3.0, 2)])

    assert len(kept) == 1


def _zero_step_reply():
    return FLModelUtils.to_shareable(
        FLModel(params={}, params_type=ParamsType.DIFF, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 0})
    )


def _unconvertible_reply():
    from nvflare.apis.dxo import MetaKey, from_shareable

    dxo = from_shareable(
        FLModelUtils.to_shareable(
            FLModel(
                params={"w": np.array([1.0])}, params_type=ParamsType.DIFF, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 5}
            )
        )
    )
    dxo.meta[MetaKey.INITIAL_METRICS] = 0.8
    return dxo.to_shareable()


def _wire_controller(controller, replies, model):
    clients = [f"site-{i + 1}" for i in range(len(replies))]
    controller.fl_ctx = FLContext()
    controller.abort_signal = Signal()
    controller.engine = MagicMock(get_clients=lambda: clients)
    controller.event = lambda *_: None
    controller.fire_event_with_data = lambda *_: None
    controller.info = MagicMock()
    controller.warning = MagicMock()
    controller.sample_clients = lambda _: clients
    controller.load_model = lambda: model
    controller.save_model = MagicMock()
    controller._accept_train_result = lambda result, **_: result.get_return_code() in (None, "OK")

    def broadcast_and_wait(task, fl_ctx, targets=None, **_):
        for name, reply in zip(clients, replies):
            client_task = ClientTask(Client(name, name), task)
            client_task.result = reply
            task.result_received_cb(client_task, fl_ctx)

    controller.broadcast_and_wait = broadcast_and_wait
    controller.broadcast = broadcast_and_wait
    return controller


@pytest.mark.parametrize("workflow", ["scaffold", "fedavg-lr"])
def test_batch_workflow_reports_the_original_validation_failure(workflow):
    from nvflare.app_common.workflows.lr.fedavg import FedAvgLR
    from nvflare.app_common.workflows.scaffold import Scaffold

    initial = FLModel(params={"w": np.array([9.0])})
    if workflow == "scaffold":
        controller = Scaffold(num_clients=2, num_rounds=1, persistor_id="")
        controller.model = initial
        controller._global_ctrl_weights = {"w": np.zeros(1)}
        updates = [
            FLModel(params={"w": np.array([value])}, meta={AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"w": np.ones(1)}})
            for value in (2.0, float("nan"))
        ]
    else:
        controller = FedAvgLR(num_clients=2, num_rounds=1, damping_factor=0.5, epsilon=1.0, n_features=1)
        updates = [
            FLModel(params={"gradient": np.array([value]), "hessian": np.ones((1, 1))}) for value in (2.0, float("nan"))
        ]
    _wire_controller(controller, [FLModelUtils.to_shareable(result) for result in updates], initial)
    controller.panic = MagicMock()
    controller.update_model = MagicMock()

    controller.control_flow(controller.abort_signal, controller.fl_ctx)

    controller.panic.assert_called_once()
    assert "input contains nonfinite values" in controller.panic.call_args.args[0]
    controller.update_model.assert_not_called()
    controller.save_model.assert_not_called()
    if workflow == "fedavg-lr":
        assert controller.aggregator.get_len() == 0


class TestServerOwnedZeroStepDecision:
    def test_scaffold_run_fails_zero_step_round_with_unconvertible_reply(self):
        from nvflare.app_common.workflows.scaffold import Scaffold

        model = FLModel(params={"w": np.array([1.0])}, params_type=ParamsType.FULL, meta={})
        controller = _wire_controller(
            Scaffold(num_clients=2, num_rounds=1, persistor_id=""), [_zero_step_reply(), _unconvertible_reply()], model
        )
        controller.model = model
        controller._global_ctrl_weights = {"w": np.array([0.0])}

        with pytest.raises(RuntimeError, match="no accepted contributions"):
            controller.run()
        controller.save_model.assert_not_called()

    def test_fedavg_lr_run_fails_zero_step_round_with_unconvertible_reply(self):
        from nvflare.app_common.workflows.lr.fedavg import FedAvgLR

        model = FLModel(params={"w": np.array([1.0, 2.0, 3.0])}, params_type=ParamsType.FULL, meta={})
        controller = _wire_controller(
            FedAvgLR(num_clients=2, num_rounds=1, damping_factor=0.5, epsilon=1.0, n_features=2),
            [_zero_step_reply(), _unconvertible_reply()],
            model,
        )

        with pytest.raises(RuntimeError, match="no accepted contributions"):
            controller.run()
        controller.save_model.assert_not_called()

    def test_fedavg_run_ignores_client_unchanged_flag_from_custom_aggregator(self):
        class PickFirst(ModelAggregator):
            def __init__(self):
                super().__init__()
                self.picked = None

            def accept_model(self, model):
                self.picked = self.picked or model

            def aggregate_model(self):
                picked, self.picked = self.picked, None
                return picked

            def reset_stats(self):
                self.picked = None

        model = FLModel(params={"w": np.array([0.0])}, params_type=ParamsType.FULL, meta={})
        reply = FLModelUtils.to_shareable(
            FLModel(
                params={"w": np.array([9.0])},
                params_type=ParamsType.FULL,
                meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 5, "fedavg_unchanged_model": True},
            )
        )
        controller = _wire_controller(FedAvg(num_clients=1, num_rounds=1, aggregator=PickFirst()), [reply], model)
        controller.persistor = None
        controller.get_num_standing_tasks = lambda: 0

        controller.run()

        controller.save_model.assert_called_once()
        assert controller.save_model.call_args.args[0].params["w"] == pytest.approx([9.0])


@pytest.mark.parametrize("fn_name", ["base", "scaffold"])
def test_direct_aggregate_fn_then_update_model_keeps_model_on_all_zero_round(fn_name):
    from nvflare.app_common.workflows.base_fedavg import BaseFedAvg
    from nvflare.app_common.workflows.scaffold import scaffold_aggregate_fn

    fn = BaseFedAvg.aggregate_fn if fn_name == "base" else scaffold_aggregate_fn
    controller = _base_fedavg()
    controller.fl_ctx = FLContext()
    controller.event = lambda *_: None
    model = FLModel(params={"w": np.array([5.0])}, params_type=ParamsType.FULL, metrics={"acc": 0.9}, meta={"k": 1})
    zero = FLModel(params={"w": np.array([1.0])}, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 0})

    updated = controller.update_model(model, fn([zero]))

    assert updated.params["w"] == pytest.approx([5.0])
    assert updated.metrics == {"acc": 0.9}


def _reply(params, steps, meta=None):
    meta = {FLMetaKey.NUM_STEPS_CURRENT_ROUND: steps, **(meta or {})}
    return FLModelUtils.to_shareable(FLModel(params=params, params_type=ParamsType.DIFF, meta=meta))


def _wire_batches(controller, batches, model):
    _wire_controller(controller, [None], model)
    pending = list(batches)

    def broadcast_and_wait(task, fl_ctx, targets=None, **_):
        for i, reply in enumerate(pending.pop(0)):
            client_task = ClientTask(Client(f"site-{i + 1}", f"site-{i + 1}"), task)
            client_task.result = reply
            task.result_received_cb(client_task, fl_ctx)

    controller.broadcast_and_wait = broadcast_and_wait
    return controller


def _validate_before_train(controller):
    send = controller.send_model_and_wait

    def send_with_validation(task_name="train", data=None, **kwargs):
        if task_name == "train":
            send(task_name="validate", data=data, **kwargs)
        return send(task_name=task_name, data=data, **kwargs)

    controller.send_model_and_wait = send_with_validation


_VALIDATION = FLModelUtils.to_shareable(FLModel(params={}, metrics={"acc": 0.5}))


class TestPerBatchReplyCount:
    def test_scaffold_run_with_validation_before_training(self):
        from nvflare.app_common.workflows.scaffold import Scaffold

        model = FLModel(params={"w": np.array([1.0])}, params_type=ParamsType.FULL, meta={})
        ctrl = {AlgorithmConstants.SCAFFOLD_CTRL_DIFF: {"w": np.array([0.5])}}
        controller = _wire_batches(
            Scaffold(num_clients=1, num_rounds=2, persistor_id=""),
            [[_VALIDATION], [_reply({}, 0)], [_VALIDATION], [_reply({"w": np.array([2.0])}, 3, ctrl)]],
            model,
        )
        controller.model = model
        controller._global_ctrl_weights = {"w": np.array([0.0])}
        _validate_before_train(controller)

        controller.run()

        assert controller.save_model.call_count == 2
        assert controller.model.params["w"] == pytest.approx([3.0])
        assert controller._global_ctrl_weights["w"] == pytest.approx([0.5])

    def test_fedavg_lr_run_with_validation_before_training(self):
        from nvflare.app_common.np.constants import NPConstants
        from nvflare.app_common.workflows.lr.fedavg import FedAvgLR

        model = FLModel(params={NPConstants.NUMPY_KEY: np.zeros(3)}, params_type=ParamsType.FULL, meta={})
        trained = {"gradient": np.ones(3), "hessian": np.eye(3)}
        controller = _wire_batches(
            FedAvgLR(num_clients=1, num_rounds=2, damping_factor=1.0, epsilon=1.0, n_features=2),
            [[_VALIDATION], [_reply({}, 0)], [_VALIDATION], [_reply(trained, 3)]],
            model,
        )
        _validate_before_train(controller)

        controller.run()

        assert controller.save_model.call_count == 2
        assert not np.allclose(controller.save_model.call_args.args[0].params[NPConstants.NUMPY_KEY], 0.0)

    def test_aggregate_uses_train_batch_count_after_later_validation(self):
        model = FLModel(params={"w": np.array([1.0])}, params_type=ParamsType.FULL, meta={})
        controller = _wire_batches(_base_fedavg(), [[_reply({}, 0)], [_VALIDATION]], model)

        train_results = controller.send_model_and_wait(task_name="train", data=model)
        controller.send_model_and_wait(task_name="validate", data=model)
        aggr = controller.aggregate(train_results)

        assert controller.update_model(model, aggr).params["w"] == pytest.approx([1.0])

    def test_zero_step_and_rejected_reply_in_batch_still_fails(self):
        model = FLModel(params={"w": np.array([1.0])}, params_type=ParamsType.FULL, meta={})
        controller = _wire_batches(_base_fedavg(), [[_reply({}, 0), _unconvertible_reply()]], model)

        results = controller.send_model_and_wait(task_name="train", data=model)

        with pytest.raises(RuntimeError, match="no accepted contributions"):
            controller.aggregate(results)


class TestNoStaleKeepModel:
    def test_base_direct_update_after_all_zero_round_is_applied(self):
        from nvflare.app_common.workflows.base_fedavg import BaseFedAvg

        controller = _base_fedavg()
        controller.fl_ctx = FLContext()
        controller.event = lambda *_: None
        model = FLModel(params={"w": np.array([1.0])}, params_type=ParamsType.FULL, meta={})

        model = controller.update_model(model, controller.aggregate([_steps_result("site-1", 7.0, 0)]))
        assert model.params["w"] == pytest.approx([1.0])
        model = controller.update_model(model, BaseFedAvg.aggregate_fn([_steps_result("site-1", 5.0, 5)]))

        assert model.params["w"] == pytest.approx([5.0])

    def test_lr_direct_update_after_all_zero_round_is_applied(self):
        from nvflare.app_common.np.constants import NPConstants
        from nvflare.app_common.workflows.lr.fedavg import FedAvgLR

        controller = FedAvgLR(num_clients=1, num_rounds=1, damping_factor=1.0, epsilon=1.0, n_features=2)
        controller.fl_ctx = FLContext()
        controller.event = lambda *_: None
        controller.info = MagicMock()
        controller.warning = MagicMock()
        controller.current_round = 0
        model = FLModel(params={NPConstants.NUMPY_KEY: np.zeros(3)}, params_type=ParamsType.FULL, meta={})
        zero = FLModel(params={}, params_type=ParamsType.DIFF, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 0})
        trained = FLModel(
            params={"gradient": np.ones(3), "hessian": np.eye(3)},
            params_type=ParamsType.DIFF,
            meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 5},
        )

        model = controller.update_model(
            model, controller.aggregate([zero], aggregate_fn=controller.newton_raphson_aggregator_fn)
        )
        np.testing.assert_array_equal(model.params[NPConstants.NUMPY_KEY], np.zeros(3))
        model = controller.update_model(model, controller.newton_raphson_aggregator_fn([trained]))

        assert not np.allclose(model.params[NPConstants.NUMPY_KEY], 0.0)
