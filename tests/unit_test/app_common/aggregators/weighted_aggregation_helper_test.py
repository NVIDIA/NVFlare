# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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

import numpy as np
import pytest
import torch

from nvflare.app_common.aggregators.weighted_aggregation_helper import (
    AggregationShapeError,
    AggregationStatsKey,
    AggregationValidationError,
    WeightedAggregationHelper,
    _is_aggregatable_metric_value,
    filter_aggregatable_metrics,
)


class TestIsAggregatableMetricValue:
    """Test _is_aggregatable_metric_value predicate."""

    def test_none_is_not_aggregatable(self):
        assert _is_aggregatable_metric_value(None) is False

    def test_dict_list_set_tuple_str_not_aggregatable(self):
        assert _is_aggregatable_metric_value({}) is False
        assert _is_aggregatable_metric_value({"a": 1}) is False
        assert _is_aggregatable_metric_value([]) is False
        assert _is_aggregatable_metric_value([1, 2]) is False
        assert _is_aggregatable_metric_value(set()) is False
        assert _is_aggregatable_metric_value((1, 2)) is False
        assert _is_aggregatable_metric_value("") is False
        assert _is_aggregatable_metric_value("hello") is False

    def test_int_float_bool_aggregatable(self):
        assert _is_aggregatable_metric_value(0) is True
        assert _is_aggregatable_metric_value(1) is True
        assert _is_aggregatable_metric_value(1.0) is True
        assert _is_aggregatable_metric_value(True) is True
        assert _is_aggregatable_metric_value(False) is True

    def test_numpy_array_aggregatable(self):
        assert _is_aggregatable_metric_value(np.array([1.0, 2.0])) is True
        assert _is_aggregatable_metric_value(np.float64(3.14)) is True

    def test_torch_tensor_aggregatable(self):
        assert _is_aggregatable_metric_value(torch.tensor([1.0, 2.0])) is True
        assert _is_aggregatable_metric_value(torch.tensor(3.14)) is True

    def test_object_with_shape_and_arithmetic_aggregatable(self):
        class FakeArray:
            shape = (2, 3)

            def __mul__(self, other):
                return self

            def __add__(self, other):
                return self

        assert _is_aggregatable_metric_value(FakeArray()) is True

    def test_object_supporting_mul_add_aggregatable(self):
        class Scalelike:
            def __mul__(self, other):
                return self

            def __add__(self, other):
                return self

        assert _is_aggregatable_metric_value(Scalelike()) is True

    def test_object_not_supporting_mul_not_aggregatable(self):
        class NoMul:
            def __add__(self, other):
                return self

        assert _is_aggregatable_metric_value(NoMul()) is False

    def test_object_not_supporting_add_not_aggregatable(self):
        class NoAdd:
            def __mul__(self, other):
                return self

        assert _is_aggregatable_metric_value(NoAdd()) is False

    def test_numpy_string_array_not_aggregatable(self):
        assert _is_aggregatable_metric_value(np.array(["a"])) is False

    def test_object_raising_value_error_not_aggregatable(self):
        class BadValue:
            def __mul__(self, other):
                raise ValueError("unsupported")

            def __add__(self, other):
                return self

        assert _is_aggregatable_metric_value(BadValue()) is False

    def test_object_raising_unexpected_exception_propagates(self):
        class UnexpectedError(Exception):
            pass

        class BadValue:
            def __mul__(self, other):
                raise UnexpectedError("unexpected")

            def __add__(self, other):
                return self

        with pytest.raises(UnexpectedError, match="unexpected"):
            _is_aggregatable_metric_value(BadValue())

    def test_object_raising_runtime_error_propagates(self):
        class BadValue:
            def __mul__(self, other):
                raise RuntimeError("runtime failure")

            def __add__(self, other):
                return self

        with pytest.raises(RuntimeError, match="runtime failure"):
            _is_aggregatable_metric_value(BadValue())


class TestFilterAggregatableMetrics:
    def test_none_or_empty_returns_empty_dict(self):
        assert filter_aggregatable_metrics(None) == {}
        assert filter_aggregatable_metrics({}) == {}

    def test_filters_non_aggregatable_values(self):
        data = {
            "loss": 0.5,
            "accuracy": 0.9,
            "converged": True,
            "config": {"lr": 0.01},
            "tags": ["a", "b"],
            "name": "run1",
        }
        filtered = filter_aggregatable_metrics(data)
        assert filtered == {"loss": 0.5, "accuracy": 0.9, "converged": True}

    def test_warn_skipped_called_for_each_skipped_key(self):
        warned = []

        def capture(key, type_name):
            warned.append((key, type_name))

        data = {"loss": 0.5, "meta": {"x": 1}, "label": "train"}
        filtered = filter_aggregatable_metrics(data, warn_skipped=capture)
        assert filtered == {"loss": 0.5}
        assert len(warned) == 2
        assert ("meta", "dict") in warned
        assert ("label", "str") in warned

    def test_warned_metric_keys_only_warn_once(self):
        warned = []
        warned_keys = set()

        def capture(key, type_name):
            warned.append((key, type_name))

        filtered = filter_aggregatable_metrics(
            {"loss": 0.1, "meta": {}, "name": "x"},
            warn_skipped=capture,
            warned_metric_keys=warned_keys,
        )
        assert filtered == {"loss": 0.1}
        assert len(warned) == 2
        assert warned_keys == {"meta", "name"}

        filtered = filter_aggregatable_metrics(
            {"acc": 0.2, "meta": {}, "name": "y"},
            warn_skipped=capture,
            warned_metric_keys=warned_keys,
        )
        assert filtered == {"acc": 0.2}
        assert len(warned) == 2
        assert warned_keys == {"meta", "name"}

    def test_all_skipped_returns_empty_dict(self):
        filtered = filter_aggregatable_metrics({"a": [], "b": "x"})
        assert filtered == {}


class TestWeightedAggregationHelper:
    """Test WeightedAggregationHelper with PyTorch tensors and NumPy arrays."""

    def test_pytorch_float_single_contribution(self):
        """Test single contribution with PyTorch float tensors."""
        helper = WeightedAggregationHelper()

        data = {"w1": torch.tensor([1.0, 2.0, 3.0]), "w2": torch.tensor([4.0, 5.0])}
        helper.add(data, weight=2.0, contributor_name="site-1", contribution_round=0)

        result = helper.get_result()

        # Should be weighted by 2.0, then divided by 2.0 = original values
        assert torch.allclose(result["w1"], torch.tensor([1.0, 2.0, 3.0]))
        assert torch.allclose(result["w2"], torch.tensor([4.0, 5.0]))

    def test_pytorch_float_multiple_contributions(self):
        """Test multiple contributions with PyTorch float tensors."""
        helper = WeightedAggregationHelper()

        # First contribution
        data1 = {"w": torch.tensor([2.0, 4.0, 6.0])}
        helper.add(data1, weight=1.0, contributor_name="site-1", contribution_round=0)

        # Second contribution
        data2 = {"w": torch.tensor([3.0, 6.0, 9.0])}
        helper.add(data2, weight=2.0, contributor_name="site-2", contribution_round=0)

        result = helper.get_result()

        # Expected: (2*1 + 3*2) / (1+2) = (2+6)/3 = [8/3, 16/3, 24/3]
        expected = torch.tensor([8.0 / 3, 16.0 / 3, 24.0 / 3])
        assert torch.allclose(result["w"], expected)

    def test_bfloat16_parameter_mean_keeps_contributions_beyond_256(self):
        helper = WeightedAggregationHelper(widen_fp16_params=True)
        update = torch.ones(1, dtype=torch.bfloat16)
        # In BF16, adding 1 to a running sum of 256 rounds back to 256.
        for i in range(512):
            helper.add({"w": update}, 1.0, f"site-{i}", 0)

        result = helper.get_result()["w"]
        assert result.dtype == torch.bfloat16
        assert result.item() == 1.0
        assert update.item() == 1.0

    def test_pytorch_int_tensor_weighting(self):
        """Test PyTorch integer tensors are weighted the same as float tensors."""
        helper = WeightedAggregationHelper()

        # First contribution (integer tensor)
        data1 = {"count": torch.tensor([10, 20, 30], dtype=torch.long)}
        helper.add(data1, weight=2.0, contributor_name="site-1", contribution_round=0)

        # Second contribution
        data2 = {"count": torch.tensor([5, 10, 15], dtype=torch.long)}
        helper.add(data2, weight=3.0, contributor_name="site-2", contribution_round=0)

        result = helper.get_result()

        expected = torch.tensor([7.0, 14.0, 21.0])
        assert torch.allclose(result["count"], expected)

    @pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.bool])
    @pytest.mark.parametrize("weights", [(2, 3), (2, 3.0)])
    @pytest.mark.parametrize("weigh_by_local_iter", [True, False])
    def test_pytorch_integral_accumulator(self, dtype, weights, weigh_by_local_iter):
        helper = WeightedAggregationHelper(weigh_by_local_iter=weigh_by_local_iter)
        values = ([True, False], [False, True]) if dtype == torch.bool else ([100, 120], [80, 60])
        inputs = [torch.tensor(value, dtype=dtype) for value in values]
        originals = [value.clone() for value in inputs]
        expected = torch.zeros(2)
        for i, (value, weight) in enumerate(zip(inputs, weights)):
            helper.add({"count": value}, weight=weight, contributor_name=f"site-{i}", contribution_round=0)
            expected += originals[i].float() * (weight if weigh_by_local_iter else 1)
        expected /= sum(weights)

        result = helper.get_result()

        torch.testing.assert_close(result["count"], expected)
        for value, original in zip(inputs, originals):
            assert torch.equal(value, original)
        assert helper.get_len() == 0

    @pytest.mark.parametrize("default_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    @pytest.mark.parametrize("weigh_by_local_iter", [True, False])
    def test_integral_accumulator_ignores_low_precision_default(self, default_dtype, weigh_by_local_iter):
        original_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(default_dtype)
            first = torch.nn.BatchNorm1d(2).state_dict()["num_batches_tracked"]
            first.fill_(40000)
            second = first.clone()
            helper = WeightedAggregationHelper(weigh_by_local_iter=weigh_by_local_iter)
            weight = 2 if weigh_by_local_iter else 1
            helper.add({"num_batches_tracked": first}, weight, "site-1", 0)
            helper.add({"num_batches_tracked": second}, weight, "site-2", 0)
            result = helper.get_result()["num_batches_tracked"]
            assert result.dtype == (torch.float64 if default_dtype == torch.float64 else torch.float32)
            assert result.item() == 40000
            model = torch.nn.BatchNorm1d(2)
            model.load_state_dict({"num_batches_tracked": result}, strict=False)
            assert model.num_batches_tracked.item() == 40000
            assert first.item() == second.item() == 40000
            assert first.dtype == second.dtype == torch.int64
            assert torch.get_default_dtype() == default_dtype
        finally:
            torch.set_default_dtype(original_dtype)

    def test_pytorch_batchnorm_state_with_integer_weights(self):
        first = torch.nn.BatchNorm1d(2).state_dict()
        second = torch.nn.BatchNorm1d(2).state_dict()
        first["num_batches_tracked"].fill_(2)
        second["num_batches_tracked"].fill_(4)
        helper = WeightedAggregationHelper()
        helper.add(first, weight=2, contributor_name="site-1", contribution_round=0)
        helper.add(second, weight=3, contributor_name="site-2", contribution_round=0)

        result = helper.get_result()

        for key in first:
            torch.testing.assert_close(result[key], (first[key] * 2.0 + second[key] * 3.0) / 5)
        assert first["num_batches_tracked"].item() == 2
        assert second["num_batches_tracked"].item() == 4

    def test_pytorch_mixed_float_int_tensors(self):
        """Test mixed float and integer tensors."""
        helper = WeightedAggregationHelper()

        data1 = {
            "weights": torch.tensor([2.0, 4.0]),
            "counts": torch.tensor([10, 20], dtype=torch.long),
        }
        helper.add(data1, weight=1.0, contributor_name="site-1", contribution_round=0)

        data2 = {
            "weights": torch.tensor([3.0, 6.0]),
            "counts": torch.tensor([5, 10], dtype=torch.long),
        }
        helper.add(data2, weight=2.0, contributor_name="site-2", contribution_round=0)

        result = helper.get_result()

        # Float weights: (2*1 + 3*2)/(1+2) = 8/3, (4*1 + 6*2)/(1+2) = 16/3
        assert torch.allclose(result["weights"], torch.tensor([8.0 / 3, 16.0 / 3]))
        assert torch.allclose(result["counts"], torch.tensor([20.0 / 3, 40.0 / 3]))

    def test_numpy_single_contribution(self):
        """Test single contribution with NumPy arrays."""
        helper = WeightedAggregationHelper()

        data = {"w": np.array([1.0, 2.0, 3.0])}
        helper.add(data, weight=2.0, contributor_name="site-1", contribution_round=0)

        result = helper.get_result()

        # Should be weighted by 2.0, then divided by 2.0 = original values
        np.testing.assert_allclose(result["w"], np.array([1.0, 2.0, 3.0]))

    def test_numpy_multiple_contributions(self):
        """Test multiple contributions with NumPy arrays."""
        helper = WeightedAggregationHelper()

        data1 = {"w": np.array([2.0, 4.0, 6.0])}
        helper.add(data1, weight=1.0, contributor_name="site-1", contribution_round=0)

        data2 = {"w": np.array([3.0, 6.0, 9.0])}
        helper.add(data2, weight=2.0, contributor_name="site-2", contribution_round=0)

        result = helper.get_result()

        # Expected: (2*1 + 3*2) / (1+2) = [8/3, 16/3, 24/3]
        expected = np.array([8.0 / 3, 16.0 / 3, 24.0 / 3])
        np.testing.assert_allclose(result["w"], expected)

    def test_exclude_vars_regex(self):
        """Test exclude_vars regex filtering."""
        helper = WeightedAggregationHelper(exclude_vars="bias")

        data = {
            "layer1.weight": torch.tensor([1.0, 2.0]),
            "layer1.bias": torch.tensor([0.1, 0.2]),  # Should be excluded
            "layer2.weight": torch.tensor([3.0, 4.0]),
        }
        helper.add(data, weight=1.0, contributor_name="site-1", contribution_round=0)

        result = helper.get_result()

        # bias should be excluded
        assert "layer1.weight" in result
        assert "layer2.weight" in result
        assert "layer1.bias" not in result

    def test_weigh_by_local_iter_false(self):
        """Test weigh_by_local_iter=False (equal weighting regardless of weight param)."""
        helper = WeightedAggregationHelper(weigh_by_local_iter=False)

        data1 = {"w": torch.tensor([2.0, 4.0])}
        helper.add(data1, weight=1.0, contributor_name="site-1", contribution_round=0)

        data2 = {"w": torch.tensor([4.0, 8.0])}
        helper.add(data2, weight=100.0, contributor_name="site-2", contribution_round=0)  # Large weight

        result = helper.get_result()

        # With weigh_by_local_iter=False:
        # - First contribution: stored without weighting
        # - Subsequent contributions: added without alpha
        # - Counts still accumulate weights
        # Result = (2+4) / (1+100) = 6/101, (4+8) / (1+100) = 12/101
        expected = torch.tensor([6.0 / 101, 12.0 / 101])
        assert torch.allclose(result["w"], expected)

    def test_reset_stats(self):
        """Test reset_stats clears accumulated data."""
        helper = WeightedAggregationHelper()

        data = {"w": torch.tensor([1.0, 2.0])}
        helper.add(data, weight=1.0, contributor_name="site-1", contribution_round=0)

        assert len(helper.total) == 1
        assert len(helper.history) == 1

        helper.reset_stats()

        assert len(helper.total) == 0
        assert len(helper.counts) == 0
        assert len(helper.history) == 0

    def test_history_tracking(self):
        """Test contribution history is tracked."""
        helper = WeightedAggregationHelper()

        data1 = {"w": torch.tensor([1.0])}
        helper.add(data1, weight=2.0, contributor_name="site-1", contribution_round=0)

        data2 = {"w": torch.tensor([2.0])}
        helper.add(data2, weight=3.0, contributor_name="site-2", contribution_round=1)

        assert len(helper.history) == 2
        assert helper.history[0] == {"contributor_name": "site-1", "round": 0, "weight": 2.0}
        assert helper.history[1] == {"contributor_name": "site-2", "round": 1, "weight": 3.0}

    def test_get_len(self):
        """Test get_len returns number of contributions."""
        helper = WeightedAggregationHelper()

        assert helper.get_len() == 0

        data1 = {"w": torch.tensor([1.0])}
        helper.add(data1, weight=1.0, contributor_name="site-1", contribution_round=0)

        assert helper.get_len() == 1

        data2 = {"w": torch.tensor([2.0])}
        helper.add(data2, weight=1.0, contributor_name="site-2", contribution_round=0)

        assert helper.get_len() == 2

    def test_empty_data(self):
        """Test handling of empty data dict."""
        helper = WeightedAggregationHelper()

        helper.add({}, weight=1.0, contributor_name="site-1", contribution_round=0)

        result = helper.get_result()
        assert len(result) == 0

    def test_thread_safety_simulation(self):
        """Test that multiple additions work (basic thread safety check)."""
        helper = WeightedAggregationHelper()

        # Simulate concurrent additions (though not truly concurrent in test)
        for i in range(10):
            data = {"w": torch.tensor([float(i)])}
            helper.add(data, weight=1.0, contributor_name=f"site-{i}", contribution_round=0)

        result = helper.get_result()

        # Expected: sum(0..9) / 10 = 45/10 = 4.5
        assert torch.allclose(result["w"], torch.tensor([4.5]))

    def test_different_keys_per_contribution(self):
        """Test contributions with different sets of keys."""
        helper = WeightedAggregationHelper()

        data1 = {"w1": torch.tensor([1.0]), "w2": torch.tensor([2.0])}
        helper.add(data1, weight=1.0, contributor_name="site-1", contribution_round=0)

        data2 = {"w2": torch.tensor([3.0]), "w3": torch.tensor([4.0])}
        helper.add(data2, weight=1.0, contributor_name="site-2", contribution_round=0)

        result = helper.get_result()

        # w1: only from site-1 = 1.0
        # w2: from both = (2.0 + 3.0) / 2 = 2.5
        # w3: only from site-2 = 4.0
        assert torch.allclose(result["w1"], torch.tensor([1.0]))
        assert torch.allclose(result["w2"], torch.tensor([2.5]))
        assert torch.allclose(result["w3"], torch.tensor([4.0]))

    def test_non_callable_materialize_attribute_is_ignored(self):
        """Test objects with non-callable materialize attribute are not treated as lazy refs."""
        helper = WeightedAggregationHelper()

        class _ValueWithNonCallableMaterialize:
            def __init__(self, value: float):
                self.materialize = "not-callable"
                self.value = value

            def __mul__(self, other):
                return self.value * other

            def __rmul__(self, other):
                return self.__mul__(other)

            def __add__(self, other):
                return self.value + other

        data = {"w": _ValueWithNonCallableMaterialize(3.0)}
        helper.add(data, weight=2.0, contributor_name="site-1", contribution_round=0)

        result = helper.get_result()
        assert result["w"] == pytest.approx(3.0)


class TestShapeValidation:
    @pytest.mark.parametrize("array", [np.array, torch.tensor], ids=["numpy", "torch"])
    @pytest.mark.parametrize(
        "expected_shape,received_shape",
        [((2,), (1,)), ((2,), (3,)), ((2,), (1, 2)), ((2, 3), (2, 1)), ((), (1,)), ((1,), ())],
    )
    def test_rejects_unequal_shapes(self, array, expected_shape, received_shape):
        helper = WeightedAggregationHelper()
        helper.add({"weight": array(np.ones(expected_shape))}, 1.0, "site-1", 7)

        with pytest.raises(AggregationShapeError) as exc_info:
            helper.add({"weight": array(np.ones(received_shape))}, 2.0, "site-2", 7)

        message = str(exc_info.value)
        assert "weight" in message
        assert "site-2" in message
        assert "round 7" in message
        assert f"expected {expected_shape}" in message
        assert f"got {received_shape}" in message

    @pytest.mark.parametrize("array", [np.array, torch.tensor], ids=["numpy", "torch"])
    @pytest.mark.parametrize("weigh_by_local_iter", [True, False])
    @pytest.mark.parametrize("bad_shape", [(1,), (3,)])
    def test_late_mismatch_preserves_round_state(self, array, weigh_by_local_iter, bad_shape):
        helper = WeightedAggregationHelper(exclude_vars="bias", weigh_by_local_iter=weigh_by_local_iter)
        helper.add({"previous": array([1.0])}, 1.0, "site-1", 6)
        helper.get_result()
        first = {"early": array([1.0, 2.0]), "late": array([3.0, 4.0])}
        helper.add(first, 2.0, "site-1", 7)
        rejected = {
            "bias": array([0.0]),
            "new": array([5.0]),
            "early": array([10.0, 20.0]),
            "late": array(np.ones(bad_shape)),
        }
        initial_inputs = copy.deepcopy((first, rejected))
        initial_totals = copy.deepcopy(helper.total)
        state_fields = ("counts", "history", "key_contribution_counts", "skipped_keys", "last_aggregation_stats")
        initial_state = {name: copy.deepcopy(getattr(helper, name)) for name in state_fields}
        initial_stats = helper.get_aggregation_stats()

        with pytest.raises(ValueError, match="late"):
            helper.add(rejected, 3.0, "site-2", 7)

        assert helper.total.keys() == initial_totals.keys()
        for key, value in initial_totals.items():
            np.testing.assert_array_equal(helper.total[key], value)
        for name, value in initial_state.items():
            assert getattr(helper, name) == value
        assert helper.get_aggregation_stats() == initial_stats
        for actual, expected in zip((first, rejected), initial_inputs):
            for key in actual:
                np.testing.assert_array_equal(actual[key], expected[key])

        # A rejected contribution must not affect a later valid contribution or its average.
        helper.add(first, 3.0, "site-2", 7)
        result = helper.get_result()
        for key, value in first.items():
            expected = value if weigh_by_local_iter else value * (2.0 / 5.0)
            np.testing.assert_allclose(result[key], expected)
            np.testing.assert_array_equal(value, initial_inputs[0][key])
        assert helper.last_aggregation_stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 2
        assert helper.last_aggregation_stats[AggregationStatsKey.FULLY_MATCHED_KEYS] == 2

    def test_rejects_incompatible_linear_state_dicts(self):
        helper = WeightedAggregationHelper()
        helper.add(torch.nn.Linear(2, 2).state_dict(), 1.0, "site-1", 0)

        with pytest.raises(ValueError, match="weight"):
            helper.add(torch.nn.Linear(1, 2).state_dict(), 1.0, "site-2", 0)

    def test_excluded_values_are_not_inspected(self):
        class ExcludedValue:
            @property
            def shape(self):
                raise AssertionError("Excluded shape was inspected")

            def materialize(self):
                raise AssertionError("Excluded value was materialized")

        helper = WeightedAggregationHelper(exclude_vars="bias")
        for client in ("site-1", "site-2"):
            helper.add({"weight": np.ones(2), "bias": ExcludedValue()}, 1.0, client, 0)

        np.testing.assert_array_equal(helper.get_result()["weight"], np.ones(2))
        assert helper.last_aggregation_stats[AggregationStatsKey.SKIPPED_KEYS] == 1

    @pytest.mark.parametrize("scalar", [int, float, bool, np.float64, np.array, torch.tensor])
    def test_scalar_metrics(self, scalar):
        helper = WeightedAggregationHelper()
        helper.add({"metric": scalar(1)}, 2.0, "site-1", 0)
        helper.add({"metric": scalar(0)}, 3.0, "site-2", 0)

        assert float(helper.get_result()["metric"]) == pytest.approx(0.4)

    @pytest.mark.parametrize("first,second", [(1.0, np.array([3.0])), (np.array([1.0]), 3.0)])
    def test_missing_shape_on_either_value_preserves_arithmetic(self, first, second):
        helper = WeightedAggregationHelper()
        helper.add({"metric": first}, 1.0, "site-1", 0)
        helper.add({"metric": second}, 1.0, "site-2", 0)

        np.testing.assert_array_equal(helper.get_result()["metric"], np.array([2.0]))

    def test_equivalent_list_and_tuple_shapes(self):
        class ListShapeValue:
            shape = [2]

            def __mul__(self, weight):
                return np.array([3.0, 4.0]) * weight

        helper = WeightedAggregationHelper()
        helper.add({"weight": np.array([1.0, 2.0])}, 1.0, "site-1", 0)
        helper.add({"weight": ListShapeValue()}, 1.0, "site-2", 0)

        np.testing.assert_array_equal(helper.get_result()["weight"], np.array([2.0, 3.0]))


class TestNumericValidation:
    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("w", None, "unsupported value type"),
            ("w", "x", "unsupported value type"),
            ("w", b"x", "unsupported value type"),
            ("w", [1.0], "unsupported value type"),
            ("w", {"nested": 1.0}, "unsupported value type"),
            ("w", 10**400, "exceeds the float range"),
            (3, 1.0, "must be a string"),
        ],
    )
    def test_invalid_plaintext_input_preserves_the_running_total(self, key, value, message):
        helper = WeightedAggregationHelper(exclude_vars="excluded")
        helper.add({"w": np.ones(1)}, 1.0, "first", 0)
        with pytest.raises(AggregationValidationError, match=message):
            helper.add({"early": np.ones(1), key: value}, 1.0, "bad", 0)
        assert helper.get_len() == 1
        assert helper.counts == {"w": 1.0}
        np.testing.assert_array_equal(helper.get_result()["w"], [1.0])

    @pytest.mark.parametrize(
        ("dtype", "value", "weight"),
        [(torch.float16, 65504.0, 1e-8), (torch.bfloat16, 3e38, 1e-41)],
    )
    @pytest.mark.parametrize("small_first", [False, True])
    def test_narrow_tensor_keeps_tiny_weight_in_either_order(self, dtype, value, weight, small_first):
        sample = torch.tensor([value], dtype=dtype)
        inputs = [(torch.zeros_like(sample), 1.0), (sample, weight)]
        if small_first:
            inputs.reverse()
        helper = WeightedAggregationHelper()
        for index, (tensor, scale) in enumerate(inputs):
            helper.add({"w": tensor}, scale, f"site-{index}", 0)
        expected = sample.mul(weight).div(1.0 + weight)
        assert expected.item() > 0
        assert helper.get_len() == 2
        torch.testing.assert_close(helper.get_result()["w"], expected, rtol=0, atol=0)

    @pytest.mark.parametrize("array", [np.array, torch.tensor], ids=["numpy", "torch"])
    @pytest.mark.parametrize(
        "bad_value", [float("nan"), float("inf"), -float("inf")], ids=["nan", "inf", "negative-inf"]
    )
    def test_late_nonfinite_value_rejects_entire_contribution(self, array, bad_value):
        helper = WeightedAggregationHelper(exclude_vars="excluded")
        helper.add({"early": array([1.0]), "late": array([2.0])}, 2.0, "first", 0)
        before = helper.get_aggregation_stats()

        class LazyValue:
            def materialize(self):
                return array([bad_value])

        with pytest.raises(AggregationValidationError, match="late.*nonfinite"):
            helper.add(
                {"excluded": None, "new": array([8.0]), "early": array([90.0]), "late": LazyValue()}, 3.0, "bad", 0
            )
        assert helper.get_aggregation_stats() == before
        assert helper.counts == {"early": 2.0, "late": 2.0}
        np.testing.assert_array_equal(helper.total["early"], [2.0])
        np.testing.assert_array_equal(helper.total["late"], [4.0])

        helper.add({"early": array([3.0]), "late": array([4.0])}, 2.0, "good", 0)
        result = helper.get_result()
        np.testing.assert_array_equal(result["early"], [2.0])
        np.testing.assert_array_equal(result["late"], [3.0])
        assert helper.last_aggregation_stats[AggregationStatsKey.CONTRIBUTORS] == ["first", "good"]

    @pytest.mark.parametrize(
        ("value", "weight", "error"),
        [
            pytest.param(np.float64(0), 1e308, "sum of weights", id="denominator-overflow"),
            pytest.param(np.array([1e308]), 2.0, "weighted sum", id="weighted-numerator-overflow"),
            pytest.param(torch.tensor([3e38]), 2.0, "weighted sum", id="torch-weighted-numerator-overflow"),
            pytest.param(1e308, 1.0, "weighted sum", id="running-sum-overflow"),
        ],
    )
    def test_rejects_nonfinite_accumulation_of_finite_values(self, value, weight, error):
        helper = WeightedAggregationHelper()
        initial = value if weight != 2.0 else value * 0
        helper.add({"w": initial}, weight, "first", 0)
        with pytest.raises(AggregationValidationError, match=error):
            helper.add({"w": value}, weight, "bad", 0)

        assert helper.get_len() == 1
        assert helper.counts == {"w": weight}
        np.testing.assert_array_equal(helper.get_result()["w"], initial)

    def test_all_masked_numpy_values_remain_masked(self):
        helper = WeightedAggregationHelper()
        helper.add({"w": np.ma.array([1.0, 2.0], mask=True)}, 1.0, "site-1", 0)
        assert np.ma.getmaskarray(helper.get_result()["w"]).all()

    def test_numeric_numpy_object_arrays_are_aggregated_and_checked(self):
        helper = WeightedAggregationHelper()
        helper.add({"w": np.array([1.0, 2.0], dtype=object)}, 1.0, "first", 0)
        with pytest.raises(AggregationValidationError, match="nonfinite"):
            helper.add({"w": np.array([1.0, float("inf")], dtype=object)}, 1.0, "bad", 0)
        helper.add({"w": np.array([3.0, 4.0], dtype=object)}, 1.0, "second", 0)
        np.testing.assert_array_equal(helper.get_result()["w"], [2.0, 3.0])

    def test_rejects_finite_unweighted_total_that_would_normalize_to_infinity(self):
        helper = WeightedAggregationHelper(weigh_by_local_iter=False)
        with pytest.raises(AggregationValidationError, match="normalized value"):
            helper.add({"w": torch.ones(1, dtype=torch.float32)}, 1e-39, "bad", 0)
        assert helper.get_len() == 0
        assert helper.get_result() == {}

    def test_filter_keeps_finite_keys_and_omits_nonfinite_scalars_and_arrays(self):
        metrics = {
            "valid": np.array([0.1, 0.2]),
            "scalar": float("nan"),
            "array": np.array([1.0, np.nan]),
            "tensor": torch.tensor([1.0, float("inf")]),
        }
        skipped = []
        filtered = filter_aggregatable_metrics(metrics, warn_skipped=lambda key, _: skipped.append(key))
        assert set(filtered) == {"valid"}
        np.testing.assert_array_equal(filtered["valid"], metrics["valid"])
        assert skipped == ["scalar", "array", "tensor"]

    @pytest.mark.parametrize(
        ("value", "weight", "error"),
        [
            pytest.param(torch.ones(1), 1e40, "division dtype", id="torch-denominator-cast-overflow"),
            pytest.param(torch.empty(0), 1e-50, "division dtype", id="torch-denominator-cast-underflow"),
            pytest.param(np.ones(1, dtype=np.float32), 1e46, "reciprocal", id="numpy-reciprocal-cast-underflow"),
        ],
    )
    def test_denominator_must_work_in_tensor_dtype(self, value, weight, error):
        helper = WeightedAggregationHelper(weigh_by_local_iter=False)
        with pytest.raises(AggregationValidationError, match=error):
            helper.add({"w": value}, weight, "bad", 0)
        assert helper.get_len() == 0
        assert helper.get_result() == {}

    @pytest.mark.parametrize(
        ("value", "weight"),
        [
            pytest.param(np.ones(1, dtype=np.float16), 1e-5, id="float16-large-reciprocal"),
            pytest.param(np.empty(0, dtype=np.float32), 1e-50, id="float32-empty-large-reciprocal"),
        ],
    )
    def test_numpy_normalization_uses_the_backends_promoted_dtype(self, value, weight):
        helper = WeightedAggregationHelper()
        with np.errstate(over="ignore", invalid="ignore"):
            expected = (value * weight) * (1.0 / weight)
            scale_fits = np.isfinite(expected.dtype.type(1.0 / weight))

        if scale_fits:
            helper.add({"w": value}, weight, "site", 0)
            result = helper.get_result()["w"]
            assert result.dtype == expected.dtype
            np.testing.assert_array_equal(result, expected)
        else:
            with pytest.raises(AggregationValidationError, match="reciprocal"):
                helper.add({"w": value}, weight, "site", 0)
            assert helper.get_result() == {}

    def test_numpy_reciprocal_can_round_to_a_finite_scalar(self):
        value = np.ones(1, dtype=np.float16)
        # This reciprocal is above the float16 maximum, but rounds back to a finite
        # value on a backend that keeps the multiplication in float16.
        helper = WeightedAggregationHelper()
        helper.add({"w": value}, 1.0 / 65510, "site", 0)
        np.testing.assert_allclose(helper.get_result()["w"], value, rtol=0.002)

    def test_weighted_torch_contribution_overflow_does_not_change_the_running_total(self):
        helper = WeightedAggregationHelper()
        value = torch.tensor([1.0], dtype=torch.float16)
        helper.add({"w": value}, 1.0, "first", 0)

        # Even when multiplication can use a wider scalar, the resulting
        # product must fit in the accumulator dtype.
        with pytest.raises(AggregationValidationError, match="weighted sum"):
            helper.add({"w": value}, 1e6, "bad", 0)

        assert helper.counts == {"w": 1.0}
        assert helper.get_len() == 1
        torch.testing.assert_close(helper.get_result()["w"], value)

    def test_mixed_torch_dtypes_preserve_accumulator_dtype(self):
        helper = WeightedAggregationHelper()
        helper.add({"w": torch.ones(1, dtype=torch.float16)}, 100.0, "first", 0)
        helper.add({"w": torch.tensor([1e-4], dtype=torch.float64)}, 1e6, "second", 0)

        assert helper.total["w"].dtype == torch.float16
        torch.testing.assert_close(helper.total["w"], torch.tensor([200.0], dtype=torch.float16))
        torch.testing.assert_close(helper.get_result()["w"], torch.tensor([2e-4], dtype=torch.float16))

    @pytest.mark.parametrize("weight", [0.0, -1.0, float("inf"), 5e-324])
    def test_helper_rejects_weights_that_cannot_normalize_the_result(self, weight):
        helper = WeightedAggregationHelper()
        with pytest.raises(AggregationValidationError, match="weight"):
            helper.add({"w": 1.0}, weight, "bad", 0)
        assert helper.get_len() == 0
        assert helper.counts == {}
        assert helper.get_result() == {}


class TestAggregationStats:
    """Test per-round key-matching aggregation stats."""

    def test_empty_helper_stats(self):
        helper = WeightedAggregationHelper()

        stats = helper.get_aggregation_stats()

        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 0
        assert stats[AggregationStatsKey.CONTRIBUTORS] == []
        assert stats[AggregationStatsKey.KEYS_AGGREGATED] == 0
        assert stats[AggregationStatsKey.KEYS_SEEN] == 0
        assert stats[AggregationStatsKey.FULLY_MATCHED_KEYS] == 0
        assert stats[AggregationStatsKey.PARTIALLY_MATCHED_KEYS] == 0
        assert stats[AggregationStatsKey.SKIPPED_KEYS] == 0

    def test_fully_and_partially_matched_keys(self):
        helper = WeightedAggregationHelper()

        data1 = {"w1": torch.tensor([1.0]), "w2": torch.tensor([2.0])}
        helper.add(data1, weight=1.0, contributor_name="site-1", contribution_round=0)

        data2 = {"w2": torch.tensor([3.0]), "w3": torch.tensor([4.0])}
        helper.add(data2, weight=1.0, contributor_name="site-2", contribution_round=0)

        stats = helper.get_aggregation_stats()

        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 2
        assert stats[AggregationStatsKey.CONTRIBUTORS] == ["site-1", "site-2"]
        assert stats[AggregationStatsKey.KEYS_AGGREGATED] == 3
        assert stats[AggregationStatsKey.KEYS_SEEN] == 3
        # only w2 was contributed by both sites
        assert stats[AggregationStatsKey.FULLY_MATCHED_KEYS] == 1
        assert stats[AggregationStatsKey.PARTIALLY_MATCHED_KEYS] == 2
        assert stats[AggregationStatsKey.SKIPPED_KEYS] == 0

    def test_skipped_keys_via_exclude_vars(self):
        helper = WeightedAggregationHelper(exclude_vars="bias")

        data = {
            "layer1.weight": torch.tensor([1.0]),
            "layer1.bias": torch.tensor([2.0]),
            "layer2.bias": torch.tensor([3.0]),
        }
        helper.add(data, weight=1.0, contributor_name="site-1", contribution_round=0)
        helper.add(data, weight=1.0, contributor_name="site-2", contribution_round=0)

        stats = helper.get_aggregation_stats()

        assert stats[AggregationStatsKey.KEYS_AGGREGATED] == 1
        assert stats[AggregationStatsKey.KEYS_SEEN] == 3
        assert stats[AggregationStatsKey.FULLY_MATCHED_KEYS] == 1
        assert stats[AggregationStatsKey.PARTIALLY_MATCHED_KEYS] == 0
        assert stats[AggregationStatsKey.SKIPPED_KEYS] == 2

    def test_get_result_snapshots_last_stats_and_resets(self):
        helper = WeightedAggregationHelper()

        data = {"w": torch.tensor([1.0])}
        helper.add(data, weight=1.0, contributor_name="site-1", contribution_round=0)

        helper.get_result()

        assert helper.last_aggregation_stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 1
        assert helper.last_aggregation_stats[AggregationStatsKey.KEYS_AGGREGATED] == 1
        # live stats are reset after get_result
        stats = helper.get_aggregation_stats()
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 0
        assert stats[AggregationStatsKey.KEYS_AGGREGATED] == 0

    def test_stats_reset_between_rounds(self):
        helper = WeightedAggregationHelper(exclude_vars="bias")

        helper.add(
            {"w": torch.tensor([1.0]), "bias": torch.tensor([1.0])},
            weight=1.0,
            contributor_name="site-1",
            contribution_round=0,
        )
        helper.get_result()

        # next round: skipped keys from the previous round must not linger
        helper.add({"w": torch.tensor([2.0])}, weight=1.0, contributor_name="site-1", contribution_round=1)
        stats = helper.get_aggregation_stats()

        assert stats[AggregationStatsKey.KEYS_SEEN] == 1
        assert stats[AggregationStatsKey.SKIPPED_KEYS] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
