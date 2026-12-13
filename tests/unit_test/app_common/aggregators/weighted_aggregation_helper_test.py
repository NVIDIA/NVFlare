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
import math
import numbers
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.aggregators.weighted_aggregation_helper import (
    AggregationShapeError,
    AggregationStatsKey,
    WeightedAggregationHelper,
    _is_aggregatable_metric_value,
    filter_aggregatable_metrics,
    is_non_finite_number,
    record_non_finite_metrics,
)

NON_FINITE_SCALARS = [
    pytest.param(math.nan, id="float-nan"),
    pytest.param(math.inf, id="float-inf"),
    pytest.param(-math.inf, id="float-neg-inf"),
    pytest.param(np.float64("nan"), id="float64-nan"),
    pytest.param(np.float64("inf"), id="float64-inf"),
    pytest.param(np.float64("-inf"), id="float64-neg-inf"),
    pytest.param(np.float32("nan"), id="float32-nan"),
    pytest.param(np.float32("inf"), id="float32-inf"),
    pytest.param(np.float32("-inf"), id="float32-neg-inf"),
    pytest.param(np.longdouble("nan"), id="longdouble-nan"),
    pytest.param(np.longdouble("inf"), id="longdouble-inf"),
    pytest.param(np.longdouble("-inf"), id="longdouble-neg-inf"),
]

NON_FINITE_SINGLE_ELEMENT_VALUES = [
    pytest.param(np.array(np.nan), id="ndarray-0d-nan"),
    pytest.param(np.array([np.inf]), id="ndarray-1-inf"),
    pytest.param(np.array([[-np.inf]], dtype=np.float32), id="ndarray-1x1-float32-neg-inf"),
    pytest.param(np.array(np.inf, dtype=np.longdouble), id="ndarray-0d-longdouble-inf"),
    pytest.param(torch.tensor(float("nan")), id="tensor-0d-nan"),
    pytest.param(torch.tensor([float("inf")]), id="tensor-1-inf"),
    pytest.param(torch.tensor([[float("-inf")]], dtype=torch.float16), id="tensor-1x1-float16-neg-inf"),
    pytest.param(torch.tensor(float("nan"), dtype=torch.bfloat16), id="tensor-0d-bfloat16-nan"),
]

FINITE_OR_MULTI_ELEMENT_VALUES = [
    pytest.param(np.array(0.5), id="ndarray-0d-finite"),
    pytest.param(np.array([0.5]), id="ndarray-1-finite"),
    pytest.param(np.array([np.nan, 1.0]), id="ndarray-multi-with-nan"),
    pytest.param(np.array([], dtype=np.float64), id="ndarray-empty"),
    pytest.param(torch.tensor(0.5), id="tensor-0d-finite"),
    pytest.param(torch.tensor([0.5]), id="tensor-1-finite"),
    pytest.param(torch.tensor([float("inf"), 1.0]), id="tensor-multi-with-inf"),
    pytest.param(torch.tensor(3), id="tensor-0d-int"),
]


def optional_dtype_param(dtype_name, make, *args, id=None):
    """Build a param from torch.<dtype_name>, or a skipped param when this torch build lacks that dtype."""
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        reason = f"torch {torch.__version__} has no torch.{dtype_name}"
        return pytest.param(None, *args, id=id or dtype_name, marks=pytest.mark.skip(reason=reason))
    return pytest.param(make(dtype), *args, id=id)


def _number(value):
    """The complex number a one-element value holds."""
    return complex(value.item() if isinstance(value, torch.Tensor) else np.asarray(value).item())


def _one_element_kinds():
    """One-element metric values of every kind: Python and NumPy scalars, and arrays and tensors of shape (), (1,), (1, 1)."""
    kinds = [
        pytest.param(0.5, id="float"),
        pytest.param(3, id="int"),
        pytest.param(True, id="bool"),
        pytest.param(np.float64(0.5), id="np.float64"),
        pytest.param(np.float32(0.5), id="np.float32"),
        pytest.param(np.longdouble(0.5), id="np.longdouble"),
    ]
    sample = {"bool": True, "int64": 3, "complex128": 0.5 + 0.5j, "complex64": 0.5 + 0.5j}
    for shape in ((), (1,), (1, 1)):
        for name in ("float64", "float32", "float16", "longdouble", "int64", "bool", "complex128"):
            value = np.full(shape, sample.get(name, 0.5), dtype=getattr(np, name))
            kinds.append(pytest.param(value, id=f"numpy-{name}-{shape}"))
        for name in ("float32", "float16", "bfloat16", "int64", "bool", "complex64"):
            value = torch.full(shape, sample.get(name, 0.5), dtype=getattr(torch, name))
            kinds.append(pytest.param(value, id=f"torch-{name}-{shape}"))
    return kinds


ONE_ELEMENT_KINDS = _one_element_kinds()

requires_extended_longdouble = pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
    reason="np.longdouble has no range beyond float64 on this platform (for example Windows), "
    "so a finite value larger than the float64 max cannot be represented",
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

    @pytest.mark.parametrize("value", NON_FINITE_SCALARS)
    def test_non_finite_scalar_not_aggregatable(self, value):
        assert _is_aggregatable_metric_value(value) is False

    @pytest.mark.parametrize("value", NON_FINITE_SINGLE_ELEMENT_VALUES)
    def test_non_finite_single_element_array_or_tensor_not_aggregatable(self, value):
        assert is_non_finite_number(value) is True
        assert _is_aggregatable_metric_value(value) is False

    @pytest.mark.parametrize("value", FINITE_OR_MULTI_ELEMENT_VALUES)
    def test_finite_or_multi_element_array_or_tensor_unchanged(self, value):
        assert is_non_finite_number(value) is False
        assert _is_aggregatable_metric_value(value) is True

    def test_single_element_jagged_tensor_keeps_arithmetic_path(self):
        """A one-element jagged tensor supports arithmetic but raises on .item(); it must stay aggregatable."""
        try:
            value = torch.nested.nested_tensor([torch.tensor([0.5])], layout=torch.jagged)
        except (AttributeError, TypeError, RuntimeError) as e:
            pytest.skip(f"this torch build cannot create a jagged nested tensor: {e}")
        assert is_non_finite_number(value) is False
        assert _is_aggregatable_metric_value(value) is True

    @requires_extended_longdouble
    def test_finite_0d_longdouble_array_beyond_float64_range_is_finite(self):
        assert is_non_finite_number(np.array(np.longdouble("1e400"))) is False

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(np.float32(0.5), id="float32"),
            pytest.param(np.int64(3), id="int64"),
            pytest.param(np.int32(-2), id="int32"),
            pytest.param(np.bool_(True), id="bool_-true"),
            pytest.param(np.bool_(False), id="bool_-false"),
            pytest.param(10**400, id="int-too-large-for-float"),
        ],
    )
    def test_finite_numpy_scalars_ints_and_bools_aggregatable(self, value):
        assert _is_aggregatable_metric_value(value) is True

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

    @pytest.mark.parametrize("value", NON_FINITE_SCALARS)
    def test_non_finite_value_skipped_other_keys_kept(self, value):
        metrics = {"accuracy": value, "loss": 0.5, "converged": True}
        assert filter_aggregatable_metrics(metrics, non_finite_keys=set()) == {"loss": 0.5, "converged": True}

    @pytest.mark.parametrize("value", NON_FINITE_SCALARS)
    def test_non_finite_value_kept_when_caller_does_not_collect_non_finite_keys(self, value):
        """Without non_finite_keys, as for callers written before non-finite skipping, NaN/inf pass through."""
        filtered = filter_aggregatable_metrics({"accuracy": value, "loss": 0.5})
        assert list(filtered) == ["accuracy", "loss"]
        assert is_non_finite_number(filtered["accuracy"])

    def test_non_finite_value_skipped_without_warning(self):
        warned = []
        filtered = filter_aggregatable_metrics(
            {"accuracy": math.nan, "loss": np.float32("inf"), "name": "x"},
            warn_skipped=lambda key, type_name: warned.append(key),
            non_finite_keys=set(),
        )
        assert filtered == {}
        assert warned == ["name"]

    def test_non_finite_keys_collects_only_non_finite_skips(self):
        non_finite_keys = {"earlier"}
        filtered = filter_aggregatable_metrics(
            {"accuracy": math.nan, "auc": np.array([np.inf]), "loss": 0.5, "name": "x"},
            non_finite_keys=non_finite_keys,
        )
        assert filtered == {"loss": 0.5}
        assert non_finite_keys == {"earlier", "accuracy", "auc"}

    @pytest.mark.parametrize(
        "weight, recorded",
        [(1.0, {"accuracy"}), (1e-12, {"accuracy"}), (0.0, set()), (-1.0, set()), (math.nan, set())],
    )
    def test_record_non_finite_metrics_marks_round_only_for_positive_weight(self, weight, recorded):
        """Only a positive-weight client marks round keys; every client warns once per (client, key)."""
        component, round_keys, warned = MagicMock(), set(), set()
        for _ in range(2):
            record_non_finite_metrics(component, "site", {"accuracy"}, weight, round_keys, warned)
        assert round_keys == recorded
        component.warning.assert_called_once_with("Skipping non-finite value of metric 'accuracy' from client 'site'.")
        assert warned == {("site", "accuracy")}


class TestNonFiniteMetricAggregation:
    """Non-finite client metrics are skipped per key, as the FedAvg metric aggregation paths use the helpers."""

    @staticmethod
    def _aggregate(contributions):
        helper = WeightedAggregationHelper()
        for name, metrics, weight in contributions:
            filtered = filter_aggregatable_metrics(metrics, non_finite_keys=set())
            if filtered:
                helper.add(data=filtered, weight=weight, contributor_name=name, contribution_round=0)
        return helper.get_result()

    @pytest.mark.parametrize("value", NON_FINITE_SCALARS)
    def test_finite_values_of_other_clients_aggregate(self, value):
        result = self._aggregate([("site-1", {"accuracy": 0.9}, 10.0), ("site-2", {"accuracy": value}, 10.0)])
        assert result["accuracy"] == pytest.approx(0.9)

    @pytest.mark.parametrize("value", NON_FINITE_SCALARS)
    def test_skipped_weight_left_out_of_key_denominator_only(self, value):
        result = self._aggregate(
            [
                ("site-1", {"accuracy": 0.9, "loss": 0.2}, 1.0),
                ("site-2", {"accuracy": value, "loss": 0.6}, 3.0),
            ]
        )
        # accuracy: only site-1 contributes; loss: both contribute, weighted (0.2 * 1 + 0.6 * 3) / 4
        assert result["accuracy"] == pytest.approx(0.9)
        assert result["loss"] == pytest.approx(0.5)

    def test_key_non_finite_for_every_client_is_omitted(self):
        result = self._aggregate(
            [
                ("site-1", {"accuracy": math.nan, "loss": 0.2}, 1.0),
                ("site-2", {"accuracy": np.float32("inf"), "loss": 0.4}, 1.0),
                ("site-3", {"accuracy": np.float64("-inf"), "loss": 0.6}, 1.0),
            ]
        )
        assert "accuracy" not in result
        assert result["loss"] == pytest.approx(0.4)

    def test_finite_numpy_scalars_ints_and_bools_unchanged(self):
        result = self._aggregate(
            [
                ("site-1", {"f64": np.float64(0.2), "f32": np.float32(0.25), "i": 2, "b": True}, 1.0),
                ("site-2", {"f64": np.float64(0.6), "f32": np.float32(0.75), "i": np.int64(4), "b": False}, 3.0),
            ]
        )
        assert result["f64"] == pytest.approx(0.5)
        assert result["f32"] == pytest.approx(0.625)
        assert result["i"] == pytest.approx(3.5)
        assert result["b"] == pytest.approx(0.25)

    @requires_extended_longdouble
    def test_finite_longdouble_beyond_float64_range_is_kept(self):
        big = np.longdouble("1e400")
        assert _is_aggregatable_metric_value(big) is True
        assert filter_aggregatable_metrics({"score": big}) == {"score": big}

        result = self._aggregate([("site-1", {"score": big}, 1.0), ("site-2", {"score": 3 * big}, 1.0)])
        assert np.isfinite(result["score"])
        assert abs(result["score"] / (2 * big) - 1) < 1e-12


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


@pytest.mark.parametrize(
    "metadata", [object(), type("Metadata", (), {"shape": None})()], ids=["no-shape", "shape-none"]
)
def test_filter_skips_ref_like_value_without_usable_shape(metadata):
    """A value with materialize() and get_metadata() but no usable shape is skipped as before, never loaded."""

    class RefLike:
        materialize_calls = 0

        def get_metadata(self):
            return metadata

        def materialize(self):
            RefLike.materialize_calls += 1
            return 0.5

    skipped = []
    filtered = filter_aggregatable_metrics(
        {"accuracy": RefLike(), "loss": 1.0}, warn_skipped=lambda key, type_name: skipped.append((key, type_name))
    )
    assert filtered == {"loss": 1.0}
    assert skipped == [("accuracy", "RefLike")]
    assert RefLike.materialize_calls == 0


class TestOneElementMetricScalars:
    """One-element tensor and array metrics aggregate as NumPy scalars of shape (), whatever their shape or dtype."""

    @pytest.mark.parametrize(
        "value, expected, expected_type",
        [
            pytest.param(torch.tensor(0.5), 0.5, np.float64, id="torch-0d"),
            pytest.param(torch.tensor([0.5]), 0.5, np.float64, id="torch-1"),
            pytest.param(torch.tensor([[0.5]]), 0.5, np.float64, id="torch-1x1"),
            pytest.param(torch.tensor(0.5, dtype=torch.float16), 0.5, np.float64, id="fp16"),
            pytest.param(torch.tensor(0.5, dtype=torch.bfloat16), 0.5, np.float64, id="bf16"),
            pytest.param(torch.tensor(0.5, dtype=torch.float64), 0.5, np.float64, id="fp64"),
            pytest.param(torch.tensor(3), 3, np.int64, id="int64"),
            pytest.param(torch.tensor([True]), 1.0, np.float64, id="bool"),
            *[
                optional_dtype_param(name, lambda dtype: torch.tensor(7, dtype=dtype), 7, np.int64, id=name)
                for name in ("uint16", "uint32", "uint64")
            ],
            *[
                optional_dtype_param(name, lambda dtype: torch.tensor(0.5).to(dtype), 0.5, np.float64, id=id)
                for name, id in (
                    ("float8_e4m3fn", "float8-e4m3fn"),
                    ("float8_e5m2", "float8-e5m2"),
                    ("float8_e8m0fnu", "float8-e8m0fnu"),
                )
            ],
            pytest.param(np.array(0.5), 0.5, np.float64, id="numpy-0d"),
            pytest.param(np.array([0.5], dtype=np.float32), 0.5, np.float64, id="numpy-1"),
            pytest.param(np.array([3]), 3, np.int64, id="numpy-int"),
            pytest.param(np.array(True), 1.0, np.float64, id="numpy-bool"),
        ],
    )
    def test_one_element_values_become_numpy_scalars(self, value, expected, expected_type):
        filtered = filter_aggregatable_metrics({"m": value})
        assert type(filtered["m"]) is expected_type
        assert filtered["m"] == expected

    @pytest.mark.parametrize(
        "value, expected_type",
        [
            (np.array([1.5], dtype=np.longdouble), np.longdouble),
            (np.array([[1 + 2j]], dtype=np.complex64), np.complex128),
            (torch.tensor([1 + 2j]), np.complex128),
        ],
        ids=["longdouble", "numpy-complex64", "torch-complex64"],
    )
    def test_one_element_longdouble_and_complex_become_numpy_scalars(self, value, expected_type):
        """np.longdouble keeps its precision and complex widens to complex128, like float16 to float64."""
        filtered = filter_aggregatable_metrics({"m": value})["m"]
        assert type(filtered) is expected_type
        assert filtered == value.item()

    @pytest.mark.skipif(
        np.finfo(np.longdouble).max <= np.finfo(np.float64).max, reason="longdouble is no wider than float64 here"
    )
    def test_longdouble_beyond_float64_range_stays_finite(self):
        big = np.array([np.longdouble(np.finfo(np.float64).max) * 4])
        filtered = filter_aggregatable_metrics({"m": big})["m"]
        assert type(filtered) is np.longdouble
        assert filtered == big.item()

    @pytest.mark.parametrize(
        "value", [np.array([True]), np.bool_(True), torch.tensor(True)], ids=["numpy-1", "np.bool_", "torch-0d"]
    )
    def test_one_element_bools_sum_as_numbers_without_local_iter_weights(self, value):
        """Unweighted sums add bools as 1.0, not as a logical or (np.bool_ + np.bool_ is True)."""
        helper = WeightedAggregationHelper(weigh_by_local_iter=False)
        for site in ("site-1", "site-2"):
            helper.add(filter_aggregatable_metrics({"b": value}), 1.0, site, 0)
        assert helper.get_result() == {"b": 1.0}

    @pytest.mark.parametrize("order", ["complex-first", "float64-first"])
    def test_complex64_and_float64_aggregate_in_complex128_precision(self, order):
        """A complex64 tensor metric does not round a float64 metric of the same key to complex64 precision."""
        values = [torch.tensor([0.3 + 0j], dtype=torch.complex64), np.array([0.1])]
        if order == "float64-first":
            values.reverse()
        helper = WeightedAggregationHelper(metrics=True)
        for index, value in enumerate(values):
            helper.add(filter_aggregatable_metrics({"m": value}), 1.0, f"site-{index}", 0)
        result = helper.get_result()["m"]
        assert (type(result), result.dtype, result.shape) == (np.ndarray, np.complex128, ())
        assert result == (complex(np.complex64(0.3)) + 0.1) / 2

    @pytest.mark.parametrize("partner", [None, "first", "second"], ids=["alone", "float64-first", "float64-second"])
    @pytest.mark.parametrize("value", ONE_ELEMENT_KINDS)
    def test_aggregated_one_element_metric_survives_fobs(self, isolated_fobs, value, partner):
        """Aggregated metrics are sent to clients in the DXO meta, so they must serialize with FOBS.

        Each one-element kind is aggregated alone (two clients) and mixed with a float64 (1,) array in both orders.
        """
        from nvflare.app_common.utils.fl_model_utils import FLModelUtils
        from nvflare.app_opt.pt.decomposers import TensorDecomposer
        from nvflare.fuel.utils import fobs

        fobs.register(TensorDecomposer)
        other = value if partner is None else np.array([0.25])
        values = (other, value) if partner == "first" else (value, other)
        helper = WeightedAggregationHelper(metrics=True)
        for index, metric in enumerate(values):
            helper.add(filter_aggregatable_metrics({"m": metric}), 1.0, f"site-{index}", 0)
        model = FLModel(params={}, params_type=ParamsType.FULL, metrics=helper.get_result())
        received = FLModelUtils.from_shareable(fobs.loads(fobs.dumps(FLModelUtils.to_shareable(model))))
        assert list(received.metrics) == ["m"]
        assert _number(received.metrics["m"]) == pytest.approx((_number(values[0]) + _number(values[1])) / 2)

    @pytest.mark.parametrize("failure", ["size", "item"])
    def test_object_whose_size_or_item_fails_is_skipped_as_before(self, failure):
        """An object whose element count or .item() raises is left to the arithmetic check, as on main."""

        class Odd:
            size = np.array([1, 1]) if failure == "size" else 1

            def item(self):
                raise TypeError("no item")

        skipped = []
        assert filter_aggregatable_metrics({"m": Odd()}, warn_skipped=lambda k, t: skipped.append((k, t))) == {}
        assert skipped == [("m", "Odd")]

    @pytest.mark.parametrize("value", [torch.ones(3), np.ones(3), torch.ones(0)], ids=["torch-3", "numpy-3", "empty"])
    def test_multi_element_values_are_unchanged(self, value):
        assert filter_aggregatable_metrics({"m": value})["m"] is value

    @pytest.mark.parametrize("value", [np.array(["a"]), np.array([{"x": 1}], dtype=object)], ids=["str", "object"])
    def test_one_element_arrays_of_non_numbers_are_skipped_as_before(self, value):
        skipped = []
        assert filter_aggregatable_metrics({"m": value}, warn_skipped=lambda k, t: skipped.append((k, t))) == {}
        assert skipped == [("m", "ndarray")]

    def test_tensor_whose_item_fails_stays_on_existing_path(self):
        value = torch.empty(1, device="meta")
        assert filter_aggregatable_metrics({"m": value})["m"] is value

    @pytest.mark.parametrize(
        "values",
        [
            (torch.tensor(0.25), torch.tensor([0.75])),
            (torch.tensor([[0.25]]), 0.75),
            (np.array(0.25), torch.tensor([0.75])),
            (np.array([0.25], dtype=np.float32), np.float64(0.75)),
        ],
        ids=["0d-and-1", "1x1-and-float", "numpy-and-torch", "numpy-array-and-scalar"],
    )
    def test_mixed_one_element_shapes_and_types_aggregate(self, values):
        helper = WeightedAggregationHelper(metrics=True)
        for index, value in enumerate(values):
            helper.add(filter_aggregatable_metrics({"m": value}), 1.0, f"site-{index}", 0)
        result = helper.get_result()
        assert isinstance(result["m"], numbers.Number)  # a tensor would compare equal to 0.5 as well
        assert result == {"m": 0.5}

    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float16,
            torch.bfloat16,
            *(optional_dtype_param(name, lambda dtype: dtype) for name in ("uint16", "float8_e4m3fn")),
        ],
    )
    def test_large_weights_apply_in_float64_precision(self, dtype):
        helper = WeightedAggregationHelper(metrics=True)
        for site in ("site-1", "site-2"):
            helper.add(filter_aggregatable_metrics({"loss": torch.tensor(10.0).to(dtype)}), 5000.0, site, 0)
        result = helper.get_result()
        assert type(result["loss"]) is np.float64
        assert result == {"loss": 10.0}


class TestMetricsHelper:
    """Metric shapes follow the default helper; with metrics=True, keys without positive weight are omitted."""

    @pytest.mark.parametrize(
        "first, second", [(0.5, np.ones(2)), (np.ones(2), 0.5)], ids=["float-first", "array-first"]
    )
    def test_plain_number_is_not_shape_checked(self, first, second):
        """A plain Python number has no shape, so it aggregates with a multi-element value as on the default path."""
        helper = WeightedAggregationHelper(metrics=True)
        for site, value in (("site-1", first), ("site-2", second)):
            helper.add(filter_aggregatable_metrics({"m": value}), 1.0, site, 0)
        assert np.array_equal(helper.get_result()["m"], np.full(2, 0.75))

    @pytest.mark.parametrize("first, second", [(np.float64(0.5), np.ones(2)), (np.ones(2), np.float32(0.5))])
    def test_numpy_scalar_keeps_shape_check(self, first, second):
        """A NumPy scalar sent by a client keeps its shape (), as on the default path."""
        helper = WeightedAggregationHelper(metrics=True)
        helper.add(filter_aggregatable_metrics({"m": first}), 1.0, "site-1", 0)
        with pytest.raises(AggregationShapeError, match="from contributor 'site-2'"):
            helper.add(filter_aggregatable_metrics({"m": second}), 1.0, "site-2", 0)

    @pytest.mark.parametrize("first", [0.25, np.float64(0.25), torch.tensor(0.25), np.array([[0.25]])])
    def test_converted_one_element_value_mixes_with_scalars(self, first):
        helper = WeightedAggregationHelper(metrics=True)
        for site, value in (("site-1", first), ("site-2", torch.tensor([0.75]))):
            helper.add(filter_aggregatable_metrics({"m": value}), 1.0, site, 0)
        assert helper.get_result() == {"m": 0.5}

    def test_negative_weight_with_positive_total_is_aggregated(self):
        helper = WeightedAggregationHelper(metrics=True)
        helper.add({"m": 0.1}, -0.5, "negative", 0)
        helper.add({"m": 0.9}, 1.0, "positive", 0)
        assert helper.get_result()["m"] == pytest.approx(1.7)

    @pytest.mark.parametrize("first, second", [(torch.ones(2), torch.ones(1)), (torch.ones(1), torch.ones(2))])
    def test_one_element_metric_cannot_mix_with_multi_element_metric(self, first, second):
        helper = WeightedAggregationHelper(metrics=True)
        helper.add(filter_aggregatable_metrics({"m": first}), 1.0, "site-1", 0)
        with pytest.raises(AggregationShapeError, match="Shape mismatch for parameter 'm' from contributor 'site-2'"):
            helper.add(filter_aggregatable_metrics({"m": second}), 1.0, "site-2", 0)

    def test_parameters_keep_number_and_tensor_behavior(self):
        helper = WeightedAggregationHelper()
        helper.add({"w": 1.0}, 1.0, "site-1", 0)
        helper.add({"w": torch.ones(2)}, 1.0, "site-2", 0)
        assert torch.equal(helper.get_result()["w"], torch.ones(2))

    def test_zero_weight_only_key_is_omitted(self):
        helper = WeightedAggregationHelper(metrics=True)
        helper.add({"accuracy": 0.8, "loss": 0.5}, 0.0, "muted", 0)
        helper.add({"loss": 0.25}, 2.0, "active", 0)
        assert helper.get_result() == {"loss": 0.25}

    def test_all_zero_weights_omit_every_key(self):
        helper = WeightedAggregationHelper(metrics=True)
        helper.add({"accuracy": 0.8}, 0.0, "a", 0)
        helper.add({"accuracy": 0.6}, 0.0, "b", 0)
        assert helper.get_result() == {}

    def test_positive_weights_are_unchanged(self):
        expected, actual = WeightedAggregationHelper(), WeightedAggregationHelper(metrics=True)
        for helper in (expected, actual):
            helper.add({"a": 0.8, "t": torch.ones(2)}, 0.0, "muted", 0)
            helper.add({"a": 0.2, "t": torch.zeros(2)}, 3.0, "active", 0)
        default = expected.get_result()
        omitted = actual.get_result()  # metrics=True
        assert omitted["a"] == default["a"]
        assert torch.equal(omitted["t"], default["t"])

    def test_default_result_keeps_zero_weight_division(self):
        helper = WeightedAggregationHelper()
        helper.add({"w": torch.ones(1)}, 0.0, "muted", 0)
        assert torch.isnan(helper.get_result()["w"]).all()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
