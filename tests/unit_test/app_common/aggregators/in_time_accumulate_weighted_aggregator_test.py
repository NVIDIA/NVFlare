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

import copy
import random
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, current_thread
from types import SimpleNamespace

import numpy as np
import pytest

from nvflare.apis.dxo import DXO, DataKind, MetaKey, from_shareable
from nvflare.apis.fl_constant import ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.abstract.model import ModelLearnableKey, make_model_learnable
from nvflare.app_common.aggregators.dxo_aggregator import DXOAggregator
from nvflare.app_common.aggregators.intime_accumulate_model_aggregator import InTimeAccumulateWeightedAggregator
from nvflare.app_common.aggregators.weighted_aggregation_helper import AggregationStatsKey
from nvflare.app_common.app_constant import AlgorithmConstants, AppConstants
from nvflare.app_common.shareablegenerators.full_model_shareable_generator import FullModelShareableGenerator


class TestInTimeAccumulateWeightedAggregator:
    @pytest.mark.parametrize("next_algorithm", [None, "valid-algorithm"])
    def test_rejected_shape_does_not_commit_algorithm_metadata(self, next_algorithm):
        aggregator = DXOAggregator()
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)
        assert aggregator.accept(DXO(DataKind.WEIGHT_DIFF, {"w": np.array([1.0, 2.0])}), "site-1", 0, fl_ctx)
        rejected = DXO(
            DataKind.WEIGHT_DIFF,
            {"w": np.array([100.0])},
            meta={MetaKey.PROCESSED_ALGORITHM: "rejected-algorithm"},
        )

        assert not aggregator.accept(rejected, "site-2", 0, fl_ctx)
        assert aggregator.processed_algorithm is None
        valid = DXO(DataKind.WEIGHT_DIFF, {"w": np.array([3.0, 4.0])})
        if next_algorithm is not None:
            valid.set_meta_prop(MetaKey.PROCESSED_ALGORITHM, next_algorithm)
        assert aggregator.accept(valid, "site-3", 0, fl_ctx)
        result = aggregator.aggregate(fl_ctx)

        np.testing.assert_allclose(result.data["w"], [2.0, 3.0])
        assert result.get_meta_prop(MetaKey.PROCESSED_ALGORITHM) == next_algorithm
        assert aggregator.last_aggregation_stats[AggregationStatsKey.CONTRIBUTORS] == ["site-1", "site-3"]

    @pytest.mark.parametrize("bad_member", ["weights", "metrics"])
    def test_collection_shape_rejection_preserves_all_members(self, bad_member):
        aggregator = InTimeAccumulateWeightedAggregator(
            expected_data_kind={"weights": DataKind.WEIGHTS, "metrics": DataKind.METRICS}
        )
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        def contribution(name, value, rejected=False):
            members = {}
            for key, kind in aggregator.expected_data_kind.items():
                values = [value] if rejected and key == bad_member else [value, value + 1]
                members[key] = DXO(kind, {"w": np.array(values)}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1})
                if rejected:
                    members[key].set_meta_prop(MetaKey.PROCESSED_ALGORITHM, "rejected-algorithm")
            shareable = DXO(DataKind.COLLECTION, members).to_shareable()
            shareable.set_peer_props({ReservedKey.IDENTITY_NAME: name})
            shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            return shareable

        assert aggregator.accept(contribution("site-1", 1.0), fl_ctx)
        state_fields = (
            "total",
            "counts",
            "history",
            "key_contribution_counts",
            "skipped_keys",
            "last_aggregation_stats",
        )
        before = {
            key: {field: copy.deepcopy(getattr(member.aggregation_helper, field)) for field in state_fields}
            for key, member in aggregator.dxo_aggregators.items()
        }

        assert not aggregator.accept(contribution("site-2", 100.0, rejected=True), fl_ctx)
        for key, member in aggregator.dxo_aggregators.items():
            helper = member.aggregation_helper
            for field in state_fields:
                if field == "total":
                    assert helper.total.keys() == before[key][field].keys()
                    for param, total in helper.total.items():
                        np.testing.assert_array_equal(total, before[key][field][param])
                else:
                    assert getattr(helper, field) == before[key][field]
            assert member.processed_algorithm is None

        assert aggregator.accept(contribution("site-3", 3.0), fl_ctx)
        result = from_shareable(aggregator.aggregate(fl_ctx))
        for member in result.data.values():
            np.testing.assert_allclose(member.data["w"], [2.0, 3.0])
            assert member.get_meta_prop(MetaKey.PROCESSED_ALGORITHM) is None
        stats = fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
        assert stats[AggregationStatsKey.CONTRIBUTORS] == ["site-1", "site-3"]
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 2

    def test_arithmetic_value_error_is_not_treated_as_shape_rejection(self):
        class FailingValue:
            shape = (2,)

            def __mul__(self, weight):
                raise ValueError("arithmetic failure")

        aggregator = DXOAggregator()
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)
        first = DXO(DataKind.WEIGHT_DIFF, {"early": np.ones(2), "late": np.ones(2)})
        assert aggregator.accept(first, "site-1", 0, fl_ctx)
        second = DXO(DataKind.WEIGHT_DIFF, {"early": np.ones(2), "late": FailingValue()})

        # Arithmetic may fail after an earlier key was accumulated; it is not a safe rejection.
        with pytest.raises(ValueError, match="arithmetic failure"):
            aggregator.accept(second, "site-2", 0, fl_ctx)

    @pytest.mark.parametrize("operation", ["accept", "aggregate"])
    def test_collection_accumulation_cannot_be_interleaved(self, monkeypatch, operation):
        aggregator = InTimeAccumulateWeightedAggregator(
            expected_data_kind={"first": DataKind.WEIGHTS, "last": DataKind.WEIGHTS}
        )
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)
        first_added, release, waiting = Event(), Event(), Event()

        class ObservedLock:
            def __init__(self):
                self.lock = Lock()

            def __enter__(self):
                if current_thread().name.startswith("other"):
                    waiting.set()
                self.lock.acquire()

            def __exit__(self, *args):
                self.lock.release()

        monkeypatch.setattr(aggregator, "_lock", ObservedLock())
        helper = aggregator.dxo_aggregators["first"].aggregation_helper
        original_add = helper.add

        def pause_after_first_member(data, weight, contributor_name, contribution_round):
            original_add(data, weight, contributor_name, contribution_round)
            if contributor_name == "site-1":
                first_added.set()
                assert release.wait(5), "test did not release collection accumulation"

        monkeypatch.setattr(helper, "add", pause_after_first_member)

        def contribution(name, last_shape):
            members = {
                "first": DXO(DataKind.WEIGHTS, {"w": np.ones(2)}),
                "last": DXO(DataKind.WEIGHTS, {"w": np.ones(last_shape)}),
            }
            result = DXO(DataKind.COLLECTION, members).to_shareable()
            result.set_peer_props({ReservedKey.IDENTITY_NAME: name})
            result.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            return result

        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="first") as first_pool:
            first = first_pool.submit(aggregator.accept, contribution("site-1", 2), fl_ctx)
            try:
                assert first_added.wait(5), "first collection never started accumulating"
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="other") as other_pool:
                    if operation == "accept":
                        other = other_pool.submit(aggregator.accept, contribution("site-2", 1), fl_ctx)
                    else:
                        other = other_pool.submit(aggregator.aggregate, fl_ctx)
                    try:
                        assert waiting.wait(5), "other operation never reached the collection lock"
                        assert not other.done(), "another operation observed a partially accumulated collection"
                    finally:
                        release.set()
                    assert first.result(timeout=5)
                    outcome = other.result(timeout=5)
            finally:
                release.set()

        if operation == "accept":
            assert outcome is False
            outcome = aggregator.aggregate(fl_ctx)
        for member in from_shareable(outcome).data.values():
            np.testing.assert_array_equal(member.data["w"], np.ones(2))
        stats = fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
        assert stats[AggregationStatsKey.CONTRIBUTORS] == ["site-1"]
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 1

    @pytest.mark.parametrize(
        "exclude_vars,aggregation_weights,expected_data_kind,error,error_msg,is_regex",
        [
            (
                2.0,
                None,
                DataKind.WEIGHT_DIFF,
                ValueError,
                f"exclude_vars = 2.0 should be a regex string but got {type(2.0)}.",
                False,
            ),
            (
                {"dxo1": 3.0, "dxo2": ""},
                None,
                {"dxo1": DataKind.WEIGHT_DIFF, "dxo2": DataKind.WEIGHT_DIFF},
                ValueError,
                f"exclude_vars[dxo1] = 3.0 should be a regex string but got {type(3.0)}.",
                False,
            ),
            (
                None,
                None,
                DataKind.ANALYTIC,
                ValueError,
                r"expected_data_kind.*ANALYTIC.*is not.*WEIGHT_DIFF.*WEIGHTS.*METRICS",
                True,
            ),
            (
                None,
                None,
                {"dxo1": DataKind.WEIGHT_DIFF, "dxo2": DataKind.ANALYTIC},
                ValueError,
                r"expected_data_kind\[dxo2\].*ANALYTIC.*is not.*WEIGHT_DIFF.*WEIGHTS.*METRICS",
                True,
            ),
            (
                None,
                {"dxo1": {"client_0": 1.0, "client_1": 2.0}},
                {"dxo1": DataKind.WEIGHT_DIFF, "dxo2": DataKind.WEIGHT_DIFF},
                ValueError,
                "A dict of dict aggregation_weights should specify aggregation_weights "
                "for every key in expected_data_kind. But missed these keys: ['dxo2']",
                False,
            ),
            (
                {"dxo2": ""},
                None,
                {"dxo1": DataKind.WEIGHT_DIFF, "dxo2": DataKind.WEIGHT_DIFF},
                ValueError,
                "A dict exclude_vars should specify exclude_vars for every key in expected_data_kind. "
                "But missed these keys: ['dxo1']",
                False,
            ),
        ],
    )
    def test_invalid_create(self, exclude_vars, aggregation_weights, expected_data_kind, error, error_msg, is_regex):
        with pytest.raises(error) as exc_info:
            aggregator = InTimeAccumulateWeightedAggregator(
                exclude_vars=exclude_vars,
                aggregation_weights=aggregation_weights,
                expected_data_kind=expected_data_kind,
            )
            aggregator._initialize(
                aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind
            )

        # Check if the error message matches the expected pattern
        actual_error = str(exc_info.value)

        if is_regex:
            # This is a regex pattern - remove the r"..." wrapper
            pattern = error_msg[2:-1] if error_msg.startswith('r"') else error_msg
            assert re.search(pattern, actual_error), f"Expected pattern '{pattern}' not found in '{actual_error}'"
        else:
            # Simple string match
            assert error_msg in actual_error, f"Expected '{error_msg}' not found in '{actual_error}'"

    @pytest.mark.parametrize(
        "exclude_vars,aggregation_weights,expected_data_kind,expected_object",
        [
            (
                None,
                None,
                DataKind.WEIGHTS,
                InTimeAccumulateWeightedAggregator(
                    exclude_vars=None, aggregation_weights=None, expected_data_kind=DataKind.WEIGHTS
                ),
            ),
            (
                "hello",
                None,
                {"dxo1": DataKind.WEIGHTS, "dxo2": DataKind.WEIGHT_DIFF},
                InTimeAccumulateWeightedAggregator(
                    exclude_vars={"dxo1": "hello", "dxo2": "hello"},
                    aggregation_weights=None,
                    expected_data_kind={"dxo1": DataKind.WEIGHTS, "dxo2": DataKind.WEIGHT_DIFF},
                ),
            ),
            (
                None,
                {"client_0": 1.0, "client_1": 2.0},
                {"dxo1": DataKind.WEIGHTS, "dxo2": DataKind.WEIGHT_DIFF},
                InTimeAccumulateWeightedAggregator(
                    exclude_vars=None,
                    aggregation_weights={
                        "dxo1": {"client_0": 1.0, "client_1": 2.0},
                        "dxo2": {"client_0": 1.0, "client_1": 2.0},
                    },
                    expected_data_kind={"dxo1": DataKind.WEIGHTS, "dxo2": DataKind.WEIGHT_DIFF},
                ),
            ),
        ],
    )
    def test_create(self, exclude_vars, aggregation_weights, expected_data_kind, expected_object):
        expected_object._initialize(
            expected_object.aggregation_weights, expected_object.exclude_vars, expected_object.expected_data_kind
        )
        result = InTimeAccumulateWeightedAggregator(
            exclude_vars=exclude_vars, aggregation_weights=aggregation_weights, expected_data_kind=expected_data_kind
        )
        result._initialize(result.aggregation_weights, result.exclude_vars, result.expected_data_kind)
        assert result.exclude_vars == expected_object.exclude_vars
        assert result.aggregation_weights == expected_object.aggregation_weights
        assert result.expected_data_kind == expected_object.expected_data_kind

    @pytest.mark.parametrize("current_round,contribution_round,expected", [(1, 1, True), (2, 1, False)])
    def test_accept(self, current_round, contribution_round, expected):
        aggregation_weights = {f"client_{i}": random.random() for i in range(2)}
        agg = InTimeAccumulateWeightedAggregator(aggregation_weights=aggregation_weights)
        agg._initialize(agg.aggregation_weights, agg.exclude_vars, agg.expected_data_kind)
        client_name = "client_0"
        iter_number = 1
        weights = np.random.random(4)

        fl_ctx = FLContext()
        s = Shareable()
        s.set_peer_props({ReservedKey.IDENTITY_NAME: client_name})
        s.add_cookie(AppConstants.CONTRIBUTION_ROUND, contribution_round)
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, current_round)
        dxo = DXO(
            DataKind.WEIGHT_DIFF,
            data={"var1": weights},
            meta={
                MetaKey.NUM_STEPS_CURRENT_ROUND: iter_number,
            },
        )
        assert agg.accept(dxo.update_shareable(s), fl_ctx) == expected

    @pytest.mark.parametrize(
        "received,expected",
        [
            (
                {"client1": {"weight": 0.5, "iter_number": 1, "aggr_data": {"var1": np.array([2.0, 3.0, 1.1, 0.1])}}},
                {"var1": np.array([2.0, 3.0, 1.1, 0.1])},
            ),
            (
                {"client1": {"weight": 1.0, "iter_number": 1, "aggr_data": {"var1": np.array([2.0, 3.0, 1.1, 0.1])}}},
                {"var1": np.array([2.0, 3.0, 1.1, 0.1])},
            ),
            (
                {
                    "client1": {"weight": 0.5, "iter_number": 1, "aggr_data": {"var1": np.array([2.0, 3.0, 1.1, 0.1])}},
                    "client2": {"weight": 1.0, "iter_number": 1, "aggr_data": {"var1": np.array([1.0, 1.0, 2.1, 0.5])}},
                },
                {
                    "var1": np.array(
                        [
                            (0.5 * 2.0 + 1.0 * 1.0) / (0.5 + 1),
                            (0.5 * 3.0 + 1.0 * 1.0) / (0.5 + 1),
                            (0.5 * 1.1 + 1.0 * 2.1) / (0.5 + 1),
                            (0.5 * 0.1 + 1.0 * 0.5) / (0.5 + 1),
                        ]
                    )
                },
            ),
            (
                {
                    "client1": {"weight": 1.0, "iter_number": 2, "aggr_data": {"var1": np.array([2.0, 3.0, 1.1, 0.1])}},
                    "client2": {"weight": 1.0, "iter_number": 4, "aggr_data": {"var1": np.array([1.0, 1.0, 2.1, 0.5])}},
                },
                {
                    "var1": np.array(
                        [
                            (2 * 2.0 + 4 * 1.0) / (2 + 4),
                            (2 * 3.0 + 4 * 1.0) / (2 + 4),
                            (2 * 1.1 + 4 * 2.1) / (2 + 4),
                            (2 * 0.1 + 4 * 0.5) / (2 + 4),
                        ]
                    )
                },
            ),
        ],
    )
    def test_aggregate(self, received, expected):
        aggregation_weights = {k: v["weight"] for k, v in received.items()}
        agg = InTimeAccumulateWeightedAggregator(aggregation_weights=aggregation_weights)
        agg._initialize(agg.aggregation_weights, agg.exclude_vars, agg.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)
        for k, v in received.items():
            dxo = DXO(
                DataKind.WEIGHT_DIFF,
                data=v["aggr_data"],
                meta={
                    MetaKey.NUM_STEPS_CURRENT_ROUND: v["iter_number"],
                },
            )

            s = Shareable()
            s.set_peer_props({ReservedKey.IDENTITY_NAME: k})
            s.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            agg.accept(dxo.update_shareable(s), fl_ctx)

        result = agg.aggregate(fl_ctx)
        np.testing.assert_allclose(result["DXO"]["data"]["var1"], expected["var1"])

    @pytest.mark.parametrize(
        ("steps", "expected_accepted", "expected_data"),
        [
            pytest.param([5, 0], [True, False], {"w": np.array([1.0])}, id="mixed-round-uses-trained-sites"),
            pytest.param([0, 0], [False, False], {}, id="all-zero-round-keeps-the-global-model"),
        ],
    )
    def test_zero_step_results_are_skipped(self, steps, expected_accepted, expected_data):
        agg = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHTS)
        agg._initialize(agg.aggregation_weights, agg.exclude_vars, agg.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)
        accepted = []
        for i, num_steps in enumerate(steps):
            dxo = DXO(
                DataKind.WEIGHTS, {"w": np.array([float(i + 1)])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: num_steps}
            )
            s = Shareable()
            s.set_peer_props({ReservedKey.IDENTITY_NAME: f"site-{i + 1}"})
            s.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            accepted.append(agg.accept(dxo.update_shareable(s), fl_ctx))

        result = agg.aggregate(fl_ctx)

        assert accepted == expected_accepted
        data = from_shareable(result).data
        assert data.keys() == expected_data.keys()
        for key, value in expected_data.items():
            np.testing.assert_allclose(data[key], value)
        stats = fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == sum(expected_accepted)

        global_model = make_model_learnable({"w": np.array([9.0])}, {})
        fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, global_model)
        new_model = FullModelShareableGenerator().shareable_to_learnable(result, fl_ctx)
        expected_weights = expected_data or {"w": np.array([9.0])}
        np.testing.assert_allclose(new_model[ModelLearnableKey.WEIGHTS]["w"], expected_weights["w"])

    @pytest.mark.parametrize(
        ("num_steps", "expected"),
        [
            ("not-a-number", True),
            (object(), True),
            (float("nan"), True),
            (False, True),
            (np.bool_(False), True),
            (None, True),
            (0.0, False),
            ("-0.0", False),
            (np.int64(0), False),
        ],
    )
    def test_can_accept_does_not_convert_unusable_step_counts(self, num_steps, expected):
        agg = DXOAggregator()
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)
        dxo = DXO(DataKind.WEIGHT_DIFF, {"w": np.array([1.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: num_steps})

        assert agg.can_accept(dxo, "site-1", 0, fl_ctx) is expected

    def test_collection_zero_step_preflight_is_atomic(self):
        aggregator = InTimeAccumulateWeightedAggregator(
            expected_data_kind={"weights": DataKind.WEIGHTS, "metrics": DataKind.METRICS}
        )
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        invalid_collection = DXO(
            DataKind.COLLECTION,
            {
                "weights": DXO(DataKind.WEIGHTS, {"w": np.array([10.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}),
                "metrics": DXO(DataKind.WEIGHTS, {"loss": np.array([0.5])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}),
            },
        ).to_shareable()
        invalid_collection.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
        invalid_collection.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)

        assert aggregator.accept(invalid_collection, fl_ctx) is False
        assert aggregator.dxo_aggregators["weights"].aggregation_helper.get_len() == 0
        assert aggregator.dxo_aggregators["metrics"].aggregation_helper.get_len() == 0

    def test_collection_zero_step_member_keeps_other_valid_updates(self):
        aggregator = InTimeAccumulateWeightedAggregator(
            expected_data_kind={"a": DataKind.WEIGHTS, "b": DataKind.WEIGHTS}
        )
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        site1 = DXO(
            DataKind.COLLECTION,
            {
                "a": DXO(DataKind.WEIGHTS, {"w": np.array([100.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}),
                "b": DXO(DataKind.WEIGHTS, {"w": np.array([999.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}),
            },
        ).to_shareable()
        site1.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
        site1.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)

        site2 = DXO(
            DataKind.COLLECTION,
            {
                "a": DXO(DataKind.WEIGHTS, {"w": np.array([0.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}),
                "b": DXO(DataKind.WEIGHTS, {"w": np.array([50.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}),
            },
        ).to_shareable()
        site2.set_peer_props({ReservedKey.IDENTITY_NAME: "site-2"})
        site2.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)

        assert aggregator.accept(site1, fl_ctx) is True
        assert aggregator.accept(site2, fl_ctx) is True

        result = from_shareable(aggregator.aggregate(fl_ctx))
        np.testing.assert_allclose(result.data["a"].data["w"], [50.0])
        np.testing.assert_allclose(result.data["b"].data["w"], [50.0])

    def test_all_rejected_nonzero_round_returns_empty_result(self):
        aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHT_DIFF)
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        for site in ("site-1", "site-2"):
            wrong_kind = DXO(
                DataKind.METRICS, {"loss": np.array([0.5])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}
            ).to_shareable()
            wrong_kind.set_peer_props({ReservedKey.IDENTITY_NAME: site})
            wrong_kind.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            assert aggregator.accept(wrong_kind, fl_ctx) is False

        result = aggregator.aggregate(fl_ctx)
        assert from_shareable(result).data == {}
        assert not result.get_header(AppConstants.ALL_ZERO_STEPS, False)

    def test_all_zero_round_sets_all_zero_steps_header(self):
        aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHT_DIFF)
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        for site in ("site-1", "site-2"):
            zero = DXO(
                DataKind.WEIGHT_DIFF, {"w": np.array([1.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}
            ).to_shareable()
            zero.set_peer_props({ReservedKey.IDENTITY_NAME: site})
            zero.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            assert aggregator.accept(zero, fl_ctx) is False

        result = aggregator.aggregate(fl_ctx)
        assert from_shareable(result).data == {}
        assert result.get_header(AppConstants.ALL_ZERO_STEPS, False) is True

    def test_unknown_task_zero_step_reply_does_not_fail_all_rejected_nonzero_round(self):
        aggregator = InTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHT_DIFF)
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        wrong_kind = DXO(
            DataKind.METRICS, {"loss": np.array([0.5])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}
        ).to_shareable()
        wrong_kind.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
        wrong_kind.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
        assert aggregator.accept(wrong_kind, fl_ctx) is False

        late_zero = DXO(
            DataKind.WEIGHT_DIFF, {"w": np.array([1.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}
        ).to_shareable()
        late_zero.set_peer_props({ReservedKey.IDENTITY_NAME: "site-2"})
        late_zero.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
        fl_ctx.set_prop(AppConstants.IS_UNKNOWN_TASK, True, private=True, sticky=False)
        assert aggregator.accept(late_zero, fl_ctx) is False
        fl_ctx.remove_prop(AppConstants.IS_UNKNOWN_TASK)

        result = aggregator.aggregate(fl_ctx)
        assert from_shareable(result).data == {}
        assert not result.get_header(AppConstants.ALL_ZERO_STEPS, False)

    def test_he_aggregator_preserves_all_zero_steps_header(self, monkeypatch):
        import importlib.util
        import sys

        he_mod = "nvflare.app_opt.he.intime_accumulate_model_aggregator"
        stubbed = he_mod not in sys.modules and importlib.util.find_spec("tenseal") is None
        if stubbed:
            monkeypatch.setitem(sys.modules, "tenseal", SimpleNamespace(CKKSVector=type("CKKSVector", (), {})))
            monkeypatch.setitem(sys.modules, "nvflare.app_opt.he.decomposers", SimpleNamespace(register=lambda: None))
        try:
            from nvflare.app_opt.he.intime_accumulate_model_aggregator import HEInTimeAccumulateWeightedAggregator

            aggregator = HEInTimeAccumulateWeightedAggregator(expected_data_kind=DataKind.WEIGHT_DIFF)
            aggregator._initialize(
                aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind
            )
            fl_ctx = FLContext()
            fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

            for site in ("site-1", "site-2"):
                zero = DXO(
                    DataKind.WEIGHT_DIFF, {"w": np.array([1.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}
                ).to_shareable()
                zero.set_peer_props({ReservedKey.IDENTITY_NAME: site})
                zero.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
                assert aggregator.accept(zero, fl_ctx) is False

            result = aggregator.aggregate(fl_ctx)
            assert result.get_header(AppConstants.ALL_ZERO_STEPS, False) is True
            assert from_shareable(result).get_meta_prop(MetaKey.PROCESSED_KEYS) == {}
        finally:
            if stubbed:
                sys.modules.pop(he_mod, None)

    def test_collection_zero_step_with_invalid_member_counts_as_rejection(self):
        aggregator = InTimeAccumulateWeightedAggregator(
            expected_data_kind={"weights": DataKind.WEIGHTS, "metrics": DataKind.METRICS}
        )
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        mixed_invalid = DXO(
            DataKind.COLLECTION,
            {
                "weights": DXO(DataKind.WEIGHTS, {"w": np.array([10.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}),
                "metrics": DXO(DataKind.WEIGHTS, {"loss": np.array([0.5])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}),
            },
        ).to_shareable()
        mixed_invalid.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
        mixed_invalid.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)

        assert aggregator.accept(mixed_invalid, fl_ctx) is False
        with pytest.raises(RuntimeError, match="no accepted contributions"):
            aggregator.aggregate(fl_ctx)

    def test_collection_zero_step_with_malformed_member_counts_as_rejection(self):
        aggregator = InTimeAccumulateWeightedAggregator(
            expected_data_kind={"weights": DataKind.WEIGHTS, "metrics": DataKind.METRICS}
        )
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        malformed = DXO(
            DataKind.COLLECTION,
            {
                "weights": DXO(DataKind.WEIGHTS, {"w": np.array([10.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 0}),
                "metrics": {"loss": 0.5},
            },
        ).to_shareable()
        malformed.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
        malformed.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)

        assert aggregator.accept(malformed, fl_ctx) is False
        with pytest.raises(RuntimeError, match="no accepted contributions"):
            aggregator.aggregate(fl_ctx)

    def test_collection_positive_step_with_malformed_member_rejects_atomically(self):
        aggregator = InTimeAccumulateWeightedAggregator(
            expected_data_kind={"weights": DataKind.WEIGHTS, "metrics": DataKind.METRICS}
        )
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        malformed = DXO(
            DataKind.COLLECTION,
            {
                "weights": DXO(DataKind.WEIGHTS, {"w": np.array([10.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 5}),
                "metrics": {"loss": 0.5},
            },
        ).to_shareable()
        malformed.set_peer_props({ReservedKey.IDENTITY_NAME: "site-1"})
        malformed.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)

        assert aggregator.accept(malformed, fl_ctx) is False
        assert aggregator.dxo_aggregators["weights"].aggregation_helper.get_len() == 0

        valid = DXO(
            DataKind.COLLECTION,
            {
                "weights": DXO(DataKind.WEIGHTS, {"w": np.array([4.0])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 2}),
                "metrics": DXO(DataKind.METRICS, {"loss": np.array([0.25])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 2}),
            },
        ).to_shareable()
        valid.set_peer_props({ReservedKey.IDENTITY_NAME: "site-2"})
        valid.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)

        assert aggregator.accept(valid, fl_ctx) is True
        result = from_shareable(aggregator.aggregate(fl_ctx))
        np.testing.assert_allclose(result.data["weights"].data["w"], [4.0])
        np.testing.assert_allclose(result.data["metrics"].data["loss"], [0.25])

    def test_scaffold_positive_steps_keep_unweighted_control_delta_average(self):
        aggregator = InTimeAccumulateWeightedAggregator(
            expected_data_kind={
                AppConstants.MODEL_WEIGHTS: DataKind.WEIGHTS,
                AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DataKind.WEIGHT_DIFF,
            }
        )
        aggregator._initialize(aggregator.aggregation_weights, aggregator.exclude_vars, aggregator.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        for site_name, steps, weight, ctrl_diff in [
            ("site-1", 1, 10.0, 1.0),
            ("site-2", 3, 20.0, 3.0),
        ]:
            shareable = DXO(
                DataKind.COLLECTION,
                {
                    AppConstants.MODEL_WEIGHTS: DXO(
                        DataKind.WEIGHTS, {"w": np.array([weight])}, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: steps}
                    ),
                    AlgorithmConstants.SCAFFOLD_CTRL_DIFF: DXO(DataKind.WEIGHT_DIFF, {"w": np.array([ctrl_diff])}),
                },
            ).to_shareable()
            shareable.set_peer_props({ReservedKey.IDENTITY_NAME: site_name})
            shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            assert aggregator.accept(shareable, fl_ctx) is True

        result = from_shareable(aggregator.aggregate(fl_ctx))
        np.testing.assert_allclose(result.data[AppConstants.MODEL_WEIGHTS].data["w"], [17.5])
        np.testing.assert_allclose(result.data[AlgorithmConstants.SCAFFOLD_CTRL_DIFF].data["w"], [2.0])

    def test_aggregate_publishes_aggregation_stats(self):
        agg = InTimeAccumulateWeightedAggregator(exclude_vars="bias")
        agg._initialize(agg.aggregation_weights, agg.exclude_vars, agg.expected_data_kind)
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)

        contributions = {
            "client1": {"var1": np.array([1.0]), "var2": np.array([2.0]), "bias": np.array([0.5])},
            "client2": {"var1": np.array([3.0])},
        }
        for client_name, data in contributions.items():
            dxo = DXO(DataKind.WEIGHT_DIFF, data=data, meta={MetaKey.NUM_STEPS_CURRENT_ROUND: 1})
            s = Shareable()
            s.set_peer_props({ReservedKey.IDENTITY_NAME: client_name})
            s.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            assert agg.accept(dxo.update_shareable(s), fl_ctx)

        agg.aggregate(fl_ctx)

        stats = fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
        assert stats is not None
        assert stats[AggregationStatsKey.ROUND] == 0
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 2
        assert stats[AggregationStatsKey.CONTRIBUTORS] == ["client1", "client2"]
        assert stats[AggregationStatsKey.KEYS_AGGREGATED] == 2
        assert stats[AggregationStatsKey.KEYS_SEEN] == 3
        assert stats[AggregationStatsKey.FULLY_MATCHED_KEYS] == 1
        assert stats[AggregationStatsKey.PARTIALLY_MATCHED_KEYS] == 1
        assert stats[AggregationStatsKey.SKIPPED_KEYS] == 1

    def test_collection_stats_count_disjoint_contributors(self):
        def make_stats(contributor):
            return {
                AggregationStatsKey.ROUND: 0,
                AggregationStatsKey.ACCEPTED_CONTRIBUTIONS: 1,
                AggregationStatsKey.CONTRIBUTORS: [contributor],
                AggregationStatsKey.KEYS_AGGREGATED: 1,
                AggregationStatsKey.KEYS_SEEN: 1,
                AggregationStatsKey.FULLY_MATCHED_KEYS: 1,
                AggregationStatsKey.PARTIALLY_MATCHED_KEYS: 0,
                AggregationStatsKey.SKIPPED_KEYS: 0,
            }

        agg = InTimeAccumulateWeightedAggregator()
        agg.dxo_aggregators = {
            "weights": SimpleNamespace(last_aggregation_stats=make_stats("site-1")),
            "metrics": SimpleNamespace(last_aggregation_stats=make_stats("site-2")),
        }
        fl_ctx = FLContext()

        agg._publish_aggregation_stats(fl_ctx)

        stats = fl_ctx.get_prop(AppConstants.AGGREGATION_STATS)
        assert stats[AggregationStatsKey.CONTRIBUTORS] == ["site-1", "site-2"]
        assert stats[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] == 2

    @pytest.mark.parametrize("shape", [4, (6, 6)])
    @pytest.mark.parametrize("n_clients", [10, 50, 100])
    def test_aggregate_random(self, shape, n_clients):
        aggregation_weights = {f"client_{i}": random.random() for i in range(n_clients)}
        agg = InTimeAccumulateWeightedAggregator(aggregation_weights=aggregation_weights)
        agg._initialize(agg.aggregation_weights, agg.exclude_vars, agg.expected_data_kind)
        weighted_sum = np.zeros(shape)
        sum_of_weights = 0
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)
        for client_name in aggregation_weights:
            iter_number = random.randint(1, 50)
            weights = np.random.random(shape)
            s = Shareable()
            s.set_peer_props({ReservedKey.IDENTITY_NAME: client_name})
            s.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            dxo = DXO(
                DataKind.WEIGHT_DIFF,
                data={"var1": weights},
                meta={
                    MetaKey.NUM_STEPS_CURRENT_ROUND: iter_number,
                },
            )
            weighted_sum = weighted_sum + (weights * iter_number * aggregation_weights[client_name])
            sum_of_weights = sum_of_weights + (iter_number * aggregation_weights[client_name])
            agg.accept(dxo.update_shareable(s), fl_ctx)

        result = agg.aggregate(fl_ctx)
        result_dxo = from_shareable(result)
        np.testing.assert_allclose(result_dxo.data["var1"], weighted_sum / sum_of_weights)

    @pytest.mark.parametrize("num_dxo", [1, 2, 3])
    @pytest.mark.parametrize("shape", [4, (6, 6)])
    @pytest.mark.parametrize("n_clients", [10, 50, 100])
    def test_aggregate_random_dxos(self, num_dxo, shape, n_clients):
        dxo_names = [f"dxo_{i}" for i in range(num_dxo)]
        client_names = [f"client_{i}" for i in range(n_clients)]
        aggregation_weights = {
            dxo_name: {client_name: random.random() for client_name in client_names} for dxo_name in dxo_names
        }
        agg = InTimeAccumulateWeightedAggregator(
            aggregation_weights=aggregation_weights,
            expected_data_kind={dxo_name: DataKind.WEIGHT_DIFF for dxo_name in dxo_names},
        )
        agg._initialize(agg.aggregation_weights, agg.exclude_vars, agg.expected_data_kind)
        weighted_sum = {dxo_name: np.zeros(shape) for dxo_name in dxo_names}
        sum_of_weights = {dxo_name: 0 for dxo_name in dxo_names}
        fl_ctx = FLContext()
        fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0)
        for client_name in client_names:
            iter_number = random.randint(1, 50)

            dxo_collection_data = {}
            for dxo_name in dxo_names:
                values = np.random.random(shape)
                dxo = DXO(
                    data_kind=DataKind.WEIGHT_DIFF,
                    data={"var1": values},
                    meta={
                        MetaKey.NUM_STEPS_CURRENT_ROUND: iter_number,
                    },
                )
                dxo_collection_data[dxo_name] = dxo
                weighted_sum[dxo_name] = (
                    weighted_sum[dxo_name] + values * iter_number * aggregation_weights[dxo_name][client_name]
                )
                sum_of_weights[dxo_name] = (
                    sum_of_weights[dxo_name] + iter_number * aggregation_weights[dxo_name][client_name]
                )

            dxo_collection = DXO(data_kind=DataKind.COLLECTION, data=dxo_collection_data)
            s = Shareable()
            s.set_peer_props({ReservedKey.IDENTITY_NAME: client_name})
            s.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
            agg.accept(dxo_collection.update_shareable(s), fl_ctx)

        result = agg.aggregate(fl_ctx)
        result_dxo = from_shareable(result)
        for dxo_name in dxo_names:
            np.testing.assert_allclose(
                result_dxo.data[dxo_name].data["var1"], weighted_sum[dxo_name] / sum_of_weights[dxo_name]
            )
