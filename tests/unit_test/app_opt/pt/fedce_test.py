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

import json
import math
from unittest.mock import MagicMock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nvflare.apis.fl_constant import FLMetaKey
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.aggregators.weighted_aggregation_helper import (
    AggregationValidationError,
    WeightedAggregationHelper,
)
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.workflows.base_fedavg import _keeps_model
from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.app_opt.pt import fedce
from nvflare.app_opt.pt.fedce import FedCEConstants, FedCEModelAggregator, PTFedCEHelper, _normalize


def _result(client, update, minus_score, round_number=0, *, steps=None, metrics=None):
    result = FLModel(
        params={"weight": torch.tensor(update, dtype=torch.float32)},
        params_type=ParamsType.DIFF,
        current_round=round_number,
        metrics=metrics,
        meta={"client_name": client},
    )
    PTFedCEHelper.set_minus_model_score(result, minus_score)
    if steps is not None:
        result.meta[FLMetaKey.NUM_STEPS_CURRENT_ROUND] = steps
    return result


def test_fedce_weights_favor_higher_minus_model_score():
    aggregator = FedCEModelAggregator(mode="plus")
    aggregator.accept_model(_result("site-1", [1.0, 0.0], 0.9))
    aggregator.accept_model(_result("site-2", [0.0, 1.0], 0.1))

    result = aggregator.aggregate_model()
    weights = result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS]

    assert result.params_type == ParamsType.DIFF
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["site-1"] > weights["site-2"]
    assert result.params["weight"].tolist() == pytest.approx([weights["site-1"], weights["site-2"]])
    assert result.meta[FedCEConstants.AGGREGATION_WEIGHTS] == weights


def test_weighted_fedce_fails_fast_before_publishing_new_weights():
    aggregator = FedCEModelAggregator()
    aggregator.accept_model(_result("site-1", [2.0, 0.0], 0.5))
    aggregator.accept_model(_result("site-2", [float("nan"), 1.0], 0.5))

    with pytest.raises(AggregationValidationError, match="site-2.*nonfinite"):
        aggregator.aggregate_model()
    assert aggregator._contribution_weights == {}
    assert aggregator._cosine_counts == {}
    assert aggregator._cosine_means == {}


@pytest.mark.parametrize("mode, first_score", [("plus", 0.7), ("times", 0.9)])
def test_estimate_only_changes_scores_without_changing_fedavg_update_or_metrics(mode, first_score, caplog):
    aggregator = FedCEModelAggregator(mode=mode, estimate_only=True)
    for rnd, scores in enumerate([(0.9, 0.1), (0.1, 0.9)]):
        aggregator.reset_stats()
        aggregator.accept_model(_result("a", [1, 0], scores[0], rnd, steps=1, metrics={"dice": 0.8}))
        aggregator.accept_model(_result("b", [0, 1], scores[1], rnd, steps=3, metrics={"dice": 0.4}))
        with caplog.at_level("INFO"):
            result = aggregator.aggregate_model()

        assert result.params_type == ParamsType.DIFF
        torch.testing.assert_close(result.params["weight"], torch.tensor([0.25, 0.75]))
        assert result.metrics == pytest.approx({"dice": 0.5})
        expected = first_score if rnd == 0 else 1 - first_score
        assert PTFedCEHelper.get_contribution_weight(result, "a") == pytest.approx(expected)
        assert result.meta[FedCEConstants.AGGREGATION_WEIGHTS] == {"a": 0.25, "b": 0.75}

    # The final round is never dispatched to the clients. Its estimates must be available on the server.
    records = [json.loads(msg.split("FEDCE_AGGREGATION ")[1]) for msg in caplog.messages if "FEDCE_AGGREGATION " in msg]
    assert [entry["round"] for entry in records] == [0, 1]
    assert records[-1][FedCEConstants.CONTRIBUTION_WEIGHTS] == result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS]
    assert records[-1][FedCEConstants.AGGREGATION_WEIGHTS] == {"a": 0.25, "b": 0.75}


@pytest.mark.parametrize("estimate_only", [False, True])
@pytest.mark.parametrize(
    "mode, score_a, score_b, expected_a",
    [
        ("plus", 0.6, 0.6, 1 / 3),
        ("times", 0.6, 0.6, 1 / 3),
        ("plus", 0.2, 0.6, 1 / 4),
        ("times", 0.2, 0.6, 1 / 6),
        ("plus", None, None, 1 / 3),
        ("times", None, None, 1 / 3),
    ],
)
def test_missing_minus_score_gets_neutral_validation_weight(mode, estimate_only, score_a, score_b, expected_a):
    aggregator = FedCEModelAggregator(mode=mode, estimate_only=estimate_only)
    # Orthogonal updates give each site the same novelty, isolating the validation signal.
    aggregator.accept_model(_result("a", [1, 0, 0], score_a, round_number=2, steps=1))
    aggregator.accept_model(_result("b", [0, 1, 0], score_b, round_number=2, steps=2))
    aggregator.accept_model(_result("c", [0, 0, 1], None, round_number=2, steps=3))

    result = aggregator.aggregate_model()
    weights = result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS]
    assert weights == pytest.approx({"a": expected_a, "b": 2 / 3 - expected_a, "c": 1 / 3})
    if estimate_only:
        assert result.meta[FedCEConstants.AGGREGATION_WEIGHTS] == pytest.approx({"a": 1 / 6, "b": 2 / 6, "c": 3 / 6})


@pytest.mark.parametrize("mode", ["plus", "times"])
def test_estimate_only_preserves_small_opposing_peer_update(mode):
    aggregator = FedCEModelAggregator(mode=mode, estimate_only=True)
    # The second term disappears when added to the first in float32.
    aggregator.accept_model(_result("a", [1.0], 0.5, steps=128))
    aggregator.accept_model(_result("b", [-2e-6], 0.5, steps=1))
    result = aggregator.aggregate_model()

    assert aggregator._cosine_means == pytest.approx({"a": -1.0, "b": -1.0})
    assert result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS] == pytest.approx({"a": 0.5, "b": 0.5})
    assert result.meta[FedCEConstants.AGGREGATION_WEIGHTS] == pytest.approx({"a": 128 / 129, "b": 1 / 129})
    assert result.params["weight"].dtype == torch.float32


def test_estimate_only_block_cosines_match_direct_peer_sums(monkeypatch):
    # Force several blocks per strided tensor and include a scalar in the same cosine.
    monkeypatch.setattr(fedce, "_SCORE_BUFFER_BYTES", 7 * 3 * 8)
    aggregator = FedCEModelAggregator(estimate_only=True)
    steps = {"a": 2, "b": 3, "c": 5}
    vectors = {}
    for site, weight in steps.items():
        row = _result(site, [], 0.5, steps=weight)
        matrix = (torch.arange(20, dtype=torch.float32).reshape(4, 5) - 3 * weight).T
        bias = torch.tensor(float(weight))
        row.params = {"matrix": matrix, "bias": bias}
        vectors[site] = torch.cat([matrix.flatten(), bias.view(1)]).double()
        aggregator.accept_model(row)

    aggregator.aggregate_model()
    for site, vector in vectors.items():
        peers = sum(steps[other] * update for other, update in vectors.items() if other != site)
        expected = torch.cosine_similarity(vector, peers, dim=0).item()
        assert aggregator._cosine_means[site] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("bad_component", ["params", "metrics"])
@pytest.mark.parametrize("disk_backed", [False, True], ids=["memory", "disk"])
def test_estimate_only_rejects_incompatible_shapes_like_fedavg(bad_component, disk_backed, tmp_path, monkeypatch):
    def aggregate(aggregator):
        controller = FedAvg(num_clients=3, aggregator=aggregator)
        controller.current_round = 0
        controller._expected_count = 3
        if aggregator is None:
            controller._aggr_helper = WeightedAggregationHelper()
            controller._aggr_metrics_helper = WeightedAggregationHelper()
        first = _result("a", [1, 0], 0.5, steps=1, metrics={"dice": torch.tensor([0.2, 0.4])})
        last = _result("b", [0, 1], 0.5, steps=3, metrics={"dice": torch.tensor([0.6, 0.8])})
        if bad_component == "params":
            rejected = _result("c", [99], 1.0, steps=40, metrics=None)
        else:
            rejected = _result("c", [99, 99], 1.0, steps=40, metrics={"dice": torch.tensor([0.9])})
        rows = (first, rejected, last)
        if disk_backed:
            from safetensors.torch import save_file

            from nvflare.app_opt.pt.lazy_tensor_dict import safetensors_refs

            for row in rows:
                path = str(tmp_path / f"{row.meta['client_name']}.safetensors")
                save_file(row.params, path)
                row.params = safetensors_refs(path)

            def unexpected_load():
                pytest.fail("Shape rejection must happen before loading the rejected client's tensor")

            monkeypatch.setattr(rejected.params["weight"], "materialize", unexpected_load)

        accepted = [controller._aggregate_one_result(row) for row in rows]
        assert accepted == [True, False, True]
        return controller._get_aggregated_result()

    baseline = aggregate(None)
    torch.testing.assert_close(baseline.params["weight"], torch.tensor([0.25, 0.75]))
    torch.testing.assert_close(baseline.metrics["dice"], torch.tensor([0.5, 0.7]))
    aggregator = FedCEModelAggregator(estimate_only=True)
    result = aggregate(aggregator)
    torch.testing.assert_close(result.params["weight"], baseline.params["weight"], rtol=0, atol=0)
    torch.testing.assert_close(result.metrics["dice"], baseline.metrics["dice"], rtol=0, atol=0)
    assert result.meta["nr_aggregated"] == baseline.meta["nr_aggregated"] == 2
    assert result.meta[FedCEConstants.AGGREGATION_WEIGHTS] == {"a": 0.25, "b": 0.75}
    assert result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS] == pytest.approx({"a": 0.5, "b": 0.5})
    assert aggregator._cosine_counts == {"a": 1, "b": 1}


def test_estimate_only_rejects_nonfinite_parameters_without_changing_either_accumulator():
    aggregator = FedCEModelAggregator(estimate_only=True)
    aggregator.accept_model(_result("a", [2.0], 0.5, metrics={"loss": 2.0}))
    assert aggregator.accept_model(_result("b", [float("nan")], 0.5, metrics={"loss": 100.0})) is False
    aggregator.accept_model(_result("b", [4.0], 0.5, metrics={"loss": 4.0}))

    result = aggregator.aggregate_model()
    torch.testing.assert_close(result.params["weight"], torch.tensor([3.0]))
    assert result.metrics == {"loss": 3.0}
    assert result.meta["nr_aggregated"] == 2


@pytest.mark.parametrize("bad_metric", [float("nan"), torch.tensor([1.0, float("nan")])], ids=["scalar", "array"])
@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_estimate_only_accepts_both_orders_with_missing_and_nonfinite_metrics(bad_metric, order):
    aggregator = FedCEModelAggregator(estimate_only=True)
    rows = [_result("a", [2.0], 0.5), _result("b", [100.0], 0.5, metrics={"loss": bad_metric})]
    for index in order:
        assert aggregator.accept_model(rows[index]) is not False
    result = aggregator.aggregate_model()
    torch.testing.assert_close(result.params["weight"], torch.tensor([51.0]))
    assert result.metrics is None
    assert result.meta["nr_aggregated"] == 2


def test_estimate_only_missing_metrics_disable_shape_checks_until_reset():
    aggregator = FedCEModelAggregator(estimate_only=True)
    for rnd in (0, 1):
        aggregator.reset_stats()
        aggregator.accept_model(_result("a", [1], 0.5, rnd, metrics={"dice": torch.ones(2)}))
        if rnd == 0:
            aggregator.accept_model(_result("b", [2], 0.5, rnd, metrics=None))
        accepted = aggregator.accept_model(_result("c", [3], 0.5, rnd, metrics={"dice": torch.ones(1)}))
        result = aggregator.aggregate_model()
        if rnd == 0:
            assert accepted is not False
            assert result.metrics is None
            assert result.meta["nr_aggregated"] == 3
        else:
            assert accepted is False
            torch.testing.assert_close(result.metrics["dice"], torch.ones(2))
            assert result.meta[FedCEConstants.AGGREGATION_WEIGHTS] == {"a": 1.0}
            assert result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS] == {}


@pytest.mark.parametrize("score", [1, None])
def test_estimate_only_scores_against_current_step_weighted_peers(score):
    aggregator = FedCEModelAggregator(mode="times", estimate_only=True)
    # The missing step count has FedAvg weight one. The zero-step site must not affect either calculation.
    aggregator.accept_model(_result("a", [1, 0], score))
    aggregator.accept_model(_result("b", [1, 0], score, steps=3))
    aggregator.accept_model(_result("c", [0, 1], score, steps=4))
    aggregator.accept_model(_result("idle", [100, 100], 100, steps=0))
    result = aggregator.aggregate_model()

    # The other sites' weighted directions are (3, 4), (1, 4) and (4, 0), respectively.
    novelty = {"a": 1 - 3 / 5, "b": 1 - 1 / math.sqrt(17), "c": 1}
    expected = {name: score / sum(novelty.values()) for name, score in novelty.items()}
    assert result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS] == pytest.approx(expected)
    assert result.meta[FedCEConstants.AGGREGATION_WEIGHTS] == {"a": 0.125, "b": 0.375, "c": 0.5}
    assert result.meta["nr_aggregated"] == 3
    torch.testing.assert_close(result.params["weight"], torch.tensor([0.5, 0.5]))


def test_estimate_only_minus_model_removes_applied_share_and_drops_absent_clients():
    aggregator = FedCEModelAggregator(estimate_only=True)
    aggregator.accept_model(_result("a", [[1, 0]], 0.9, steps=1))
    aggregator.accept_model(_result("b", [[0, 1]], 0.1, steps=3))
    first = aggregator.aggregate_model()
    model = torch.nn.Linear(2, 1, bias=False)
    model.load_state_dict(first.params)
    first.current_round = 1
    weight = PTFedCEHelper.get_aggregation_weight(first, "a")
    minus = PTFedCEHelper.make_minus_model(model, {"weight": torch.tensor([[1.0, 0.0]])}, weight)
    torch.testing.assert_close(minus.weight, torch.tensor([[0.0, 1.0]]))

    aggregator.reset_stats()
    aggregator.accept_model(_result("b", [[1, 0]], 0.2, 1, steps=0))
    aggregator.accept_model(_result("c", [[0, 1]], 0.8, 1, steps=2))
    second = aggregator.aggregate_model()
    assert second.meta[FedCEConstants.CONTRIBUTION_WEIGHTS] == {}
    assert PTFedCEHelper.get_aggregation_weight(second, "a") == 0
    assert PTFedCEHelper.get_aggregation_weight(second, "b") == 0
    assert PTFedCEHelper.get_aggregation_weight(second, "c") == 1
    assert second.meta["nr_aggregated"] == 1

    aggregator.reset_stats()
    idle = FLModel(params={}, params_type=ParamsType.DIFF, current_round=2, meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 0})
    assert aggregator.accept_model(idle) is False
    assert _keeps_model(aggregator.aggregate_model())
    second.current_round = 3
    assert PTFedCEHelper.get_aggregation_weight(second, "c") == 0
    aggregator.reset_stats()
    with pytest.raises(ValueError, match="empty result"):
        aggregator.aggregate_model()


def test_fedce_reset_keeps_constant_space_cosine_mean_for_next_round():
    aggregator = FedCEModelAggregator()
    aggregator.accept_model(_result("site-1", [1.0], 0.7))
    aggregator.accept_model(_result("site-2", [2.0], 0.3))
    first = aggregator.aggregate_model().meta[FedCEConstants.CONTRIBUTION_WEIGHTS]

    aggregator.reset_stats()
    aggregator.accept_model(_result("site-1", [2.0], 0.7, round_number=1))
    aggregator.accept_model(_result("site-2", [1.0], 0.3, round_number=1))
    aggregator.aggregate_model()

    assert aggregator._contribution_weights
    assert first.keys() == aggregator._contribution_weights.keys()
    assert aggregator._cosine_counts["site-1"] == 2
    assert set(aggregator._cosine_means) == {"site-1", "site-2"}


def test_fedce_recovers_prior_weights_from_dispatched_model_metadata():
    aggregator = FedCEModelAggregator()
    prior_weights = {"site-1": 0.8, "site-2": 0.2}
    site_1 = _result("site-1", [1.0], 0.7)
    site_1.meta["props"] = {FedCEConstants.CONTRIBUTION_WEIGHTS: prior_weights}

    aggregator.accept_model(site_1)
    aggregator.accept_model(_result("site-2", [2.0], 0.3))

    assert aggregator._get_prior_weights(["site-1", "site-2"]) == prior_weights


def test_fedce_carries_weights_across_partial_participation(caplog):
    aggregator = FedCEModelAggregator()
    aggregator.accept_model(_result("site-1", [1.0, 0.0], 0.5))
    aggregator.accept_model(_result("site-3", [0.0, 1.0], 0.5))
    first_weights = aggregator.aggregate_model().meta[FedCEConstants.CONTRIBUTION_WEIGHTS]

    aggregator.reset_stats()
    aggregator.accept_model(_result("site-2", [1.0, 1.0], 0.5, round_number=1))
    aggregator.accept_model(_result("site-3", [0.0, 1.0], 0.5, round_number=1))

    prior_weights = aggregator._get_prior_weights(["site-2", "site-3"])
    dispatched = FLModel(meta={FedCEConstants.CONTRIBUTION_WEIGHTS: first_weights})
    assert prior_weights == {"site-2": pytest.approx(1.0 / 3.0), "site-3": pytest.approx(0.5)}
    assert PTFedCEHelper.get_contribution_weight(dispatched, "site-2") == pytest.approx(prior_weights["site-2"])
    with caplog.at_level("WARNING"):
        second = aggregator.aggregate_model()

    second_weights = second.meta[FedCEConstants.CONTRIBUTION_WEIGHTS]
    assert "partial participation" in caplog.text
    assert set(second_weights) == {"site-1", "site-2", "site-3"}
    assert second_weights["site-1"] == pytest.approx(first_weights["site-1"])
    assert second_weights["site-2"] + second_weights["site-3"] == pytest.approx(1.0)
    assert PTFedCEHelper.get_contribution_weight(second, "site-1") == pytest.approx(first_weights["site-1"])

    next_prior_weights = aggregator._get_prior_weights(["site-3", "site-4"])
    assert PTFedCEHelper.get_contribution_weight(second, "site-4") == pytest.approx(next_prior_weights["site-4"])


def test_fedce_requires_minus_model_score():
    aggregator = FedCEModelAggregator()
    result = FLModel(
        params={"weight": torch.tensor([1.0])},
        params_type=ParamsType.DIFF,
        meta={"client_name": "site-1"},
    )

    with pytest.raises(ValueError, match=FedCEConstants.MINUS_MODEL_SCORE):
        aggregator.accept_model(result)


def test_fedce_requires_diff_results():
    aggregator = FedCEModelAggregator()
    result = FLModel(
        params={"weight": torch.tensor([1.0])},
        params_type=ParamsType.FULL,
        meta={"client_name": "site-1", FedCEConstants.MINUS_MODEL_SCORE: 1.0},
    )

    with pytest.raises(ValueError, match="ParamsType.DIFF"):
        aggregator.accept_model(result)


def test_fedce_helper_builds_minus_model_and_attaches_score():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(10.0)
    previous = {"weight": torch.tensor([[4.0]])}

    minus_model = PTFedCEHelper.make_minus_model(model, previous, contribution_weight=0.25)
    result = FLModel(params={"weight": torch.tensor([[1.0]])}, params_type=ParamsType.DIFF)
    PTFedCEHelper.set_minus_model_score(result, 0.8)

    assert minus_model.weight.item() == pytest.approx(12.0)
    assert result.meta[FedCEConstants.MINUS_MODEL_SCORE] == pytest.approx(0.8)


def test_legacy_coefficients_only_apply_to_known_clients_in_the_preceding_update():
    model = FLModel(current_round=1, meta={"current_round": 0, "fedce_coef": {"a": 0.7, "b": 0.3}})
    assert PTFedCEHelper.get_aggregation_weight(model, "a") == pytest.approx(0.7)
    assert PTFedCEHelper.get_aggregation_weight(model, "c") == 0.0
    model.current_round = 2
    assert PTFedCEHelper.get_aggregation_weight(model, "a") == 0.0


def test_fedce_helper_reads_weight_and_handles_non_trainable_buffers():
    class BufferedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([10.0]))
            self.register_buffer("counter", torch.tensor([3], dtype=torch.int64))
            self.register_buffer("untouched", torch.tensor([4], dtype=torch.int64))

    global_model = FLModel(meta={FedCEConstants.CONTRIBUTION_WEIGHTS: {"site-1": 0.4, "site-3": 0.6}})
    assert PTFedCEHelper.get_contribution_weight(global_model, "site-1") == pytest.approx(0.4)
    assert PTFedCEHelper.get_contribution_weight(global_model, "site-2") == pytest.approx(1.0 / 3.0)
    assert PTFedCEHelper.get_contribution_weight(global_model, "site-2", default=0.2) == pytest.approx(0.2)
    assert PTFedCEHelper.get_contribution_weight(FLModel(meta={}), "site-1") == pytest.approx(0.0)

    model = BufferedModel()
    minus_model = PTFedCEHelper.make_minus_model(
        model,
        {"weight": torch.tensor([4.0]), "counter": torch.tensor([99], dtype=torch.int64)},
        contribution_weight=0.25,
    )

    assert minus_model.counter.item() == 3
    assert minus_model.untouched.item() == 4
    assert minus_model.weight.item() == pytest.approx(12.0)


@pytest.mark.parametrize("weight", [-0.1, 1.0])
def test_fedce_helper_rejects_invalid_contribution_weight(weight):
    with pytest.raises(ValueError, match="contribution_weight must be"):
        PTFedCEHelper.make_minus_model(torch.nn.Linear(1, 1), {}, weight)


def test_fedce_normalize_distinguishes_zero_from_missing_after_clipping():
    assert _normalize([0.0, None, 0.6], epsilon=0.2) == pytest.approx([1 / 6, 1 / 3, 1 / 2])


@pytest.mark.parametrize("values", [[], [float("nan")], [float("inf")], [None, float("-inf")]])
def test_fedce_normalize_rejects_invalid_values(values):
    with pytest.raises(ValueError):
        _normalize(values, epsilon=1e-6)


def test_fedce_aggregator_validates_configuration_and_results():
    with pytest.raises(ValueError, match="mode must be"):
        FedCEModelAggregator(mode="invalid")
    with pytest.raises(ValueError, match="epsilon must be"):
        FedCEModelAggregator(epsilon=0.0)

    aggregator = FedCEModelAggregator()
    with pytest.raises(ValueError, match="missing FLModel.meta"):
        aggregator.accept_model(
            FLModel(
                params={"weight": torch.tensor([1.0])},
                params_type=ParamsType.DIFF,
                meta={FedCEConstants.MINUS_MODEL_SCORE: 1.0},
            )
        )
    with pytest.raises(ValueError, match="empty parameters"):
        aggregator.accept_model(
            FLModel(
                params={},
                params_type=ParamsType.DIFF,
                meta={"client_name": "site-1", FedCEConstants.MINUS_MODEL_SCORE: 1.0},
            )
        )
    with pytest.raises(ValueError, match="empty result set"):
        aggregator.aggregate_model()

    result = _result("site-1", [1.0], 1.0)
    aggregator.accept_model(result)
    with pytest.raises(ValueError, match="more than one result"):
        aggregator.accept_model(result)


def test_fedce_times_mode_handles_zero_updates_and_aggregates_metrics():
    aggregator = FedCEModelAggregator(mode="times")
    site_1 = _result("site-1", [0.0, 0.0], 0.8)
    site_1.metrics = {"accuracy": 0.5, "label": "ignored"}
    site_2 = _result("site-2", [1.0, 0.0], 0.2)
    site_2.metrics = {"accuracy": 1.0, "label": "ignored"}
    aggregator.accept_model(site_1)
    aggregator.accept_model(site_2)

    result = aggregator.aggregate_model()

    weights = result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS]
    expected_accuracy = 0.5 * weights["site-1"] + weights["site-2"]
    assert result.metrics["accuracy"] == pytest.approx(expected_accuracy)
    assert "label" not in result.metrics
    assert result.meta["nr_aggregated"] == 2


@pytest.mark.parametrize(
    "second, expected",
    [
        ({"accuracy": float("-inf"), "loss": 0.4}, ["accuracy"]),
        ({"loss": 0.4}, ["accuracy"]),
        ({"accuracy": 0.5, "loss": 0.4}, None),
    ],
)
def test_fedce_non_finite_metric_keys_meta_and_warning_once_per_client_and_key(second, expected):
    aggregator = FedCEModelAggregator(mode="plus")
    aggregator.warning = MagicMock()
    for round_number in range(2):
        aggregator.reset_stats()
        site_1 = _result("site-1", [1.0, 0.0], 0.5, round_number)
        site_1.metrics = {"accuracy": torch.tensor(float("nan")), "loss": 0.2}
        site_2 = _result("site-2", [0.0, 1.0], 0.5, round_number)
        site_2.metrics = dict(second)
        aggregator.accept_model(site_1)
        aggregator.accept_model(site_2)
        result = aggregator.aggregate_model()
        assert result.meta.get(AppConstants.NON_FINITE_METRIC_KEYS) == expected
        weights = result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS]
        assert result.metrics["loss"] == pytest.approx(0.2 * weights["site-1"] + 0.4 * weights["site-2"])

    warned = sorted(c.args[0] for c in aggregator.warning.call_args_list)
    expected_warnings = ["Skipping non-finite value of metric 'accuracy' from client 'site-1'."]
    if "accuracy" in second and expected:
        expected_warnings.append("Skipping non-finite value of metric 'accuracy' from client 'site-2'.")
    assert warned == expected_warnings


def test_fedce_aggregates_disk_backed_single_element_metrics(tmp_path):
    from safetensors.torch import save_file

    from nvflare.app_opt.pt.lazy_tensor_dict import safetensors_refs

    aggregator = FedCEModelAggregator(mode="plus")
    aggregator.warning = MagicMock()
    for client, accuracy in (("site-1", 0.25), ("site-2", float("nan"))):
        path = tmp_path / f"{client}.safetensors"
        save_file({"accuracy": torch.tensor(accuracy), "target": torch.tensor(float("nan"))}, path)
        result = _result(client, [1.0, 0.0] if client == "site-1" else [0.0, 1.0], 0.5)
        result.metrics = {**safetensors_refs(str(path)), "loss": 0.2}
        aggregator.accept_model(result)
    result = aggregator.aggregate_model()
    assert result.metrics["accuracy"] == 0.25
    assert result.meta[AppConstants.NON_FINITE_METRIC_KEYS] == ["target"]
    assert sorted(c.args[0] for c in aggregator.warning.call_args_list) == [
        "Skipping non-finite value of metric 'accuracy' from client 'site-2'.",
        "Skipping non-finite value of metric 'target' from client 'site-1'.",
        "Skipping non-finite value of metric 'target' from client 'site-2'.",
    ]


@pytest.mark.parametrize("disk_backed", [False, True], ids=["memory", "disk-backed"])
@pytest.mark.parametrize("first_shape, second_shape", [((), (1,)), ((1,), ()), ((1, 1), ())])
def test_fedce_one_element_metrics_of_different_shapes_aggregate(tmp_path, disk_backed, first_shape, second_shape):
    from safetensors.torch import save_file

    from nvflare.app_opt.pt.lazy_tensor_dict import safetensors_refs

    aggregator = FedCEModelAggregator(mode="plus")
    for client, shape, value in (("site-1", first_shape, 0.25), ("site-2", second_shape, 0.75)):
        accuracy = torch.full(shape, value)
        if disk_backed:
            path = tmp_path / f"{client}.safetensors"
            save_file({"accuracy": accuracy}, path)
            accuracy = safetensors_refs(str(path))["accuracy"]
        result = _result(client, [1.0, 0.0] if client == "site-1" else [0.0, 1.0], 0.5)
        result.metrics = {"accuracy": accuracy}
        aggregator.accept_model(result)
    result = aggregator.aggregate_model()
    weights = result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS]
    expected = (0.25 * weights["site-1"] + 0.75 * weights["site-2"]) / (weights["site-1"] + weights["site-2"])
    accuracy = result.metrics["accuracy"]
    assert (accuracy.shape, accuracy.dtype) == (torch.Size([]), torch.float32)
    assert accuracy.item() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("first, second", [(torch.tensor([0.5]), torch.ones(2)), (torch.ones(2), torch.tensor([0.5]))])
def test_fedce_one_element_metric_cannot_mix_with_multi_element_metric(first, second):
    """A one-element metric, aggregated as a number, still cannot mix with a multi-element metric."""
    from nvflare.app_common.aggregators.weighted_aggregation_helper import AggregationShapeError

    aggregator = FedCEModelAggregator(mode="plus")
    for client, accuracy in (("site-1", first), ("site-2", second)):
        result = _result(client, [1.0, 0.0] if client == "site-1" else [0.0, 1.0], 0.5)
        result.metrics = {"accuracy": accuracy}
        aggregator.accept_model(result)
    with pytest.raises(AggregationShapeError, match="accuracy"):
        aggregator.aggregate_model()


@pytest.mark.parametrize(
    "first, second",
    [
        pytest.param(np.array([0.25]), np.array([0.75], dtype=np.longdouble), id="f64-then-longdouble"),
        pytest.param(np.array([0.25], dtype=np.longdouble), np.array([0.75]), id="longdouble-then-f64"),
        pytest.param(np.array([0.25]), np.array([0.75 + 0j]), id="f64-then-complex"),
        pytest.param(torch.tensor([0.25 + 0j]), torch.tensor([0.75]), id="torch-complex-then-f32"),
    ],
)
def test_fedce_one_element_metrics_of_any_dtype_combine(first, second):
    """A one-element float metric combines with a one-element np.longdouble or complex one, as on main."""
    aggregator = FedCEModelAggregator(mode="plus")
    for client, accuracy in (("site-1", first), ("site-2", second)):
        result = _result(client, [1.0, 0.0] if client == "site-1" else [0.0, 1.0], 0.5)
        result.metrics = {"accuracy": accuracy}
        aggregator.accept_model(result)
    result = aggregator.aggregate_model()
    weights = result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS]
    expected = (0.25 * weights["site-1"] + 0.75 * weights["site-2"]) / (weights["site-1"] + weights["site-2"])
    accuracy = result.metrics["accuracy"]
    accuracy = accuracy.numpy() if isinstance(accuracy, torch.Tensor) else np.asarray(accuracy)
    assert complex(accuracy.item()) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("first, second", [(0.5, np.ones(2)), (np.ones(2), 0.5)])
def test_fedce_plain_number_metric_mixes_with_multi_element_metric_as_on_main(first, second):
    aggregator = FedCEModelAggregator(mode="plus")
    for client, accuracy in (("site-1", first), ("site-2", second)):
        result = _result(client, [1.0, 0.0] if client == "site-1" else [0.0, 1.0], 0.5)
        result.metrics = {"accuracy": accuracy}
        aggregator.accept_model(result)
    assert aggregator.aggregate_model().metrics["accuracy"].shape == (2,)


def test_fedce_zero_contribution_weight_fails_fast_before_publishing_weights():
    # epsilon=nan passes the constructor check, so a 0 minus-model score gives site-1 a contribution weight of 0.
    aggregator = FedCEModelAggregator(mode="times", epsilon=float("nan"))
    site_1 = _result("site-1", [1.0, 0.0], 0.0)
    site_1.metrics = {"accuracy": 0.3, "loss": 0.1}
    site_2 = _result("site-2", [0.0, 1.0], 1.0)
    site_2.metrics = {"accuracy": float("nan"), "loss": 0.4}
    aggregator.accept_model(site_1)
    aggregator.accept_model(site_2)

    with pytest.raises(AggregationValidationError, match="weight"):
        aggregator.aggregate_model()
    assert aggregator._contribution_weights == {}


def test_fedce_rejects_updates_without_common_trainable_parameters():
    aggregator = FedCEModelAggregator(trainable_param_names=["missing"])
    aggregator.accept_model(_result("site-1", [1.0], 0.5))
    aggregator.accept_model(_result("site-2", [2.0], 0.5))

    with pytest.raises(ValueError, match="no common trainable parameters"):
        aggregator.aggregate_model()


def test_fedce_rejects_updates_with_inconsistent_parameter_sets():
    aggregator = FedCEModelAggregator()
    aggregator.accept_model(_result("site-1", [1.0], 0.5))
    site_2 = _result("site-2", [2.0], 0.5)
    site_2.params["bias"] = torch.tensor([1.0])
    aggregator.accept_model(site_2)

    with pytest.raises(
        ValueError,
        match=r"client 'site-2' parameters do not match client 'site-1'.*unexpected=\['bias'\]",
    ):
        aggregator.aggregate_model()


@pytest.mark.parametrize(
    ("site_1_update", "site_2_update", "expected_shape", "received_shape"),
    [
        ([1.0, 2.0], [[1.0, 2.0, 3.0]], "(2,)", "(1, 3)"),
        ([[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0, 3.0, 4.0], "(2, 2)", "(4,)"),
    ],
)
def test_fedce_rejects_updates_with_inconsistent_parameter_shapes(
    site_1_update, site_2_update, expected_shape, received_shape
):
    aggregator = FedCEModelAggregator()
    aggregator.accept_model(_result("site-1", site_1_update, 0.5))
    aggregator.accept_model(_result("site-2", site_2_update, 0.5))

    with pytest.raises(ValueError, match=r"client 'site-2' parameter 'weight' shape does not match") as exc_info:
        aggregator.aggregate_model()

    assert f"expected={expected_shape}" in str(exc_info.value)
    assert f"got={received_shape}" in str(exc_info.value)


def test_fedce_rejects_buffer_shape_mismatch_outside_scoring_set():
    aggregator = FedCEModelAggregator(trainable_param_names=["weight"])
    site_1 = _result("site-1", [1.0], 0.5)
    site_1.params["running_mean"] = torch.tensor([1.0, 2.0])
    site_2 = _result("site-2", [2.0], 0.5)
    site_2.params["running_mean"] = torch.tensor([[1.0, 2.0]])
    aggregator.accept_model(site_1)
    aggregator.accept_model(site_2)

    with pytest.raises(ValueError, match=r"parameter 'running_mean' shape does not match"):
        aggregator.aggregate_model()


def test_fedce_rejects_lazy_parameter_shape_mismatch():
    class LazyValue:
        def __init__(self, value):
            self.value = torch.tensor(value)

        def materialize(self):
            return self.value

    aggregator = FedCEModelAggregator()
    site_1 = _result("site-1", [1.0], 0.5)
    site_1.params["weight"] = LazyValue([1.0, 2.0])
    site_2 = _result("site-2", [2.0], 0.5)
    site_2.params["weight"] = LazyValue([[1.0, 2.0]])
    aggregator.accept_model(site_1)
    aggregator.accept_model(site_2)

    with pytest.raises(ValueError, match=r"parameter 'weight' shape does not match"):
        aggregator.aggregate_model()


def test_fedce_materializes_lazy_parameters():
    class LazyValue:
        @staticmethod
        def materialize():
            return torch.tensor([1.0, 2.0])

    assert FedCEModelAggregator._get_param_shape(LazyValue()) == (2,)
    flattened = FedCEModelAggregator._flatten_params({"weight": LazyValue()}, ["weight"])

    assert flattened.tolist() == [1.0, 2.0]
