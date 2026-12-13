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

from unittest.mock import MagicMock

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_opt.pt.fedce import FedCEConstants, FedCEModelAggregator, PTFedCEHelper, _normalize


def _result(client, update, minus_score, round_number=0):
    return FLModel(
        params={"weight": torch.tensor(update, dtype=torch.float32)},
        params_type=ParamsType.DIFF,
        current_round=round_number,
        meta={
            "client_name": client,
            FedCEConstants.MINUS_MODEL_SCORE: minus_score,
        },
    )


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


@pytest.mark.parametrize("values", [[], [float("nan")], [float("inf")]])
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
    assert type(result.metrics["accuracy"]) is np.float64
    assert result.metrics["accuracy"] == pytest.approx(expected, rel=1e-12)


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


def test_fedce_zero_weight_client_cannot_fill_metric_of_all_nan_positive_weight_client():
    # epsilon=nan passes the constructor check, so a 0 minus-model score gives site-1 a contribution weight of 0.
    aggregator = FedCEModelAggregator(mode="times", epsilon=float("nan"))
    site_1 = _result("site-1", [1.0, 0.0], 0.0)
    site_1.metrics = {"accuracy": 0.3, "loss": 0.1}
    site_2 = _result("site-2", [0.0, 1.0], 1.0)
    site_2.metrics = {"accuracy": float("nan"), "loss": 0.4}
    aggregator.accept_model(site_1)
    aggregator.accept_model(site_2)

    result = aggregator.aggregate_model()

    assert result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS] == {"site-1": 0.0, "site-2": 1.0}
    assert result.metrics == {"loss": pytest.approx(0.4)}
    assert result.meta[AppConstants.NON_FINITE_METRIC_KEYS] == ["accuracy"]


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
