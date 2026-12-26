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

import numpy as np
import pytest

from nvflare.apis.dxo import DXO, DataKind, MetaKey, from_shareable
from nvflare.apis.filter import ContentBlockedException
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.filters.exclude_vars import ExcludeVars
from nvflare.app_common.filters.percentile_privacy import PercentilePrivacy


@pytest.mark.parametrize(
    "name, value",
    [
        ("gamma", 0),
        ("gamma", -0.1),
        ("gamma", np.nan),
        ("gamma", np.inf),
        ("gamma", True),
        ("percentile", -1),
        ("percentile", 101),
        ("percentile", np.nan),
        ("percentile", np.inf),
        ("percentile", None),
    ],
)
def test_reject_invalid_configuration(name, value):
    with pytest.raises(ValueError, match=name):
        PercentilePrivacy(**{name: value})


def test_changed_policy_cannot_pass_the_original_update_through():
    privacy = PercentilePrivacy()
    privacy.gamma = 0
    update = DXO(DataKind.WEIGHT_DIFF, {"layer": np.array([100.0, -250.0, 999.0])})
    with pytest.raises(ValueError, match="gamma"):
        privacy.process(update.to_shareable(), FLContext())


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("kind", [DataKind.WEIGHT_DIFF, DataKind.WEIGHTS])
def test_one_invalid_coordinate_blocks_the_whole_update(kind, bad):
    clean = np.arange(1.0, 101.0)
    update = DXO(kind, {"clean": clean, "other": np.array([1.0, bad])})
    with pytest.raises(ContentBlockedException):
        PercentilePrivacy(percentile=99).process(update.to_shareable(), FLContext())
    np.testing.assert_array_equal(clean, np.arange(1.0, 101.0))
    assert update.get_filter_history() is None


@pytest.mark.parametrize("steps", [-1, np.nan, np.inf, None, True, False, "0"])
def test_invalid_step_count_blocks_update(steps):
    update = DXO(DataKind.WEIGHT_DIFF, {"x": np.ones(2)}, {MetaKey.NUM_STEPS_CURRENT_ROUND: steps})
    with pytest.raises(ContentBlockedException, match="steps"):
        PercentilePrivacy().process(update.to_shareable(), FLContext())


@pytest.mark.parametrize("kind", [DataKind.WEIGHTS, DataKind.WEIGHT_DIFF])
def test_zero_steps_filters_with_unit_scale_and_preserves_zero_weight(kind):
    update = DXO(kind, {"layer": np.array([1.0, -2.0, 5.0])}, {MetaKey.NUM_STEPS_CURRENT_ROUND: 0})
    out = from_shareable(PercentilePrivacy(percentile=50, gamma=3).process(update.to_shareable(), FLContext()))

    np.testing.assert_array_equal(out.data["layer"], [0.0, -2.0, 3.0])
    assert out.get_meta_prop(MetaKey.NUM_STEPS_CURRENT_ROUND) == 0


def test_zero_steps_still_blocks_nonfinite_weights():
    update = DXO(DataKind.WEIGHTS, {"layer": np.array([1.0, np.nan])}, {MetaKey.NUM_STEPS_CURRENT_ROUND: 0})
    with pytest.raises(ContentBlockedException, match="finite updates"):
        PercentilePrivacy().process(update.to_shareable(), FLContext())


def test_global_cutoff_and_per_step_clip_include_zero_dimensional_weights():
    data = {
        "small": np.array(1.0, dtype=np.float32),
        "large": np.array(-500.0, dtype=np.float32),
        "layer": np.array([[2.0, -4.0, 6.0]], dtype=np.float32),
    }
    update = DXO(DataKind.WEIGHTS, data, {MetaKey.NUM_STEPS_CURRENT_ROUND: 2})
    out = from_shareable(PercentilePrivacy(percentile=50, gamma=2.5).process(update.to_shareable(), FLContext()))
    assert out.data["small"].shape == out.data["large"].shape == ()
    assert out.data["small"] == 0
    assert out.data["large"] == -5
    np.testing.assert_array_equal(out.data["layer"], [[0.0, -4.0, 5.0]])
    assert out.data["layer"].dtype == np.float32
    assert out.get_meta_prop(MetaKey.NUM_STEPS_CURRENT_ROUND) == 2
    assert out.get_filter_history() == ["PercentilePrivacy"]


def test_finite_update_keeps_only_largest_magnitude_at_percentile_99():
    update = DXO(DataKind.WEIGHT_DIFF, {"x": np.arange(1.0, 101.0)})
    out = from_shareable(PercentilePrivacy(percentile=99).process(update.to_shareable(), FLContext()))
    assert np.count_nonzero(out.data["x"]) == 1
    assert out.data["x"][-1] == pytest.approx(0.01)


def test_large_step_count_preserves_mixed_precision_and_global_cutoff():
    data = {
        "half": np.array([1.0, -2.0, 5.0], dtype=np.float16),
        "single": np.array(0.5, dtype=np.float32),
        "double": np.array([2.5000000001], dtype=np.float64),
    }
    update = DXO(DataKind.WEIGHT_DIFF, data, {MetaKey.NUM_STEPS_CURRENT_ROUND: 100_000})
    out = from_shareable(PercentilePrivacy(percentile=50, gamma=3e-5).process(update.to_shareable(), FLContext()))

    # The global median is 2 before normalization. The per-step bound rescales to 3.
    np.testing.assert_array_equal(out.data["half"], [0.0, -2.0, 3.0])
    assert out.data["single"] == 0
    np.testing.assert_allclose(out.data["double"], [2.5000000001], rtol=1e-14)
    for name, original in data.items():
        assert out.data[name].dtype == original.dtype
        assert out.data[name].shape == original.shape
    np.testing.assert_array_equal(data["half"], [1.0, -2.0, 5.0])


def test_native_fp16_tensors_support_step_counts_above_fp16_range():
    torch = pytest.importorskip("torch")
    data = {"layer": torch.tensor([1.0, -2.0], dtype=torch.float16), "scale": torch.tensor(5.0, dtype=torch.float16)}
    update = DXO(DataKind.WEIGHTS, data, {MetaKey.NUM_STEPS_CURRENT_ROUND: 100_000})
    out = from_shareable(PercentilePrivacy(percentile=50, gamma=3e-5).process(update.to_shareable(), FLContext()))

    torch.testing.assert_close(out.data["layer"], torch.tensor([0.0, -2.0], dtype=torch.float16))
    torch.testing.assert_close(out.data["scale"], torch.tensor(3.0, dtype=torch.float16))
    assert data["scale"].item() == 5.0


@pytest.mark.parametrize("values", [np.array([]), np.array([1 + 2j]), "invalid"])
def test_blocks_unusable_weights(values):
    update = DXO(DataKind.WEIGHTS, {"x": values})
    with pytest.raises(ContentBlockedException):
        PercentilePrivacy().process(update.to_shareable(), FLContext())


@pytest.mark.parametrize("kind", [DataKind.WEIGHTS, DataKind.WEIGHT_DIFF])
@pytest.mark.parametrize(
    "buffer", [np.array(7, dtype=np.int64), np.array([1, 2], dtype=np.uint8), np.array(True), np.bool_(True)]
)
def test_non_float_buffer_blocks_entire_update(kind, buffer):
    update = DXO(kind, {"weights": np.array([1.0, 2.0, 3.0]), "buffer": buffer})
    privacy = PercentilePrivacy(percentile=50, gamma=10)
    ctx = FLContext()
    with pytest.raises(ContentBlockedException, match="ExcludeVars"):
        privacy.process(update.to_shareable(), ctx)
    np.testing.assert_array_equal(update.data["weights"], [1.0, 2.0, 3.0])
    assert update.data["buffer"] is buffer
    assert update.get_filter_history() is None

    filtered = ExcludeVars(exclude_vars=["buffer"]).process(update.to_shareable(), ctx)
    out = from_shareable(privacy.process(filtered, ctx))
    assert "buffer" not in out.data
    np.testing.assert_array_equal(out.data["weights"], [0.0, 2.0, 3.0])


def test_nonfinite_cutoff_blocks_finite_update(monkeypatch):
    update = DXO(DataKind.WEIGHT_DIFF, {"x": np.array([1.0, 2.0])})
    monkeypatch.setattr(np, "percentile", lambda values, percentile: np.nan)
    with pytest.raises(ContentBlockedException, match="cutoff"):
        PercentilePrivacy().process(update.to_shareable(), FLContext())


def test_blocks_overflow_when_restoring_step_scale():
    largest = np.finfo(np.float64).max
    update = DXO(DataKind.WEIGHT_DIFF, {"x": np.array([largest])}, {MetaKey.NUM_STEPS_CURRENT_ROUND: 3})
    with pytest.raises(ContentBlockedException, match="rescaling"):
        PercentilePrivacy(gamma=largest).process(update.to_shareable(), FLContext())


@pytest.mark.parametrize("percentile, expected", [(0, [1, -2, 2]), (100, [0, -2, 2])])
def test_endpoint_percentiles_retain_ties(percentile, expected):
    update = DXO(DataKind.WEIGHT_DIFF, {"x": np.array([1.0, -2.0, 2.0])})
    out = from_shareable(PercentilePrivacy(percentile=percentile, gamma=2).process(update.to_shareable(), FLContext()))
    np.testing.assert_array_equal(out.data["x"], expected)


def test_masked_coordinates_cannot_be_exposed_by_array_conversion():
    masked = np.ma.array([0.001, 0.002, 0.0079], mask=[False, False, True])
    with pytest.raises(ContentBlockedException):
        PercentilePrivacy().process(DXO(DataKind.WEIGHTS, {"x": masked}).to_shareable(), FLContext())


def test_native_tensor_state_dict_stays_loadable_and_clips_scalars():
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 1)
    model.register_buffer("scale", torch.tensor(500.0))
    data = model.state_dict()
    data["weight"].copy_(torch.tensor([[0.1, -2.0]]))
    data["bias"].fill_(1.0)
    update = DXO(DataKind.WEIGHTS, data)
    out = from_shareable(PercentilePrivacy(percentile=50, gamma=1.5).process(update.to_shareable(), FLContext()))
    assert data["scale"].item() == 500.0
    model.load_state_dict(out.data)
    torch.testing.assert_close(model.weight, torch.tensor([[0.0, -1.5]]))
    torch.testing.assert_close(model.bias, torch.tensor([0.0]))
    torch.testing.assert_close(model.scale, torch.tensor(1.5))


def test_batchnorm_buffers_stay_local_with_explicit_exclusion():
    torch = pytest.importorskip("torch")
    model = torch.nn.BatchNorm1d(2)
    model.num_batches_tracked.fill_(7)
    model.register_buffer("flag", torch.tensor(True))
    update = DXO(DataKind.WEIGHTS, model.state_dict()).to_shareable()
    privacy = PercentilePrivacy(percentile=50, gamma=0.5)
    ctx = FLContext()
    with pytest.raises(ContentBlockedException, match="ExcludeVars"):
        privacy.process(update, ctx)

    filtered = ExcludeVars(exclude_vars=["num_batches_tracked", "flag"]).process(update, ctx)
    out = from_shareable(privacy.process(filtered, ctx))
    assert set(out.data) == {"weight", "bias", "running_mean", "running_var"}
    model.load_state_dict({**model.state_dict(), **out.data})
    torch.testing.assert_close(model.weight, torch.tensor([0.5, 0.5]))
    assert model.num_batches_tracked.item() == 7
    assert model.flag.item() is True
