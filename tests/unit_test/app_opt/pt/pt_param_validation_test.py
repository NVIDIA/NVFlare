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

"""Unit tests for PyTorch model param validation during exchange and persistence."""

import logging

import numpy as np
import pytest
import torch
import torch.nn as nn

from nvflare.apis.fl_constant import FLMetaKey
from nvflare.app_common.abstract.model import make_model_learnable
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_opt.pt.model_persistence_format_manager import PTModelPersistenceFormatManager
from nvflare.app_opt.pt.utils import feed_vars


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)


def _clone_state_dict(model: nn.Module) -> dict:
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def test_feed_vars_assigns_matching_params():
    model = SimpleNet()
    expected = _clone_state_dict(model)
    expected["fc.weight"] = torch.full_like(expected["fc.weight"], 2.0)
    expected["fc.bias"] = torch.full_like(expected["fc.bias"], -1.0)

    assign_ops, updated_local_model = feed_vars(model, expected)

    assert len(assign_ops) == 2
    assert torch.equal(updated_local_model["fc.weight"], expected["fc.weight"])
    assert torch.equal(updated_local_model["fc.bias"], expected["fc.bias"])


def test_feed_vars_raises_when_no_keys_match_and_suggests_prefix():
    model = SimpleNet()
    params = {
        "model.fc.weight": torch.ones_like(model.state_dict()["fc.weight"]),
        "model.fc.bias": torch.zeros_like(model.state_dict()["fc.bias"]),
    }

    with pytest.raises(
        RuntimeError,
        match=r"None of the 2 incoming model parameter\(s\) matched the local model's 2 parameter\(s\)",
    ):
        feed_vars(model, params)

    with pytest.raises(RuntimeError, match="stripping common prefix 'model\\.'"):
        feed_vars(model, params)

    with pytest.raises(RuntimeError, match=r"Incoming keys: 2 sample=\['model.fc.bias', 'model.fc.weight'\]"):
        feed_vars(model, params)

    with pytest.raises(RuntimeError, match=r"Local keys: 2 sample=\['fc.bias', 'fc.weight'\]"):
        feed_vars(model, params)


def test_feed_vars_raises_on_shape_mismatch():
    model = SimpleNet()
    params = _clone_state_dict(model)
    params["fc.weight"] = torch.ones(3, 4)

    with pytest.raises(RuntimeError, match=r"fc.weight: expected \(2, 4\), got \(3, 4\)"):
        feed_vars(model, params)

    with pytest.raises(RuntimeError, match=r"Incoming keys: 2 sample=\['fc.bias', 'fc.weight'\]"):
        feed_vars(model, params)


def test_feed_vars_filters_global_keys_not_in_local_model(caplog):
    """Local model loading can ignore extra global keys in non-strict mode."""
    model = SimpleNet()
    params = _clone_state_dict(model)
    params["model.fc.weight"] = torch.ones_like(model.state_dict()["fc.weight"])

    with caplog.at_level(logging.WARNING):
        assign_ops, _ = feed_vars(model, params)

    assert len(assign_ops) == 2
    assert "Ignoring 1 unexpected model parameter" in caplog.text
    assert "Incoming keys: 3 sample=" in caplog.text


def test_weights_only_checkpoint_normalizes_nested_numpy_metadata_without_changing_live_model(tmp_path):
    steps = np.array(102)
    weight = np.float32(0.25)
    counts = np.array([2, 3])
    tensor = torch.tensor([7.0])
    meta = {
        FLMetaKey.NUM_STEPS_CURRENT_ROUND: steps,
        AppConstants.METRICS_AGGREGATION_INFO: {"site_weights": [{"weight": weight}]},
        "custom": {"stats": (counts, tensor)},
    }
    manager = PTModelPersistenceFormatManager({"model": {"w": torch.ones(1)}, "meta_props": meta})
    path = tmp_path / "model.pt"
    torch.save(manager.to_persistence_dict(), path)
    restored = torch.load(path, weights_only=True)["meta_props"]

    assert restored[FLMetaKey.NUM_STEPS_CURRENT_ROUND] == 102
    assert restored[AppConstants.METRICS_AGGREGATION_INFO]["site_weights"] == [{"weight": 0.25}]
    assert restored["custom"]["stats"][0] == [2, 3]
    assert torch.equal(restored["custom"]["stats"][1], tensor)
    assert meta[FLMetaKey.NUM_STEPS_CURRENT_ROUND] is steps
    assert meta[AppConstants.METRICS_AGGREGATION_INFO]["site_weights"][0]["weight"] is weight
    assert meta["custom"]["stats"][0] is counts


def test_persistence_manager_accepts_partial_known_updates():
    """Client updates may contain any subset of the server checkpoint schema."""
    model = SimpleNet()
    manager = PTModelPersistenceFormatManager(_clone_state_dict(model))
    new_weight = torch.full_like(model.state_dict()["fc.weight"], 5.0)

    manager.update(make_model_learnable(weights={"fc.weight": new_weight}, meta_props={}))

    assert torch.equal(manager.var_dict["fc.weight"], new_weight)
    assert torch.equal(manager.var_dict["fc.bias"], model.state_dict()["fc.bias"])


def test_persistence_manager_bootstraps_empty_checkpoint_from_first_update():
    """InitializeGlobalWeights can seed the server checkpoint from the first client model."""
    model = SimpleNet()
    manager = PTModelPersistenceFormatManager({})
    weights = _clone_state_dict(model)

    manager.update(make_model_learnable(weights=weights, meta_props={}))

    assert set(manager.var_dict) == set(weights)
    for key, value in weights.items():
        assert torch.equal(manager.var_dict[key], value)

    with pytest.raises(ValueError, match=r"None of the 1 incoming model parameter\(s\) matched"):
        manager.update(
            make_model_learnable(
                weights={"model.fc.weight": torch.ones_like(model.state_dict()["fc.weight"])},
                meta_props={},
            )
        )


def test_persistence_manager_bootstraps_empty_complex_checkpoint_from_first_update():
    """Complex persistence dicts with an empty model section can be bootstrapped."""
    model = SimpleNet()
    data = {
        PTModelPersistenceFormatManager.PERSISTENCE_KEY_MODEL: {},
        PTModelPersistenceFormatManager.PERSISTENCE_KEY_TRAIN_CONF: {"train": {"model": "SimpleNet"}},
        "extra_prop": "kept",
    }
    manager = PTModelPersistenceFormatManager(data)
    weights = _clone_state_dict(model)

    manager.update(make_model_learnable(weights=weights, meta_props={}))

    assert manager.var_dict is data[PTModelPersistenceFormatManager.PERSISTENCE_KEY_MODEL]
    assert set(manager.var_dict) == set(weights)
    persistence_dict = manager.to_persistence_dict()
    assert set(persistence_dict[PTModelPersistenceFormatManager.PERSISTENCE_KEY_MODEL]) == set(weights)
    assert (
        persistence_dict[PTModelPersistenceFormatManager.PERSISTENCE_KEY_TRAIN_CONF]
        == data[PTModelPersistenceFormatManager.PERSISTENCE_KEY_TRAIN_CONF]
    )
    assert persistence_dict["extra_prop"] == "kept"


def test_persistence_manager_rejects_client_keys_outside_server_schema():
    """Client updates may not introduce keys outside the server checkpoint schema."""
    model = SimpleNet()
    manager = PTModelPersistenceFormatManager(_clone_state_dict(model))
    weights = {
        "fc.weight": torch.full_like(model.state_dict()["fc.weight"], 5.0),
        "model.fc.bias": torch.zeros_like(model.state_dict()["fc.bias"]),
    }

    with pytest.raises(ValueError, match="Rejecting 1 unexpected model parameter"):
        manager.update(make_model_learnable(weights=weights, meta_props={}))


@pytest.mark.parametrize("conversion", [False, True])
def test_checkpoint_numpy_normalization_preserves_storage_and_processed_weights(conversion):
    from nvflare.apis.dxo import MetaKey

    array = np.array([1.0, 2.0], dtype=np.float32)
    tensor = torch.tensor([3.0], dtype=torch.bfloat16)
    processed = np.array([4.0], dtype=np.float32)
    manager = PTModelPersistenceFormatManager(
        {
            "model": {"array": array, "scalar": np.int64(5), "tensor": tensor, "processed": processed},
            "meta_props": {MetaKey.PROCESSED_KEYS: {"processed": True}},
        },
        allow_numpy_conversion=conversion,
    )
    weights = manager.to_persistence_dict()["model"]
    assert isinstance(weights["array"], torch.Tensor)
    assert weights["array"].data_ptr() == array.ctypes.data
    assert weights["scalar"].item() == 5
    assert weights["tensor"] is tensor
    assert weights["processed"] is processed
    assert manager.var_dict["array"] is array
