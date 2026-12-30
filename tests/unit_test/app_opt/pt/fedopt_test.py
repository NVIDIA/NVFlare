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

torch = pytest.importorskip("torch")

from nvflare.apis.dxo import DXO, DataKind
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.abstract.model import ModelLearnableKey, make_model_learnable
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_opt.pt.fedopt import PTFedOptModelShareableGenerator
from nvflare.app_opt.pt.fedopt_ctl import FedOpt
from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor


class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2, 1)
        self.register_buffer("offset", torch.zeros(1))

    def forward(self, x):
        return self.lin(x)


@pytest.mark.filterwarnings("ignore:To copy construct from a tensor:UserWarning")
def test_fedopt_shareable_generator_preserves_torch_weights_when_base_model_uses_tensors():
    model = SimpleModel()
    generator = PTFedOptModelShareableGenerator(
        optimizer_args={"path": "torch.optim.SGD", "args": {"lr": 1.0}},
        device="cpu",
    )
    generator.model = model
    generator.device = torch.device("cpu")
    generator.optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    generator.optimizer_name = "torch.optim.SGD"

    fl_ctx = FLContext()
    base_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(base_weights, {}), private=True, sticky=True)
    fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)

    model_diff = {name: torch.ones_like(value) for name, value in base_weights.items()}
    shareable = DXO(data_kind=DataKind.WEIGHT_DIFF, data=model_diff).to_shareable()

    learnable = generator.shareable_to_learnable(shareable, fl_ctx)
    weights = learnable[ModelLearnableKey.WEIGHTS]

    assert weights
    model_state = generator.model.state_dict()
    for name, value in weights.items():
        assert isinstance(value, torch.Tensor)
        assert value.device.type == "cpu"
        assert value.data_ptr() != model_state[name].data_ptr()
        assert torch.allclose(value, base_weights[name] + model_diff[name])


@pytest.mark.filterwarnings("ignore:To copy construct from a tensor:UserWarning")
@pytest.mark.parametrize("as_numpy", [False, True])
def test_fedopt_buffer_update_keeps_integral_dtype(as_numpy):
    model = torch.nn.BatchNorm1d(1)
    generator = _make_generator(model)
    base_weights = {name: value.detach().clone() for name, value in model.state_dict().items()}
    base_weights["num_batches_tracked"].fill_(70001)
    if as_numpy:
        base_weights = {name: value.numpy() for name, value in base_weights.items()}
    fl_ctx = FLContext()
    fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(base_weights, {}), private=True, sticky=True)
    fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    # Aggregation returns the counter difference in floating point.
    model_diff = {name: value * 0 for name, value in base_weights.items()}
    model_diff["num_batches_tracked"] = np.float64(4.0) if as_numpy else torch.tensor(4.0)
    shareable = DXO(data_kind=DataKind.WEIGHT_DIFF, data=model_diff).to_shareable()

    counter = generator.shareable_to_learnable(shareable, fl_ctx)[ModelLearnableKey.WEIGHTS]["num_batches_tracked"]

    assert counter.dtype == (np.int64 if as_numpy else torch.int64)
    assert counter.item() == 70005


def _make_generator(model):
    generator = PTFedOptModelShareableGenerator(
        optimizer_args={"path": "torch.optim.SGD", "args": {"lr": 1.0}},
        device="cpu",
    )
    generator.model = model
    generator.device = torch.device("cpu")
    generator.optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    generator.optimizer_name = "torch.optim.SGD"
    return generator


def _empty_global_model_fl_ctx():
    fl_ctx = FLContext()
    fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable({}, {}), private=True, sticky=True)
    fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=False)
    return fl_ctx


def _make_server(server_type, model, **sgd_args):
    if server_type is FedOpt:
        server = FedOpt(source_model=model, device="cpu")
        server.torch_model = model
    else:
        server = _make_generator(model)
    server.optimizer = torch.optim.SGD(model.parameters(), **sgd_args)
    return server


def _step(server, weights, diff, current_round):
    if isinstance(server, FedOpt):
        server.current_round = current_round
        update = FLModel(params=diff, params_type=ParamsType.DIFF)
        return server.update_model(FLModel(params=weights), update).params

    ctx = FLContext()
    ctx.set_prop(AppConstants.GLOBAL_MODEL, make_model_learnable(weights, {}), private=True, sticky=True)
    ctx.set_prop(AppConstants.CURRENT_ROUND, current_round, private=True, sticky=False)
    result = server.shareable_to_learnable(DXO(DataKind.WEIGHT_DIFF, diff).to_shareable(), ctx)
    return result[ModelLearnableKey.WEIGHTS]


@pytest.mark.parametrize("server_type", [PTFedOptModelShareableGenerator, FedOpt])
@pytest.mark.parametrize("use_numpy", [True, False])
@pytest.mark.filterwarnings("ignore:To copy construct from a tensor:UserWarning")
def test_fedopt_uses_checkpoint_and_replaced_global_weights(tmp_path, server_type, use_numpy):
    model = SimpleModel()
    checkpoint = tmp_path / "initial.pt"
    torch.save({k: torch.full_like(v, 5) for k, v in model.state_dict().items()}, checkpoint)
    persistor = PTFileModelPersistor(
        model=model, source_ckpt_file_full_name=str(checkpoint), allow_numpy_conversion=use_numpy, load_device="cpu"
    )
    weights = persistor.load_model(FLContext())[ModelLearnableKey.WEIGHTS]
    server = _make_server(server_type, model, lr=1.0, momentum=0.5)

    # A zero update must keep even the checkpoint values omitted from the diff.
    fill = np.full_like if use_numpy else torch.full_like
    result = _step(server, weights, {"lin.weight": fill(weights["lin.weight"], 0)}, 0)
    for name in ("lin.weight", "lin.bias", "offset"):
        np.testing.assert_allclose(result[name], 5.0, err_msg=name)

    diff = {"lin.weight": fill(weights["lin.weight"], 1), "offset": fill(weights["offset"], 2)}
    result = _step(server, result, diff, 1)
    np.testing.assert_allclose(result["lin.weight"], 6.0)
    np.testing.assert_allclose(result["offset"], 7.0)

    # Replace the parameter independently of the server's storage. Momentum contributes another 0.5.
    result["lin.weight"] = fill(weights["lin.weight"], 10)
    result = _step(server, result, {"lin.weight": diff["lin.weight"]}, 2)
    np.testing.assert_allclose(result["lin.weight"], 11.5)
    np.testing.assert_allclose(result["offset"], 7.0)


@pytest.mark.parametrize("server_type", [PTFedOptModelShareableGenerator, FedOpt])
def test_fedopt_updates_tied_weights_once_per_round(server_type):
    model = torch.nn.Module()
    model.x = model.y = torch.nn.Parameter(torch.zeros(1))
    server = _make_server(server_type, model, lr=0.5)
    weights = {name: np.zeros(1, dtype=np.float32) for name in ("x", "y")}
    diff = {name: np.ones_like(value) for name, value in weights.items()}

    for current_round, expected in enumerate((0.5, 1.0)):
        weights = _step(server, weights, diff, current_round)
        np.testing.assert_allclose(weights["x"], expected)
        np.testing.assert_allclose(weights["y"], expected)


@pytest.mark.parametrize(
    "server_type, fill_diff",
    [(PTFedOptModelShareableGenerator, np.ones), (FedOpt, np.ones), (FedOpt, torch.ones)],
)
def test_fedopt_averages_expanded_buffer_without_writing_to_its_shared_storage(server_type, fill_diff):
    model = SimpleModel()
    model.register_buffer("grid", torch.zeros(1).expand(3))
    server = _make_server(server_type, model, lr=1.0)
    weights = {name: np.full_like(value.numpy(), 5) for name, value in model.state_dict().items()}

    result = _step(server, weights, {"grid": fill_diff(3)}, 0)
    np.testing.assert_allclose(result["grid"], [6, 6, 6])
    np.testing.assert_allclose(model.grid.numpy(), [0, 0, 0])

    # The buffer keeps its value when the next update omits it.
    result = _step(server, result, {"lin.bias": np.zeros(1, dtype=np.float32)}, 1)
    np.testing.assert_allclose(result["grid"], [6, 6, 6])


@pytest.mark.parametrize("server_type", [PTFedOptModelShareableGenerator, FedOpt])
def test_fedopt_rejects_unmatched_global_weights_before_optimizing(server_type):
    model = SimpleModel()
    server = _make_server(server_type, model, lr=1.0)
    initial = model.lin.weight.detach().clone()
    value = np.ones((1, 2), dtype=np.float32)
    with pytest.raises(RuntimeError, match="None of the 1 incoming model parameter"):
        _step(server, {"module.lin.weight": value}, {"lin.weight": value}, 0)
    assert torch.equal(model.lin.weight, initial)


@pytest.mark.filterwarnings("ignore:To copy construct from a tensor:UserWarning")
def test_fedopt_buffer_update_falls_back_to_model_state_when_base_weights_empty():
    model = SimpleModel()
    generator = _make_generator(model)
    fl_ctx = _empty_global_model_fl_ctx()

    model_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model_diff = {name: torch.ones_like(value) for name, value in model_state.items()}
    shareable = DXO(data_kind=DataKind.WEIGHT_DIFF, data=model_diff).to_shareable()

    learnable = generator.shareable_to_learnable(shareable, fl_ctx)
    weights = learnable[ModelLearnableKey.WEIGHTS]

    assert isinstance(weights["offset"], torch.Tensor)
    assert torch.allclose(weights["offset"], model_state["offset"] + model_diff["offset"])


def test_fedopt_numpy_buffer_update_falls_back_to_model_state_when_base_weights_empty():
    model = SimpleModel()
    generator = _make_generator(model)
    fl_ctx = _empty_global_model_fl_ctx()

    model_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    model_diff = {name: np.ones_like(value.numpy()) for name, value in model_state.items()}
    shareable = DXO(data_kind=DataKind.WEIGHT_DIFF, data=model_diff).to_shareable()

    learnable = generator.shareable_to_learnable(shareable, fl_ctx)
    weights = learnable[ModelLearnableKey.WEIGHTS]

    assert isinstance(weights["offset"], np.ndarray)
    assert np.allclose(weights["offset"], model_state["offset"].numpy() + model_diff["offset"])


def test_fedopt_default_optimizer_args_use_dict_config_type():
    generator = PTFedOptModelShareableGenerator()
    assert generator.optimizer_args["path"] == "torch.optim.SGD"
    assert generator.optimizer_args["args"] == {"lr": 1.0}
    # config_type "dict" keeps the component builder from instantiating SGD at config-load
    # time, before the model parameters are available at runtime.
    assert generator.optimizer_args["config_type"] == "dict"
