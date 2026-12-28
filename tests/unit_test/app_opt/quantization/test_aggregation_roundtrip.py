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
import torch

from nvflare.apis.dxo import DataKind
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLMetaKey, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.abstract.model import ModelLearnableKey, make_model_learnable
from nvflare.app_common.aggregators import InTimeAccumulateWeightedAggregator
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.ccwf.comps.simple_model_shareable_generator import SimpleModelShareableGenerator
from nvflare.app_common.decomposers import numpy_decomposers
from nvflare.app_common.shareablegenerators.full_model_shareable_generator import FullModelShareableGenerator
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.app_common.workflows.base_fedavg import BaseFedAvg
from nvflare.app_opt.pt.decomposers import TensorDecomposer
from nvflare.app_opt.pt.quantization.dequantizer import ModelDequantizer
from nvflare.app_opt.pt.quantization.quantizer import ModelQuantizer
from nvflare.fuel.utils import fobs

COUNTER = "num_batches_tracked"
# float16 cannot hold a value above 65504.
START_COUNT = 70001


def _batch_norm():
    # momentum=None makes the counter the weight of the running statistics.
    return torch.nn.BatchNorm1d(1, momentum=None)


def _send(model, quantization_type, native):
    """Return the model that the receiver gets after quantization, serialization and dequantization."""
    model = FLModel(params=dict(model.params), params_type=model.params_type, meta=dict(model.meta or {}))
    shareable = FLModelUtils.to_dxo(model).to_shareable() if native else FLModelUtils.to_shareable(model)
    shareable = ModelQuantizer(quantization_type).process(shareable, FLContext())
    shareable = fobs.loads(fobs.dumps(shareable))
    return FLModelUtils.from_shareable(ModelDequantizer().process(shareable, FLContext()))


def _fedavg_round(global_params, replies):
    global_model = FLModel(params=global_params, params_type=ParamsType.FULL)
    return FLModelUtils.update_model(global_model, BaseFedAvg.aggregate_fn(replies)).params


def _scatter_and_gather_round(global_params, replies, generator_class=FullModelShareableGenerator):
    fl_ctx = FLContext()
    global_model = make_model_learnable(global_params, {})
    fl_ctx.set_prop(AppConstants.GLOBAL_MODEL, global_model, private=True, sticky=True)
    fl_ctx.set_prop(AppConstants.CURRENT_ROUND, 0, private=True, sticky=True)
    is_full = replies[0].params_type == ParamsType.FULL
    aggregator = InTimeAccumulateWeightedAggregator(
        expected_data_kind=DataKind.WEIGHTS if is_full else DataKind.WEIGHT_DIFF
    )
    aggregator.handle_event(EventType.START_RUN, fl_ctx)
    for reply in replies:
        shareable = FLModelUtils.to_shareable(reply)
        shareable.add_cookie(AppConstants.CONTRIBUTION_ROUND, 0)
        shareable.set_peer_props({ReservedKey.IDENTITY_NAME: reply.meta["client_name"]})
        assert aggregator.accept(shareable, fl_ctx)
    learnable = generator_class().shareable_to_learnable(aggregator.aggregate(fl_ctx), fl_ctx)
    return learnable[ModelLearnableKey.WEIGHTS]


def _swarm_round(global_params, replies):
    return _scatter_and_gather_round(global_params, replies, SimpleModelShareableGenerator)


@pytest.mark.parametrize("local_batches", [(2,), (4, 4), (0, 4)], ids=["one_client", "equal", "weighted"])
@pytest.mark.parametrize("params_type", [ParamsType.FULL, ParamsType.DIFF])
@pytest.mark.parametrize("native", [False, True], ids=["legacy", "native"])
@pytest.mark.parametrize("quantization_type", ["float16", "adaquant", "int4"])
@pytest.mark.parametrize("server_round", [_fedavg_round, _scatter_and_gather_round, _swarm_round])
def test_batch_norm_counter_survives_aggregation(server_round, quantization_type, native, params_type, local_batches):
    """Test the counter and the running statistics after aggregation between two filter round trips."""
    fobs.register(TensorDecomposer)
    global_params = dict(_batch_norm().state_dict())
    global_params[COUNTER] = torch.tensor(START_COUNT)
    weights = (3.0, 7.0)

    replies = []
    for i, batches in enumerate(local_batches):
        received = _send(FLModel(params=global_params), quantization_type, native).params
        is_full = params_type == ParamsType.FULL
        local = {name: value.clone() if is_full else torch.zeros_like(value) for name, value in received.items()}
        local[COUNTER] += batches
        meta = {FLMetaKey.NUM_STEPS_CURRENT_ROUND: weights[i], "client_name": f"site-{i}"}
        reply = _send(FLModel(params=local, params_type=params_type, meta=meta), quantization_type, native)
        assert reply.params[COUNTER].dtype == torch.int64
        reply.current_round = 0
        replies.append(reply)

    updated_params = server_round(dict(global_params), replies)
    received = _send(FLModel(params=updated_params), quantization_type, native).params

    # The weighted average of 70001 and 70005 is 70003.8, which rounds to 70004. Equal weights would give 70003.
    steps = sum(b * w for b, w in zip(local_batches, weights)) / sum(weights[: len(local_batches)])
    expected_count = round(START_COUNT + steps)
    assert received[COUNTER].dtype == torch.int64
    assert received[COUNTER].item() == expected_count

    actual, expected = _batch_norm(), _batch_norm()
    actual.load_state_dict(received)
    expected.load_state_dict({**global_params, COUNTER: torch.tensor(expected_count)})
    batch = torch.tensor([[999.0], [1001.0]])
    actual(batch)
    expected(batch)
    for name, value in expected.state_dict().items():
        assert torch.equal(actual.state_dict()[name], value), name


@pytest.mark.parametrize("params_type", [ParamsType.FULL, ParamsType.DIFF])
@pytest.mark.parametrize("native", [False, True], ids=["legacy", "native"])
@pytest.mark.parametrize("quantization_type", ["float16", "adaquant", "int4"])
@pytest.mark.parametrize("server_round", [_fedavg_round, _scatter_and_gather_round, _swarm_round])
def test_numpy_batch_norm_counter_advances_in_each_round(server_round, quantization_type, native, params_type):
    """Test a client that trains one batch in each round while the server aggregates NumPy arrays."""
    numpy_decomposers.register()
    batch = torch.tensor([[900.0], [1100.0]])
    # This model trains the same batches without a server.
    expected = _batch_norm()
    expected.num_batches_tracked.fill_(60)
    global_params = {name: value.numpy().copy() for name, value in expected.state_dict().items()}

    for count in (60, 61, 62, 63):
        received = _send(FLModel(params=global_params), quantization_type, native).params
        assert received[COUNTER].dtype == np.int64
        assert received[COUNTER] == count

        client = _batch_norm()
        client.load_state_dict({name: torch.as_tensor(value) for name, value in received.items()})
        client(batch)
        expected(batch)
        # Quantization changes the statistics by less than 0.1%, and a counter that is one batch behind by 0.8%.
        assert client.running_mean.item() == pytest.approx(expected.running_mean.item(), rel=5e-3)
        assert client.running_var.item() == pytest.approx(expected.running_var.item(), rel=5e-3)

        local = {name: value.numpy() for name, value in client.state_dict().items()}
        if params_type == ParamsType.DIFF:
            local = {name: value - received[name] for name, value in local.items()}
        # The NumPy average of 61 with this weight is 60.99999999999999.
        meta = {FLMetaKey.NUM_STEPS_CURRENT_ROUND: 49.0, "client_name": "site-0"}
        reply = _send(FLModel(params=local, params_type=params_type, meta=meta), quantization_type, native)
        reply.current_round = 0
        global_params = server_round(dict(global_params), [reply])
