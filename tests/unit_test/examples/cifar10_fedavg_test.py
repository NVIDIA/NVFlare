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

import importlib.util
import math
import random
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

PT_DIR = Path(__file__).resolve().parents[3] / "examples/advanced/cifar10/pt"


def _load(relative_path):
    path = PT_DIR / relative_path
    spec = importlib.util.spec_from_file_location(f"cifar10_fedavg_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def job(monkeypatch):
    split = SimpleNamespace(split_and_save=Mock(return_value="/unused"))
    monkeypatch.setitem(sys.modules, "data.cifar10_data_split", split)
    monkeypatch.setitem(sys.modules, "model", SimpleNamespace(ModerateCNN=Mock()))
    module = _load("cifar10-sim/cifar10_fedavg/job.py")
    module.FedAvgRecipe = Mock()
    module.SimEnv = Mock()
    module.add_experiment_tracking = Mock()
    return module


@pytest.mark.parametrize(
    "options, partition_seed, training_seed, norm",
    [
        ([], 0, None, "10.0"),
        (["--no_grad_clip"], 0, None, None),
        (["--partition_seed", "7"], 7, None, "10.0"),
        (["--training_seed", str(2**32 - 8)], 0, str(2**32 - 8), "10.0"),
        (["--partition_seed", "7", "--training_seed", "0", "--max_grad_norm", "2.5"], 7, "0", "2.5"),
    ],
)
def test_job_routes_split_and_training_options_independently(
    job, monkeypatch, options, partition_seed, training_seed, norm
):
    monkeypatch.setattr(sys, "argv", ["job.py", "--alpha", "0.1", *options])
    job.main()

    assert job.split_and_save.call_args.kwargs["seed"] == partition_seed
    recipe = job.FedAvgRecipe.call_args.kwargs
    tokens = shlex.split(recipe["train_args"])
    args = dict(zip(tokens[::2], tokens[1::2], strict=True))
    assert "--partition_seed" not in args
    assert args.get("--training_seed") == training_seed
    assert args.get("--max_grad_norm") == norm
    assert float(args["--lr"]) == 0.05
    assert recipe["num_rounds"] * int(args["--aggregation_epochs"]) == 200


def test_job_rejects_conflicting_clipping_options(job, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["job.py", "--max_grad_norm", "5", "--no_grad_clip"])
    with pytest.raises(SystemExit) as error:
        job.main()
    assert error.value.code == 2
    job.split_and_save.assert_not_called()


@pytest.mark.parametrize(
    "option, value",
    [
        ("--partition_seed", "-1"),
        ("--training_seed", "-1"),
        ("--training_seed", str(2**32 - 7)),  # site-8 would exceed NumPy's seed range
        ("--max_grad_norm", "0"),
        ("--max_grad_norm", "nan"),
        ("--max_grad_norm", "inf"),
    ],
)
def test_job_rejects_invalid_options_before_preparing_data(job, monkeypatch, option, value):
    monkeypatch.setattr(sys, "argv", ["job.py", option, value])
    with pytest.raises(SystemExit) as error:
        job.main()
    assert error.value.code == 2
    job.split_and_save.assert_not_called()


@pytest.fixture
def client(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    # Keep model.set_seed on the CPU generator restored by fork_rng, including on MPS hosts.
    monkeypatch.setattr(torch, "manual_seed", torch.random.default_generator.manual_seed)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", False)
    monkeypatch.setitem(sys.modules, "model", _load("src/model.py"))
    monkeypatch.setitem(sys.modules, "train_utils", _load("src/train_utils.py"))
    data = SimpleNamespace(create_datasets=Mock(return_value=(None, None)), create_data_loaders=Mock())
    monkeypatch.setitem(sys.modules, "data.cifar10_data_utils", data)
    module = _load("cifar10-sim/cifar10_fedavg/client.py")
    module.flare = Mock(FLModel=module.flare.FLModel)
    module.flare.get_site_name.return_value = "site-3"
    module.SummaryWriter = Mock
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        try:
            yield module
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def _args(training_seed=None, max_grad_norm=None):
    return SimpleNamespace(
        training_seed=training_seed,
        max_grad_norm=max_grad_norm,
        aggregation_epochs=1,
        batch_size=1,
        evaluate_local=False,
        lr=0.05,
        no_lr_scheduler=True,
        num_workers=0,
        train_idx_root="/unused",
    )


@pytest.mark.parametrize(
    "site, training_seed, expected_seed", [("site-3", None, None), ("site-1", 0, 0), ("site-3", 143, 145)]
)
def test_training_stream_at_loader_creation(client, site, training_seed, expected_seed):
    torch = client.torch
    if training_seed is None:
        # The original stream continues after the constructor consumes initialization draws.
        client.ModerateCNN(seed=42)
        expected = random.random(), np.random.random(), torch.rand(1).item()
    else:
        expected = (
            random.Random(expected_seed).random(),
            np.random.RandomState(expected_seed).random(),
            torch.rand(1, generator=torch.Generator().manual_seed(expected_seed)).item(),
        )
    observed = []

    def observe_rng(*args, **kwargs):
        observed.append((random.random(), np.random.random(), torch.rand(1).item()))
        return [], []

    client.flare.get_site_name.return_value = site
    client.create_data_loaders.side_effect = observe_rng
    client.flare.is_running.side_effect = [False]
    client.main(_args(training_seed))
    assert observed == [expected]


@pytest.fixture
def single_batch(client):
    torch = client.torch
    model = torch.nn.Linear(1, 2)
    batch = (torch.tensor([[3.0]]), torch.tensor([0]))
    initial = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    client.ModerateCNN = lambda: model
    client.create_data_loaders.return_value = ([batch], [batch])
    client.flare.is_running.side_effect = [True, False]
    client.flare.receive.return_value = client.flare.FLModel(params=initial, current_round=8)
    return model, batch


@pytest.mark.parametrize("limit", [None, 0.25, 10.0])
def test_local_sgd_applies_one_norm_limit_across_weight_and_bias(client, single_batch, limit):
    client.main(_args(max_grad_norm=limit))
    update = client.flare.send.call_args.args[0].params
    # At zero logits the gradients are (-1.5, 1.5) and (-0.5, 0.5), with joint norm sqrt(5).
    scale = 0.05 * (min(1.0, limit / math.sqrt(5)) if limit is not None else 1.0)
    assert update["weight"].flatten().tolist() == pytest.approx([1.5 * scale, -1.5 * scale])
    assert update["bias"].tolist() == pytest.approx([0.5 * scale, -0.5 * scale])


@pytest.mark.parametrize(
    "failure, limit, exception",
    [("loss", None, FloatingPointError), ("gradient", None, FloatingPointError), ("gradient", 10.0, RuntimeError)],
)
def test_nonfinite_batch_aborts_before_step_or_send(client, single_batch, monkeypatch, failure, limit, exception):
    model, (inputs, _) = single_batch
    if failure == "loss":
        inputs.fill_(math.nan)
    else:
        model.bias.register_hook(lambda grad: client.torch.full_like(grad, math.inf))
    step = Mock()
    monkeypatch.setattr(client.optim.SGD, "step", step)
    with pytest.raises(exception) as error:
        client.main(_args(max_grad_norm=limit))
    message = str(error.value)
    assert failure in message.lower()
    for field in ("site=site-3", "round=8", "epoch=0", "batch=0", "lr=0.05"):
        assert field in message
    step.assert_not_called()
    client.flare.send.assert_not_called()
