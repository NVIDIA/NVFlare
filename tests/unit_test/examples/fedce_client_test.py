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

import random
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("monai")

CLIENT = Path(__file__).resolve().parents[3] / "research/fed-ce/jobs/fedce_prostate/client.py"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.syspath_prepend(str(CLIENT.parent))
    original_model = sys.modules.pop("model", None)
    # Keep checkpoint tests independent of the host's CUDA availability.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch_rng, numpy_rng, python_rng = torch.get_rng_state(), np.random.get_state(), random.getstate()
    try:
        yield runpy.run_path(str(CLIENT))
    finally:
        torch.set_rng_state(torch_rng)
        np.random.set_state(numpy_rng)
        random.setstate(python_rng)
        if original_model is None:
            sys.modules.pop("model", None)
        else:
            sys.modules["model"] = original_model


def test_checkpoint_restores_fedce_optimizer_and_random_state(client, tmp_path):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    previous = {key: value.detach().clone() for key, value in model.state_dict().items()}
    scores = {0: 0.0, 1: 0.25}
    path = str(tmp_path / "candidate.pt")
    client["_save_state"](
        {"output": path}, optimizer, previous, scores, job_id="job", client_name="site", current_round=1
    )
    expected_random = (torch.rand(3), np.random.random(3), random.random())
    fresh_model = torch.nn.Linear(2, 1)
    fresh_optimizer = torch.optim.Adam(fresh_model.parameters())
    restored, history = client["_restore_state"](
        {"input": path}, fresh_optimizer, job_id="job", client_name="site", current_round=2
    )
    assert history == scores
    for key in previous:
        assert torch.equal(restored[key], previous[key])
    for index, state in optimizer.state_dict()["state"].items():
        for key, value in state.items():
            assert torch.equal(fresh_optimizer.state_dict()["state"][index][key], value)
    assert torch.equal(torch.rand(3), expected_random[0])
    np.testing.assert_array_equal(np.random.random(3), expected_random[1])
    assert random.random() == expected_random[2]


@pytest.mark.parametrize("visible_gpu_count", [1, 3])
def test_checkpoint_restores_only_visible_cuda_generators(client, tmp_path, monkeypatch, visible_gpu_count):
    model = torch.nn.Linear(2, 1)
    optimizer = torch.optim.Adam(model.parameters())
    saved_states = [torch.Generator().manual_seed(seed).get_state() for seed in (11, 22)]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: saved_states)
    path = str(tmp_path / "candidate.pt")
    client["_save_state"]({"output": path}, optimizer, {}, {0: 0.0}, job_id="job", client_name="site", current_round=0)

    # Exercise PyTorch's real CUDA restore indexing with CPU generators, without a CUDA driver.
    generators = tuple(torch.Generator().manual_seed(33) for _ in range(visible_gpu_count))
    initial_states = [generator.get_state() for generator in generators]
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible_gpu_count)
    monkeypatch.setattr(torch.cuda, "default_generators", generators)
    monkeypatch.setattr(torch.cuda.random, "_lazy_call", lambda callback: callback())
    client["_restore_state"]({"input": path}, optimizer, job_id="job", client_name="site", current_round=1)

    for index, generator in enumerate(generators):
        expected = saved_states[index] if index < len(saved_states) else initial_states[index]
        assert torch.equal(generator.get_state(), expected)


@pytest.mark.parametrize("field,value", [("job_id", "other"), ("client_name", "other"), ("round", 1)])
def test_checkpoint_rejects_wrong_scope_or_round(client, tmp_path, field, value):
    path = tmp_path / "invalid.pt"
    state = {"job_id": "job", "client_name": "site", "round": 0}
    state[field] = value
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="different job or client|preceding round"):
        client["_restore_state"]({"input": str(path)}, None, job_id="job", client_name="site", current_round=1)


def test_missing_checkpoint_only_allowed_at_round_zero(client):
    assert client["_restore_state"]({"input": None}, None, job_id="job", client_name="site", current_round=0) == (
        None,
        {},
    )
    with pytest.raises(RuntimeError, match="requires a client checkpoint"):
        client["_restore_state"]({"input": None}, None, job_id="job", client_name="site", current_round=1)
