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
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def lightning_client(monkeypatch):
    pl = pytest.importorskip("pytorch_lightning")
    pytest.importorskip("torchvision")
    monkeypatch.setattr(pl, "seed_everything", Mock())
    monkeypatch.setitem(sys.modules, "model", SimpleNamespace(LitNet=Mock()))
    example = Path(__file__).resolve().parents[3] / "examples/advanced/multi-gpu/lightning/client.py"
    spec = importlib.util.spec_from_file_location("lightning_ddp_example", example)
    client = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(client)
    return client


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("rounds", [1, 2])
def test_all_ranks_enter_first_round_and_stop_with_rank_zero(lightning_client, monkeypatch, rank, rounds):
    trainer = Mock(global_rank=rank)
    flare = Mock()
    flare.is_running.side_effect = [True] * rounds + [False] if rank == 0 else [False]
    flare.receive.return_value = None

    def broadcast(running, src):
        assert src == 0
        if rank == src or trainer.validate.call_count == 0:
            # Lightning passes the local value through until validation starts DDP.
            return running
        return trainer.validate.call_count < rounds

    trainer.strategy.broadcast.side_effect = broadcast
    monkeypatch.setattr(lightning_client, "Trainer", Mock(return_value=trainer))
    monkeypatch.setattr(lightning_client, "flare", flare)

    lightning_client.main()

    assert trainer.strategy.broadcast.call_count == rounds + 1
    for stage in (trainer.validate, trainer.fit, trainer.test, trainer.predict):
        assert stage.call_count == rounds
    assert flare.is_running.call_count == (rounds + 1 if rank == 0 else 0)
    assert flare.receive.call_count == (rounds if rank == 0 else 0)
