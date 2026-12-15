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

import gc
import weakref
from types import SimpleNamespace

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from nvflare.app_opt.lightning.callbacks import RestoreState


class _AdamWLightningModule(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        return F.cross_entropy(self.fc(inputs), labels)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=0.05)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        return [optimizer], [scheduler]


class _FakeStrategy:
    def __init__(self, optimizers):
        self.optimizers = optimizers

    def load_optimizer_state_dict(self, checkpoint):
        for optimizer, opt_state in zip(self.optimizers, checkpoint["optimizer_states"]):
            optimizer.load_state_dict(opt_state)


class _FakeScaler:
    def __init__(self, scale=65536.0):
        self._state = {"scale": scale, "growth_factor": 2.0}

    def state_dict(self):
        return dict(self._state)

    def load_state_dict(self, state_dict):
        self._state = dict(state_dict)


def _step_adamw(param, lr=0.05, with_scheduler=False):
    optimizer = torch.optim.AdamW([param], lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5) if with_scheduler else None
    loss = (param**2).sum()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if scheduler is not None:
        scheduler.step()
        return optimizer, scheduler
    return optimizer


def _make_dataloader():
    x = torch.randn(8, 4)
    y = torch.randint(0, 2, (8,))
    return DataLoader(TensorDataset(x, y), batch_size=4)


def _make_trainer(callback):
    return pl.Trainer(
        accelerator="cpu",
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[callback],
    )


def test_restore_state_restores_and_clears_saved_snapshots():
    param = nn.Parameter(torch.ones(4, 4))
    opt_round1, sched_round1 = _step_adamw(param, with_scheduler=True)
    expected_exp_avg = opt_round1.state[param]["exp_avg"].detach().clone()
    scaler_round1 = _FakeScaler(scale=1024.0)
    expected_last_epoch = sched_round1.last_epoch

    trainer_round1 = SimpleNamespace(
        optimizers=[opt_round1],
        strategy=_FakeStrategy([opt_round1]),
        scaler=scaler_round1,
        lr_scheduler_configs=[SimpleNamespace(scheduler=sched_round1)],
    )

    cb = RestoreState()
    cb.on_fit_end(trainer_round1, None)

    saved_tensor_ref = weakref.ref(cb.optimizer_states[0]["state"][0]["exp_avg"])

    fresh_param = nn.Parameter(torch.ones(4, 4))
    opt_round2 = torch.optim.AdamW([fresh_param], lr=0.05)
    scaler_round2 = _FakeScaler(scale=65536.0)
    sched_round2 = torch.optim.lr_scheduler.StepLR(opt_round2, step_size=1, gamma=0.5)
    trainer_round2 = SimpleNamespace(
        optimizers=[opt_round2],
        strategy=_FakeStrategy([opt_round2]),
        scaler=scaler_round2,
        lr_scheduler_configs=[SimpleNamespace(scheduler=sched_round2)],
    )

    cb.on_fit_start(trainer_round2, None)
    gc.collect()

    assert torch.allclose(opt_round2.state[fresh_param]["exp_avg"], expected_exp_avg)
    assert scaler_round2.state_dict()["scale"] == 1024.0
    assert sched_round2.last_epoch == expected_last_epoch

    assert cb.optimizer_states == []
    assert cb.scaler_states == []
    assert cb.lr_scheduler_states == []

    del opt_round2, sched_round2, trainer_round2
    gc.collect()
    assert saved_tensor_ref() is None, "saved optimizer state tensor must not remain referenced on RestoreState"


def test_restore_state_multi_round_lightning_trainer():
    dataloader = _make_dataloader()
    cb = RestoreState()

    model_r1 = _AdamWLightningModule()
    trainer_r1 = _make_trainer(cb)
    trainer_r1.fit(model_r1, dataloader)

    r1_opt_state = trainer_r1.optimizers[0].state_dict()
    r1_lr = trainer_r1.lr_scheduler_configs[0].scheduler.get_last_lr()
    assert len(cb.optimizer_states) == 1
    assert len(cb.lr_scheduler_states) == 1

    model_r2 = _AdamWLightningModule()
    model_r2.load_state_dict(model_r1.state_dict())
    trainer_r2 = _make_trainer(cb)

    restored_steps_at_start = []

    class _InspectAtTrainStart(pl.Callback):
        def on_train_start(self, trainer, pl_module):
            opt_state = trainer.optimizers[0].state_dict()
            first_param_state = next(iter(opt_state["state"].values()))
            restored_steps_at_start.append(first_param_state["step"].item())
            assert cb.optimizer_states == []
            assert cb.scaler_states == []
            assert cb.lr_scheduler_states == []
            assert trainer.lr_scheduler_configs[0].scheduler.get_last_lr() == r1_lr

    trainer_r2.callbacks.append(_InspectAtTrainStart())
    trainer_r2.fit(model_r2, dataloader)

    r1_first_step = next(iter(r1_opt_state["state"].values()))["step"].item()
    assert restored_steps_at_start == [r1_first_step]

    r2_opt_state = trainer_r2.optimizers[0].state_dict()
    r2_first_step = next(iter(r2_opt_state["state"].values()))["step"].item()
    assert r2_first_step == r1_first_step * 2

    model_r3 = _AdamWLightningModule()
    model_r3.load_state_dict(model_r2.state_dict())
    trainer_r3 = _make_trainer(cb)
    trainer_r3.fit(model_r3, dataloader)

    r3_first_step = next(iter(trainer_r3.optimizers[0].state_dict()["state"].values()))["step"].item()
    assert r3_first_step == r1_first_step * 3


def test_restore_state_edge_cases():
    cb = RestoreState()
    param = nn.Parameter(torch.ones(2, 2))
    opt = _step_adamw(param)
    empty_trainer = SimpleNamespace(
        optimizers=[opt],
        strategy=_FakeStrategy([opt]),
        scaler=None,
        lr_scheduler_configs=[],
    )

    cb.on_fit_start(empty_trainer, None)
    assert cb.optimizer_states == []
    assert cb.scaler_states == []
    assert cb.lr_scheduler_states == []

    cb.on_fit_end(empty_trainer, None)
    assert len(cb.optimizer_states) == 1
    assert cb.scaler_states == []
    assert cb.lr_scheduler_states == []

    cb.on_fit_start(empty_trainer, None)
    assert cb.optimizer_states == []
    assert cb.scaler_states == []
    assert cb.lr_scheduler_states == []


def test_restore_state_on_fit_end_back_to_back_releases_previous_snapshot():
    param = nn.Parameter(torch.ones(4, 4))
    opt = _step_adamw(param)
    scaler = _FakeScaler(scale=512.0)
    trainer_with_scaler = SimpleNamespace(
        optimizers=[opt],
        strategy=_FakeStrategy([opt]),
        scaler=scaler,
        lr_scheduler_configs=[],
    )

    cb = RestoreState()
    cb.on_fit_end(trainer_with_scaler, None)
    first_snapshot_ref = weakref.ref(cb.optimizer_states[0]["state"][0]["exp_avg"])

    released_before_copy = []
    orig_state_dict = opt.state_dict

    def checked_state_dict():
        gc.collect()
        released_before_copy.append(first_snapshot_ref() is None)
        return orig_state_dict()

    opt.state_dict = checked_state_dict

    trainer_without_scaler = SimpleNamespace(
        optimizers=[opt],
        strategy=_FakeStrategy([opt]),
        scaler=None,
        lr_scheduler_configs=[],
    )
    cb.on_fit_end(trainer_without_scaler, None)
    gc.collect()

    assert released_before_copy == [True]
    assert first_snapshot_ref() is None
    assert cb.scaler_states == []
