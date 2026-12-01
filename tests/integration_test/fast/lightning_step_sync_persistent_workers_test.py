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

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")

import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset, TensorDataset

from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_opt.lightning.api import patch as lightning_patch
from nvflare.client.config import ConfigKey


class _FakeFlare:
    def __init__(self, tasks):
        self._tasks = list(tasks)
        self._current = None

    def receive(self, *args, **kwargs):
        if self._current is None:
            if not self._tasks:
                return None
            self._current = self._tasks.pop(0)
        return self._current[1]

    def is_train(self):
        return self._current is not None and self._current[0] == "train"

    def is_evaluate(self):
        return self._current is not None and self._current[0] == "evaluate"

    def is_submit_model(self):
        return self._current is not None and self._current[0] == "submit_model"

    def send(self, model, clear_cache=True):
        if clear_cache:
            self.clear()

    def clear(self):
        self._current = None


class _StochasticValDataset(Dataset):
    def __init__(self, num_samples=8):
        self.inputs = torch.arange(num_samples, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
        self.labels = torch.arange(num_samples) % 2

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        noise = torch.randn(2)
        return self.inputs[idx] + noise, self.labels[idx]


class _Net(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(2, 2)

    def training_step(self, batch, batch_idx):
        inputs, labels = batch
        return F.cross_entropy(self.fc(inputs), labels)

    def validation_step(self, batch, batch_idx):
        inputs, labels = batch
        loss = F.cross_entropy(self.fc(inputs), labels)
        self.log("val_loss", loss, on_epoch=True, batch_size=inputs.shape[0])
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)


def _run_fit(tmp_path, train_with_evaluation):
    pl.seed_everything(0, workers=True)
    net = _Net()
    weights = {k: v.detach().clone() for k, v in net.state_dict().items()}
    tasks = [("train", FLModel(params=weights, current_round=r, meta={})) for r in range(3)]
    fake = _FakeFlare(tasks)
    logger = CSVLogger(tmp_path / "logs")
    checkpoint = ModelCheckpoint(monitor="val_loss", dirpath=tmp_path / "ckpt", save_top_k=1)

    train_inputs = torch.arange(8, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
    train_loader = DataLoader(TensorDataset(train_inputs, torch.arange(8) % 2), batch_size=1, shuffle=False)
    val_loader = DataLoader(
        _StochasticValDataset(num_samples=8),
        batch_size=2,
        shuffle=False,
        num_workers=1,
        persistent_workers=True,
    )

    api = "nvflare.app_opt.lightning.api"
    config = {ConfigKey.TASK_EXCHANGE: {ConfigKey.TRAIN_WITH_EVAL: train_with_evaluation}}
    with ExitStack() as stack:
        stack.enter_context(patch(f"{api}.init"))
        stack.enter_context(patch(f"{api}.get_config", return_value=config))
        for name in ("receive", "is_train", "is_evaluate", "is_submit_model", "send", "clear"):
            stack.enter_context(patch(f"{api}.{name}", new=getattr(fake, name)))

        trainer = pl.Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=2,
            val_check_interval=3,
            logger=logger,
            log_every_n_steps=1,
            enable_checkpointing=True,
            enable_progress_bar=False,
            enable_model_summary=False,
            num_sanity_val_steps=0,
            callbacks=[checkpoint],
        )
        lightning_patch(trainer, sync_every_n_steps=2)
        trainer.fit(net, train_dataloaders=train_loader, val_dataloaders=val_loader)

    return dict(
        logged=Path(logger.log_dir, "metrics.csv").read_text(),
        best_score=float(checkpoint.best_model_score),
        best_k=sorted(float(v) for v in checkpoint.best_k_models.values()),
    )


def test_step_sync_global_eval_isolates_persistent_val_workers(tmp_path):
    without = _run_fit(tmp_path / "without", train_with_evaluation=False)
    with_eval = _run_fit(tmp_path / "with", train_with_evaluation=True)
    assert with_eval == without
