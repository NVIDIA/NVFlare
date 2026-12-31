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

import os
import queue
import socket
from contextlib import ExitStack
from datetime import timedelta
from unittest.mock import patch

import pytest

from tests.timing_utils import stop_processes

torch = pytest.importorskip("torch")
pl = pytest.importorskip("pytorch_lightning")

gloo_available = torch.distributed.is_available() and torch.distributed.is_gloo_available()
nccl_available = torch.distributed.is_available() and torch.distributed.is_nccl_available()
two_gpus = torch.cuda.is_available() and torch.cuda.device_count() >= 2
running_under_xdist = bool(os.environ.get("PYTEST_XDIST_WORKER"))


pytestmark = pytest.mark.skipif(
    running_under_xdist, reason="nested torch.multiprocessing DDP tests are unstable under xdist"
)
ddp_accelerators = pytest.mark.parametrize(
    "accelerator",
    [
        pytest.param("cpu", marks=pytest.mark.skipif(not gloo_available, reason="torch.distributed gloo is required")),
        pytest.param(
            "gpu",
            marks=pytest.mark.skipif(not (nccl_available and two_gpus), reason="NCCL and two GPUs are required"),
        ),
    ],
)


class _FakeFlare:
    def __init__(self, tasks, rank):
        self._rank = rank
        self._tasks = list(tasks)
        self._current = None
        self.events = []
        self.sent_steps = []
        self.scores = []

    def receive(self, *args, **kwargs):
        if self._current is None:
            if not self._tasks:
                self.events.append("receive:none")
                return None
            self._current = self._tasks.pop(0)
        self.events.append("receive")
        return self._current[1]

    def is_running(self):
        return self.receive() is not None

    def _task(self):
        if self._rank != 0:
            raise RuntimeError("only rank 0 can call is_train/is_evaluate/is_submit_model!")
        return self._current[0] if self._current is not None else None

    def is_train(self):
        return self._task() == "train"

    def is_evaluate(self):
        return self._task() == "evaluate"

    def is_submit_model(self):
        return self._task() == "submit_model"

    def send(self, model, clear_cache=True):
        from nvflare.app_common.abstract.fl_model import MetaKey

        if model.metrics is not None:
            self.scores.append(model.metrics["score"])
        self.sent_steps.append(
            model.meta.get(MetaKey.NUM_STEPS_CURRENT_ROUND) if model.params is not None else "metrics"
        )
        self.events.append("send")
        if clear_cache:
            self.clear()

    def clear(self):
        self._current = None


def _init_validation_worker(worker_id):
    # The worker must see the original dataset. Prepare inputs 1..5 instead of 0..4.
    dataset = torch.utils.data.get_worker_info().dataset
    inputs, labels = dataset.tensors
    dataset.tensors = (inputs + 1, labels)


def _worker(rank, port, result_queue, accelerator, num_samples, scenario):
    import torch.nn.functional as F
    from pytorch_lightning.plugins.environments import LightningEnvironment
    from pytorch_lightning.strategies import DDPStrategy
    from torch.utils.data import DataLoader, TensorDataset
    from torchmetrics import Accuracy

    from nvflare.app_common.abstract.fl_model import FLModel
    from nvflare.app_opt.lightning import api as lightning_api
    from nvflare.app_opt.lightning.api import patch as lightning_patch
    from nvflare.client.config import ConfigKey

    class Net(pl.LightningModule):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(2, 2)
            self.accuracy = Accuracy(task="multiclass", num_classes=2)
            self.register_buffer("counter", torch.tensor(-1))
            self.seen = []
            self.validated = 0

        def training_step(self, batch, batch_idx):
            self.seen.append((self.fc.weight.device.type, float(self.fc.weight.detach()[0, 0]), self.counter.item()))
            inputs, labels = batch
            outputs = self.fc(inputs)
            self.accuracy.update(outputs.detach(), labels)
            return F.cross_entropy(outputs, labels)

        def validation_step(self, batch, batch_idx):
            assert self.fc.weight.device.type == ("cuda" if accelerator == "gpu" else "cpu")
            inputs, labels = batch
            self.log("val_loss", F.cross_entropy(self.fc(inputs), labels), sync_dist=True)
            self.log("score", self.fc.weight[0, 0] + rank, sync_dist=True)

        def on_validation_end(self):
            self.validated += 1
            if scenario == "peer_error" and rank == 1 and self.trainer.state.fn == "validate":
                raise RuntimeError("rank 1 validation failed")

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    class ScoreNet(Net):
        validation_step = pl.LightningModule.validation_step

        def compute_metrics(self, batch):
            if scenario == "score_error" and rank == 1:
                raise RuntimeError("peer metric failed")
            inputs, _ = batch
            assert not self.training and inputs.device == self.fc.weight.device
            return {"score": self.fc.weight[0, 0] + inputs[:, 0].square().mean()}

    class FilterOnPeer(pl.Callback):
        def on_fl_receive(self, trainer, pl_module, fl_model):
            if fl_model.current_round == 1:
                if scenario == "filter_peer":
                    fl_model.params.clear()
                else:
                    del fl_model.params["fc.bias"]

    class FailBeforeSend(pl.Callback):
        def on_fl_before_send(self, trainer, pl_module, fl_model):
            if rank == 1 and trainer.state.fn == "validate":
                raise RuntimeError("rank 1 send hook failed")

    fake = None
    try:
        os.environ.update(
            MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), WORLD_SIZE="2", NODE_RANK="0", LOCAL_RANK=str(rank)
        )
        weights = [
            {"fc.weight": torch.full((2, 2), float(r)), "fc.bias": torch.zeros(2), "counter": torch.tensor(10 + r)}
            for r in range(3)
        ]
        tasks = [("train", FLModel(params=weights[r], current_round=r)) for r in range(2)]
        tasks += [("evaluate", FLModel(params=weights[2])), ("submit_model", FLModel(params={}))]
        if scenario == "shutdown":
            tasks = tasks[:2]
        elif scenario == "explicit_evaluator":
            tasks = tasks[2:3]
        elif scenario != "manual":
            tasks.insert(2, ("evaluate", FLModel(params=weights[1])))
        fake = _FakeFlare(tasks if rank == 0 else [], rank)
        api = lightning_api.__name__
        with ExitStack() as stack:
            stack.enter_context(patch(f"{api}.init"))
            context = stack.enter_context(patch("nvflare.client.api.get_context")).return_value
            context.api.should_clear_cuda_cache_on_send.side_effect = lambda: len(fake.sent_steps) == 1
            cleanups = []
            cleanup = stack.enter_context(patch("nvflare.fuel.utils.memory_utils.cleanup_memory"))
            cleanup.side_effect = lambda cuda_empty_cache: cleanups.append((trainer.global_step, cuda_empty_cache))
            stack.enter_context(patch(f"{api}.get_config", return_value={}))
            # In attach mode only rank 0 receives the recipe settings through SESSION_OPEN.
            if rank == 0 and scenario not in ("manual", "explicit_evaluator"):
                lightning_api.get_config.return_value[ConfigKey.TASK_EXCHANGE] = {ConfigKey.AUTO_VALIDATE: True}
            for name in ("receive", "is_train", "is_evaluate", "is_submit_model", "send", "clear"):
                stack.enter_context(patch(f"{api}.{name}", new=getattr(fake, name)))

            inputs = torch.arange(num_samples, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
            eval_loader = None
            if scenario == "score_workers":
                eval_loader = DataLoader(
                    TensorDataset(inputs[:5], torch.arange(5)),
                    batch_size=2,
                    num_workers=1,
                    worker_init_fn=_init_validation_worker,
                    persistent_workers=True,
                    multiprocessing_context="spawn",
                )
            elif scenario == "score_sampler":
                from torch.utils.data import BatchSampler, SequentialSampler

                data = TensorDataset(inputs[:5], torch.arange(5))
                eval_loader = DataLoader(data, batch_sampler=BatchSampler(SequentialSampler(data), 2, drop_last=False))

            backend = "nccl" if accelerator == "gpu" else "gloo"
            callbacks = [FailBeforeSend()] if scenario == "hook_error" else []
            if scenario in ("filter_peer", "partial_peer") and rank == 1:
                callbacks.append(FilterOnPeer())
            trainer = pl.Trainer(
                accelerator=accelerator,
                devices=2,
                strategy=DDPStrategy(process_group_backend=backend, timeout=timedelta(seconds=60)),
                plugins=[LightningEnvironment()],
                callbacks=callbacks,
                max_epochs=1,
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                val_check_interval=2,
            )
            # Observe the actual object collective, including validation after fit. Never retain its tensors.
            object_broadcast = torch.distributed.broadcast_object_list
            serialized_weights = []

            def record_objects(objects, *args, **kwargs):
                result = object_broadcast(objects, *args, **kwargs)
                for obj in objects:
                    for item in obj if isinstance(obj, tuple) else (obj,):
                        if isinstance(item, FLModel) and item.params:
                            serialized_weights.append(item.current_round)
                return result

            stack.enter_context(patch.object(torch.distributed, "broadcast_object_list", record_objects))
            loader = DataLoader(TensorDataset(inputs, torch.arange(num_samples) % 2), batch_size=1, shuffle=False)
            validation = loader
            net = ScoreNet() if eval_loader is not None else Net()
            if scenario in ("score", "score_error", "missing_scorer", "filter_peer", "partial_peer"):
                if scenario != "missing_scorer" or rank == 0:
                    net = ScoreNet()
                validation = DataLoader(TensorDataset(inputs[:5], torch.arange(5)), batch_size=2)
            if scenario == "no_data" and rank == 1:
                # Only the peer lacks validation. Both ranks must stop before the first receive.
                trainer.limit_val_batches = 0
            if scenario == "explicit_evaluator":

                def evaluate(model, batches):
                    assert rank == 0
                    samples = torch.cat([x[:, 0] for x, _ in batches])
                    assert samples.tolist() == list(range(5))
                    return {"score": samples.sum()}

                lightning_patch(trainer, evaluator=evaluate)
                validation = DataLoader(TensorDataset(inputs[:5], torch.arange(5) % 2), batch_size=2)
                trainer.validate(net, dataloaders=validation, verbose=False)
            else:
                lightning_patch(trainer, sync_every_n_steps=2, eval_dataloader=eval_loader)
                trainer.fit(net, train_dataloaders=loader, val_dataloaders=validation)
            while scenario == "manual":
                evaluate = trainer.global_rank == 0 and fake.is_running() and fake.is_evaluate()
                if not trainer.strategy.broadcast(evaluate, src=0):
                    break
                trainer.validate(net, dataloaders=loader)
            module = trainer.lightning_module
        result_queue.put(
            {
                "rank": rank,
                "ok": True,
                "global_step": trainer.global_step,
                "sent_steps": fake.sent_steps,
                "events": fake.events,
                "seen": module.seen,
                "serialized_weights": serialized_weights,
                "peer_cleanups": cleanups,
                "final_counter": net.counter.item(),
                "validated": net.validated,
                "scores": fake.scores,
                "pending_task": fake._current[0] if fake._current else None,
            }
        )
    except Exception as e:
        result_queue.put(
            {
                "rank": rank,
                "ok": False,
                "error": repr(e),
                "sent_steps": fake.sent_steps if fake else [],
                "events": fake.events if fake else [],
            }
        )


def _run_ranks(accelerator, num_samples, scenario):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    ctx = torch.multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    procs = [
        ctx.Process(target=_worker, args=(rank, port, result_queue, accelerator, num_samples, scenario))
        for rank in range(2)
    ]
    try:
        for proc in procs:
            proc.start()
    finally:
        stop_processes(*procs, timeout=60)
    assert all(proc.exitcode == 0 for proc in procs)

    try:
        results = [result_queue.get(timeout=5) for _ in procs]
    except queue.Empty:
        pytest.fail("timed out waiting for a DDP step-sync worker result")
    return sorted(results, key=lambda result: result["rank"])


@pytest.mark.skipif(not gloo_available, reason="torch.distributed gloo is required")
def test_explicit_ddp_evaluator_receives_full_loader_before_lightning_pads_it():
    rank0, rank1 = _run_ranks("cpu", 5, "explicit_evaluator")
    assert rank0["ok"] and rank1["ok"], (rank0, rank1)
    assert rank0["validated"] == rank1["validated"] == 1
    assert rank0["sent_steps"] == ["metrics"]
    assert rank0["scores"] == [10.0]
    assert rank1["events"] == []


@ddp_accelerators
@pytest.mark.parametrize("num_samples", [8, 12], ids=["sync-at-epoch-end", "sync-mid-epoch"])
def test_step_sync_under_ddp_pauses_all_ranks_together_and_only_rank_zero_exchanges(accelerator, num_samples):
    rank0, rank1 = _run_ranks(accelerator, num_samples, "manual")
    assert rank0["ok"] and rank1["ok"], (rank0, rank1)

    assert rank0["global_step"] == rank1["global_step"] == 4
    assert rank0["sent_steps"] == [2, 2, "metrics"]
    assert rank0["validated"] == rank1["validated"] == 3
    assert rank0["pending_task"] == "submit_model"
    assert rank1["events"] == []
    assert rank0["seen"] == rank1["seen"]
    assert len(rank0["seen"]) == 4
    assert rank0["serialized_weights"] == rank1["serialized_weights"] == []
    assert rank0["peer_cleanups"] == []  # send() owns rank zero's cleanup.
    assert rank1["peer_cleanups"] == [(4, True)]
    assert rank0["final_counter"] == rank1["final_counter"] == 12
    assert [counter for _, _, counter in rank0["seen"]] == [10, 10, 11, 11]
    assert {device for device, _, _ in rank0["seen"]} == {"cuda" if accelerator == "gpu" else "cpu"}
    assert [rank0["seen"][0][1], rank0["seen"][2][1]] == [0.0, 1.0]


@ddp_accelerators
@pytest.mark.parametrize("scenario", ["evaluate", "shutdown", "no_data", "peer_error", "hook_error"])
def test_post_fit_evaluation_under_ddp(accelerator, scenario):
    rank0, rank1 = _run_ranks(accelerator, 12, scenario)
    assert rank1["sent_steps"] == []
    if scenario in ("no_data", "peer_error", "hook_error"):
        assert not rank0["ok"] and not rank1["ok"], (rank0, rank1)
        if scenario == "no_data":
            assert rank0["events"] == rank1["events"] == []
            assert "limit_val_batches" in rank0["error"] and "limit_val_batches" in rank1["error"]
        else:
            assert rank0["sent_steps"] == [2, 2]
            assert "another rank" in rank0["error"]
            expected = "rank 1 validation failed" if scenario == "peer_error" else "rank 1 send hook failed"
            assert expected in rank1["error"]
        return

    assert rank0["ok"] and rank1["ok"], (rank0, rank1)
    assert rank0["global_step"] == rank1["global_step"] == 4
    assert rank1["events"] == []
    if scenario == "shutdown":
        assert rank0["sent_steps"] == [2, 2]
        assert rank0["events"].count("receive:none") == 1
    else:
        assert rank0["sent_steps"] == [2, 2, "metrics", "metrics"]
        assert rank0["scores"] == [1.5, 2.5]  # Each model's weight plus the mean rank.
        assert rank0["validated"] == rank1["validated"] == 4
        assert rank0["pending_task"] == "submit_model"


@pytest.mark.skipif(not gloo_available, reason="torch.distributed gloo is required")
@pytest.mark.parametrize(
    "scenario",
    ["score", "score_workers", "score_sampler", "score_error", "missing_scorer", "filter_peer", "partial_peer"],
)
def test_step_sync_global_scoring_on_uneven_shards(scenario):
    rank0, rank1 = _run_ranks("cpu", 12, scenario)
    assert rank1["events"] == []
    if scenario in ("score", "score_workers", "score_sampler"):
        assert rank0["ok"] and rank1["ok"], (rank0, rank1)
        # No padded sample. Both incoming and standalone scores use all five examples exactly once.
        mean_square = 11.0 if scenario == "score_workers" else 6.0
        assert rank0["scores"] == [mean_square + weight for weight in (0, 1, 1, 2)]
        assert rank0["sent_steps"] == [2, 2, "metrics", "metrics"]
        assert rank0["pending_task"] == "submit_model"
        assert rank0["global_step"] == rank1["global_step"] == 4
        assert rank0["validated"] == rank1["validated"] == 0
    else:
        assert not rank0["ok"] and not rank1["ok"], (rank0, rank1)
        if scenario in ("filter_peer", "partial_peer"):
            assert rank0["sent_steps"] == [2]
            cause = "on_fl_receive" if scenario == "filter_peer" else "fc.bias"
            assert "another rank" in rank0["error"] and cause in rank1["error"]
            return
        assert rank0["sent_steps"] == []
        if scenario == "missing_scorer":
            assert "same scorer" in rank0["error"] and "same scorer" in rank1["error"]
            assert rank0["events"] == []
        else:
            assert "another rank" in rank0["error"] and "peer metric failed" in rank1["error"]
