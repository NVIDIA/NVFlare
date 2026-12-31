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


from types import SimpleNamespace

import pytest
import torch

from nvflare.app_opt.lightning.evaluation import _find_metric_method, _loader_for_rank, _scalars
from nvflare.client.lightning import compute_metrics


class _Parent:
    @property
    def unrelated(self):
        raise AssertionError("Discovery must leave properties untouched")

    @compute_metrics
    def score(self, batch):
        return {"a": batch}


def test_scorer_discovery_uses_effective_methods_and_deduplicates_aliases():
    class Child(_Parent):
        alias = _Parent.score

    class Override(_Parent):
        def score(self, batch):
            raise AssertionError

    assert _find_metric_method(Child())(4) == {"a": 4}
    assert _find_metric_method(Override()) is None


def test_conventional_method_wins_even_with_multiple_decorated_methods():
    class Ambiguous(_Parent):
        @compute_metrics
        def other(self, batch):
            raise AssertionError

    class Conventional(Ambiguous):
        def compute_metrics(self, batch):
            return {"b": batch}

    assert _find_metric_method(Conventional())(5) == {"b": 5}
    with pytest.raises(ValueError, match="other, score"):
        _find_metric_method(Ambiguous())


@pytest.mark.parametrize("invalid", [None, 3, lambda self, x, y: None, property(lambda self: 1 / 0)])
def test_bad_convention_is_not_silently_skipped(invalid):
    class Model(_Parent):
        compute_metrics = invalid

    with pytest.raises(ValueError, match="compute_metrics"):
        _find_metric_method(Model())


@pytest.mark.parametrize("invalid", [None, {}, {"a": torch.ones(2)}, {"a": float("inf")}, {"a": "text"}, {1: 0.0}])
def test_only_named_finite_metric_scalars_are_accepted(invalid):
    with pytest.raises(ValueError, match="scalar"):
        _scalars(invalid)


@pytest.mark.parametrize("fails", [False, True])
def test_restore_custom_train_hooks_and_mixed_child_modes(fails):
    from pytorch_lightning import LightningModule, Trainer
    from torch.utils.data import DataLoader, TensorDataset

    from nvflare.app_opt.lightning.evaluation import GlobalEvaluator

    class Adapter(torch.nn.Linear):
        merged = False

        def train(self, mode=True):
            if mode == self.merged:
                with torch.no_grad():
                    self.weight.add_(-1 if mode else 1)
                self.merged = not mode
            return super().train(mode)

    class Net(LightningModule):
        def __init__(self):
            super().__init__()
            self.adapter = Adapter(1, 1, bias=False)
            self.frozen = torch.nn.Sequential(self.adapter).eval()
            self.adapter.train()
            torch.nn.init.zeros_(self.adapter.weight)

        def compute_metrics(self, batch):
            assert self.adapter.merged and not self.frozen.training
            if fails:
                raise RuntimeError("scoring failed")
            return {"score": self.adapter(batch[0]).mean()}

    model = Net()
    trainer = Trainer(accelerator="cpu", logger=False, enable_checkpointing=False)
    scorer = GlobalEvaluator.create(trainer, model, None, DataLoader(TensorDataset(torch.ones(1, 1))))
    if fails:
        with pytest.raises(RuntimeError, match="scoring failed"):
            scorer(trainer, model)
    else:
        assert scorer(trainer, model) == {"score": 1.0}
    assert model.training and model.adapter.training and not model.frozen.training
    assert not model.adapter.merged and model.adapter.weight.item() == 0.0


def test_ddp_scoring_preserves_loader_settings_and_only_shards_indices():
    from torch.utils.data import DataLoader

    # Inspect configuration and batch indices only. Iterating the loader would start workers.
    loader = DataLoader(
        range(7),
        batch_size=2,
        num_workers=2,
        worker_init_fn=torch.manual_seed,
        generator=torch.Generator().manual_seed(42),
        collate_fn=tuple,
        multiprocessing_context="spawn",
        prefetch_factor=3,
        persistent_workers=True,
        pin_memory=True,
        timeout=15,
    )
    rank = SimpleNamespace(world_size=2, global_rank=1)
    shard = _loader_for_rank(rank, loader, full_dataset=False)

    assert shard.dataset is loader.dataset
    assert list(shard.batch_sampler) == [[1, 3], [5]]
    assert list(loader.batch_sampler) == [[0, 1], [2, 3], [4, 5], [6]]
    assert shard.num_workers == 2 and shard.persistent_workers
    assert shard.worker_init_fn is loader.worker_init_fn
    assert shard.generator is loader.generator
    assert shard.collate_fn is loader.collate_fn
    assert shard.multiprocessing_context is loader.multiprocessing_context
    assert shard.prefetch_factor == 3 and shard.pin_memory and shard.timeout == 15


@pytest.mark.parametrize("random,drop_last", [(False, False), (True, False), (False, True)])
def test_ddp_checks_effective_batch_sampler_options(random, drop_last):
    from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

    data = range(7)
    sampler = RandomSampler(data) if random else SequentialSampler(data)
    loader = DataLoader(data, batch_sampler=BatchSampler(sampler, batch_size=2, drop_last=drop_last))
    rank = SimpleNamespace(world_size=2, global_rank=0)

    if random or drop_last:
        with pytest.raises(ValueError, match="sequential.*without drop_last"):
            _loader_for_rank(rank, loader, full_dataset=False)
    else:
        shard = _loader_for_rank(rank, loader, full_dataset=False)
        assert list(shard.batch_sampler) == [[0, 2], [4, 6]]
        assert list(loader.batch_sampler) == [[0, 1], [2, 3], [4, 5], [6]]


def test_ddp_full_dataset_evaluator_accepts_variable_batches_without_repartitioning():
    from torch.utils.data import BatchSampler, DataLoader, SequentialSampler

    class VariableBatches(BatchSampler):
        def __iter__(self):
            yield [0]
            yield [1, 2]
            yield [3, 4]

    data = range(5)
    loader = DataLoader(data, batch_sampler=VariableBatches(SequentialSampler(data), 2, drop_last=False))
    rank = SimpleNamespace(world_size=2, global_rank=0)
    full = _loader_for_rank(rank, loader, full_dataset=True)
    assert [batch.tolist() for batch in full] == [[0], [1, 2], [3, 4]]
    with pytest.raises(ValueError, match="sequential"):
        _loader_for_rank(rank, loader, full_dataset=False)


@pytest.mark.parametrize("sharded", [False, True])
def test_ddp_full_dataset_evaluator_rejects_incomplete_batches(sharded):
    from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, SequentialSampler

    data = range(5)
    sampler = DistributedSampler(data, num_replicas=2, rank=0) if sharded else SequentialSampler(data)
    loader = DataLoader(data, batch_sampler=BatchSampler(sampler, 2, drop_last=not sharded))
    with pytest.raises(ValueError, match="unsharded.*without drop_last"):
        _loader_for_rank(SimpleNamespace(world_size=2, global_rank=0), loader, full_dataset=True)
