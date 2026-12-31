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

"""Score incoming global models independently of Lightning's local validation loop."""

import inspect
import math
import random
from collections.abc import Sized
from contextlib import contextmanager
from numbers import Real

import numpy as np
import torch
from lightning_fabric.utilities.apply_func import move_data_to_device
from pytorch_lightning.utilities.data import extract_batch_size
from pytorch_lightning.utilities.model_helpers import is_overridden
from torch.utils.data import BatchSampler, DataLoader, SequentialSampler


def compute_metrics(method):
    """Mark a LightningModule method returning a dictionary of scalar batch means.

    A method named compute_metrics(self, batch) needs no decorator and takes precedence.
    """
    method._nvflare_compute_metrics = True
    return method


def _check_signature(fn, name, *args):
    try:
        inspect.signature(fn).bind(*args)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected callable {name}") from exc


def _find_metric_method(module):
    # Inspect descriptors without evaluating unrelated properties. An override hides
    # the base implementation, and aliases of the same method count only once.
    missing = object()
    conventional = inspect.getattr_static(module, "compute_metrics", missing)
    if conventional is not missing:
        if isinstance(conventional, property):
            raise ValueError("Expected callable compute_metrics(batch)")
        name = "compute_metrics"
    else:
        methods = {}
        for cls in reversed(type(module).__mro__):
            methods.update(vars(cls))
        marked = {}
        for name, method in methods.items():
            if isinstance(method, (staticmethod, classmethod)):
                method = method.__func__
            if inspect.isfunction(method) and getattr(method, "_nvflare_compute_metrics", False):
                marked.setdefault(method, name)
        if not marked:
            return None
        if len(marked) > 1:
            raise ValueError(f"Multiple @flare.compute_metrics methods: {', '.join(sorted(marked.values()))}")
        name = next(iter(marked.values()))
    fn = getattr(module, name)
    _check_signature(fn, f"{name}(batch)", None)
    return fn


@contextmanager
def evaluation_stage(trainer, name):
    """Keep peers from advancing to the next collective when one rank reports an error."""
    error = None
    try:
        yield
    except Exception as exc:
        error = exc
    success = trainer.strategy.reduce_boolean_decision(error is None)
    if error is not None:
        raise error
    if not success:
        raise RuntimeError(f"NVFlare evaluation task failed on another rank during {name}")


@contextmanager
def _isolated_rng(device, loader=None):
    # Preserve the current device only. Initializing every CUDA device on every
    # rank would defeat the memory savings of in-place model distribution.
    devices = [] if device.type == "cpu" else [device]
    generators = {
        g
        for g in (getattr(loader, "generator", None), getattr(getattr(loader, "sampler", None), "generator", None))
        if isinstance(g, torch.Generator)
    }
    states = {g: g.get_state() for g in generators}
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices, device_type=device.type if devices else "cuda"):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for generator, state in states.items():
            generator.set_state(state)


@contextmanager
def _evaluation_mode(module):
    # Visit shared children after each parent that can recursively change their mode.
    modes = [(child, child.training) for _, child in module.named_modules(remove_duplicate=False)]
    try:
        module.eval()
        yield
    finally:
        # Some adapters merge weights in eval() and unmerge in train(). Restore
        # parents first, then reapply any child-specific modes they changed.
        for child, training in modes:
            if child.training != training:
                child.train(training)


def _scalars(metrics):
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("Global evaluation must return a nonempty dictionary of scalar metrics")
    result = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            value = value.item()
        if not isinstance(key, str) or not key or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"Expected a named finite scalar for global metric {key!r}")
        result[key] = float(value)
    return result


def _loader_for_rank(trainer, loader, full_dataset):
    if not isinstance(loader, DataLoader):
        raise ValueError("Global evaluation requires one validation DataLoader")
    if isinstance(loader.dataset, Sized) and len(loader) == 0:
        raise ValueError("Global evaluation received no validation samples")
    if trainer.world_size == 1:
        return loader
    if (
        not isinstance(loader.sampler, SequentialSampler)
        or type(loader.batch_sampler) is not BatchSampler
        or loader.drop_last
    ):
        raise ValueError(
            "DDP global evaluation requires an unsharded sequential validation DataLoader without drop_last"
        )
    if full_dataset:
        return loader
    # DistributedSampler pads uneven datasets. Assign each example exactly once
    # and permit empty shards when the dataset is smaller than the world size.
    indices = range(trainer.global_rank, len(loader.dataset), trainer.world_size)
    # Shard the sampler so worker_init_fn still sees the original dataset. Forward
    # the installed PyTorch version's loader options, including worker and RNG settings.
    options = {
        name: getattr(loader, name)
        for name in inspect.signature(DataLoader).parameters
        if name not in ("dataset", "sampler", "batch_sampler", "shuffle") and hasattr(loader, name)
    }
    return DataLoader(loader.dataset, sampler=indices, **options)


class _DeviceBatches:
    """Expose validation batches on the replica's device without training augmentation hooks."""

    def __init__(self, loader, precision, device):
        self.loader = loader
        self.precision = precision
        self.device = device
        self.seen = False

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            self.seen = True
            yield move_data_to_device(self.precision.convert_input(batch), self.device)


class GlobalEvaluator:
    """One scoring path for training inputs and subsequent evaluation requests."""

    def __init__(self, fn, loader, full_dataset):
        self.fn = fn
        self.loader = loader
        self.full_dataset = full_dataset

    @classmethod
    def create(cls, trainer, module, evaluator, loader):
        with evaluation_stage(trainer, "configuring global evaluation"):
            if evaluator is not None:
                _check_signature(evaluator, "evaluator(model, dataloader)", module, None)
                fn = evaluator
                kind = ("dataset", getattr(evaluator, "__name__", type(evaluator).__name__))
            else:
                fn = _find_metric_method(module)
                kind = ("batch", getattr(fn, "__name__", "compute_metrics")) if fn is not None else None
            if fn is not None:
                if loader is None:
                    source = trainer.datamodule if trainer.datamodule is not None else module
                    if not is_overridden("val_dataloader", source):
                        raise ValueError(
                            "Global evaluation needs validation data. Provide val_dataloader() or eval_dataloader."
                        )
                    with _isolated_rng(module.device):
                        loader = source.val_dataloader()
                loader = _loader_for_rank(trainer, loader, evaluator is not None)
        expected = trainer.strategy.broadcast(kind, src=0)
        if not trainer.strategy.reduce_boolean_decision(kind == expected):
            raise ValueError("Global evaluation must use the same scorer on every rank")
        return cls(fn, loader, evaluator is not None) if fn is not None else None

    def __call__(self, trainer, module):
        with (
            evaluation_stage(trainer, "scoring the global model"),
            _isolated_rng(module.device, self.loader),
            torch.no_grad(),
            _evaluation_mode(module),
            trainer.precision_plugin.val_step_context(),
        ):
            batches = _DeviceBatches(self.loader, trainer.precision_plugin, module.device)
            if self.full_dataset:
                # Non-additive metrics (e.g. AUROC) need all predictions.
                scores = None
                if trainer.global_rank == 0:
                    scores = _scalars(self.fn(module, batches))
                    if not batches.seen:
                        raise ValueError("The evaluator must consume validation batches")
            else:
                count, totals = self._batch_sums(batches)
        if self.full_dataset:
            return trainer.strategy.broadcast(scores, src=0)

        # Only exchange scalars, after every rank has finished its local batches.
        parts = [(count, totals)]
        if trainer.world_size > 1:
            parts = [None] * trainer.world_size
            torch.distributed.all_gather_object(parts, (count, totals))
        samples = sum(n for n, _ in parts)
        if not samples:
            raise ValueError("Global evaluation received no validation samples")
        values = [v for n, v in parts if n]
        if any(v.keys() != values[0].keys() for v in values):
            raise ValueError("Global metric names differ across ranks")
        return {key: sum(v[key] for v in values) / samples for key in values[0]}

    def _batch_sums(self, batches):
        count = 0
        totals = {}
        for batch in batches:
            size = extract_batch_size(batch)
            metrics = _scalars(self.fn(batch))
            if totals and totals.keys() != metrics.keys():
                raise ValueError("Global metric names differ across validation batches")
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + size * value
            count += size
        return count, totals
