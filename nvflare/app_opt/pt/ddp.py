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

"""Internal PyTorch utilities for in-place synchronization of replicated modules."""

import sys
from collections.abc import Callable, Iterable
from typing import Optional

import torch
import torch.distributed as dist


def _replica_state(module, keys, device_type):
    """Describe only incoming entries that map directly to replicated parameters or persistent buffers."""
    state = module.state_dict(keep_vars=True)
    registered = {id(t) for t in module.parameters()} | {id(t) for t in module.buffers()}
    tensors = {}
    if keys is None:
        keys = state.keys()
    for key in keys:
        if key not in state:
            continue  # Rank zero applies the usual strict/non-strict load policy.
        t = state[key]
        if (
            id(t) not in registered
            or t.layout != torch.strided
            or t.device.type != device_type
            or t.is_quantized
            or t.is_conj()
            or t.is_neg()
            or not t.is_contiguous()
        ):
            return None
        tensors[key] = t.detach()
    return tensors


def _layout(tensors):
    if tensors is None:
        return None
    return {key: (tuple(t.shape), t.dtype) for key, t in tensors.items()}


def replica_layout(module: torch.nn.Module, device_type: str, keys: Optional[Iterable[str]] = None):
    """Return ordered tensor descriptions, or None when the state requires a local load.

    Omitting keys selects the full state. For partial updates the caller still applies
    its own policy for unexpected or missing keys when loading the source model.
    """
    return _layout(_replica_state(module, keys, device_type))


def needs_local_load(module: torch.nn.Module) -> bool:
    """Custom loaders and hooks can update local state outside the incoming tensors."""
    if type(module).load_state_dict is not torch.nn.Module.load_state_dict:
        return True
    # BatchNorm's compatibility loader preserves the local counter when it is omitted.
    loaders = (torch.nn.Module._load_from_state_dict, torch.nn.BatchNorm1d._load_from_state_dict)
    # A Metric instance implies torchmetrics is already loaded. Keep the plain PyTorch path dependency-free.
    metric = getattr(sys.modules.get("torchmetrics"), "Metric", None)
    for child in module.modules():
        if child._load_state_dict_pre_hooks or child._load_state_dict_post_hooks:
            return True
        cls = type(child)
        if cls.state_dict is torch.nn.Module.state_dict and cls._load_from_state_dict in loaders:
            continue
        # Metric's loader only restores metric keys present in the state dict. Ordinary Accuracy
        # counters stay local. Never skip an arbitrary custom loader, even on a child with no keys.
        if (
            metric is not None
            and isinstance(child, metric)
            and cls.state_dict is metric.state_dict
            and cls._load_from_state_dict is metric._load_from_state_dict
            and isinstance(getattr(child, "_persistent", None), dict)
            and not any(child._persistent.values())
        ):
            continue
        return True
    return False


@torch.no_grad()
def broadcast_weights(
    module: torch.nn.Module,
    layout: dict,
    device_type: str,
    *,
    all_ready: Callable[[bool], bool],
    load_weights: Optional[Callable[[], None]] = None,
    src: int = 0,
    group=None,
    full_state: bool = False,
):
    """Broadcast into existing storage in the source's key order.

    The source may supply a load function. All ranks must agree on readiness
    before entering the tensor collectives, including when loading failed.
    """
    error = None
    views = []
    try:
        if load_weights is not None:
            load_weights()
        tensors = _replica_state(module, None if full_state else layout, device_type)
        if _layout(tensors) != layout:
            raise RuntimeError("DDP ranks must have matching model parameters and buffers.")
        # Byte views support scalar buffers and non-native dtypes without a copy. Squeeze first
        # because PyTorch permits arbitrary strides on singleton dimensions of contiguous tensors.
        for key in layout:
            tensor = tensors[key]
            if tensor.numel():
                views.append(tensor.squeeze().view(-1).view(torch.uint8))
    except Exception as exc:
        error = exc
    if not all_ready(error is None):
        if error is not None:
            raise error
        raise RuntimeError("Another DDP rank failed to load the global model.")

    for view in views:
        dist.broadcast(view, src=src, group=group)
