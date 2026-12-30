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

"""Exchange replicated Lightning weights without serializing a second model on every rank."""

import copy

import torch
import torch.distributed as dist
from pytorch_lightning.strategies import DDPStrategy

from nvflare.client import api as client_api


def is_replicated_ddp(trainer) -> bool:
    # DeepSpeed and XLA also inherit DDPStrategy but do not share this storage/collective contract.
    return (
        type(getattr(trainer, "strategy", None)) is DDPStrategy
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() > 1
    )


def _replica_state(module, keys, device_type):
    """Describe only incoming entries that map directly to replicated parameters or persistent buffers."""
    state = module.state_dict(keep_vars=True)
    registered = {id(t) for t in module.parameters()} | {id(t) for t in module.buffers()}
    tensors = {}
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


def _needs_local_load(module) -> bool:
    # Custom loaders and PyTorch load hooks can update local state outside the incoming tensors.
    if type(module).load_state_dict is not torch.nn.Module.load_state_dict:
        return True
    # BatchNorm's compatibility loader preserves the local counter when it is omitted.
    loaders = (torch.nn.Module._load_from_state_dict, torch.nn.BatchNorm1d._load_from_state_dict)
    return any(
        type(m).state_dict is not torch.nn.Module.state_dict
        or type(m)._load_from_state_dict not in loaders
        or m._load_state_dict_pre_hooks
        or m._load_state_dict_post_hooks
        for m in module.modules()
    )


def share_ddp_model(trainer, receive_task=None, has_hooks=False, pending_model=None):
    """Share a new task or refresh the tensor layout for a pending validation model.

    A None layout means every rank received the full model and should load it locally.
    """
    strategy = trainer.strategy
    # A hook installed on even one rank needs the original, editable payload.
    can_sync = strategy.reduce_boolean_decision(not has_hooks and not _needs_local_load(trainer.lightning_module))
    model = pending_model
    header = flags = layout = error = None
    clear_cache = False
    if trainer.global_rank == 0:
        try:
            if receive_task is not None:
                model, flags = receive_task()
                # Only the control rank knows the live session's cleanup policy and send count.
                clear_cache = client_api.get_context().api.should_clear_cuda_cache_on_send()
            if can_sync and model is not None and model.params:
                layout = _layout(_replica_state(trainer.lightning_module, model.params, strategy.root_device.type))
            if layout is None:
                header = model
            elif pending_model is None:
                # Preserve the Client API's original model for DIFF transfers.
                header = copy.copy(model)
                header.params = header.optimizer_params = None
        except Exception as exc:
            error = str(exc)

    header, flags, layout, clear_cache, error = strategy.broadcast((header, flags, layout, clear_cache, error), src=0)
    if error is not None:
        raise RuntimeError(f"Rank zero failed to receive the global model: {error}")
    if trainer.global_rank != 0 and header is not None:
        model = header
    return model, flags, layout, clear_cache


@torch.no_grad()
def broadcast_weights(trainer, module, layout, load_weights):
    """Load on rank zero and propagate failures before peers wait for the first tensor."""
    error = None
    try:
        if trainer.global_rank == 0:
            load_weights()
        tensors = _replica_state(module, layout, trainer.strategy.root_device.type)
        if _layout(tensors) != layout:
            raise RuntimeError("DDP ranks must have matching model parameters and buffers.")
        # Byte views support scalar buffers and non-native dtypes without a copy. Squeeze first
        # because PyTorch permits arbitrary strides on singleton dimensions of contiguous tensors.
        views = [t.squeeze().view(-1).view(torch.uint8) for t in tensors.values() if t.numel()]
    except Exception as exc:
        error = exc
    if not trainer.strategy.reduce_boolean_decision(error is None):
        if error is not None:
            raise error
        raise RuntimeError("Another DDP rank failed to load the global model.")

    for view in views:
        dist.broadcast(view, src=0)
