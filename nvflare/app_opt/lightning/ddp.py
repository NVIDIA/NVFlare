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
from typing import NamedTuple

import torch.distributed as dist
from pytorch_lightning.strategies import DDPStrategy

from nvflare.app_opt.pt.ddp import broadcast_weights, needs_local_load, replica_layout
from nvflare.client import api as client_api


def is_replicated_ddp(trainer) -> bool:
    # DeepSpeed and XLA also inherit DDPStrategy but do not share this storage/collective contract.
    return (
        type(getattr(trainer, "strategy", None)) is DDPStrategy
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() > 1
    )


class _DDPPlan(NamedTuple):
    layout: dict
    keys: tuple


def share_ddp_model(trainer, receive_task=None, has_hooks=False, pending_model=None, on_fallback=None):
    """Share a new task or refresh the tensor layout for a pending validation model.

    Rank zero retains the full payload until every rank confirms the plan at load time.
    """
    strategy = trainer.strategy
    model = pending_model
    header = flags = plan = error = None
    clear_cache = False
    if trainer.global_rank == 0:
        try:
            if receive_task is not None:
                model, flags = receive_task()
                # Only the control rank knows the live session's cleanup policy and send count.
                clear_cache = client_api.get_context().api.should_clear_cuda_cache_on_send()
            if model is not None and model.params:
                module = trainer.lightning_module
                if not has_hooks and not needs_local_load(module):
                    layout = replica_layout(module, strategy.root_device.type, model.params)
                    if layout is not None:
                        # Include keys that a non-strict load would skip on rank zero.
                        plan = _DDPPlan(layout, tuple(model.params))
                if plan is None and on_fallback is not None:
                    on_fallback("rank zero requires local loading or has unsupported state")
            if plan is None:
                header = model
            elif pending_model is None:
                # Preserve the Client API's original model for DIFF transfers.
                header = copy.copy(model)
                header.params = header.optimizer_params = None
        except Exception as exc:
            error = str(exc)

    header, flags, plan, clear_cache, error = strategy.broadcast((header, flags, plan, clear_cache, error), src=0)
    if error is not None:
        raise RuntimeError(f"Rank zero failed to receive the global model: {error}")
    if trainer.global_rank != 0 and header is not None:
        model = header
    return model, flags, plan, clear_cache


def confirm_ddp_model(trainer, module, model, plan, has_hooks, on_fallback):
    """Vote just before loading. A prefetched task can outlive a hook or layout change."""
    if plan is None:
        return model, None
    strategy = trainer.strategy
    try:
        ready = (
            not has_hooks
            and not needs_local_load(module)
            and replica_layout(module, strategy.root_device.type, plan.keys) == plan.layout
        )
    except Exception:
        # Even a failed local inspection must participate in the collective.
        ready = False
    if strategy.reduce_boolean_decision(ready):
        return model, plan
    if trainer.global_rank == 0:
        on_fallback("a rank requires local loading or has a different tensor layout")
    return strategy.broadcast(model, src=0), None


def broadcast_ddp_weights(trainer, module, layout, load_weights):
    """Use Lightning's process group and readiness vote for the shared tensor transfer."""
    broadcast_weights(
        module,
        layout,
        trainer.strategy.root_device.type,
        all_ready=trainer.strategy.reduce_boolean_decision,
        load_weights=load_weights if trainer.global_rank == 0 else None,
    )
