# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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

import logging
from threading import Lock
from typing import Any, Dict, Optional, Union

from nvflare.apis.analytix import AnalyticsDataType
from nvflare.app_common.abstract.fl_model import FLModel

# this import is to let existing scripts import client.api
from .api_context import ClientAPIType  # noqa: F401
from .api_context import APIContext
from .rank import resolve_process_rank

global_context_lock = Lock()
context_dict = {}
default_context = None


def get_context(ctx: Optional[APIContext] = None) -> APIContext:
    """Gets an APIContext.

    Args:
        ctx (Optional[APIContext]): The context to use,
            if None means use default context. Defaults to None.

    Raises:
        RuntimeError: if can't get a valid APIContext.

    Returns:
        An APIContext.
    """
    if ctx:
        return ctx
    elif default_context:
        return default_context
    else:
        raise RuntimeError("APIContext is None. Did you call flare.init() before using the Client API?")


def init(rank: Optional[Union[str, int]] = None, config_file: Optional[str] = None) -> APIContext:
    """Initializes NVFlare Client API environment.

    Args:
        rank (str): optional global process-rank override for Client API control-path behavior.
            When omitted, initialization resolves an initialized Torch process-group rank or
            the launcher's global RANK. Never use a device-local rank for this value.
        config_file (str): client api configuration.

    Returns:
        APIContext
    """

    # Cache contexts by the same canonical rank that API engines use. Rankless
    # distributed callers resolve from an initialized Torch process group or
    # the launcher's global RANK and fail before context creation when neither
    # source is available.
    rank = resolve_process_rank(rank)

    with global_context_lock:
        global context_dict
        global default_context
        local_ctx = context_dict.get((rank, config_file))

        if local_ctx is None:
            local_ctx = APIContext(rank=rank, config_file=config_file)
            context_dict[(rank, config_file)] = local_ctx
            default_context = local_ctx
        else:
            logging.warning(
                "Warning: called init() more than once with same parameters." "The subsequence calls are ignored"
            )
        return local_ctx


def receive(timeout: Optional[float] = None, ctx: Optional[APIContext] = None) -> Optional[FLModel]:
    """Receives model from NVFlare side.

    Returns:
        An FLModel received.
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.receive(timeout)


def broadcast_model(model, src: int = 0, *, params: Optional[Dict] = None) -> None:
    """Synchronize a replicated PyTorch model in place between training rounds.

    Call on every rank in the DDP process group, or the default group for an
    unwrapped module. Use Gloo with CPU tensors or NCCL with the current CUDA
    device set on each rank. Only parameters and persistent buffers are shared.

    Args:
        model: A torch.nn.Module or its DistributedDataParallel wrapper.
        src: Global rank that supplies the weights.
        params: Optional full state dict with unwrapped keys, on the source
            only. If omitted, broadcast the source module's current state.

    Raises:
        RuntimeError: If the group or model is unsupported, the source cannot
            load the weights, or the replicas disagree on keys, shapes or dtypes.
    """
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    from nvflare.app_opt.pt.ddp import broadcast_weights, needs_local_load, replica_layout

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("Initialize torch.distributed before calling broadcast_model().")
    group = None
    if isinstance(model, DistributedDataParallel):
        group = model.process_group
        model = model.module
    if not 0 <= src < dist.get_world_size():
        raise ValueError(f"Invalid global source rank {src}.")
    if group is not None:
        dist.get_group_rank(group, src)  # Reject a global source outside this DDP group.
    # get_backend() may be "undefined" or a composite name. The configuration
    # lists the actual device/backend pairs even when PyTorch chose them.
    backends = dist.get_backend_config(group).split(",")
    devices = [kind for kind, pair in (("cpu", "cpu:gloo"), ("cuda", "cuda:nccl")) if pair in backends]
    if not devices:
        raise RuntimeError(f"broadcast_model requires CPU/Gloo or CUDA/NCCL, got {backends}.")
    source = dist.get_rank() == src

    # All ranks must use the same device type for the readiness vote, including
    # when a peer has a misplaced tensor or the source cannot inspect its state.
    header = [None, None, None]
    if source:
        try:
            first = next(model.parameters(), None)
            if first is None:
                # Buffer-only modules may also have nonpersistent scratch buffers on other devices.
                first = next(iter(model.state_dict().values()), None)
            device = first.device.type if first is not None else devices[0]
            if device not in devices:
                raise RuntimeError(f"No supported backend for {device} tensors in {backends}.")
            header = [replica_layout(model, device), device, None]
        except Exception as exc:
            header[2] = str(exc)
    dist.broadcast_object_list(header, src=src, group=group)
    layout, device, error = header
    if error is not None:
        raise RuntimeError(f"Cannot inspect the source model: {error}")
    if layout is None:
        raise RuntimeError(f"Expected contiguous replicated parameters and persistent buffers on {device}.")

    def prepare():
        if needs_local_load(model):
            raise RuntimeError("broadcast_model does not support custom state loaders or load hooks.")
        if params is not None:
            if not source:
                raise RuntimeError("Only the source rank can supply params.")
            # TorchMetrics can consume keys for nonpersistent counters even under strict=True.
            # Such keys would update only the source and cannot be part of a replicated load.
            unexpected = params.keys() - layout.keys()
            if unexpected:
                raise RuntimeError(f"Unexpected keys in broadcast_model params: {sorted(unexpected)}")
            model.load_state_dict(params, strict=True)

    def all_ready(ready):
        flag = torch.tensor(int(ready), dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
        return bool(flag.item())

    broadcast_weights(
        model, layout, device, all_ready=all_ready, load_weights=prepare, src=src, group=group, full_state=True
    )


def send(model: FLModel, clear_cache: bool = True, ctx: Optional[APIContext] = None) -> None:
    """Sends the model to NVFlare side.

    Args:
        model (FLModel): The FLModel object to be sent.
        clear_cache (bool): Whether to clear the cache after send.

    Raises:
        RuntimeError: If the model cannot be submitted to NVFLARE.
    """
    if not isinstance(model, FLModel):
        raise TypeError("model needs to be an instance of FLModel")
    local_ctx = get_context(ctx)
    return local_ctx.api.send(model, clear_cache)


def system_info(ctx: Optional[APIContext] = None) -> Dict:
    """Gets NVFlare system information.

    System information will be available after a valid FLModel is received.
    It does not retrieve information actively.

    Note:
        system information includes job id and site name.

    Returns:
       A dict of system information.

    """
    local_ctx = get_context(ctx)
    return local_ctx.api.system_info()


def get_config(ctx: Optional[APIContext] = None) -> Dict:
    """Gets the ClientConfig dictionary.

    Returns:
        A dict of the configuration used in Client API.
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.get_config()


def get_job_id(ctx: Optional[APIContext] = None) -> str:
    """Gets job id.

    Returns:
        The current job id.
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.get_job_id()


def get_site_name(ctx: Optional[APIContext] = None) -> str:
    """Gets site name.

    Returns:
        The site name of this client.
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.get_site_name()


def get_task_name(ctx: Optional[APIContext] = None) -> str:
    """Gets task name.

    Returns:
        The task name.
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.get_task_name()


def is_running(ctx: Optional[APIContext] = None) -> bool:
    """Returns whether the NVFlare system is up and running.

    Returns:
        True, if the system is up and running. False, otherwise.
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.is_running()


def is_train(ctx: Optional[APIContext] = None) -> bool:
    """Returns whether the current task is a training task.

    Returns:
        True, if the current task is a training task. False, otherwise.
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.is_train()


def is_evaluate(ctx: Optional[APIContext] = None) -> bool:
    """Returns whether the current task is an evaluate task.

    Returns:
        True, if the current task is an evaluate task. False, otherwise.
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.is_evaluate()


def is_submit_model(ctx: Optional[APIContext] = None) -> bool:
    """Returns whether the current task is a submit_model task.

    Returns:
        True, if the current task is a submit_model. False, otherwise.
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.is_submit_model()


def log(key: str, value: Any, data_type: AnalyticsDataType, ctx: Optional[APIContext] = None, **kwargs):
    """Logs a key value pair.

    We suggest users use the high-level APIs in nvflare/client/tracking.py

    Args:
        key (str): key string.
        value (Any): value to log.
        data_type (AnalyticsDataType): the data type of the "value".
        kwargs: additional arguments to be included.

    Returns:
        whether the key value pair is logged successfully
    """
    local_ctx = get_context(ctx)
    return local_ctx.api.log(key, value, data_type, **kwargs)


def clear(ctx: Optional[APIContext] = None):
    """Clears the cache."""
    local_ctx = get_context(ctx)
    return local_ctx.api.clear()


def shutdown(ctx: Optional[APIContext] = None):
    """Releases all threads and resources used by the API and stops operation."""
    local_ctx = get_context(ctx)
    return local_ctx.api.shutdown()
