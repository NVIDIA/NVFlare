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

"""Adapt PyTorch weights at the server's per-client task boundary."""

import fnmatch

import numpy as np
import torch

from nvflare.apis.dxo import DXO, DataKind, MetaKey
from nvflare.apis.dxo_filter import ModelParameterFilter
from nvflare.apis.fl_constant import FLContextKey
from nvflare.apis.job_def import ALL_SITES
from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor
from nvflare.app_common.workflows.cross_site_model_eval import CrossSiteModelEval
from nvflare.client.config import ExchangeFormat


def _task_entry(task, entries):
    # Both the client task router and server filter table prefer an exact match, then the first wildcard.
    fallback = None
    for tasks, entry in entries:
        if task in tasks:
            return entry
        if fallback is None and any("*" in pattern and fnmatch.fnmatch(task, pattern) for pattern in tasks):
            fallback = entry
    return fallback


def _add_exchange_filter(chains, workflow_id, task, formats):
    # A new exact task entry would shadow a matching wildcard chain, including its privacy filters.
    filters = _task_entry(task, chains)
    if filters is None:
        filters = []
        chains.append(({task}, filters))
    filters.append(PTModelExchange(workflow_id, task, formats))


def configure_pt_model_exchange(cid, server, clients, use_numpy):
    """Install adapters only where a client or custom aggregator can change representation."""
    model_format = ExchangeFormat.NUMPY if use_numpy else ExchangeFormat.PYTORCH
    for workflow in server.workflows:
        controller = workflow.controller
        validation = isinstance(controller, CrossSiteModelEval)
        if validation:
            # Validation reads the same checkpoints through the PyTorch model locator.
            locator = server.components.get(controller._model_locator_id)
            if getattr(locator, "pt_persistor_id", None) != cid:
                continue
            task = controller._validation_task_name
        else:
            if getattr(controller, "_persistor_id", getattr(controller, "persistor_id", None)) != cid:
                continue
            task = getattr(controller, "task_name", getattr(controller, "train_task_name", None))
            if not task:
                continue
        formats = {}
        for site, app in clients.items():
            executor = _task_entry(task, ((entry.tasks, entry.executor) for entry in app.executors))
            if isinstance(executor, ClientAPIExecutor):
                fmt = executor._server_expected_format
                if fmt in (ExchangeFormat.NUMPY, ExchangeFormat.PYTORCH):
                    formats[site] = fmt.value
        mismatched = {site: model_format.value for site, fmt in formats.items() if fmt != model_format}
        if mismatched or (formats and getattr(controller, "aggregator", None) is not None):
            _add_exchange_filter(server.task_data_filters, workflow.id, task, formats)
        if mismatched and not validation:
            _add_exchange_filter(server.task_result_filters, workflow.id, task, mismatched)


class PTModelExchange(ModelParameterFilter):
    """Convert ordinary parameters for a single recipient, leaving the broadcast model intact."""

    def __init__(self, workflow_id: str, task: str, formats: dict):
        super().__init__([DataKind.WEIGHTS, DataKind.WEIGHT_DIFF], None)
        self.workflow_id = workflow_id
        self.task = task
        self.formats = formats

    def process(self, shareable, fl_ctx):
        if fl_ctx.get_prop(FLContextKey.TASK_NAME) != self.task:
            return shareable
        if fl_ctx.get_prop(FLContextKey.WORKFLOW) != self.workflow_id:
            return shareable
        return super().process(shareable, fl_ctx)

    def process_dxo(self, dxo, shareable, fl_ctx):
        peer = fl_ctx.get_peer_context()
        target = self.formats.get(peer.get_identity_name(), self.formats.get(ALL_SITES))
        if not target:
            return None
        processed = dxo.get_meta_prop(MetaKey.PROCESSED_KEYS) or {}
        changes = {}
        for key, value in dxo.data.items():
            if processed.get(key):
                continue
            if target == ExchangeFormat.PYTORCH and isinstance(value, (np.ndarray, np.generic)):
                changes[key] = torch.as_tensor(value)
            elif target == ExchangeFormat.NUMPY and isinstance(value, torch.Tensor):
                value = value.detach().cpu()
                changes[key] = value.float().numpy() if value.dtype == torch.bfloat16 else value.numpy()
        if not changes:
            return None
        meta = dict(dxo.meta)
        meta.pop(MetaKey.FILTER_HISTORY, None)
        return DXO(dxo.data_kind, {**dxo.data, **changes}, meta)
