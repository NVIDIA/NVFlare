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

from threading import Lock

from nvflare.apis.client import Client
from nvflare.apis.controller_spec import OperatorMethod, Task, TaskOperatorKey
from nvflare.apis.dxo import DataKind, from_shareable
from nvflare.apis.fl_constant import ReturnCode
from nvflare.app_common.abstract.fl_model import FLModel
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.utils.fl_model_utils import FLModelUtils


def evaluate_final_global_model(controller, model: FLModel, clients, timeout: int):
    """Evaluate the last aggregate without another training or aggregation round.

    Replies use a dedicated callback rather than the training-result pipeline.
    Only complete, metrics-only replies are published for best-model selection.
    An incomplete evaluation is logged and skipped rather than raised: training has
    already finished and its checkpoints are saved. Runtime checks outside this function
    can still abort the job, such as a min_sites violation or a TASK_UNKNOWN reply.
    The training round counter is unchanged; model_round identifies the number
    of completed training updates represented by the final evaluation broadcast.
    """
    if controller.abort_signal.triggered:
        return
    targets = [client.name if isinstance(client, Client) else client for client in clients]
    if not targets:
        raise RuntimeError("Final model evaluation requires at least one client")
    model_round = controller.current_round + 1
    request = FLModel(
        params=model.params,
        current_round=model_round,
        start_round=model.start_round,
        total_rounds=model.total_rounds,
    )
    replies = {}
    failures = {}
    state = {"closed": False}
    lock = Lock()

    def receive(client_task, fl_ctx):
        name = client_task.client.name
        result = client_task.result
        try:
            with lock:
                if state["closed"] or name not in targets or name in replies or name in failures:
                    return
                try:
                    if result.get_return_code() != ReturnCode.OK:
                        raise ValueError("client returned an evaluation error")
                    round_number = result.get_header(AppConstants.CURRENT_ROUND)
                    if round_number is not None and round_number != model_round:
                        raise ValueError("evaluation reply belongs to another model round")
                    dxo = from_shareable(result)
                    if dxo.data_kind != DataKind.METRICS or not isinstance(dxo.data, dict) or not dxo.data:
                        raise ValueError("expected a non-empty metrics-only evaluation reply")
                    replies[name] = {"name": name, "metrics": dict(dxo.data), "meta": dict(dxo.meta)}
                except Exception as error:
                    failures[name] = type(error).__name__
        finally:
            client_task.result = None

    task = Task(
        name=AppConstants.TASK_VALIDATION,
        data=FLModelUtils.to_shareable(request),
        operator={
            TaskOperatorKey.OP_ID: AppConstants.TASK_VALIDATION,
            TaskOperatorKey.METHOD: OperatorMethod.BROADCAST,
            TaskOperatorKey.TIMEOUT: timeout,
        },
        timeout=timeout,
        result_received_cb=receive,
    )
    controller.info("Evaluating the final global model (no local training)")
    try:
        controller.broadcast_and_wait(
            task=task,
            targets=targets,
            min_responses=len(targets),
            wait_time_after_min_received=0,
            fl_ctx=controller.fl_ctx,
            abort_signal=controller.abort_signal,
        )
    finally:
        with lock:
            state["closed"] = True
    if controller.abort_signal.triggered:
        return
    if failures or len(replies) != len(targets):
        problems = ", ".join(f"{name}: {failures.get(name, 'no reply')}" for name in targets if name not in replies)
        controller.warning(
            f"Final model evaluation skipped: {len(replies)}/{len(targets)} clients returned valid metrics "
            f"({problems}). The final model is not considered for best-model selection; saved checkpoints are "
            "unchanged. Clients must handle flare.is_evaluate() and return metrics only."
        )
        return
    payload = {"model_round": model_round, "sites": [replies[name] for name in targets]}
    controller.fl_ctx.set_prop(AppConstants.FINAL_MODEL_EVALUATION, payload, private=True, sticky=False)
    controller.event(AppEventType.FINAL_MODEL_EVALUATION_COMPLETED)
