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
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType


def validate_final_evaluation_options(evaluate_final_model: bool, final_evaluation_timeout: int):
    if not isinstance(evaluate_final_model, bool):
        raise TypeError("evaluate_final_model must be a bool")
    if type(final_evaluation_timeout) is not int or final_evaluation_timeout <= 0:
        raise ValueError("final_evaluation_timeout must be a positive integer")


def broadcast_final_model(
    controller, data: Shareable, clients, model_round: int, fl_ctx: FLContext, abort_signal: Signal
):
    """Evaluate the final weights without another training or aggregation round.

    Replies use a dedicated callback rather than the training-result pipeline.
    Only complete, metrics-only replies are published for best-model selection.
    An incomplete evaluation logs a warning and leaves existing checkpoints intact.
    Runtime checks such as a min_sites violation or a TASK_UNKNOWN reply can still
    abort the job. The evaluation uses the next model round without advancing
    the training round counter.
    """
    if abort_signal.triggered:
        return
    # A custom cyclic order may visit the same client more than once.
    targets = list(dict.fromkeys(client.name if isinstance(client, Client) else client for client in clients))
    if not targets:
        raise RuntimeError("Final model evaluation requires at least one client")
    timeout = controller.final_evaluation_timeout
    data.set_header(AppConstants.CURRENT_ROUND, model_round)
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
        data=data,
        operator={
            TaskOperatorKey.OP_ID: AppConstants.TASK_VALIDATION,
            TaskOperatorKey.METHOD: OperatorMethod.BROADCAST,
            TaskOperatorKey.TIMEOUT: timeout,
        },
        timeout=timeout,
        result_received_cb=receive,
    )
    controller.log_info(fl_ctx, "Evaluating the final global model (no local training)")
    try:
        controller.broadcast_and_wait(
            task=task,
            targets=targets,
            min_responses=len(targets),
            wait_time_after_min_received=0,
            fl_ctx=fl_ctx,
            abort_signal=abort_signal,
        )
    finally:
        with lock:
            state["closed"] = True
    if abort_signal.triggered:
        return
    if failures or len(replies) != len(targets):
        problems = ", ".join(f"{name}: {failures.get(name, 'no reply')}" for name in targets if name not in replies)
        controller.log_warning(
            fl_ctx,
            f"Final model evaluation skipped: {len(replies)}/{len(targets)} clients returned valid metrics "
            f"({problems}). The final model is not considered for best-model selection; saved checkpoints are "
            "unchanged. Clients must handle flare.is_evaluate() and return metrics only.",
        )
        return
    payload = {"model_round": model_round, "sites": [replies[name] for name in targets]}
    fl_ctx.set_prop(AppConstants.FINAL_MODEL_EVALUATION, payload, private=True, sticky=False)
    controller.fire_event(AppEventType.FINAL_MODEL_EVALUATION_COMPLETED, fl_ctx)
