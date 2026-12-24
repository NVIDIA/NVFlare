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

from nvflare.apis.controller_spec import Task, TaskCompletionStatus
from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.impl.controller import Controller
from nvflare.apis.shareable import Shareable


class HelloController(Controller):
    def start_controller(self, fl_ctx):
        self.log_info(fl_ctx, "Starting the controller")

    def control_flow(self, abort_signal, fl_ctx):
        greeting = DXO(DataKind.APP_DEFINED, {"message": "howdy, I'm the controller"})
        for name in ("hello", "say_hello", "reply"):
            if abort_signal.triggered:
                return
            data = Shareable() if name == "hello" else greeting.to_shareable()
            task = Task(name=name, data=data, timeout=60, result_received_cb=self.collect)
            self.broadcast_and_wait(task=task, fl_ctx=fl_ctx, min_responses=0, abort_signal=abort_signal)
            if abort_signal.triggered:
                return
            if task.completion_status != TaskCompletionStatus.OK:
                raise RuntimeError(f"Task {name} failed with {task.completion_status}")

    def collect(self, client_task, fl_ctx):
        client = client_task.client
        response = client_task.result
        if response.get_return_code() != ReturnCode.OK:
            raise RuntimeError(f"{client.name} returned {response.get_return_code()}")
        if client_task.task.name == "reply":
            message = from_shareable(response).data["message"]
            self.log_info(fl_ctx, f"Received message from {client.name}: {message}")

    def stop_controller(self, fl_ctx):
        self.log_info(fl_ctx, "Stopping the controller")


class CountController(Controller):
    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold

    def start_controller(self, fl_ctx):
        self.counts = {}

    def control_flow(self, abort_signal, fl_ctx):
        sites = [client.name for client in fl_ctx.get_engine().get_clients()]
        request = DXO(DataKind.APP_DEFINED, {"threshold": self.threshold})
        task = Task(name="count", data=request.to_shareable(), timeout=60, result_received_cb=self.collect)
        self.broadcast_and_wait(task=task, targets=sites, fl_ctx=fl_ctx, min_responses=0, abort_signal=abort_signal)
        if abort_signal.triggered:
            return
        missing = set(sites) - self.counts.keys()
        if missing:
            raise RuntimeError(f"Missing payment counts from {sorted(missing)}")
        total = sum(self.counts.values())
        self.log_info(fl_ctx, f"Payments at or above {self.threshold} = {total}")

    def collect(self, client_task, fl_ctx):
        site = client_task.client.name
        reply = client_task.result
        if reply.get_return_code() != ReturnCode.OK:
            raise RuntimeError(f"{site} returned {reply.get_return_code()}")
        count = from_shareable(reply).data["count"]
        self.counts[site] = count
        self.log_info(fl_ctx, f"Payment count from {site} = {count}")

    def stop_controller(self, fl_ctx):
        self.counts.clear()
