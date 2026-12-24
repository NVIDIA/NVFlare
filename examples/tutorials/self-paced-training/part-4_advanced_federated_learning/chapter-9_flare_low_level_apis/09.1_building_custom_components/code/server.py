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

from nvflare.apis.controller_spec import Task
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.impl.controller import Controller
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal


class PlaceholderController(Controller):
    def control_flow(self, abort_signal: Signal, fl_ctx: FLContext):
        pass

    def start_controller(self, fl_ctx: FLContext):
        pass

    def stop_controller(self, fl_ctx: FLContext):
        pass


class LoggingController(PlaceholderController):
    def start_controller(self, fl_ctx: FLContext):
        self.log_info(fl_ctx, "Starting the controller")

    def stop_controller(self, fl_ctx: FLContext):
        self.log_info(fl_ctx, "Stopping the controller")


class ReadyController(Controller):
    def start_controller(self, fl_ctx):
        self.completed = set()

    def control_flow(self, abort_signal, fl_ctx):
        sites = [client.name for client in fl_ctx.get_engine().get_clients()]
        task = Task(name="ready", data=Shareable(), timeout=60, result_received_cb=self.collect)
        self.broadcast_and_wait(task=task, targets=sites, fl_ctx=fl_ctx, min_responses=0, abort_signal=abort_signal)
        if abort_signal.triggered:
            return
        missing = set(sites) - self.completed
        if missing:
            raise RuntimeError(f"Missing acknowledgements from {sorted(missing)}")

    def collect(self, client_task, fl_ctx):
        site = client_task.client.name
        if client_task.result.get_return_code() != ReturnCode.OK:
            raise RuntimeError(f"{site} returned {client_task.result.get_return_code()}")
        self.completed.add(site)
        self.log_info(fl_ctx, f"Ready reply from {site}")

    def stop_controller(self, fl_ctx):
        self.log_info(fl_ctx, "Check stopped")
