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

from random import Random

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.executor import Executor
from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.shareable import make_reply

# Ten synthetic payments per site. A real deployment would read only local records.
PAYMENTS = {
    "site-1": [10, 15, 22, 40, 48, 53, 64, 99, 100, 160],
    "site-2": [20, 25, 44, 55, 71, 88, 102, 110, 150, 180],
    "site-3": [75, 100, 105, 115, 130, 140, 155, 170, 190, 210],
}


class HelloExecutor(Executor):
    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        if abort_signal.triggered:
            return make_reply(ReturnCode.TASK_ABORTED)
        if task_name == "hello":
            self.log_info(fl_ctx, f"Received task with name {task_name}")
            return make_reply(ReturnCode.OK)
        if task_name in ("say_hello", "reply"):
            message = from_shareable(shareable).data["message"]
            self.log_info(fl_ctx, f"Received message from server: {message}")
            if task_name == "say_hello":
                return make_reply(ReturnCode.OK)
            return DXO(DataKind.APP_DEFINED, {"message": "howdy, I'm a client"}).to_shareable()
        return make_reply(ReturnCode.TASK_UNKNOWN)


class CountExecutor(Executor):
    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        if task_name != "count":
            return make_reply(ReturnCode.TASK_UNKNOWN)
        if abort_signal.triggered:
            return make_reply(ReturnCode.TASK_ABORTED)
        threshold = from_shareable(shareable).data["threshold"]
        site = fl_ctx.get_identity_name()
        payments = PAYMENTS.get(site)
        if payments is None:
            # Give additional or renamed sites a repeatable synthetic sample.
            payments = Random(site).sample(range(10, 211), 10)
        count = sum(amount >= threshold for amount in payments)
        return DXO(DataKind.APP_DEFINED, {"count": count}).to_shareable()
