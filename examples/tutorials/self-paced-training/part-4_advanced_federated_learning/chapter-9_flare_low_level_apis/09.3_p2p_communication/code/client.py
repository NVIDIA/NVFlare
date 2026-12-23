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

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.event_type import EventType
from nvflare.apis.executor import Executor
from nvflare.apis.fl_constant import ReservedKey, ReturnCode
from nvflare.apis.shareable import make_reply


class PeerExecutor(Executor):
    def handle_event(self, event_type, fl_ctx):
        if event_type == EventType.START_RUN:
            engine = fl_ctx.get_engine()
            engine.register_aux_message_handler(topic="greeting", message_handle_func=self.receive)

    def receive(self, topic, request, fl_ctx):
        sender = request.get_peer_prop(ReservedKey.IDENTITY_NAME, default=None)
        message = from_shareable(request).data["message"]
        self.log_info(fl_ctx, f"Peer message from {sender} to {fl_ctx.get_identity_name()}: {message}")
        return make_reply(ReturnCode.OK)

    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        if task_name != "exchange":
            return make_reply(ReturnCode.TASK_UNKNOWN)
        if abort_signal.triggered:
            return make_reply(ReturnCode.TASK_ABORTED)
        identity = fl_ctx.get_identity_name()
        peers = [site for site in shareable["sites"] if site != identity]
        greeting = DXO(DataKind.APP_DEFINED, {"message": f"Hello from {identity}"})
        replies = fl_ctx.get_engine().send_aux_request(
            targets=peers, topic="greeting", request=greeting.to_shareable(), timeout=15, fl_ctx=fl_ctx
        )
        for peer in peers:
            if peer not in replies or replies[peer].get_return_code() != ReturnCode.OK:
                self.log_error(fl_ctx, f"Missing acknowledgement from {peer}")
                return make_reply(ReturnCode.EXECUTION_EXCEPTION)
        return make_reply(ReturnCode.OK)
