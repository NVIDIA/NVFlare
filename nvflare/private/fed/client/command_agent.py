# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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

from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.apis.utils.fl_context_utils import gen_new_peer_ctx
from nvflare.fuel.f3.cellnet.core_cell import Message as CellMessage
from nvflare.fuel.f3.cellnet.core_cell import MessageHeaderKey, ReturnCode
from nvflare.fuel.f3.cellnet.core_cell import make_reply as make_cellnet_reply
from nvflare.fuel.f3.cellnet.defs import MessagePropKey
from nvflare.fuel.f3.cellnet.fqcn import FQCN
from nvflare.fuel.sec.authn import is_message_origin_trusted
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.private.defs import CellChannel, InternalFLContextKey, new_cell_message
from nvflare.private.fed.app.callback_admission import CallbackAdmission

from .admin_commands import AdminCommands


class CommandAgent(object):
    def __init__(self, federated_client) -> None:
        """To init the CommandAgent.

        Args:
            federated_client: FL client object
        """
        self.federated_client = federated_client
        self.thread = None
        self.asked_to_stop = False
        self._callback_admission = CallbackAdmission()

        self.commands = AdminCommands.commands
        self.logger = get_obj_logger(self)

    def start(self, fl_ctx: FLContext):
        self.engine = fl_ctx.get_engine()
        self.register_cell_cb()

    def register_cell_cb(self):
        self.federated_client.cell.register_request_cb(
            channel=CellChannel.CLIENT_COMMAND,
            topic="*",
            cb=self.execute_command,
        )
        self.federated_client.cell.register_request_cb(
            channel=CellChannel.AUX_COMMUNICATION,
            topic="*",
            cb=self.aux_communication,
        )

    def execute_command(self, request: CellMessage) -> CellMessage:

        assert isinstance(request, CellMessage), "request must be CellMessage but got {}".format(type(request))
        if not self._callback_admission.enter():
            return make_cellnet_reply(ReturnCode.SERVICE_UNAVAILABLE)
        try:
            return self._execute_command(request)
        finally:
            self._callback_admission.leave()

    def _execute_command(self, request: CellMessage) -> CellMessage:

        parent = FQCN.get_parent(self.federated_client.cell.get_fqcn())
        origin = request.get_header(MessageHeaderKey.ORIGIN)
        endpoint = request.get_prop(MessagePropKey.ENDPOINT)
        if not endpoint or not (
            origin == parent
            and endpoint.name == parent
            or origin == FQCN.ROOT_SERVER
            and endpoint.name in (FQCN.ROOT_SERVER, parent)
        ):
            return make_cellnet_reply(ReturnCode.UNAUTHENTICATED, "command must originate from server or parent")

        command_name = request.get_header(MessageHeaderKey.TOPIC)
        data = request.payload

        command = AdminCommands.get_command(command_name)
        if command:
            with self.engine.new_context() as new_fl_ctx:
                reply = command.process(data=data, fl_ctx=new_fl_ctx)
                if reply is not None:
                    return_message = new_cell_message({}, reply)
                    return_message.set_header(MessageHeaderKey.RETURN_CODE, ReturnCode.OK)
                else:
                    return_message = new_cell_message({}, None)
                return return_message
        return make_cellnet_reply(ReturnCode.INVALID_REQUEST, "", None)

    def aux_communication(self, request: CellMessage) -> CellMessage:

        assert isinstance(request, CellMessage), "request must be CellMessage but got {}".format(type(request))
        if not self._callback_admission.enter():
            return make_cellnet_reply(ReturnCode.SERVICE_UNAVAILABLE)
        try:
            return self._aux_communication(request)
        finally:
            self._callback_admission.leave()

    def _aux_communication(self, request: CellMessage) -> CellMessage:
        shareable = request.payload

        with self.engine.new_context() as fl_ctx:
            topic = request.get_header(MessageHeaderKey.TOPIC)
            fl_ctx.set_prop(
                InternalFLContextKey.AUX_MESSAGE_ORIGIN,
                request.get_header(MessageHeaderKey.ORIGIN),
                private=True,
                sticky=False,
            )
            # Use receiver-owned Cell metadata. AuxRunner puts the peer's
            # public properties in a separate, sender-controlled context.
            origin = None
            if is_message_origin_trusted(request, self.federated_client.cell.get_fqcn()):
                origin = request.get_header(MessageHeaderKey.ORIGIN)
            fl_ctx.put(InternalFLContextKey.TRUSTED_AUX_ORIGIN, origin, private=True, sticky=False)
            reply = self.engine.dispatch(topic=topic, request=shareable, fl_ctx=fl_ctx)
            assert isinstance(reply, Shareable)
            shared_fl_ctx = gen_new_peer_ctx(fl_ctx)
            reply.set_peer_context(shared_fl_ctx)

            if reply is not None:
                return_message = new_cell_message({}, reply)
                return_message.set_header(MessageHeaderKey.RETURN_CODE, ReturnCode.OK)
            else:
                return_message = new_cell_message({}, None)
            return return_message

    def shutdown(self):
        self.asked_to_stop = True
        self._callback_admission.close()

    def wait_for_callbacks(self, timeout: float) -> bool:
        return self._callback_admission.wait(timeout)
