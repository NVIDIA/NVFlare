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

import logging
import os
from typing import Optional, Union

from nvflare.apis.fl_constant import ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.streaming import StreamContext, StreamContextKey
from nvflare.app_common.streamers.file_streamer import FileStreamer
from nvflare.fuel.f3.cellnet.cell import Cell
from nvflare.fuel.f3.cellnet.defs import CellChannel, MessagePropKey
from nvflare.fuel.f3.message import Message as CellMessage
from nvflare.fuel.hci.conn import Connection
from nvflare.fuel.hci.proto import (
    MetaKey,
    MetaStatusValue,
    ProtoKey,
    ReplyKeyword,
    StreamChannel,
    make_meta,
    validate_proto,
)
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.private.defs import InternalFLContextKey
from nvflare.private.fed.server.cred_keeper import CredKeeper
from nvflare.security.logging import secure_log_traceback

from .constants import ConnProps
from .reg import ServerCommandRegister

logger = logging.getLogger(__name__)


class AdminServer:

    def __init__(
        self,
        cell: Cell,
        cmd_reg: Optional[ServerCommandRegister],
        engine,
        extra_conn_props=None,
        enable_hci: bool = True,
    ):
        """Base class of FedAdminServer to create a server that can receive commands.

        Args:
            cell: the communication cell
            cmd_reg: CommandRegister, or None when HCI is disabled
            extra_conn_props: a dict of extra conn props, if specified
            enable_hci: whether to register inbound HCI command and upload handlers
        """
        if extra_conn_props is not None:
            assert isinstance(extra_conn_props, dict), "extra_conn_props must be dict but got {}".format(
                extra_conn_props
            )

        self.cell = cell
        self.engine = engine
        self.fl_ctx = None
        self.extra_conn_props = extra_conn_props
        self.cmd_reg = cmd_reg
        self.enable_hci = enable_hci
        self.cred_keeper = CredKeeper() if enable_hci else None
        self.logger = get_obj_logger(self)

        if not enable_hci:
            return

        if cmd_reg is None:
            raise ValueError("cmd_reg is required when HCI is enabled")

        cmd_reg.finalize()

        cell.register_request_cb(
            channel=CellChannel.HCI,
            topic="*",
            cb=self._process_admin_request,
        )

        if engine:
            self.fl_ctx = engine.new_context()
            FileStreamer.register_stream_processing(
                fl_ctx=self.fl_ctx,
                channel=StreamChannel.UPLOAD,
                topic="*",
                stream_done_cb=self._process_upload,
            )

    def get_id_asserter(self):
        if self.cred_keeper is None:
            return None
        return self.cred_keeper.get_id_asserter(self.fl_ctx)

    def get_id_verifier(self):
        if self.cred_keeper is None:
            return None
        return self.cred_keeper.get_id_verifier(self.fl_ctx)

    def _create_conn(self, conn_data: str, cmd_headers=None) -> (bool, str, Connection):
        conn = Connection(
            props={
                ConnProps.ENGINE: self.engine,
                ConnProps.HCI_SERVER: self,
            }
        )

        if self.extra_conn_props:
            conn.set_props(self.extra_conn_props)
        if self.cmd_reg.conn_props:
            conn.set_props(self.cmd_reg.conn_props)

        if cmd_headers:
            conn.set_prop(ConnProps.CMD_HEADERS, cmd_headers)

        try:
            req = conn_data.strip()
            command = None
            req_json = validate_proto(req)
            conn.request = req_json

            if req_json is not None:
                meta = req_json.get(ProtoKey.META, None)
                if meta and isinstance(meta, dict):
                    cmd_timeout = meta.get(MetaKey.CMD_TIMEOUT)
                    if cmd_timeout:
                        conn.set_prop(ConnProps.CMD_TIMEOUT, cmd_timeout)

                    custom_props = meta.get(MetaKey.CUSTOM_PROPS)
                    if custom_props:
                        conn.set_prop(ConnProps.CUSTOM_PROPS, custom_props)

                    cmd_props = meta.get(MetaKey.CMD_PROPS)
                    if cmd_props:
                        conn.set_prop(ConnProps.CMD_PROPS, cmd_props)

                data = req_json[ProtoKey.DATA]
                for item in data:
                    it = item[ProtoKey.TYPE]
                    if it == ProtoKey.COMMAND:
                        command = item[ProtoKey.DATA]
                        break

                if command is None:
                    self.logger.error("protocol violation: no command specified in request")
                    conn.append_error(
                        "protocol violation",
                        meta=make_meta(MetaStatusValue.INTERNAL_ERROR, "protocol violation"),
                    )
                    return False, "", conn
                else:
                    return True, command, conn
            else:
                # not json encoded
                conn.append_error(
                    "protocol violation", meta=make_meta(MetaStatusValue.INTERNAL_ERROR, "protocol violation")
                )
                return False, "", conn
        except:
            secure_log_traceback()
            return False, "", conn

    def _process_upload(self, stream_ctx: StreamContext, fl_ctx: FLContext, **kwargs):
        file_location = FileStreamer.get_file_location(stream_ctx)
        try:
            grant = fl_ctx.get_prop(InternalFLContextKey.ADMIN_TRANSPORT_GRANT)
            if not grant:
                return self._inactive_session_reply()
            if stream_ctx.get(StreamContextKey.RC) != ReturnCode.OK:
                conn = Connection()
                conn.append_error("Upload failed", meta=make_meta(MetaStatusValue.INTERNAL_ERROR, "Upload failed"))
                return conn.close()
            conn_data = stream_ctx.get("conn_data")
            self.logger.debug("received admin upload")
            ok, command, conn = self._create_conn(conn_data)
            conn.set_prop(ConnProps.FILE_LOCATION, file_location)
            conn.set_prop(ConnProps.ADMIN_TRANSPORT_GRANT, grant)
            if ok:
                self.cmd_reg.process_command(conn, command)
            return conn.close()
        finally:
            if file_location:
                try:
                    os.unlink(file_location)
                except FileNotFoundError:
                    pass
                except OSError:
                    self.logger.warning("Could not remove the temporary admin upload file")

    @staticmethod
    def _inactive_session_reply():
        conn = Connection()
        conn.append_error(ReplyKeyword.SESSION_INACTIVE)
        return conn.close()

    def _process_admin_request(self, request: CellMessage) -> Union[None, CellMessage]:
        grant = request.get_prop(MessagePropKey.ADMIN_TRANSPORT_GRANT)
        if not grant:
            return CellMessage(payload=self._inactive_session_reply())

        ok, command, conn = self._create_conn(request.payload, request.headers)
        conn.set_prop(ConnProps.REQUEST, request)
        conn.set_prop(ConnProps.ADMIN_TRANSPORT_GRANT, grant)
        if ok:
            self.logger.debug(f"processing command {command}")
            self.cmd_reg.process_command(conn, command)
        else:
            self.logger.error("received invalid admin command")
        payload = conn.close()
        return CellMessage(payload=payload)

    def stop(self):
        if self.cmd_reg is not None:
            self.cmd_reg.close()
        logger.info("Admin Server is stopped!")

    def set_command_registry(self, cmd_reg: ServerCommandRegister):
        if cmd_reg:
            cmd_reg.finalize()

            if self.cmd_reg:
                self.cmd_reg.close()

            self.cmd_reg = cmd_reg

    def start(self):
        if self.enable_hci:
            logger.info("Admin Server is started")
        else:
            logger.info("Admin Server HCI is disabled")
