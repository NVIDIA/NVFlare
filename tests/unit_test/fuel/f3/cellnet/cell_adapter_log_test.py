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

import logging
from unittest.mock import MagicMock, patch

from nvflare.fuel.f3.cellnet.cell import Adapter
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey
from nvflare.fuel.f3.streaming.stream_const import StreamHeaderKey


class _UnrenderablePayload:
    def __repr__(self):
        raise AssertionError("payload was rendered")


def test_call_does_not_render_payload_in_debug_log(caplog):
    caplog.set_level(logging.DEBUG)
    cell = MagicMock()
    cell.decode_pass_through_channels = set()
    cell.decode_pass_through_topics = set()
    cell.get_fobs_context.return_value = {}
    cb = MagicMock(return_value=MagicMock())
    future = MagicMock()
    future.headers = {
        StreamHeaderKey.STREAM_REQ_ID: "stream-1",
        StreamHeaderKey.CHANNEL: "aux_communication",
        StreamHeaderKey.TOPIC: "result",
        MessageHeaderKey.ORIGIN: "client1",
        MessageHeaderKey.REQ_ID: "req-1",
        MessageHeaderKey.SECURE: False,
        MessageHeaderKey.OPTIONAL: False,
    }
    future.result.return_value = _UnrenderablePayload()

    with patch("nvflare.fuel.f3.cellnet.cell.decode_payload"):
        Adapter(cb=cb, my_info=None, cell=cell).call(future)

    cb.assert_called_once()
    assert "incoming data type=_UnrenderablePayload" in caplog.text
