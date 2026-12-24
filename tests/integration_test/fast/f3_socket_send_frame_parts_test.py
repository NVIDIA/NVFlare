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

import socket
import threading
from unittest.mock import Mock

from nvflare.fuel.f3.drivers.connector_info import ConnectorInfo, Mode
from nvflare.fuel.f3.drivers.socket_conn import SocketConnection
from nvflare.fuel.f3.sfm.constants import Types
from nvflare.fuel.f3.sfm.prefix import PREFIX_LEN, Prefix


def test_socket_conn_send_frame_parts_loopback():
    s1, s2 = socket.socketpair()
    tx = rx = None
    received = None
    rx_error = None
    rx_thread = None

    def drain_rx():
        nonlocal received, rx_error
        try:
            received = rx.read_frame()
        except Exception as ex:
            rx_error = ex

    try:
        s1.settimeout(5.0)
        s2.settimeout(5.0)
        connector = ConnectorInfo(
            "zc", Mock(is_stopping=lambda: False), {}, Mode.ACTIVE, 0, 0, False, threading.Event()
        )
        tx = SocketConnection(s1, connector)
        rx = SocketConnection(s2, connector)
        header = bytearray(PREFIX_LEN)
        payload = b"Z" * 8192
        Prefix(length=PREFIX_LEN + len(payload), type=Types.DATA).to_buffer(header, 0)
        rx_thread = threading.Thread(target=drain_rx, daemon=True)
        rx_thread.start()
        tx.send_frame_parts([header, payload])
        rx_thread.join(timeout=5.0)
        assert not rx_thread.is_alive()
        assert rx_error is None
        assert received == header + payload
    finally:
        (tx or s1).close()
        (rx or s2).close()
        if rx_thread is not None:
            rx_thread.join(timeout=5.0)
