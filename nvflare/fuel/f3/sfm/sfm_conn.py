# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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
import threading
import time
from typing import Optional

import msgpack

from nvflare.fuel.f3.connection import BytesAlike, Connection
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.fuel.f3.sfm.constants import DEFAULT_HEARTBEAT_INTERVAL, FLARE_PROTOCOL_VERSION, HandshakeKeys, Types
from nvflare.fuel.f3.sfm.prefix import PREFIX_LEN, Prefix

log = logging.getLogger(__name__)
_SCATTER_GATHER_THRESHOLD = 1024


class SfmConnection:
    """A wrapper of driver connection.

    Driver connection deals with frame. This connection handles messages.

    The frame format:

    .. code-block::

        +--------------------------------------------------------+
        |                    length (4 bytes)                    |
        +----------------------------+---------------------------+
        |        header_len (2)      |   type (1)  |  reserved   |
        +----------------------------+---------------------------+
        |          flags (2)         |        app_id (2)         |
        +----------------------------+---------------------------+
        |        stream_id (2)       |       sequence (2)        |
        +--------------------------------------------------------+
        |                        Headers                         |
        |                    header_len bytes                    |
        +--------------------------------------------------------+
        |                                                        |
        |                        Payload                         |
        |              (length-header_len-16) bytes              |
        |                                                        |
        +--------------------------------------------------------+

    """

    def __init__(
        self, conn: Connection, local_endpoint: Endpoint, heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL
    ):
        self.conn = conn
        self.local_endpoint = local_endpoint
        self.heartbeat_interval = heartbeat_interval
        self.sfm_endpoint = None
        self.created_at = time.monotonic()
        self.handshake_timeout_triggered = False
        self.last_activity = 0
        self.activity_lock = threading.Lock()
        self.receive_idle_timeout_triggered = False
        self.peer_heartbeat_interval = 0.0
        self.sequence = 0
        self.lock = threading.Lock()
        self.send_state_lock = threading.Lock()
        self.send_started_at = 0.0
        self.control_send_lock = threading.Lock()
        self.control_sends_in_flight = set()

    def get_name(self) -> str:
        return self.conn.name

    def record_receive_activity(self):
        """Record transport progress without acquiring the send or sequence locks."""
        with self.activity_lock:
            self.last_activity = time.monotonic()

    def get_last_activity(self):
        """Return the last receive-progress time under the activity lock."""
        with self.activity_lock:
            return self.last_activity

    def next_sequence(self) -> int:
        """Get next sequence number for the connection.

        Sequence is used to detect lost frames.
        """

        with self.lock:
            self.sequence = (self.sequence + 1) & 0xFFFF
            return self.sequence

    def send_handshake(self, frame_type: int):
        """Send HELLO/READY frame"""

        data = {HandshakeKeys.ENDPOINT_NAME: self.local_endpoint.name, HandshakeKeys.TIMESTAMP: time.time()}

        if self.local_endpoint.properties:
            data.update(self.local_endpoint.properties)

        data[HandshakeKeys.FLARE_PROTOCOL] = FLARE_PROTOCOL_VERSION
        data[HandshakeKeys.HEARTBEAT_INTERVAL] = self.heartbeat_interval
        self.send_dict(frame_type, 1, data)

    def send_heartbeat(self, frame_type: int, data: Optional[dict] = None):
        """Send Ping or Pong"""

        if frame_type not in (Types.PING, Types.PONG):
            log.error(f"Heartbeat type must be PING or PONG, not {frame_type}")
            return

        if not self.sfm_endpoint:
            log.debug("Trying to send heartbeat before SFM Endpoint is established")
            return

        stream_id = self.sfm_endpoint.next_stream_id()
        self.send_dict(frame_type, stream_id, data)

    def send_heartbeat_async(self, frame_type: int, data: Optional[dict] = None):
        """Send control heartbeats without blocking frame or timeout processing.

        A synchronous driver write can block behind application data and its
        connection lock. Keep at most one send of each control type in flight
        for this connection; a pending PING/PONG is already sufficient while
        that transport is backpressured.
        """
        with self.control_send_lock:
            if frame_type in self.control_sends_in_flight:
                return
            self.control_sends_in_flight.add(frame_type)

        def send():
            try:
                self.send_heartbeat(frame_type, data)
            except Exception as ex:
                log.debug(f"Heartbeat send failed for {self.conn}: {ex}")
            finally:
                with self.control_send_lock:
                    self.control_sends_in_flight.discard(frame_type)

        try:
            threading.Thread(target=send, name="f3_heartbeat", daemon=True).start()
        except Exception:
            with self.control_send_lock:
                self.control_sends_in_flight.discard(frame_type)
            raise

    def send_data(self, app_id: int, stream_id: int, headers: Optional[dict], payload: BytesAlike):
        """Send user data"""

        prefix = Prefix(0, 0, Types.DATA, 0, 0, app_id, stream_id, 0)
        self.send_frame(prefix, headers, payload)

    def send_dict(self, frame_type: int, stream_id: int, data: dict):
        """Send a dict as payload"""

        prefix = Prefix(0, 0, frame_type, 0, 0, 0, stream_id, 0)

        payload = msgpack.packb(data)
        self.send_frame(prefix, None, payload)

    def send_frame(self, prefix: Prefix, headers: Optional[dict], payload: Optional[BytesAlike]):

        if isinstance(payload, memoryview):
            payload = payload.cast("B") if payload.c_contiguous else bytes(payload)

        headers_bytes = self.headers_to_bytes(headers)
        header_len = len(headers_bytes) if headers_bytes else 0

        length = PREFIX_LEN + header_len

        if payload:
            length += len(payload)

        prefix.length = length
        prefix.header_len = header_len
        prefix.sequence = self.next_sequence()

        use_parts = (
            bool(payload)
            and len(payload) >= _SCATTER_GATHER_THRESHOLD
            and isinstance(self.conn, Connection)
            and type(self.conn).send_frame_parts is not Connection.send_frame_parts
        )

        if use_parts:
            header_buf = bytearray(PREFIX_LEN + header_len)
            prefix.to_buffer(header_buf, 0)
            if headers_bytes:
                header_buf[PREFIX_LEN:] = headers_bytes
            parts = [header_buf, payload]
        else:
            buffer = bytearray(length)
            offset = 0
            prefix.to_buffer(buffer, offset)
            offset += PREFIX_LEN
            if headers_bytes:
                buffer[offset:] = headers_bytes
                offset += header_len
            if payload:
                buffer[offset:] = payload

        log.debug(f"Sending frame: {prefix} on {self.conn}")
        # Only one thread can send data on a connection. Otherwise, the frames may interleave.
        with self.lock:
            with self.send_state_lock:
                self.send_started_at = time.monotonic()
            try:
                if use_parts:
                    self.conn.send_frame_parts(parts)
                else:
                    self.conn.send_frame(buffer)
            finally:
                with self.send_state_lock:
                    self.send_started_at = 0.0

    def get_send_stall_seconds(self) -> float:
        with self.send_state_lock:
            if self.send_started_at <= 0.0:
                return 0.0
            return time.monotonic() - self.send_started_at

    @staticmethod
    def headers_to_bytes(headers: Optional[dict]) -> Optional[bytes]:
        if headers:
            return msgpack.packb(headers)
        else:
            return None
