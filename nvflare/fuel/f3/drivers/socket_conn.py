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
import errno
import logging
import select
import socket
import time
from socketserver import BaseRequestHandler
from typing import Any, Sequence, Union

from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.comm_error import CommError
from nvflare.fuel.f3.connection import BytesAlike, Connection
from nvflare.fuel.f3.drivers.driver import ConnectorInfo
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.net_utils import MAX_FRAME_SIZE
from nvflare.fuel.f3.sfm.prefix import PREFIX_LEN, Prefix
from nvflare.security.logging import secure_format_exception

log = logging.getLogger(__name__)


class SocketConnection(Connection):
    def __init__(self, sock: Any, connector: ConnectorInfo, secure: bool = False):
        super().__init__(connector)
        self.sock = sock
        self.secure = secure
        self.closing = False
        config = CommConfigurator()
        if config.get_tcp_no_delay(True):
            self._set_tcp_no_delay()
        self.conn_props = self._get_socket_properties()
        self.send_timeout = config.get_streaming_send_timeout(30.0)

    def _set_tcp_no_delay(self):
        """Disable Nagle's algorithm.

        The cellnet request/reply pattern ping-pongs small frames (requests,
        final chunks, stream ACKs). With Nagle enabled, each such frame can
        stall behind the peer's delayed ACK (40-200ms), which dominates
        per-request latency on real networks. Bulk chunk frames are ~1MiB,
        so disabling Nagle does not increase small-packet load on the data
        path. Can be turned off with tcp_no_delay: false in comm_config.
        """
        if getattr(self.sock, "family", None) not in (socket.AF_INET, socket.AF_INET6):
            return
        try:
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError as ex:
            log.debug(f"cannot set TCP_NODELAY on connection: {ex}")

    def get_conn_properties(self) -> dict:
        return self.conn_props

    def close(self):
        self.closing = True

        if self.sock:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError as error:
                log.debug(f"Connection {self} is already closed: {error}")

            self.sock.close()

    def send_frame(self, frame: BytesAlike):
        self._send_with_error_handling(lambda: self._send_with_timeout(frame, self.send_timeout))

    def send_frame_parts(self, parts: Sequence[BytesAlike]):
        self._send_with_error_handling(lambda: self._send_parts_with_timeout(parts, self.send_timeout))

    def _send_with_error_handling(self, send_fn):
        try:
            send_fn()
        except CommError as error:
            if not self.closing:
                # A send timeout may occur after partial bytes are already written to the stream.
                # Close the connection to avoid frame-boundary desync on subsequent sends.
                if error.code == CommError.TIMEOUT:
                    self.close()
                raise
        except Exception as ex:
            if not self.closing:
                if self._is_timeout_exception(ex):
                    self.close()
                    raise CommError(
                        CommError.TIMEOUT,
                        f"send_frame timeout on conn {self}: {secure_format_exception(ex)}",
                    )
                if self._is_closed_socket_exception(ex):
                    raise CommError(
                        CommError.CLOSED,
                        f"Connection {self.name} is closed while sending: {secure_format_exception(ex)}",
                    )
                raise CommError(CommError.ERROR, f"Error sending frame on conn {self}: {secure_format_exception(ex)}")

    @staticmethod
    def _is_timeout_exception(ex: Exception) -> bool:
        return isinstance(ex, (TimeoutError, socket.timeout))

    @staticmethod
    def _is_closed_socket_exception(ex: Exception) -> bool:
        if isinstance(ex, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return True

        if isinstance(ex, OSError):
            return ex.errno in {
                errno.EPIPE,
                errno.ECONNRESET,
                errno.ENOTCONN,
                errno.ECONNABORTED,
                errno.EBADF,
                errno.ESHUTDOWN,
            }

        return False

    def _send_with_timeout(self, frame: BytesAlike, timeout_sec: float):
        self._send_parts_with_timeout((frame,), timeout_sec)

    def _send_parts_with_timeout(self, parts: Sequence[BytesAlike], timeout_sec: float):
        views = []
        for p in parts:
            if isinstance(p, memoryview):
                mv = p.cast("B") if p.c_contiguous else memoryview(bytes(p))
            else:
                mv = memoryview(p)
            if len(mv):
                views.append(mv)
        if not views:
            return

        deadline = time.monotonic() + timeout_sec
        use_sendmsg = len(views) > 1 and not self.secure and hasattr(self.sock, "sendmsg")
        dontwait = getattr(socket, "MSG_DONTWAIT", 0) if not self.secure else 0
        idx = 0
        while idx < len(views):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CommError(CommError.TIMEOUT, f"send_frame timeout after {timeout_sec} seconds on {self.name}")

            _, writable, _ = select.select([], [self.sock], [], remaining)
            if not writable:
                raise CommError(CommError.TIMEOUT, f"send_frame timeout after {timeout_sec} seconds on {self.name}")

            try:
                if use_sendmsg:
                    sent = self.sock.sendmsg(views[idx:], [], dontwait) if dontwait else self.sock.sendmsg(views[idx:])
                elif dontwait:
                    sent = self.sock.send(views[idx], dontwait)
                else:
                    # shortcut: SSLSocket forbids MSG_DONTWAIT; changing shared socket timeout breaks concurrent read_into
                    sent = self.sock.send(views[idx])
            except BlockingIOError:
                continue
            except OSError as ex:
                if ex.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    continue
                raise

            if sent <= 0:
                raise CommError(CommError.CLOSED, f"Connection {self.name} is closed while sending")

            while idx < len(views) and sent >= len(views[idx]):
                sent -= len(views[idx])
                idx += 1
            if idx < len(views) and sent:
                views[idx] = views[idx][sent:]

    def read_loop(self):
        try:
            self.read_frame_loop()
        except CommError as error:
            if error.code == CommError.CLOSED:
                log.debug(f"Connection {self.name} is closed by peer")
            else:
                log.debug(f"Connection {self.name} is closed due to error: {error}")
        except Exception as ex:
            if self.closing:
                log.debug(f"Connection {self.name} is closed")
            else:
                log.debug(f"Connection {self.name} is closed due to error: {secure_format_exception(ex)}")

    def read_frame_loop(self):
        # read_frame throws exception on stale/bad connection so this is not a dead loop
        while not self.closing:
            frame = self.read_frame()
            self.process_frame(frame)

    def read_frame(self) -> BytesAlike:

        prefix_buf = bytearray(PREFIX_LEN)
        self.read_into(prefix_buf, 0, PREFIX_LEN)
        prefix = Prefix.from_bytes(prefix_buf)

        if prefix.length == PREFIX_LEN:
            return prefix_buf

        if prefix.length < PREFIX_LEN:
            raise CommError(CommError.BAD_DATA, f"Frame length below prefix size ({prefix.length} < {PREFIX_LEN})")

        if prefix.length > MAX_FRAME_SIZE:
            raise CommError(CommError.BAD_DATA, f"Frame exceeds limit ({prefix.length} > {MAX_FRAME_SIZE}")

        frame = bytearray(prefix.length)
        frame[0:PREFIX_LEN] = prefix_buf
        self.read_into(frame, PREFIX_LEN, prefix.length - PREFIX_LEN)

        return frame

    def read_into(self, buffer: BytesAlike, offset: int, length: int):
        view = buffer if isinstance(buffer, memoryview) else memoryview(buffer)
        if offset:
            view = view[offset:]

        remaining = length
        while remaining:
            n = self.sock.recv_into(view, remaining)
            if n == 0:
                raise CommError(CommError.CLOSED, f"Connection {self.name} is closed by peer")
            self.report_receive_progress()
            view = view[n:]
            remaining -= n

    @staticmethod
    def _format_address(addr: Union[str, tuple], fileno: int) -> str:

        if isinstance(addr, tuple):
            result = f"{addr[0]}:{addr[1]}"
        else:
            result = f"{addr}:{fileno}"

        return result

    def _get_socket_properties(self) -> dict:
        conn_props = {}

        try:
            peer = self.sock.getpeername()
            fileno = self.sock.fileno()
        except OSError as ex:
            peer = "N/A"
            fileno = 0
            log.debug(f"getpeername() error: {secure_format_exception(ex)}")

        conn_props[DriverParams.PEER_ADDR.value] = self._format_address(peer, fileno)

        local = self.sock.getsockname()
        conn_props[DriverParams.LOCAL_ADDR.value] = self._format_address(local, fileno)

        if self.secure:
            self.record_peer(conn_props, self.sock.getpeercert(binary_form=True), secure=True)

        return conn_props


class ConnectionHandler(BaseRequestHandler):
    def handle(self):
        driver = self.server.driver
        if not driver.register_pending_socket(self.request):
            return
        # A silent TLS peer must not block the listener's accept/shutdown loop.
        try:
            if self.server.ssl_context:
                # Honor the connector timeout; default to asyncio's TLS handshake budget.
                timeout = self.server.connector.params.get(DriverParams.CONNECT_TIMEOUT, 60.0)
                self.request.settimeout(float(timeout) if timeout is not None else None)
                self.request.do_handshake()
                self.request.settimeout(None)
        except OSError as ex:
            log.debug(f"TLS handshake failed: {secure_format_exception(ex)}")
            return
        finally:
            driver.release_pending_socket(self.request)

        # noinspection PyUnresolvedReferences
        connection = SocketConnection(self.request, self.server.connector, self.server.ssl_context)
        # noinspection PyUnresolvedReferences
        if not driver.add_connection(connection):
            return
        connection.read_loop()
        driver.close_connection(connection)
