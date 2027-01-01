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
from asyncio import CancelledError, IncompleteReadError, StreamReader, StreamWriter
from concurrent.futures import Future
from typing import Sequence

from nvflare.fuel.f3.comm_error import CommError
from nvflare.fuel.f3.connection import BytesAlike, Connection
from nvflare.fuel.f3.drivers.aio_context import AioContext
from nvflare.fuel.f3.drivers.connector_info import ConnectorInfo
from nvflare.fuel.f3.drivers.driver_params import DriverParams
from nvflare.fuel.f3.drivers.net_utils import MAX_FRAME_SIZE
from nvflare.fuel.f3.sfm.prefix import PREFIX_LEN, Prefix
from nvflare.security.logging import secure_format_exception

log = logging.getLogger(__name__)
_PREALLOC_LIMIT = 4 * 1024 * 1024
_PENDING_BYTES_LIMIT = 64 * 1024 * 1024
_pending_bytes = 0
_pending_lock = threading.Lock()


class _PendingReservation:
    def __init__(self):
        self.amount = 0

    def reserve(self, n: int):
        global _pending_bytes
        if n <= 0:
            return
        with _pending_lock:
            if self.amount + n > _PREALLOC_LIMIT:
                raise CommError(
                    CommError.BAD_DATA,
                    f"Pre-handshake frame pending bytes limit exceeded ({self.amount + n} > {_PREALLOC_LIMIT})",
                )
            if _pending_bytes + n > _PENDING_BYTES_LIMIT:
                raise CommError(
                    CommError.BAD_DATA,
                    f"Pre-handshake pending bytes limit exceeded ({_pending_bytes + n} > {_PENDING_BYTES_LIMIT})",
                )
            _pending_bytes += n
            self.amount += n

    def release(self):
        global _pending_bytes
        with _pending_lock:
            amount = self.amount
            if amount <= 0:
                return
            self.amount = 0
            _pending_bytes = max(0, _pending_bytes - amount)


class AioConnection(Connection):
    prefers_bytes_payload = True

    def __init__(
        self,
        connector: ConnectorInfo,
        aio_ctx: AioContext,
        reader: StreamReader,
        writer: StreamWriter,
        secure: bool = False,
    ):
        super().__init__(connector)
        self.reader = reader
        self.writer = writer
        self.aio_ctx = aio_ctx
        self.closing = False
        self.secure = secure
        self.conn_props = self._get_aio_properties()

    def get_conn_properties(self) -> dict:
        return self.conn_props

    def close(self):
        self.aio_ctx.get_event_loop().call_soon_threadsafe(self._close)

    def force_close(self):
        """Return a future reporting the abort outcome from the transport loop."""
        completion = Future()

        def abort():
            if not completion.set_running_or_notify_cancel():
                return
            try:
                self._force_close()
            except Exception as ex:
                completion.set_exception(ex)
            else:
                completion.set_result(None)

        self.aio_ctx.get_event_loop().call_soon_threadsafe(abort)
        return completion

    def _force_close(self):
        if not self.writer:
            return
        self.writer.transport.abort()
        self.closing = True

    def _close(self):
        # A graceful close can wait forever for a peer that stopped reading.
        # During driver shutdown, discard queued writes so its connection
        # handlers and listener can finish without depending on that peer.
        if self.writer and self.connector.driver.is_stopping():
            self._force_close()
            return

        if self.closing:
            return
        self.closing = True

        if not self.writer:
            return

        self.writer.close()

    def send_frame(self, frame: BytesAlike):
        try:
            self.aio_ctx.run_coro(self._async_send_frame(frame))
        except Exception as ex:
            log.error(f"Error calling send coroutine for connection {self}: {secure_format_exception(ex)}")

    def send_frame_parts(self, parts: Sequence[BytesAlike]):
        safe_parts = []
        for p in parts:
            if isinstance(p, bytearray):
                safe_parts.append(bytes(p))
            elif isinstance(p, memoryview):
                if p.readonly and isinstance(p.obj, bytes) and p.c_contiguous:
                    safe_parts.append(memoryview(p).cast("B"))
                else:
                    safe_parts.append(bytes(p))
            else:
                safe_parts.append(p)
        try:
            self.aio_ctx.run_coro(self._async_send_frame_parts(safe_parts))
        except Exception as ex:
            log.error(f"Error calling send coroutine for connection {self}: {secure_format_exception(ex)}")

    def _process_frame_with_release(self, frame: BytesAlike, release):
        receiver = self.frame_receiver
        if receiver is None:
            release()
            log.error(f"Frame receiver not registered for {self}")
            return
        with_release = getattr(receiver, "process_frame_with_release", None)
        if callable(with_release):
            with_release(frame, release)
            return
        try:
            receiver.process_frame(frame)
        finally:
            release()

    async def read_loop(self):
        try:
            while not self.closing:
                reservation = _PendingReservation()
                try:
                    frame = await self._async_read_frame(reservation=reservation)
                except BaseException:
                    reservation.release()
                    raise
                try:
                    if reservation.amount:
                        self._process_frame_with_release(frame, reservation.release)
                    else:
                        self.process_frame(frame)
                except BaseException:
                    reservation.release()
                    raise

        except IncompleteReadError:
            if log.isEnabledFor(logging.DEBUG):
                closer = "locally" if self.closing else "by peer"
                log.debug(f"Connection {self} is closed {closer}")
        except CancelledError as error:
            log.debug(f"Connection {self} is closed by peer: {error}")
        except Exception as ex:
            log.error(f"Read error for connection {self}: {secure_format_exception(ex)}")

    # Internal methods

    async def _async_send_frame(self, frame: BytesAlike):
        try:
            self.writer.write(frame)
            await self.writer.drain()
        except Exception as ex:
            if not self.closing:
                log.error(f"Error sending frame for connection {self}: {secure_format_exception(ex)}")

    async def _async_send_frame_parts(self, parts: Sequence[BytesAlike]):
        try:
            self.writer.writelines(parts)
            await self.writer.drain()
        except Exception as ex:
            if not self.closing:
                log.error(f"Error sending frame for connection {self}: {secure_format_exception(ex)}")

    async def _async_read_frame(self, reservation: _PendingReservation = None):
        prefix_buf = bytearray(PREFIX_LEN)
        await self._read_into_with_progress(prefix_buf, 0, PREFIX_LEN)
        prefix = Prefix.from_bytes(prefix_buf)

        # Prefix only message
        if prefix.length == PREFIX_LEN:
            if reservation is not None and not self.handshake_complete:
                reservation.reserve(PREFIX_LEN)
            return prefix_buf

        if prefix.length < PREFIX_LEN:
            raise CommError(CommError.BAD_DATA, f"Frame length below prefix size ({prefix.length} < {PREFIX_LEN})")

        if prefix.length > MAX_FRAME_SIZE:
            raise CommError(CommError.BAD_DATA, f"Frame exceeds limit ({prefix.length} > {MAX_FRAME_SIZE}")

        if prefix.length <= _PREALLOC_LIMIT and self.handshake_complete:
            frame = bytearray(prefix.length)
            frame[0:PREFIX_LEN] = prefix_buf
            await self._read_into_with_progress(frame, PREFIX_LEN, prefix.length - PREFIX_LEN)
            return frame

        frame = bytearray(prefix_buf)
        await self._read_growing_with_progress(
            frame,
            prefix.length,
            track_pending=not self.handshake_complete,
            reservation=reservation,
        )
        return frame

    async def _read_into_with_progress(self, buffer: bytearray, offset: int, length: int):
        view = memoryview(buffer)[offset : offset + length]
        pos = 0
        while pos < length:
            chunk = await self.reader.read(length - pos)
            if not chunk:
                raise IncompleteReadError(bytes(buffer[: offset + pos]), offset + length)
            n = len(chunk)
            view[pos : pos + n] = chunk
            pos += n
            self.report_receive_progress()

    async def _read_growing_with_progress(
        self,
        buffer: bytearray,
        total_length: int,
        track_pending: bool = False,
        reservation: _PendingReservation = None,
    ):
        own_reservation = reservation is None
        if own_reservation:
            reservation = _PendingReservation()

        try:
            if track_pending:
                reservation.reserve(len(buffer))
            while len(buffer) < total_length:
                chunk = await self.reader.read(total_length - len(buffer))
                if not chunk:
                    raise IncompleteReadError(bytes(buffer), total_length)
                if track_pending:
                    if self.handshake_complete:
                        reservation.release()
                        track_pending = False
                    else:
                        reservation.reserve(len(chunk))
                buffer.extend(chunk)
                self.report_receive_progress()
            if track_pending and self.handshake_complete:
                reservation.release()
        except BaseException:
            reservation.release()
            raise
        finally:
            if own_reservation:
                reservation.release()

    def _get_aio_properties(self) -> dict:

        conn_props = {}
        if not self.writer:
            return conn_props

        fileno = 0
        local_addr = self.writer.get_extra_info("sockname", "")
        if isinstance(local_addr, tuple):
            local_addr = f"{local_addr[0]}:{local_addr[1]}"
        else:
            sock = self.writer.get_extra_info("socket", None)
            if sock:
                fileno = sock.fileno()
            local_addr = f"{local_addr}:{fileno}"

        peer_addr = self.writer.get_extra_info("peername", "")
        if isinstance(peer_addr, tuple):
            peer_addr = f"{peer_addr[0]}:{peer_addr[1]}"
        else:
            peer_addr = f"{peer_addr}:{fileno}"

        conn_props[DriverParams.LOCAL_ADDR.value] = local_addr
        conn_props[DriverParams.PEER_ADDR.value] = peer_addr

        ssl_object = self.writer.get_extra_info("ssl_object")
        self.record_peer(conn_props, ssl_object.getpeercert(binary_form=True) if ssl_object else None, self.secure)

        return conn_props
