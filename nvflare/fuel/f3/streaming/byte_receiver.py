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
import math
import threading
from collections import deque
from typing import Callable, Deque, Dict, Optional, Tuple

from nvflare.fuel.f3.cellnet.core_cell import CoreCell
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.registry import Callback, Registry
from nvflare.fuel.f3.comm_config import CommConfigurator
from nvflare.fuel.f3.connection import BytesAlike
from nvflare.fuel.f3.message import Message
from nvflare.fuel.f3.mpm import MainProcessMonitor
from nvflare.fuel.f3.stats_pool import StatsPoolManager
from nvflare.fuel.f3.streaming.deadline_scheduler import DeadlineScheduler
from nvflare.fuel.f3.streaming.stream_const import (
    EOS,
    STREAM_ACK_TOPIC,
    STREAM_CHANNEL,
    STREAM_CHUNK_SIZE,
    STREAM_DATA_TOPIC,
    STREAM_ERROR_TOPIC,
    STREAM_WINDOW_SIZE,
    StreamDataType,
    StreamHeaderKey,
)
from nvflare.fuel.f3.streaming.stream_types import Stream, StreamError, StreamFuture, StreamSessionInactive
from nvflare.fuel.f3.streaming.stream_utils import ONE_MB, stream_stats_category, stream_thread_pool

log = logging.getLogger(__name__)

MIN_OUT_SEQ_CHUNKS = 16
# Upper bound on the out-of-sequence tolerance derived from a peer's
# WINDOW_SIZE/CHUNK_SIZE headers. Those headers are hints, and an unbounded
# ratio would let a peer size this receiver's reassembly buffer at will. A site
# that legitimately needs more can raise streaming_max_out_seq_chunks in its own
# config, which is not capped.
MAX_PEER_DERIVED_OUT_SEQ_CHUNKS = 1024
# Headerless legacy senders can use windows smaller than the new sender
# default. Keep their receiver-side fallback at the historical 4 MiB so an
# ACK is sent before those senders exhaust their flow-control window.
ACK_INTERVAL = 4 * ONE_MB
READ_TIMEOUT = 300
COMPLETED_TASK_TTL = 60.0
FAILED_NON_RELIABLE_TASK_TTL = 5.0
RETRY_WAIT = 5.0
# Hard cap on the peer-requested retry window: the sender's RETRY_TIMEOUT and
# RETRY_WAIT headers are hints, and an unbounded value would let a peer pin
# completed tasks in memory indefinitely.
MAX_COMPLETED_TASK_TTL = 3600.0
COUNTER_NAME_RECEIVED = "received"

# Read result status
RESULT_DATA = 0
RESULT_NO_DATA = 1
RESULT_EOS = 2


def _abbrev(value, limit: int = 64) -> str:
    # for logging peer-controlled header values, which can be arbitrarily large
    text = repr(value)
    if len(text) > limit:
        text = f"{text[:limit]}...({len(text)} chars)"
    return text


def required_out_seq_chunks(window_size: int, chunk_size: int) -> int:
    """Return the out-of-sequence tolerance needed for a sender's flow-control window.

    Inbound frames are dispatched to a thread pool (ConnManager.process_frame), so
    chunks that arrive in order can still be *processed* out of order, with a depth
    that grows under scheduling jitter. The depth is bounded by how many chunks the
    sender may have unacked, which is what its flow-control window governs.
    TxTask coalesces short reads so every non-final frame is chunk_size bytes and
    pauses while ``window > window_size``. The EOS path may add one final frame,
    while the missing expected frame is never stored in out_seq_chunks. Therefore
    ``ceil(window_size / chunk_size) + 1`` slots cover both divisible and
    non-divisible windows. Tolerating fewer aborts healthy streams under load --
    the FLARE-3093 regression, where a 64 MiB default window put far more than 16
    chunks in flight.

    The result is capped at MAX_PEER_DERIVED_OUT_SEQ_CHUNKS because window_size and
    chunk_size may be adopted from peer-supplied headers.
    """
    if chunk_size <= 0:
        return MIN_OUT_SEQ_CHUNKS
    window_chunks = (window_size + chunk_size - 1) // chunk_size
    return max(MIN_OUT_SEQ_CHUNKS, min(window_chunks + 1, MAX_PEER_DERIVED_OUT_SEQ_CHUNKS))


class RxTask:
    """Receiving task for ByteStream"""

    rx_task_map: Dict[Tuple[str, int], "RxTask"] = {}
    map_lock = threading.Lock()
    cleanup_scheduler = DeadlineScheduler()
    _shutting_down = False

    def __init__(self, sid: int, origin: str, cell: CoreCell, reliable: bool = False):
        self.sid = sid
        self.origin = origin
        self.reliable = reliable
        self.cell = cell

        self.channel = None
        self.topic = None
        self.headers = None
        self.size = 0

        # The reassembled chunks in a double-ended queue
        self.chunks: Deque[Tuple[bool, BytesAlike]] = deque()
        self.chunk_offset = 0  # Start of the remaining data for partially read left-most chunk

        # Out-of-sequence chunks to be assembled
        self.out_seq_chunks: Dict[int, Tuple[bool, BytesAlike]] = {}
        self.stream_future = None
        self.admin_transport_grant = None
        self.reply_target_peer = None
        self.sender_flow_control_received = False
        self.next_seq = 0
        self.offset = 0
        self.received_offset = 0
        self.offset_ack = 0
        self.seq = -1
        self.seq_ack = -1
        self.waiter = threading.Event()
        self.lock = threading.Lock()
        self.ack_lock = threading.Lock()
        self.eos = False
        self.completed = False
        self.failed = False
        self.error = None
        self.error_msg = None
        self.error_type = None
        self.error_notified = False  # protected by ack_lock, like the ack state
        self.stop_lock = threading.RLock()
        self.cleanup_deadline = None

        config = CommConfigurator()
        self.timeout = config.get_streaming_read_timeout(READ_TIMEOUT)
        self.chunk_size = config.get_streaming_chunk_size(STREAM_CHUNK_SIZE)
        self.window_size = config.get_streaming_window_size(STREAM_WINDOW_SIZE)
        self.ack_interval = config.get_streaming_ack_interval(ACK_INTERVAL)
        required_max_out_seq = required_out_seq_chunks(self.window_size, self.chunk_size)
        configured_max_out_seq = config.get_streaming_max_out_seq_chunks(None)
        self.max_out_seq_is_configured = configured_max_out_seq is not None
        self.max_out_seq = configured_max_out_seq if self.max_out_seq_is_configured else required_max_out_seq
        self.completed_task_ttl = config.get_streaming_retry_timeout(
            COMPLETED_TASK_TTL
        ) + config.get_streaming_retry_wait(RETRY_WAIT)
        if not math.isfinite(self.completed_task_ttl) or self.completed_task_ttl < 0:
            log.warning("Ignoring invalid local retry window; using default receive retention")
            self.completed_task_ttl = COMPLETED_TASK_TTL + RETRY_WAIT

    def __str__(self):
        return f"Rx[SID:{self.sid} from {self.origin} for {self.channel}/{self.topic} Size: {self.size}]"

    @classmethod
    def find_or_create_task(cls, message: Message, cell: CoreCell) -> Optional["RxTask"]:

        sid = message.get_header(StreamHeaderKey.STREAM_ID)
        origin = message.get_header(MessageHeaderKey.ORIGIN)
        reliable = message.get_header(StreamHeaderKey.RELIABLE, False)
        error = message.get_header(StreamHeaderKey.ERROR_MSG, None)
        task_to_stop = None
        grant = message.get_prop(MessagePropKey.ADMIN_TRANSPORT_GRANT)
        reply_target_peer = grant.peer if grant is not None else message.get_prop(MessagePropKey.TARGET_AUTH_PEER)

        with cls.map_lock:
            if cls._shutting_down:
                return None
            task = cls.rx_task_map.get((origin, sid), None)
            if not task:
                if error:
                    log.warning(f"Received error for non-existing stream: SID {sid} from {origin}")
                    return None

                task = RxTask(sid, origin, cell, reliable)
                task.admin_transport_grant = grant
                task.reply_target_peer = reply_target_peer
                # Routing and correlation headers are repeated on every frame.
                # Preserve them immediately so errors raised before sequence 0
                # can still be correlated by the sender.
                task.channel = message.get_header(StreamHeaderKey.CHANNEL)
                task.topic = message.get_header(StreamHeaderKey.TOPIC)
                task.headers = message.headers
                cls.rx_task_map[(origin, sid)] = task
            elif task.admin_transport_grant is not grant or task.reply_target_peer != reply_target_peer:
                return None
            elif error:
                task_to_stop = task

        if task_to_stop:
            task_to_stop.stop(StreamError(f"{task_to_stop} Received error from {origin}: {error}"), notify=False)
            return None

        return task

    def read(self, size: int) -> BytesAlike:

        count = 0
        while True:
            result_code, result = self._try_to_read(size)
            if result_code == RESULT_EOS:
                return EOS
            elif result_code == RESULT_DATA:
                return result

            # result_code == RESULT_NO_DATA Block until chunks are received
            if count > 0:
                log.warning(f"{self} Read block is unblocked multiple times: {count}")

            if not self.waiter.wait(self.timeout):
                error = StreamError(f"{self} read timed out after {self.timeout} seconds")
                self.stop(error)
                raise error

            count += 1

    def process_chunk(self, message: Message) -> bool:
        """Returns True if a new stream is created"""

        with self.stop_lock:
            failed = self.failed
            error_msg = self.error_msg
            completed = self.completed
        if failed:
            if self.reliable and error_msg:
                self._send_error(error_msg, self.error_type)
            return False

        if completed:
            # The task is kept in the map for the retry window only to re-ACK retried chunks
            if self.reliable:
                self._send_ack(self._get_ack_offset(), self.seq)
            return False

        new_stream = False
        ack_to_send = None
        stop_error = None
        should_stop = False
        duplicate_start = False
        with self.lock:
            seq = message.get_header(StreamHeaderKey.SEQUENCE)
            if seq == 0:
                if self.stream_future:
                    log.warning(f"{self} Received duplicate chunk 0, ignored")
                    if self.reliable:
                        ack_to_send = (self._get_ack_offset(), self.seq)
                    duplicate_start = True
                else:
                    self._handle_new_stream(message)
                    new_stream = True
            elif not self.stream_future and not self.sender_flow_control_received:
                # Sequence 0 can be delayed by ConnManager's frame-processing pool.
                # New senders repeat these headers so the reassembly limit can be
                # raised before admitting later chunks.
                self._update_sender_flow_control(message)

            if not duplicate_start:
                should_stop, ack_to_send, stop_error = self._handle_incoming_data(seq, message)

        if ack_to_send:
            self._send_ack(*ack_to_send)

        if stop_error:
            self.stop(stop_error)
        elif should_stop:
            self.stop()

        return new_stream and not stop_error

    def _handle_new_stream(self, message: Message):
        self.channel = message.get_header(StreamHeaderKey.CHANNEL)
        self.topic = message.get_header(StreamHeaderKey.TOPIC)
        self.headers = message.headers
        self.size = message.get_header(StreamHeaderKey.SIZE, 0)
        self._update_sender_flow_control(message)

        retry_timeout = message.get_header(StreamHeaderKey.RETRY_TIMEOUT, None)
        retry_wait = message.get_header(StreamHeaderKey.RETRY_WAIT, None)
        if retry_timeout is not None and retry_wait is not None:
            # The sender's retry window is a peer-supplied hint: validate and
            # clamp it so a bad value cannot crash the chunk handler or pin
            # completed tasks in memory indefinitely.
            try:
                # int headers beyond the float range raise OverflowError;
                # equivalent strings round-trip to inf and are non-finite
                requested_ttl = float(retry_timeout) + float(retry_wait)
            except (TypeError, ValueError, OverflowError):
                requested_ttl = None
            if requested_ttl is None or not math.isfinite(requested_ttl):
                # NaN must not reach the max() below: max(a, nan) is
                # order-dependent, so non-finite values are rejected outright
                log.warning(
                    f"{self} ignoring invalid retry window headers from {self.origin}: "
                    f"{_abbrev(retry_timeout)}/{_abbrev(retry_wait)}"
                )
            else:
                if requested_ttl > MAX_COMPLETED_TASK_TTL:
                    if requested_ttl > self.completed_task_ttl:
                        # warn only when the cap actually lowers the effective
                        # window; otherwise the local config already governs
                        log.warning(
                            f"{self} retry window requested by {self.origin} ({requested_ttl}s) "
                            f"exceeds the {MAX_COMPLETED_TASK_TTL}s cap; raise streaming_retry_timeout "
                            f"on this site if a longer window is needed"
                        )
                    requested_ttl = MAX_COMPLETED_TASK_TTL
                self.completed_task_ttl = max(self.completed_task_ttl, requested_ttl)

        self.stream_future = StreamFuture(self.sid, self.headers)
        self.stream_future.receiving_endpoint = message.get_prop(MessagePropKey.ENDPOINT)
        self.stream_future.receiving_connection = message.get_prop(MessagePropKey.CONNECTION)
        self.stream_future.receiving_admin_grant = self.admin_transport_grant
        self.stream_future.receiving_job_log_streaming_allowed = message.get_prop(
            MessagePropKey.JOB_LOG_STREAMING_ALLOWED
        )
        self.stream_future.reply_target_peer = self.reply_target_peer
        self.stream_future.set_size(self.size)

    def _update_sender_flow_control(self, message: Message):
        has_flow_control_headers = all(
            message.get_header(key, None) is not None
            for key in (
                StreamHeaderKey.CHUNK_SIZE,
                StreamHeaderKey.WINDOW_SIZE,
            )
        )
        self.chunk_size = self._get_sender_parameter(
            message, StreamHeaderKey.CHUNK_SIZE, "streaming_chunk_size", self.chunk_size
        )
        self.window_size = self._get_sender_parameter(
            message, StreamHeaderKey.WINDOW_SIZE, "streaming_window_size", self.window_size
        )
        self.ack_interval = self._get_sender_parameter(
            message, StreamHeaderKey.ACK_INTERVAL, "streaming_ack_interval", self.ack_interval
        )
        if self.chunk_size > 0:
            window_chunks = (self.window_size + self.chunk_size - 1) // self.chunk_size
            if window_chunks + 1 > MAX_PEER_DERIVED_OUT_SEQ_CHUNKS:
                log.warning(
                    f"{self} streaming_window_size {self.window_size} from {self.origin} needs "
                    f"{window_chunks + 1} out-of-sequence chunks, above the "
                    f"{MAX_PEER_DERIVED_OUT_SEQ_CHUNKS} cap; raise streaming_max_out_seq_chunks on this "
                    f"site if this peer's window is legitimate"
                )
        required_max_out_seq = required_out_seq_chunks(self.window_size, self.chunk_size)
        if self.max_out_seq_is_configured:
            if required_max_out_seq > self.max_out_seq:
                log.warning(
                    f"{self} sender flow-control window needs {required_max_out_seq} out-of-sequence chunks, "
                    f"above configured streaming_max_out_seq_chunks {self.max_out_seq}; stream may fail under load"
                )
        else:
            self.max_out_seq = max(self.max_out_seq, required_max_out_seq)
        if self.ack_interval > self.window_size:
            log.warning(
                f"{self} streaming_ack_interval {self.ack_interval} from {self.origin} exceeds "
                f"streaming_window_size {self.window_size}; using {self.window_size}"
            )
            self.ack_interval = self.window_size
        self.sender_flow_control_received = has_flow_control_headers

    def _get_sender_parameter(
        self,
        message: Message,
        header_key: str,
        parameter_name: str,
        local_value: int,
        allow_non_positive: bool = False,
    ) -> int:
        value = message.get_header(header_key, None)
        if value is None:
            return local_value

        if isinstance(value, bool) or not isinstance(value, int) or (value <= 0 and not allow_non_positive):
            log.warning(f"{self} ignoring invalid {parameter_name} header from {self.origin}: {_abbrev(value)}")
            return local_value
        return value

    def _handle_incoming_data(
        self, seq: int, message: Message
    ) -> Tuple[bool, Optional[Tuple[int, int]], Optional[StreamError]]:

        data_type = message.get_header(StreamHeaderKey.DATA_TYPE)

        last_chunk = data_type == StreamDataType.FINAL
        ack_to_send = None

        if seq < self.next_seq:
            log.debug(f"{self} Duplicate chunk ignored {seq=}")
            if self.reliable:
                ack_to_send = (self._get_ack_offset(), self.seq)
            return False, ack_to_send, None

        if seq == self.next_seq:
            self._append(seq, (last_chunk, message.payload))

            # Try to reassemble out-of-seq chunks
            while self.next_seq in self.out_seq_chunks:
                chunk = self.out_seq_chunks.pop(self.next_seq)
                self._append(self.next_seq, chunk)
        else:
            # Save out-of-seq chunks
            if len(self.out_seq_chunks) >= self.max_out_seq:
                return (
                    False,
                    None,
                    StreamError(f"{self} Too many out-of-sequence chunks: {len(self.out_seq_chunks)}"),
                )
            else:
                if seq not in self.out_seq_chunks:
                    self.out_seq_chunks[seq] = last_chunk, message.payload
                else:
                    log.warning(f"{self} Duplicate out-of-seq chunk ignored {seq=}")
                    if self.reliable:
                        ack_to_send = (self._get_ack_offset(), self.seq)

        # If all chunks are lined up and last chunk received, the task can be deleted
        should_stop = False
        if not self.out_seq_chunks and self.chunks:
            last_chunk, _ = self.chunks[-1]
            if last_chunk:
                should_stop = True

        return should_stop, ack_to_send, None

    def stop(self, error: StreamError = None, notify=True):

        if not error:
            ack_to_send = None
            schedule_remove = False
            remove_now = False
            with self.stop_lock:
                if self.completed or self.failed:
                    return

                with self.lock:
                    ack_offset = self.received_offset
                    ack_seq = self.seq
                    with self.ack_lock:
                        needs_ack = ack_seq != self.seq_ack or ack_offset > self.offset_ack
                if needs_ack:
                    ack_to_send = (ack_offset, ack_seq)
                # completed also marks the trailing and post-completion
                # flow-control ACKs of a non-reliable stream as advisory: the
                # non-reliable sender finishes at send-completion and never
                # waits for them (see _send_ack).
                self.completed = True
                if self.reliable:
                    schedule_remove = True
                else:
                    remove_now = True

            if ack_to_send:
                self._send_ack(*ack_to_send)
            if schedule_remove:
                self._schedule_remove_task()
            elif remove_now:
                self._remove_task()
            return

        schedule_remove = False
        cleanup_ttl = None
        with self.stop_lock:
            if self.failed:
                return

            # Byte receipt can complete before the consumer validates the
            # assembled stream. Preserve and report a consumer failure even
            # if the receive future already contains the assembled bytes.
            completed_before_error = self.completed

            # failed must be set last: _try_to_read reads it without stop_lock and
            # expects error/error_msg to be populated once failed is observed
            self.error = error
            self.error_msg = str(error)
            self.error_type = type(error).__name__
            self.failed = True
            if completed_before_error:
                # Success cleanup has already been scheduled (reliable) or the
                # task has already left the map (non-reliable).
                pass
            elif self.reliable:
                schedule_remove = True
            else:
                # Retain a short-lived tombstone so chunks already in flight do
                # not recreate the task and amplify errors.
                schedule_remove = True
                cleanup_ttl = FAILED_NON_RELIABLE_TASK_TTL

        if self.headers:
            optional = self.headers.get(StreamHeaderKey.OPTIONAL, False)
        else:
            optional = False

        msg = f"Stream error: {error}"
        if optional:
            log.debug(msg)
        else:
            log.error(msg)

        if self.stream_future:
            self.stream_future.set_exception(error)

        if not self.waiter.is_set():
            self.waiter.set()

        if notify:
            self._send_error(str(error), type(error).__name__)

        if schedule_remove:
            self._schedule_remove_task(cleanup_ttl)

    def _send_error(self, error_msg: str, error_type: str = None):
        # Only a re-notification of an error that was already delivered is optional: the
        # first error notification is required, and a failed first attempt keeps retries
        # at ERROR (mirrors _send_ack). A retained failed task re-notifies on every
        # retried chunk, and at job teardown those re-notifications race the sender's
        # cells going away. As with ACKs, "delivered" means accepted by the first hop.
        with self.ack_lock:
            already_notified = self.error_notified
        log_func = log.debug if already_notified else log.error
        message = Message()

        headers = {
            StreamHeaderKey.STREAM_ID: self.sid,
            StreamHeaderKey.DATA_TYPE: StreamDataType.ERROR,
            StreamHeaderKey.ERROR_MSG: error_msg,
            StreamHeaderKey.CHANNEL: self.channel,
            StreamHeaderKey.TOPIC: self.topic,
        }
        if error_type:
            headers[StreamHeaderKey.ERROR_TYPE] = error_type
        req_id = (self.headers or {}).get(StreamHeaderKey.STREAM_REQ_ID)
        if req_id:
            headers[StreamHeaderKey.STREAM_REQ_ID] = req_id
        message.add_headers(headers)
        if self.reply_target_peer is not None:
            message.set_prop(MessagePropKey.TARGET_AUTH_PEER, self.reply_target_peer)
        delivered = True
        # Keep the ACK-topic copy for pre-2.9 senders, which only consume
        # receiver errors in TxTask.handle_ack. New senders consume the
        # dedicated ERROR topic for request/reply correlation.
        for topic in (STREAM_ERROR_TOPIC, STREAM_ACK_TOPIC):
            try:
                errors = self.cell.fire_and_forget(
                    STREAM_CHANNEL, topic, self.origin, message, optional=already_notified
                )
            except Exception as ex:
                delivered = False
                log_func(f"{self} failed to send error on {topic} to {self.origin}: {ex}")
                continue
            errors = errors or {}
            error = errors.get(self.origin)
            if error:
                delivered = False
                log_func(f"{self} failed to send error on {topic} to {self.origin}: {error}")

        if delivered:
            with self.ack_lock:
                self.error_notified = True

    def _remove_task(self):
        with self.stop_lock:
            if self.cleanup_deadline:
                self.cleanup_deadline.cancel()
                self.cleanup_deadline = None

        with RxTask.map_lock:
            task = RxTask.rx_task_map.get((self.origin, self.sid))
            if task is self:
                RxTask.rx_task_map.pop((self.origin, self.sid), None)

    def _schedule_remove_task(self, ttl: float = None):
        with self.stop_lock:
            if self.cleanup_deadline:
                return
            try:
                self.cleanup_deadline = self.cleanup_scheduler.schedule(
                    self.completed_task_ttl if ttl is None else ttl,
                    self._remove_task,
                )
            except RuntimeError:
                # A PID/thread limit can prevent the first worker from starting.
                # Do not lose an already-ACKed stream's application callback or
                # leave its retained task without any eventual cleanup.
                log.warning("Receive-task cleanup worker unavailable; removing task immediately")
            if self.cleanup_deadline is None:
                self._remove_task()

    @classmethod
    def get_cleanup_stats(cls):
        """Snapshot retained tasks and deadline queue/cancellation/expiry counters."""
        stats = cls.cleanup_scheduler.snapshot()
        with cls.map_lock:
            stats["retained_tasks"] = len(cls.rx_task_map)
        return stats

    @classmethod
    def shutdown(cls):
        """Release receive state after the streaming pools drain at teardown or exit."""
        with cls.map_lock:
            cls._shutting_down = True
            tasks = list(cls.rx_task_map.values())
            cls.rx_task_map.clear()
        cls.cleanup_scheduler.shutdown()
        for task in tasks:
            task._remove_task()

    def _try_to_read(self, size: int) -> Tuple[int, Optional[BytesAlike]]:

        ack_to_send = None
        with self.stop_lock:
            if self.failed:
                raise self.error or StreamError(self.error_msg)

        with self.lock:
            if self.eos:
                return RESULT_EOS, None

            if not self.chunks:
                self.waiter.clear()
                # stop(error) may have set failed and the waiter after the check at the top;
                # re-check after the clear so the wakeup is not lost until the read timeout.
                # stop_lock is not used here as it must not be acquired while holding self.lock.
                if self.failed:
                    raise self.error or StreamError(self.error_msg)
                return RESULT_NO_DATA, None

            # Get the left most chunk
            last_chunk, buf = self.chunks[0]
            if buf is None:
                buf = bytes(0)
            end_offset = self.chunk_offset + size
            if 0 < end_offset < len(buf):
                # Partial read
                result = buf[self.chunk_offset : end_offset]
                self.chunk_offset = end_offset
                final_chunk_consumed = False
            else:
                # Whole chunk is consumed
                if self.chunk_offset:
                    result = buf[self.chunk_offset :]
                else:
                    result = buf

                self.chunk_offset = 0
                self.chunks.popleft()

                if last_chunk:
                    self.eos = True
                final_chunk_consumed = last_chunk

            self.offset += len(result)

            with self.ack_lock:
                ack_lag = self.offset - self.offset_ack
                final_ack_needed = final_chunk_consumed and (self.offset > self.offset_ack or self.seq > self.seq_ack)
            if ack_lag >= self.ack_interval or final_ack_needed:
                ack_to_send = (self.offset, self.seq)

            if self.stream_future:
                self.stream_future.set_progress(self.offset)

        if ack_to_send:
            self._send_ack(*ack_to_send)

        return RESULT_DATA, result

    def _append(self, seq: int, buf: Tuple[bool, BytesAlike]):
        if self.eos:
            log.error(f"{self} Data after EOS is ignored")
            return

        self.chunks.append(buf)
        _last_chunk, payload = buf
        self.received_offset += len(payload) if payload else 0
        if seq <= self.seq:
            log.error(f"Sequence error: {seq} <= {self.seq}")
        self.seq = seq
        self.next_seq += 1

        # Wake up blocking read()
        if not self.waiter.is_set():
            self.waiter.set()

    def _get_ack_offset(self):
        return self.received_offset if self.completed else self.offset

    def _send_ack(self, offset, seq):
        # For a reliable stream, only a re-ACK at or behind state that was sent successfully
        # is optional: the first final ACK is still required even though stop() has already
        # marked the receive task completed, and a failed first attempt keeps retries at
        # ERROR. For a non-reliable stream every ACK after completion is advisory - the
        # sender finishes at send-completion and never waits for them. Note "already acked"
        # means accepted by the first hop, not delivered end-to-end; a mid-route drop is
        # still surfaced by the sender's own retry timeout.
        with self.ack_lock:
            already_acked = seq <= self.seq_ack and offset <= self.offset_ack
        optional = self.completed and (already_acked or not self.reliable)
        log_func = log.debug if optional else log.error
        message = Message()
        message.add_headers(
            {
                StreamHeaderKey.STREAM_ID: self.sid,
                StreamHeaderKey.DATA_TYPE: StreamDataType.ACK,
                StreamHeaderKey.OFFSET: offset,
                StreamHeaderKey.SEQUENCE: seq,
            }
        )
        if self.reply_target_peer is not None:
            message.set_prop(MessagePropKey.TARGET_AUTH_PEER, self.reply_target_peer)
        try:
            errors = self.cell.fire_and_forget(
                STREAM_CHANNEL, STREAM_ACK_TOPIC, self.origin, message, optional=optional
            )
        except Exception as ex:
            log_func(f"{self} failed to ack seq {seq} to {self.origin}: {ex}")
            return False
        else:
            errors = errors or {}
            error = errors.get(self.origin)
            if error:
                log_func(f"{self} failed to ack seq {seq} to {self.origin}: {error}")
                return False

        with self.ack_lock:
            self.offset_ack = max(self.offset_ack, offset)
            self.seq_ack = max(self.seq_ack, seq)
        return True


MainProcessMonitor.add_cleanup_cb(RxTask.shutdown)


class RxStream(Stream):
    """A stream that's used to read streams from the streaming task"""

    def __init__(self, task: RxTask):
        super().__init__(task.size, task.headers)
        self.task = task

    def read(self, size: int) -> bytes:
        if self.closed:
            raise StreamError("Read from closed stream")

        return self.task.read(size)

    def close(self):
        if self.task.stream_future and not self.task.stream_future.done():
            self.task.stream_future.set_result(self.task.offset)
        self.closed = True


class ByteReceiver:

    received_stream_counter_pool = StatsPoolManager.add_counter_pool(
        name="Received_Stream_Counters",
        description="Counters of received streams",
        counter_names=[COUNTER_NAME_RECEIVED],
    )

    received_stream_size_pool = StatsPoolManager.add_msg_size_pool(
        "Received_Stream_Sizes", "Sizes of streams received (MBs)"
    )

    def __init__(self, cell: CoreCell):
        self.cell = cell
        self.cell.register_request_cb(channel=STREAM_CHANNEL, topic=STREAM_DATA_TOPIC, cb=self._data_handler)
        self.registry = Registry()

    def register_callback(self, channel: str, topic: str, stream_cb: Callable, *args, **kwargs):
        if not callable(stream_cb):
            raise StreamError(f"specified stream_cb {type(stream_cb)} is not callable")

        self.registry.set(channel, topic, Callback(stream_cb, args, kwargs))

    def reject(self, message: Message, error: StreamError, *, target_peer=None):
        """Reject an incoming stream before allocating receive-side state."""
        origin = message.get_header(MessageHeaderKey.ORIGIN)
        headers = {
            StreamHeaderKey.STREAM_ID: message.get_header(StreamHeaderKey.STREAM_ID),
            StreamHeaderKey.DATA_TYPE: StreamDataType.ERROR,
            StreamHeaderKey.ERROR_MSG: str(error),
            StreamHeaderKey.ERROR_TYPE: type(error).__name__,
            StreamHeaderKey.CHANNEL: message.get_header(StreamHeaderKey.CHANNEL),
            StreamHeaderKey.TOPIC: message.get_header(StreamHeaderKey.TOPIC),
        }
        req_id = message.get_header(StreamHeaderKey.STREAM_REQ_ID)
        if req_id:
            headers[StreamHeaderKey.STREAM_REQ_ID] = req_id

        for topic in (STREAM_ERROR_TOPIC, STREAM_ACK_TOPIC):
            reply = Message(dict(headers))
            if target_peer is not None:
                reply.set_prop(MessagePropKey.TARGET_AUTH_PEER, target_peer)
            try:
                errors = self.cell.fire_and_forget(STREAM_CHANNEL, topic, origin, reply, optional=False)
            except Exception as ex:
                log.error(f"failed to reject stream on {topic} to {origin}: {ex}")
                continue
            errors = errors or {}
            send_error = errors.get(origin)
            if send_error:
                log.error(f"failed to reject stream on {topic} to {origin}: {send_error}")

    def reject_inactive(self, message: Message, peer):
        if self._reack_completed(message, peer):
            return
        sid = message.get_header(StreamHeaderKey.STREAM_ID)
        req_id = message.get_header(StreamHeaderKey.STREAM_REQ_ID)
        topic = message.get_header(StreamHeaderKey.TOPIC)
        if (
            type(sid) is int
            and isinstance(req_id, str)
            and 0 < len(req_id) <= 128
            and isinstance(topic, str)
            and 0 < len(topic) <= 128
            and message.get_header(StreamHeaderKey.DATA_TYPE) in (StreamDataType.CHUNK, StreamDataType.FINAL)
        ):
            self.reject(message, StreamSessionInactive("admin session is inactive"), target_peer=peer)

    def _reack_completed(self, message: Message, peer) -> bool:
        """Re-ack a retransmitted frame without creating state or dispatching it."""
        sid = message.get_header(StreamHeaderKey.STREAM_ID)
        origin = message.get_header(MessageHeaderKey.ORIGIN)
        seq = message.get_header(StreamHeaderKey.SEQUENCE)
        if (
            peer is None
            or type(sid) is not int
            or type(seq) is not int
            or seq < 0
            or message.get_header(StreamHeaderKey.DATA_TYPE) not in (StreamDataType.CHUNK, StreamDataType.FINAL)
        ):
            return False

        with RxTask.map_lock:
            task = RxTask.rx_task_map.get((origin, sid))
        if (
            not task
            or task.cell is not self.cell
            or not task.reliable
            or task.reply_target_peer != peer
            or task.channel != message.get_header(StreamHeaderKey.CHANNEL)
            or task.topic != message.get_header(StreamHeaderKey.TOPIC)
            or (task.headers or {}).get(StreamHeaderKey.STREAM_REQ_ID)
            != message.get_header(StreamHeaderKey.STREAM_REQ_ID)
        ):
            return False

        with task.stop_lock:
            if not task.completed or task.failed or seq > task.seq:
                return False
            offset, ack_seq = task._get_ack_offset(), task.seq
        task._send_ack(offset, ack_seq)
        return True

    def _data_handler(self, message: Message):

        task = RxTask.find_or_create_task(message, self.cell)
        if not task:
            return

        channel = message.get_header(StreamHeaderKey.CHANNEL)
        topic = message.get_header(StreamHeaderKey.TOPIC)
        callback = self.registry.find(channel, topic)
        if not callback:
            task.stop(StreamError(f"{task} No callback is registered for {channel}/{topic}"))
            return

        new_stream = task.process_chunk(message)
        if new_stream:
            # Invoke callback
            fqcn = self.cell.my_info.fqcn
            ByteReceiver.received_stream_counter_pool.increment(
                category=stream_stats_category(fqcn, task.channel, task.topic, "stream"),
                counter_name=COUNTER_NAME_RECEIVED,
            )

            ByteReceiver.received_stream_size_pool.record_value(
                category=stream_stats_category(fqcn, task.channel, task.topic, "stream"),
                value=task.size / ONE_MB,
            )

            stream_thread_pool.submit(self._callback_wrapper, task, callback)

    @staticmethod
    def _callback_wrapper(task: RxTask, callback: Callback):
        """A wrapper to catch all exceptions in the callback"""
        try:
            stream = RxStream(task)
            return callback.cb(task.stream_future, stream, False, *callback.args, **callback.kwargs)
        except Exception as ex:
            msg = f"{task} callback {callback.cb} throws exception: {ex}"
            log.error(msg)
            task.stop(StreamError(msg))
