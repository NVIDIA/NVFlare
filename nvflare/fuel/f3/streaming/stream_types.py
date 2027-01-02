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
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from nvflare.fuel.f3.connection import BytesAlike

log = logging.getLogger(__name__)


class StreamError(Exception):
    """All stream API throws this error"""

    pass


class StreamSessionInactive(StreamError):
    """The server rejected a stream because its admin session is inactive."""


class StreamTargetUnreachable(StreamError):
    """A stream cannot be delivered because its target is no longer reachable."""

    pass


class BlobSizeError(StreamError):
    """A blob cannot be streamed because its declared size exceeds the configured limit."""

    pass


class StreamCancelled(StreamError):
    """Streaming is cancelled by sender"""

    pass


class DownloadCancelled(StreamError):
    """An object download was cancelled locally by workflow cleanup."""


class DownloadUnavailable(StreamError):
    """A duplicate download lost its source to a completed download; retry the enclosing request."""


class DownloadUnavailableReason(str):
    """A recoverable rejection that preserves the consumer failure callback's string contract."""


class Stream(ABC):
    """A raw, read-only, seekable binary byte stream"""

    def __init__(self, size: int = 0, headers: Optional[dict] = None):
        """Constructor for stream

        Args:
            size: The total size of stream. 0 if unknown
            headers: Optional headers to be passed to the receiver
        """
        self.size = size
        self.pos = 0
        self.headers = headers
        self.closed = False

    def get_size(self) -> int:
        return self.size

    def get_pos(self):
        return self.pos

    def get_headers(self) -> Optional[dict]:
        return self.headers

    @abstractmethod
    def read(self, size: int) -> BytesAlike:
        """Read and return up to size bytes. It can return less but not more than the size.
        An empty bytes object is returned if the stream reaches the end.

        Args:
            size: Up to (but maybe less) this many bytes will be returned

        Returns:
            Binary data. If empty, it means the stream is depleted (EOS)
        """
        pass

    def close(self):
        """Close the stream"""
        self.closed = True

    def seek(self, offset: int):
        """Change the stream position to the given byte offset.
        Args:
            offset: Offset relative to the start of the stream

        Exception:
            StreamError: If the stream is not seekable
        """
        self.pos = offset


class StreamTaskSpec(ABC):
    def cancel(self, *, notify: bool = True):
        """Cancel the task, optionally notifying the receiver."""


class StreamFuture:
    """Future class for all stream calls.

    Fashioned after concurrent.futures.Future
    """

    def __init__(self, stream_id: int, headers: Optional[dict] = None, task_handle: StreamTaskSpec = None):
        self.stream_id = stream_id
        self.headers = headers
        # Receiver-owned transport provenance; never populated from wire headers.
        self.receiving_endpoint = None
        self.receiving_connection = None
        self.receiving_admin_grant = None
        self.receiving_job_log_streaming_allowed = None
        self.reply_target_peer = None
        self.waiter = threading.Event()
        self.lock = threading.Lock()
        self.error: Optional[StreamError] = None
        self.value = None
        self.size = 0
        self.progress = 0
        self.done_callbacks = []
        # Hold the send task for cancellation until the future finishes.
        self.task_handle = task_handle

    def get_stream_id(self) -> int:
        return self.stream_id

    def get_headers(self) -> Optional[dict]:
        return self.headers

    def get_size(self) -> int:
        return self.size

    def set_size(self, size: int):
        self.size = size

    def get_progress(self) -> int:
        return self.progress

    def set_progress(self, progress: int):
        self.progress = progress

    def cancel(self, *, notify: bool = True):
        """Cancel an unfinished stream. Return False if it already finished.

        Set notify=False to stop local sends and retries without waiting for
        an in-flight transport write or sending an error to the receiver.
        """

        with self.lock:
            if self.error or self.waiter.is_set():
                return False

            self.error = StreamCancelled(f"Stream {self.stream_id} is cancelled")
            task_handle = self.task_handle
            self.task_handle = None
            self.waiter.set()

        # TxTask.cancel() completes this same StreamFuture. Calling it while
        # holding the future's non-reentrant lock deadlocks in set_exception().
        try:
            if task_handle:
                if notify:
                    task_handle.cancel()
                else:
                    task_handle.cancel(notify=False)
        finally:
            self._invoke_callbacks()
        return True

    def cancelled(self):
        with self.lock:
            return isinstance(self.error, StreamCancelled)

    def running(self):
        """Return True if the future is currently executing."""
        with self.lock:
            return not self.waiter.is_set()

    def done(self):
        """Return True of the future was cancelled or finished executing."""
        with self.lock:
            return bool(self.error or self.waiter.is_set())

    def add_done_callback(self, done_cb: Callable, *args, **kwargs):
        """Attaches a callable that will be called when the future finishes.

        Args:
            done_cb: A callable that will be called with this future completes
        """
        with self.lock:
            if not (self.error or self.waiter.is_set()):
                self.done_callbacks.append((done_cb, args, kwargs))
                return
        # Future is already done — invoke immediately outside the lock
        try:
            done_cb(*args, **kwargs)
        except Exception as ex:
            log.error(f"Exception calling callback for {done_cb}: {ex}")

    def result(self, timeout=None) -> Any:
        """Return the result of the call that the future represents.

        Args:
            timeout: The number of seconds to wait for the result if the future
                isn't done. If None, then there is no limit on the wait time.

        Returns:
            The final result

        Raises:
            CancelledError: If the future was cancelled.
            TimeoutError: If the future didn't finish executing before the given
                timeout.
        """

        if not self.waiter.wait(timeout):
            raise TimeoutError(f"Future timed out waiting result after {timeout} seconds")

        if self.error:
            raise self.error

        return self.value

    def exception(self, timeout=None):
        """Return the exception raised by the call that the future represents.

        Args:
            timeout: The number of seconds to wait for the exception if the
                future isn't done. If None, then there is no limit on the wait
                time.

        Returns:
            The exception raised by the call that the future represents or None
            if the call completed without raising.

        Raises:
            CancelledError: If the future was cancelled.
            TimeoutError: If the future didn't finish executing before the given
                timeout.
        """

        if not self.waiter.wait(timeout):
            raise TimeoutError(f"Future timed out waiting exception after {timeout} seconds")

        return self.error

    def set_result(self, value: Any):
        """Sets the return value of work associated with the future.

        Silently ignored if the future already has an error (e.g. cancel() raced with
        a completing _read_stream). Raises StreamError if called twice with a result,
        as that is always a programming error.
        """

        with self.lock:
            if self.error:
                log.debug(f"set_result on already-failed future {self.stream_id}, ignoring")
                return
            if self.waiter.is_set():
                raise StreamError("Invalid state, future is already done")
            self.value = value
            self.task_handle = None
            self.waiter.set()

        self._invoke_callbacks()

    def set_exception(self, exception):
        """Sets the result of the future as being the given exception.

        Idempotent: a duplicate call is logged and silently ignored because
        race conditions can legitimately produce multiple set_exception calls
        (e.g. _read_stream error racing with the outer blob_cb exception handler).
        """
        if not isinstance(exception, StreamError):
            wrapped = StreamError(str(exception))
            wrapped.__cause__ = exception
            exception = wrapped
        with self.lock:
            if self.error or self.waiter.is_set():
                log.debug(f"set_exception called on already-done future {self.stream_id}: {exception}")
                return
            self.error = exception
            self.task_handle = None
            self.waiter.set()

        self._invoke_callbacks()

    def _invoke_callbacks(self):
        with self.lock:
            callbacks, self.done_callbacks = self.done_callbacks, []
        for callback, args, kwargs in callbacks:
            try:
                callback(*args, **kwargs)
            except Exception as ex:
                log.error(f"Exception calling callback for {callback}: {ex}")
