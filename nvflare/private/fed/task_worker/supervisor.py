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

"""Plain ownership of a task worker and its validated durable result.

The trusted caller supplies bootstrap configuration and a launch request factory,
translates its own lifecycle events, and validates receipt replies before passing
them here. This module neither participates in federation nor dispatches events.
Workers share the site's UID and filesystem; this is not a sandbox.
"""

import errno
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

from nvflare.apis.fl_constant import ReturnCode, TaskResultReceipt
from nvflare.apis.shareable import Shareable
from nvflare.apis.signal import Signal
from nvflare.apis.task_launcher_spec import (
    TaskExecutionInterrupted,
    TaskExecutionPhase,
    TaskExecutionStatus,
    TaskHandleSpec,
    TaskLaunchError,
    TaskLauncherSpec,
    TaskLaunchRequest,
    TaskSettlementError,
)

from .artifacts import FileTaskArtifactStore, IncompleteTaskArtifactError, TaskCompletion
from .protocol import TaskAttemptIdentity, TaskTrainerTerminationRequested, WorkerBootstrap, write_bootstrap


@dataclass(frozen=True)
class TaskSupervisorOptions:
    worker_timeout: Optional[float] = None
    settlement_timeout: float = 10.0
    poll_interval: float = 0.05
    poll_read_retry_timeout: float = 30.0

    def __post_init__(self):
        for name in ("worker_timeout", "settlement_timeout", "poll_interval", "poll_read_retry_timeout"):
            value = getattr(self, name)
            if name == "worker_timeout" and value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
                or (name in ("settlement_timeout", "poll_interval") and value == 0)
            ):
                bound = "positive" if name in ("settlement_timeout", "poll_interval") else "nonnegative"
                raise ValueError(f"invalid {name}: expected a finite {bound} number")


class _PollReadPending(Exception):
    """A transient artifact read must yield to the supervisor's next poll."""

    def __init__(self, error, started):
        self.error = error
        self.started = started


def _read_for_poll(reader):
    started = time.monotonic()
    try:
        return reader()
    except OSError as error:
        if error.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
            raise
        raise _PollReadPending(error, started) from error


@dataclass(frozen=True)
class TaskSupervisorOutcome:
    identity: TaskAttemptIdentity
    result: Optional[Shareable] = None
    completion: Optional[TaskCompletion] = None
    aborted: bool = False
    execution_status: Optional[TaskExecutionStatus] = None


@dataclass
class _Attempt:
    identity: TaskAttemptIdentity
    store: FileTaskArtifactStore
    runtime_root: str
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    handle: Optional[TaskHandleSpec] = None
    settled: bool = False
    validated: bool = False
    completion: Optional[TaskCompletion] = None
    failed: bool = False
    receipt: Optional[str] = None
    releasing: bool = False
    released: bool = False
    result_readers: int = 0
    resource_registered: bool = False
    resource_record: Optional[dict] = None
    launch_called: bool = False
    resource_unresolved: bool = False
    cleanup_delegated: bool = False


class TaskSupervisor:
    """Own one active physical attempt; retain failed or unresolved evidence.

    Instances have one job lifetime. ``end_run`` permanently closes admission.
    Strict backends fence this instance after unconfirmed settlement. A
    parent-owned backend can instead retain native cleanup separately after
    a valid application completion. There is no automatic physical retry.

    Default cleanup follows confirmed settlement, a decoded successful result
    and terminal receipt/closure. Uploads retain decoded tensors or owned local
    file references independently of worker lifetime and artifact filenames.
    ``retain_artifacts=True`` disables payload release. Completion and
    supervisor diagnostics remain after payload release in either case.
    """

    def __init__(self, *, retain_artifacts: bool = False, resource_reducer=None):
        if not isinstance(retain_artifacts, bool):
            raise TypeError("retain_artifacts must be bool")
        self._retain_artifacts = retain_artifacts
        self._resource_reducer = resource_reducer
        self._execution_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._diagnostic_lock = threading.Lock()
        self._active = None
        self._attempts = {}
        self._launch_identities = set()
        self._stopping = False
        self._settlement_unconfirmed = False
        self._issues = []

    def _resource_call(self, method, *args, **kwargs):
        if self._resource_reducer is None:
            return None
        try:
            return getattr(self._resource_reducer, method)(*args, **kwargs)
        except Exception:
            # Optional observations never change training or settlement.
            try:
                self._resource_reducer.mark_incomplete()
            except Exception:
                pass
        return None

    @property
    def settlement_unconfirmed(self) -> bool:
        with self._state_lock:
            return self._settlement_unconfirmed

    @property
    def owns_execution(self) -> bool:
        """This supervisor still owns staging, launch or physical execution."""
        with self._state_lock:
            return self._active is not None and not self._active.settled

    def take_issues(self):
        """Drain diagnostic/cleanup errors for caller-owned logging."""
        with self._state_lock:
            issues, self._issues = self._issues, []
        return issues

    def _diagnostic(self, attempt, event, **facts):
        record = {**attempt.identity.to_dict(), "event": event, "timestamp": time.time(), **facts}
        try:
            os.makedirs(attempt.runtime_root, mode=0o700, exist_ok=True)
            with self._diagnostic_lock:
                with open(os.path.join(attempt.runtime_root, "diagnostics.jsonl"), "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
        except Exception as e:
            with self._state_lock:
                attempt.failed = True
                self._issues.append(("error", f"failed to record task diagnostic: {e}"))

    def _fence(self, attempt):
        with self._state_lock:
            attempt.failed = True
            self._stopping = True
            self._settlement_unconfirmed = True
        self._diagnostic(attempt, "settlement_unconfirmed")

    def _confirm_settlement(self, attempt, status):
        if not isinstance(status, TaskExecutionStatus) or not (
            status.settled and status.phase == TaskExecutionPhase.TERMINAL
        ):
            self._fence(attempt)
            raise TaskSettlementError("task execution settlement is unconfirmed", status)
        with self._state_lock:
            attempt.settled = True
            late_resources = attempt.resource_unresolved
            attempt.resource_unresolved = False
        if late_resources:
            self._resource_call("settle", attempt.identity, attempt.resource_record, started=True, settled=True)
        return status

    def _cancel(self, attempt):
        try:
            return self._confirm_settlement(attempt, attempt.handle.cancel())
        except BaseException:
            if not self.settlement_unconfirmed:
                self._fence(attempt)
            raise

    def cancel_active(self):
        """Cancel even when staging or launch has not returned its handle yet."""
        with self._state_lock:
            attempt = self._active
            if attempt is None:
                return
            attempt.cancel_requested.set()
            if attempt.settled:
                return
            handle = attempt.handle
        if handle is not None:
            self._cancel(attempt)

    def end_run(self):
        """Close admission, cancel owned execution, then attempt safe cleanup.

        A concurrent staging/launch call may still be acquiring its handle.
        The caller must join its running ``run`` call before discarding this
        owner. That call cancels a late handle and retains unresolved ownership.
        """
        with self._state_lock:
            self._stopping = True
        try:
            self.cancel_active()
        finally:
            self.cleanup_job_payloads()

    def run(
        self,
        *,
        bootstrap: WorkerBootstrap,
        store: FileTaskArtifactStore,
        input_payload: Shareable,
        runtime_root: str,
        launcher: TaskLauncherSpec,
        abort_signal: Signal,
        request_factory: Callable[[TaskAttemptIdentity, str], TaskLaunchRequest],
        options: TaskSupervisorOptions = TaskSupervisorOptions(),
        deadline_provider: Optional[Callable[[], Optional[float]]] = None,
    ) -> TaskSupervisorOutcome:
        if not isinstance(bootstrap, WorkerBootstrap) or not isinstance(options, TaskSupervisorOptions):
            raise TypeError("bootstrap and options must be worker bootstrap and supervisor options")
        if not isinstance(input_payload, Shareable) or not isinstance(abort_signal, Signal):
            raise TypeError("input_payload and abort_signal must be Shareable and Signal")
        if not isinstance(launcher, TaskLauncherSpec):
            raise TypeError("launcher must be a TaskLauncherSpec")
        parent_cleanup = launcher.completion_requires_settlement is False
        if parent_cleanup and getattr(launcher, "cleanup_owned_by_parent", False) is not True:
            raise ValueError("completion before settlement requires a parent cleanup owner")
        if not isinstance(store, FileTaskArtifactStore):
            raise TypeError("store must be a FileTaskArtifactStore")
        if os.path.realpath(bootstrap.artifact_root) != store.root_dir:
            raise ValueError("bootstrap artifact root does not match the owned store")
        if bootstrap.max_payload_bytes != store.max_payload_bytes:
            raise ValueError("bootstrap and owned store must use the same payload policy")
        if not self._execution_lock.acquire(blocking=False):
            raise RuntimeError("this task supervisor already has an active attempt")
        attempt = None
        try:
            identity = bootstrap.identity
            launch_identity = (identity.job_id, identity.site_name, identity.task_id, identity.attempt_id)
            with self._state_lock:
                if self._stopping:
                    raise RuntimeError("task supervisor is stopping and rejects new attempts")
                if abort_signal.triggered:
                    return TaskSupervisorOutcome(identity=identity, aborted=True)
                if options.worker_timeout == 0:
                    raise TimeoutError("task worker timeout expired before launch")
                if launch_identity in self._launch_identities:
                    raise RuntimeError("task attempt identity was already owned; resubmit its saved result")
                self._launch_identities.add(launch_identity)
                attempt = _Attempt(identity, store, runtime_root)
                self._attempts[identity] = attempt
                self._active = attempt
            attempt.resource_registered = self._resource_call("register", identity) is True
            # The runtime owner enables reporting only after reserving its budget.
            # This is private bootstrap state, not a job or operator setting.
            bootstrap = replace(bootstrap, resource_reporting=attempt.resource_registered)
            store.create_attempt(identity)
            store.write_input(identity, input_payload)
            bootstrap_path = store.bootstrap_path(identity)
            write_bootstrap(bootstrap_path, bootstrap)
            request = request_factory(identity, bootstrap_path)
            if not isinstance(request, TaskLaunchRequest) or request.identity != launch_identity:
                raise ValueError("launch request does not match staged task attempt identity")
            if self._aborted(attempt, abort_signal):
                attempt.failed = True
                return TaskSupervisorOutcome(identity=identity, aborted=True)
            try:
                attempt.launch_called = True
                handle = launcher.launch_task(request)
            except TaskLaunchError as e:
                # Acquiring a handle is ownership, including post-spawn errors.
                with self._state_lock:
                    attempt.handle = e.handle
                self._diagnostic(attempt, "launch_failed", execution_id=getattr(e.handle, "execution_id", None))
                raise
            with self._state_lock:
                attempt.handle = handle
            self._diagnostic(attempt, "launched", execution_id=handle.execution_id, supervisor_pid=os.getpid())
            if handle.request.identity != launch_identity:
                raise ValueError("launcher handle does not match owned task attempt identity")
            status = self._wait(attempt, abort_signal, options, deadline_provider, parent_cleanup=parent_cleanup)
            self._diagnostic(
                attempt,
                "completed" if parent_cleanup else "settled",
                execution_id=handle.execution_id,
                exit_code=status.exit_code,
                termination_signal=status.termination_signal,
                failure_reason=status.failure_reason,
                cancel_requested=status.cancel_requested,
            )
            if self._aborted(attempt, abort_signal):
                attempt.failed = True
                return TaskSupervisorOutcome(identity=identity, aborted=True, execution_status=status)
            # A parent-owned backend may hand off the immutable completion
            # before scheduler cleanup is confirmed. Verify its payload before
            # acknowledging it or permitting the next assignment.
            attempt.failed |= (not parent_cleanup and not status.succeeded) or os.path.lexists(
                os.path.join(store.attempt_dir(identity), "failure.json")
            )
            try:
                result, completion = store.read_result(identity)
            except IncompleteTaskArtifactError as e:
                failure = store.read_failure(identity)
                if failure is not None:
                    diagnostics = failure.get("diagnostics")
                    if isinstance(diagnostics, dict):
                        attempt.resource_record = diagnostics.get("resource_stats")
                if self._aborted(attempt, abort_signal):
                    attempt.failed = True
                    return TaskSupervisorOutcome(identity=identity, aborted=True, execution_status=status)
                # A worker signal explains its local shutdown. The settled launcher
                # status determines whether the scheduler interrupted the attempt.
                if (
                    attempt.settled
                    and status.retryable
                    and not status.cancel_requested
                    and (failure is None or failure["error_type"] == TaskTrainerTerminationRequested.__name__)
                ):
                    raise TaskExecutionInterrupted(
                        f"task worker {identity.attempt_id} interrupted: "
                        f"{status.failure_reason or status.termination_signal or status.exit_code} "
                        f"(diagnostics: {store.attempt_dir(identity)})"
                    ) from e
                if failure is not None:
                    raise RuntimeError(
                        f"task worker {identity.attempt_id} failed: {failure['error_type']}: {failure['message']} "
                        f"(diagnostics: {store.attempt_dir(identity)})"
                    ) from e
                if status.failure_reason:
                    raise IncompleteTaskArtifactError(
                        f"task worker {identity.attempt_id} failed: {status.failure_reason} "
                        f"(diagnostics: {store.attempt_dir(identity)})"
                    ) from e
                raise
            if completion.identity != identity:
                raise ValueError("task completion identity does not match owned attempt")
            worker_pid = getattr(handle, "process_group_id", None)
            if worker_pid is not None and completion.worker_pid != worker_pid:
                raise ValueError("task completion worker PID does not match launched process")
            attempt.resource_record = completion.to_dict()["diagnostics"].get("resource_stats")
            with self._state_lock:
                if self._aborted(attempt, abort_signal):
                    attempt.failed = True
                    return TaskSupervisorOutcome(identity=identity, aborted=True, execution_status=status)
                attempt.validated = True
                attempt.completion = completion
                attempt.failed |= result.get_return_code(default=ReturnCode.OK) != ReturnCode.OK
            self._diagnostic(attempt, "validated", worker_pid=completion.worker_pid, worker_ppid=completion.worker_ppid)
            if parent_cleanup:
                status = self._finish_parent_cleanup(attempt, status, options.settlement_timeout)
                if self._aborted(attempt, abort_signal):
                    attempt.failed = True
                    return TaskSupervisorOutcome(identity, aborted=True, execution_status=status)
            return TaskSupervisorOutcome(identity, result, completion, execution_status=status)
        except BaseException as e:
            if attempt is not None:
                attempt.failed = True
                self._diagnostic(attempt, "failed", error_type=type(e).__name__, message=str(e))
                if attempt.handle is not None and not attempt.settled and not self.settlement_unconfirmed:
                    self._cancel(attempt)
            raise
        finally:
            if attempt is not None and attempt.resource_registered:
                with self._state_lock:
                    attempt.resource_unresolved = attempt.launch_called and not attempt.settled
                self._resource_call(
                    "settle",
                    attempt.identity,
                    attempt.resource_record,
                    started=True if attempt.handle is not None else (None if attempt.launch_called else False),
                    settled=attempt.settled,
                )
            with self._state_lock:
                if attempt is not None and (attempt.handle is None or attempt.settled or attempt.cleanup_delegated):
                    if not self._settlement_unconfirmed:
                        self._active = None
            self._execution_lock.release()
            self.cleanup_job_payloads()

    def _aborted(self, attempt, abort_signal):
        with self._state_lock:
            return self._stopping or attempt.cancel_requested.is_set() or abort_signal.triggered

    def _finish_parent_cleanup(self, attempt, status, timeout):
        """Wait once, then keep the result and leave native cleanup with CP."""
        detail = None
        try:
            observed = attempt.handle.wait_for_settlement(timeout=timeout)
            if not isinstance(observed, TaskExecutionStatus):
                raise TypeError("invalid native cleanup status")
            if observed.settled and observed.phase != TaskExecutionPhase.TERMINAL:
                raise ValueError("nonterminal native cleanup cannot be settled")
            status = observed
            attempt.settled = status.settled and status.phase == TaskExecutionPhase.TERMINAL
        except Exception as error:
            detail = str(error)
        # CP acquired ownership during launch; a lost acknowledgement cannot
        # erase it. Notification is idempotent and never declares settlement.
        attempt.cleanup_delegated = True
        try:
            attempt.handle.result_received()
        except Exception as error:
            detail = f"result acknowledgement unavailable: {error}"
        if not attempt.settled or detail:
            message = f"task cleanup unconfirmed for {attempt.handle.execution_id}; CP retains cleanup"
            if detail:
                message += f": {detail}"
            with self._state_lock:
                self._issues.append(("warning", message))
            self._diagnostic(attempt, "cleanup_unconfirmed", execution_id=attempt.handle.execution_id, detail=detail)
        return status

    @staticmethod
    def _completion_available(attempt):
        try:
            attempt.store.read_completion(attempt.identity)
        except FileNotFoundError:
            return False
        except IncompleteTaskArtifactError as error:
            if not isinstance(error.__cause__, FileNotFoundError):
                raise
            return False
        return True

    def _wait(self, attempt, abort_signal, options, deadline_provider=None, *, parent_cleanup=False):
        """Poll through transient artifact failures without restarting task deadlines."""
        deadline = None if options.worker_timeout is None else time.monotonic() + options.worker_timeout
        caller_deadline = None
        read_retry_deadline = None
        last_read_error = None
        settlement_error = None
        settlement_rechecked = False

        def remaining_time():
            execution_deadline = deadline
            if caller_deadline is not None:
                execution_deadline = caller_deadline if deadline is None else min(deadline, caller_deadline)
            remaining = None if execution_deadline is None else execution_deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                self._cancel(attempt)
                raise TimeoutError("task worker timed out")
            return remaining

        def completion_available():
            return _read_for_poll(lambda: self._completion_available(attempt))

        def raise_settlement_error():
            if isinstance(settlement_error, TimeoutError):
                self._cancel(attempt)
            elif isinstance(settlement_error, TaskSettlementError):
                self._fence(attempt)
            # Preserve an explicit scheduler cause without the polling sentinel.
            raise settlement_error from settlement_error.__cause__

        while True:
            if self._aborted(attempt, abort_signal):
                return self._cancel(attempt)
            if read_retry_deadline is not None:
                remaining_time()
                if time.monotonic() >= read_retry_deadline:
                    if settlement_error is not None:
                        raise_settlement_error()
                    raise last_read_error from None
            try:
                if deadline_provider is not None:
                    # Assignment happens only on a successful read. Keep the last
                    # known deadline when the current markers cannot be read.
                    caller_deadline = _read_for_poll(deadline_provider)
                    if caller_deadline is not None and (
                        isinstance(caller_deadline, bool)
                        or not isinstance(caller_deadline, (int, float))
                        or not math.isfinite(caller_deadline)
                    ):
                        raise ValueError("caller execution deadline must be finite or None")
                if self._aborted(attempt, abort_signal):
                    return self._cancel(attempt)
                remaining = remaining_time()
                if settlement_error is not None:
                    # Retry the completion read without restarting settlement.
                    if completion_available():
                        return status
                    if self._aborted(attempt, abort_signal):
                        return self._cancel(attempt)
                    remaining_time()
                    if not settlement_rechecked:
                        # Accounting may have confirmed settlement during the
                        # read retry. Observe it once, without another wait.
                        status = attempt.handle.poll()
                        settlement_rechecked = True
                        # Completion may have appeared during that observation.
                        # Keep this check within the same read retry budget.
                        if completion_available():
                            return status
                        if self._aborted(attempt, abort_signal):
                            return self._cancel(attempt)
                        remaining_time()
                    if status.settled and status.phase == TaskExecutionPhase.TERMINAL:
                        return self._confirm_settlement(attempt, status)
                    raise_settlement_error()
                status = attempt.handle.poll()
                if parent_cleanup:
                    available = completion_available()
                    # Keep a readable completion when a slow poll crosses the
                    # deadline. Failed read retries enforce deadlines below.
                    if available:
                        return status
                if self._aborted(attempt, abort_signal):
                    return self._cancel(attempt)
                remaining = remaining_time()
                if status.phase == TaskExecutionPhase.TERMINAL:
                    timeout = (
                        options.settlement_timeout if remaining is None else min(options.settlement_timeout, remaining)
                    )
                    try:
                        status = attempt.handle.wait_for_settlement(timeout=timeout)
                    except Exception as error:
                        settlement_error = error
                        # Completion may have been published while the scheduler
                        # wait was in progress. Preserve it before fencing failure.
                        if parent_cleanup and completion_available():
                            return status
                        raise_settlement_error()
                    if parent_cleanup and completion_available():
                        return status
                    return self._confirm_settlement(attempt, status)
            except _PollReadPending as pending:
                if self._aborted(attempt, abort_signal):
                    return self._cancel(attempt)
                remaining = remaining_time()
                last_read_error = pending.error
                if read_retry_deadline is None:
                    read_retry_deadline = pending.started + options.poll_read_retry_timeout
                retry_remaining = read_retry_deadline - time.monotonic()
                if retry_remaining <= 0:
                    if settlement_error is not None:
                        raise_settlement_error()
                    raise pending.error from None
                remaining = retry_remaining if remaining is None else min(remaining, retry_remaining)
            else:
                # Only a complete successful polling pass starts a fresh grace
                # period; successful reads before another failure do not reset it.
                read_retry_deadline = None
                last_read_error = None
            attempt.cancel_requested.wait(
                options.poll_interval if remaining is None else min(options.poll_interval, remaining)
            )

    def record_receipt(self, identity: TaskAttemptIdentity, receipt: Optional[str]) -> bool:
        """Record an already identity-validated P1 receipt; never aggregation admission.

        The caller verifies workflow, task and attempt on the transport reply.
        RETRY/unknown keep the saved result. Terminal receipt is monotonic;
        closure makes no claim about an earlier upload's receipt or use.
        """
        if receipt not in (None, TaskResultReceipt.RETRY, TaskResultReceipt.RECEIVED, TaskResultReceipt.TASK_CLOSED):
            raise ValueError("invalid task result receipt")
        with self._state_lock:
            attempt = self._attempts.get(identity)
            if attempt is None or not attempt.validated:
                return False
            if attempt.receipt is None and receipt in (TaskResultReceipt.RECEIVED, TaskResultReceipt.TASK_CLOSED):
                attempt.receipt = receipt
        self._diagnostic(attempt, "receipt", receipt=receipt)
        self.cleanup_job_payloads()
        return True

    def recover_checkpoint_result(self, assignment, store, checkpoint_file, runtime_root):
        """Restore a committed result after CP has confirmed all old workers stopped."""
        completion = store.committed_checkpoint_completion(assignment, checkpoint_file)
        if completion is None:
            return None
        identity = completion.identity
        with self._state_lock:
            if self._stopping or self._settlement_unconfirmed or self._active is not None:
                raise RuntimeError("task supervisor cannot adopt a completed result while stopping or executing")
            self._attempts.setdefault(
                identity,
                _Attempt(identity, store, runtime_root, settled=True, validated=True, completion=completion),
            )
            self._launch_identities.add((identity.job_id, identity.site_name, identity.task_id, identity.attempt_id))
        return TaskSupervisorOutcome(identity, self.read_saved_result(identity), completion)

    def read_saved_result(self, identity: TaskAttemptIdentity) -> Shareable:
        """Re-read a validated result without repeating worker side effects."""
        with self._state_lock:
            attempt = self._attempts.get(identity)
            if (
                self._stopping
                or self._settlement_unconfirmed
                or attempt is None
                or not (attempt.settled or attempt.cleanup_delegated)
                or not attempt.validated
                or attempt.releasing
                or attempt.released
            ):
                raise RuntimeError("task attempt has no retained, settled result to resubmit")
            attempt.result_readers += 1
        try:
            result, completion = attempt.store.read_result(identity)
            if completion != attempt.completion:
                raise ValueError("saved task completion changed after validation")
            return result
        except BaseException:
            with self._state_lock:
                attempt.failed = True
            raise
        finally:
            with self._state_lock:
                attempt.result_readers -= 1
            self.cleanup_job_payloads()

    def retain_attempt(self, identity: TaskAttemptIdentity):
        """Keep evidence when caller-owned result processing fails after compute."""
        with self._state_lock:
            attempt = self._attempts.get(identity)
            if attempt is not None:
                attempt.failed = True
        if attempt is not None:
            self._diagnostic(attempt, "retained_by_caller")

    def cleanup_job_payloads(self):
        """Idempotently release eligible payloads; keep evidence on uncertainty."""
        with self._state_lock:
            if self._retain_artifacts or self._settlement_unconfirmed:
                return
            attempts = list(self._attempts.values())
        for attempt in attempts:
            with self._state_lock:
                if (
                    self._settlement_unconfirmed
                    or not attempt.settled
                    or not attempt.validated
                    or attempt.failed
                    or attempt.result_readers
                    or attempt.receipt is None
                    or attempt.releasing
                    or attempt.released
                ):
                    continue
                attempt.releasing = True
            try:
                attempt.store.release_payloads(attempt.identity)
            except Exception as e:
                with self._state_lock:
                    attempt.failed = True
                    self._issues.append(("warning", f"failed to release task payloads: {e}"))
                self._diagnostic(attempt, "release_failed", message=str(e))
            else:
                with self._state_lock:
                    attempt.released = True
                self._diagnostic(attempt, "released")
                with self._state_lock:
                    if not attempt.failed:
                        # Replay prevention needs only _launch_identities;
                        # released attempts must not retain handles or join
                        # every later cleanup scan.
                        self._attempts.pop(attempt.identity, None)
