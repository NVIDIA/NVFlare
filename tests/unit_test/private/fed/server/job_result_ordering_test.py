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

"""The rule for a job's published result, checked over every ordering of the events that can change it.

1. The server job (SJ) result is closed to clients once the server parent has received the SJ's final
   status report or has observed its process exit.
2. A client outcome is applied once, when its authenticated handler takes the lifecycle locks. It changes
   the result only if its code is a failure code (FAILURE_STATUS below), that client's outcome is still
   pending, the SJ result is not closed, and no failure or abort has been applied before it.
3. An applied failure or abort is never lost afterwards: not when the SJ later reports success, when
   startup succeeds, when optional statistics validation ends, or when cancellation finishes.
4. An outcome that is not applied resolves that client's pending slot and nothing else. A missing outcome
   never changes the result.
5. An operator abort decides the result if it arrives before the server parent selects the result. The
   result is selected once the SJ has ended and, after a successful SJ, the client outcomes have arrived or
   timed out. Nothing changes it afterwards.
6. Without an applied failure or abort, the result is the SJ's own. The job failed if the SJ reported an
   error, if it exited with a failure code the server parent recognizes (SERVER_JOB_EXIT_STATUS below), or
   if it exited with any non-zero code without a final report. Otherwise the job completed, which includes
   a success report followed by an unrecognized non-zero exit code.
7. A job whose startup fails is published as failed to run, or as aborted if an abort was applied first,
   such as an unsafe-component refusal. No other client outcome changes that.

Each test starts real handlers on worker threads and lets exactly one of them advance at a time, from one
pause point to the next. Pause points are the calls a handler makes outside the lifecycle locks: optional
statistics validation, client cancellation, the wait for start replies and reading the SJ exit code.
"""

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from nvflare.apis.fl_constant import RunProcessKey, ServerCommandNames
from nvflare.apis.fl_context import FLContextManager
from nvflare.apis.job_def import RunStatus
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.fuel.f3.cellnet.defs import MessageHeaderKey, MessagePropKey
from nvflare.fuel.f3.cellnet.defs import ReturnCode as F3ReturnCode
from nvflare.fuel.f3.endpoint import Endpoint
from nvflare.private.admin_defs import Message, MsgHeader, ReturnCode
from nvflare.private.defs import ERROR_MSG_PREFIX, CellMessageHeaderKeys, JobOutcomeMsgKey, new_cell_message
from nvflare.private.fed.server import job_runner as job_runner_module
from nvflare.private.fed.server import server_engine as server_engine_module
from nvflare.private.fed.server.fed_server import FederatedServer
from nvflare.private.fed.server.job_runner import JobRunner
from nvflare.private.fed.server.message_send import ClientReply
from nvflare.private.fed.server.server_engine import ServerEngine
from nvflare.private.fed.server.server_state import HotState

JOB_ID = "job-1"
SITES = ("site-1", "site-2")
STEP_TIMEOUT = 10.0

FAILURE_STATUS = {
    ProcessExitCode.EXCEPTION: RunStatus.FINISHED_EXECUTION_EXCEPTION,
    ProcessExitCode.CONFIG_ERROR: RunStatus.FINISHED_EXECUTION_EXCEPTION,
    ProcessExitCode.INFRASTRUCTURE_ERROR: RunStatus.FINISHED_ABNORMAL,
    JobReturnCode.ABORTED: RunStatus.FINISHED_ABORTED,
    ProcessExitCode.UNSAFE_COMPONENT: RunStatus.FINISHED_ABORTED,
}


SERVER_JOB_EXIT_STATUS = {
    ProcessExitCode.EXCEPTION: RunStatus.FINISHED_EXECUTION_EXCEPTION,
    ProcessExitCode.CONFIG_ERROR: RunStatus.FINISHED_EXECUTION_EXCEPTION,
    ProcessExitCode.UNSAFE_COMPONENT: RunStatus.FINISHED_EXECUTION_EXCEPTION,
    JobReturnCode.EXECUTION_ERROR: RunStatus.FINISHED_EXECUTION_EXCEPTION,
    ProcessExitCode.INFRASTRUCTURE_ERROR: RunStatus.FINISHED_ABNORMAL,
    JobReturnCode.ABORTED: RunStatus.FINISHED_ABORTED,
}
UNRECOGNIZED_EXIT_CODE = 2
KILLED = -9


def status_required_by_rule(events):
    closed = aborted = refused_as_unsafe = reported = reported_error = False
    applied_failure = exit_code = None
    pending = set(SITES)
    for kind, *detail in events:
        if kind == "start_failed":
            return RunStatus.FINISHED_ABORTED if aborted or refused_as_unsafe else RunStatus.FAILED_TO_RUN
        elif kind == "sj_report":
            closed = reported = True
            reported_error = reported_error or detail[0]
        elif kind == "sj_exit":
            closed = True
            exit_code = detail[0]
        elif kind == "operator_abort":
            aborted = True
        elif kind == "missing_outcome":
            pending.discard(detail[0])
        elif kind == "client_outcome":
            site, code = detail
            applies = site in pending and not closed and applied_failure is None and not aborted
            pending.discard(site)
            if applies and code in FAILURE_STATUS:
                applied_failure = FAILURE_STATUS[code]
                refused_as_unsafe = code == ProcessExitCode.UNSAFE_COMPONENT
    if aborted:
        return RunStatus.FINISHED_ABORTED
    if applied_failure:
        return applied_failure
    if reported_error:
        return RunStatus.FINISHED_EXECUTION_EXCEPTION
    if exit_code in SERVER_JOB_EXIT_STATUS:
        return SERVER_JOB_EXIT_STATUS[exit_code]
    if reported:
        return RunStatus.FINISHED_COMPLETED
    if exit_code == KILLED:
        return RunStatus.FINISHED_ABNORMAL
    return RunStatus.FINISHED_EXECUTION_EXCEPTION if exit_code else RunStatus.FINISHED_COMPLETED


class Operation:
    def __init__(self, name, target, enabled):
        self.name = name
        self.target = target
        self.enabled = enabled
        self.thread = None
        self.done = False
        self.error = None
        self.paused_at = None
        self.may_continue = threading.Event()
        self.stopped = threading.Event()


class Interleaver:
    """Lets one operation at a time run from its current pause point to its next one."""

    def __init__(self, lifecycle_locks):
        self.lifecycle_locks = lifecycle_locks
        self.operations = []
        self.steps = []
        self.problems = []
        self._current = threading.local()

    def add(self, name, target, enabled=lambda: True):
        operation = Operation(name, target, enabled)
        self.operations.append(operation)
        return operation

    def pause(self, point):
        operation = getattr(self._current, "operation", None)
        if operation is None:
            return
        held = [name for name, lock in self.lifecycle_locks.items() if lock.locked()]
        if held:
            self.problems.append(f"{operation.name} holds {held} at pause point {point}")
        operation.paused_at = point
        operation.may_continue.clear()
        operation.stopped.set()
        if not operation.may_continue.wait(STEP_TIMEOUT):
            raise TimeoutError(f"{operation.name} was never resumed from {point}")

    def _run(self, operation):
        self._current.operation = operation
        try:
            operation.target()
        except BaseException as e:
            operation.error = e
        finally:
            operation.done = True
            operation.paused_at = None
            operation.stopped.set()

    def _advance(self, operation):
        operation.stopped.clear()
        if operation.thread is None:
            operation.thread = threading.Thread(target=self._run, args=(operation,), daemon=True)
            operation.thread.start()
        else:
            operation.may_continue.set()
        if not operation.stopped.wait(STEP_TIMEOUT):
            self.problems.append(f"{operation.name} did not reach its next pause point")
            return False
        self.steps.append(f"{operation.name}:{operation.paused_at or 'done'}")
        return True

    def run(self, choices):
        taken = []
        while True:
            runnable = [op for op in self.operations if not op.done and (op.thread is not None or op.enabled())]
            if not runnable:
                break
            choice = choices[len(taken)] if len(taken) < len(choices) else 0
            taken.append((choice, len(runnable)))
            if not self._advance(runnable[choice]):
                break
        for operation in self.operations:
            operation.may_continue.set()
        for operation in self.operations:
            if operation.thread is not None:
                operation.thread.join(STEP_TIMEOUT)
                if operation.thread.is_alive():
                    pytest.fail(f"{operation.name} never finished, steps so far: {self.steps}")
            if operation.error is not None:
                self.problems.append(f"{operation.name} raised {operation.error!r}")
        return taken


class Federation:
    """A real JobRunner, outcome handler, status handler and exit waiter over a fake engine."""

    def __init__(self, workspace):
        self.workspace = str(workspace)
        self.events = []
        self.statuses = []
        self.replies = []
        self.finishing = False
        self.start_fails = False
        self.now = 0.0

        self.clients = {
            f"token-{site}": SimpleNamespace(name=site, token=f"token-{site}", to_dict=lambda site=site: {"name": site})
            for site in SITES
        }
        self.runner = JobRunner(workspace_root=self.workspace)
        runner = self.runner
        for name in ("log_info", "log_warning", "log_debug", "log_error", "log_exception", "fire_event"):
            setattr(runner, name, MagicMock())
        runner.resource_stats.start_job = MagicMock()
        runner._fire_job_lifecycle_event = MagicMock()
        runner._save_workspace = MagicMock()
        runner._deploy_job = MagicMock(return_value=(JOB_ID, []))
        runner._check_job_status = MagicMock(side_effect=lambda _mgr, _id, status, _ctx: status != RunStatus.SUBMITTED)
        runner.scheduler = MagicMock()

        self.engine = MagicMock()
        engine = self.engine
        engine.lock = threading.Lock()
        engine.run_processes = {}
        engine.exception_run_processes = {}
        engine.job_runner = runner
        engine.server.server_state = HotState.__new__(HotState)
        engine.get_cell.return_value = None
        engine.client_manager.clients = self.clients
        engine.get_job_clients.return_value = self.clients
        engine.new_context.side_effect = FLContextManager(engine=engine).new_context
        engine.abort_app_on_server.return_value = ""
        engine.remove_exception_process.side_effect = lambda job_id: ServerEngine.remove_exception_process(
            engine, job_id
        )
        engine.start_app_on_server.side_effect = self._launch_server_job
        engine.start_client_job.side_effect = self._wait_for_start_replies
        engine.get_component.return_value.set_status.side_effect = lambda _id, status, _ctx: self.statuses.append(
            status
        )

        self.job = MagicMock()
        self.job.job_id = JOB_ID
        self.job.meta = {}
        self.job.min_sites = 0
        self.job.required_sites = None
        self.job.run_aborted = False
        runner.scheduler.schedule_job.return_value = (self.job, {site: MagicMock() for site in SITES})

        self.server = object.__new__(FederatedServer)
        self.server.engine = engine
        self.server.logger = MagicMock()
        self.server.client_manager = SimpleNamespace(
            clients=self.clients, is_from_authorized_client=lambda token: token in self.clients
        )

        self.interleaver = Interleaver({"JobRunner.lock": runner.lock, "engine.lock": engine.lock})
        pause = self.interleaver.pause
        runner.accept_client_resource_report = MagicMock(side_effect=lambda *_: pause("statistics") or "accepted")
        runner.abort_client_run = MagicMock(side_effect=lambda *_: pause("cancellation"))

    def _launch_server_job(self, *_args, **_kwargs):
        self.engine.run_processes[JOB_ID] = {RunProcessKey.PARTICIPANTS: dict(self.clients)}
        return ""

    def _wait_for_start_replies(self, *_args):
        self.interleaver.pause("start_replies")
        self.runner.ask_to_stop = True
        if self.start_fails:
            self.events.append(("start_failed",))
        reply = Message(topic="start", body=f"{ERROR_MSG_PREFIX}: cannot start" if self.start_fails else "")
        reply.set_header(MsgHeader.RETURN_CODE, ReturnCode.OK)
        return [ClientReply(client.token, client.name, None, reply) for client in self.clients.values()]

    def sleep(self, _seconds):
        if self.finishing:
            self.runner.stop()

    def start_job(self):
        fl_ctx = MagicMock()
        fl_ctx.get_engine.return_value = self.engine
        fl_ctx.get_prop.return_value = None
        self.runner.run(fl_ctx)

    def client_outcome(self, site, code):
        self.events.append(("client_outcome", site, code))
        request = new_cell_message(
            {CellMessageHeaderKeys.TOKEN: f"token-{site}", MessageHeaderKey.ORIGIN: site},
            {
                JobOutcomeMsgKey.JOB_ID: JOB_ID,
                JobOutcomeMsgKey.CODE: code,
                JobOutcomeMsgKey.RESOURCE_REPORT: {"participant_summary": b"report"},
            },
        )
        self.replies.append(self.server.process_job_outcome(request).get_header(MessageHeaderKey.RETURN_CODE))

    def server_job_ends(self, report, exit_code):
        if report is not None:
            self.events.append(("sj_report", report == "error"))
            request = new_cell_message({CellMessageHeaderKeys.JOB_ID: JOB_ID}, {"execution_error": report == "error"})
            request.set_header(MessageHeaderKey.TOPIC, ServerCommandNames.UPDATE_RUN_STATUS)
            request.set_header(MessageHeaderKey.ORIGIN, f"server.{JOB_ID}")
            request.set_prop(MessagePropKey.ENDPOINT, Endpoint(f"server.{JOB_ID}"))
            self.server._listen_command(request)
            self.interleaver.pause("reported")
        self.events.append(("sj_exit", exit_code))
        process = MagicMock()
        process.poll.side_effect = lambda: self.interleaver.pause("exit_observed") or exit_code
        ServerEngine.wait_for_complete(self.engine, self.workspace, JOB_ID, process)

    def operator_abort(self):
        self.events.append(("operator_abort",))
        with self.engine.new_context() as fl_ctx:
            self.runner.stop_run(JOB_ID, fl_ctx)

    def missing_outcome(self, site):
        self.events.append(("missing_outcome", site))
        self.server._resolve_missing_client_outcome(self.clients[f"token-{site}"], JOB_ID, "missing job on client")

    def finish(self):
        """Let the SJ end cleanly if it has not ended, collect the remaining outcomes and publish."""
        self.finishing = True
        record = self.engine.run_processes.get(JOB_ID)
        if record is not None:
            self.server_job_ends(None if record.get(RunProcessKey.PROCESS_FINISHED) else "ok", 0)
        for site in sorted(self.runner._pending_client_outcomes.get(JOB_ID, ())):
            self.client_outcome(site, 0)
        for _ in range(5):
            if self.statuses and self.statuses[-1].value.startswith("FINISHED"):
                break
            self.now += 1000.0
            self.runner.ask_to_stop = False
            self.runner._job_complete_process(self.engine)

    def problems(self):
        found = list(self.interleaver.problems)
        expected = status_required_by_rule(self.events)
        running = [] if self.start_fails else [RunStatus.RUNNING]
        if self.statuses != [RunStatus.DISPATCHED, *running, expected]:
            found.append(f"published {[s.value for s in self.statuses]}, the rule requires {expected.value}")
        if any(code != F3ReturnCode.OK for code in self.replies):
            found.append(f"client outcome replies were {self.replies}")
        runner, engine = self.runner, self.engine
        leftovers = {
            "running_jobs": runner.running_jobs,
            "_pending_client_outcomes": runner._pending_client_outcomes,
            "_client_outcome_deadlines": runner._client_outcome_deadlines,
            "_finished_job_states": runner._finished_job_states,
            "run_processes": engine.run_processes,
            "exception_run_processes": engine.exception_run_processes,
        }
        found.extend(f"{name} still holds the job" for name, table in leftovers.items() if JOB_ID in table)
        return found


current = SimpleNamespace(federation=None)


@pytest.fixture
def explore(monkeypatch, tmp_path):
    """Run a scenario once for every ordering of its operations and return what broke the rule."""
    job_threading = SimpleNamespace(**{name: getattr(threading, name) for name in threading.__all__})
    job_threading.Thread = MagicMock()
    monkeypatch.setattr(job_runner_module, "threading", job_threading)
    monkeypatch.setattr(
        job_runner_module,
        "time",
        SimpleNamespace(sleep=lambda s: current.federation.sleep(s), monotonic=lambda: current.federation.now),
    )
    monkeypatch.setattr(job_runner_module.ConfigService, "get_bool_var", lambda **_: False)
    ticks = iter(range(0, 10**9, 5))
    monkeypatch.setattr(
        server_engine_module, "time", SimpleNamespace(time=lambda: float(next(ticks)), sleep=lambda _: None)
    )

    def run_all_orderings(add_operations, *, already_running=True):
        broken, orderings, pending = [], 0, [[]]
        while pending:
            choices = pending.pop()
            federation = Federation(tmp_path)
            current.federation = federation
            if already_running:
                federation.start_job()
            add_operations(federation)
            taken = federation.interleaver.run(choices)
            for position in range(len(choices), len(taken)):
                choice, alternatives = taken[position]
                for alternative in range(choice + 1, alternatives):
                    pending.append([c for c, _ in taken[:position]] + [alternative])
            federation.finish()
            orderings += 1
            for problem in federation.problems():
                broken.append(f"{' > '.join(federation.interleaver.steps)}: {problem}")
        assert orderings > 1, "the scenario has only one ordering"
        return broken

    return run_all_orderings


def describe(broken):
    return f"{len(broken)} orderings break the rule:\n" + "\n".join(broken[:20])


CLIENT_CODES = [
    ProcessExitCode.EXCEPTION,
    ProcessExitCode.CONFIG_ERROR,
    ProcessExitCode.INFRASTRUCTURE_ERROR,
    JobReturnCode.ABORTED,
    ProcessExitCode.UNSAFE_COMPONENT,
    0,
]
SERVER_JOB_ENDINGS = [
    ("ok", 0),
    ("error", 0),
    (None, ProcessExitCode.EXCEPTION),
    ("ok", ProcessExitCode.EXCEPTION),
    ("ok", UNRECOGNIZED_EXIT_CODE),
    (None, UNRECOGNIZED_EXIT_CODE),
]


@pytest.mark.parametrize("code", CLIENT_CODES)
@pytest.mark.parametrize("report, exit_code", SERVER_JOB_ENDINGS)
def test_client_outcome_against_server_job_end(explore, code, report, exit_code):
    def operations(federation):
        federation.interleaver.add("client", lambda: federation.client_outcome("site-1", code))
        federation.interleaver.add("server_job", lambda: federation.server_job_ends(report, exit_code))

    broken = explore(operations)
    assert not broken, describe(broken)


@pytest.mark.parametrize("start_fails", [False, True])
@pytest.mark.parametrize("code", CLIENT_CODES)
def test_client_outcome_while_startup_waits_for_start_replies(explore, code, start_fails):
    def operations(federation):
        federation.start_fails = start_fails
        startup = federation.interleaver.add("startup", federation.start_job)
        federation.interleaver.add(
            "client",
            lambda: federation.client_outcome("site-1", code),
            enabled=lambda: startup.done or startup.paused_at == "start_replies",
        )

    broken = explore(operations, already_running=False)
    assert not broken, describe(broken)


@pytest.mark.parametrize("code", [ProcessExitCode.EXCEPTION, ProcessExitCode.UNSAFE_COMPONENT, 0])
def test_client_outcome_and_server_job_end_while_startup_waits(explore, code):
    def operations(federation):
        startup = federation.interleaver.add("startup", federation.start_job)

        def launched():
            return startup.done or startup.paused_at == "start_replies"

        federation.interleaver.add("client", lambda: federation.client_outcome("site-1", code), enabled=launched)
        federation.interleaver.add("server_job", lambda: federation.server_job_ends("ok", 0), enabled=launched)

    broken = explore(operations, already_running=False)
    assert not broken, describe(broken)


@pytest.mark.parametrize(
    "first_code, second_code",
    [
        (ProcessExitCode.EXCEPTION, ProcessExitCode.INFRASTRUCTURE_ERROR),
        (ProcessExitCode.UNSAFE_COMPONENT, ProcessExitCode.EXCEPTION),
        (0, ProcessExitCode.EXCEPTION),
        (0, 0),
    ],
)
def test_two_client_outcomes(explore, first_code, second_code):
    def operations(federation):
        federation.interleaver.add("client-1", lambda: federation.client_outcome("site-1", first_code))
        federation.interleaver.add("client-2", lambda: federation.client_outcome("site-2", second_code))

    broken = explore(operations)
    assert not broken, describe(broken)


@pytest.mark.parametrize("report, exit_code", SERVER_JOB_ENDINGS)
def test_operator_abort_against_server_job_end(explore, report, exit_code):
    def operations(federation):
        federation.interleaver.add("operator", federation.operator_abort)
        federation.interleaver.add("server_job", lambda: federation.server_job_ends(report, exit_code))

    broken = explore(operations)
    assert not broken, describe(broken)


@pytest.mark.parametrize("code", CLIENT_CODES)
def test_operator_abort_against_client_outcome(explore, code):
    def operations(federation):
        federation.interleaver.add("operator", federation.operator_abort)
        federation.interleaver.add("client", lambda: federation.client_outcome("site-1", code))

    broken = explore(operations)
    assert not broken, describe(broken)


@pytest.mark.parametrize("report, exit_code", SERVER_JOB_ENDINGS)
def test_missing_client_outcome_against_server_job_end(explore, report, exit_code):
    def operations(federation):
        federation.interleaver.add("missing", lambda: federation.missing_outcome("site-1"))
        federation.interleaver.add("server_job", lambda: federation.server_job_ends(report, exit_code))

    broken = explore(operations)
    assert not broken, describe(broken)
