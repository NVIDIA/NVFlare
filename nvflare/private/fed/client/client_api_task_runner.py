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

"""Run one Client API task with progress reporting and analytics capture."""

import argparse
import logging
import os
import re
import signal
import subprocess
import threading
import time
from concurrent.futures import Future
from functools import partial

from nvflare.apis.dxo import DataKind, from_shareable
from nvflare.apis.fl_constant import FLContextKey, FLMetaKey
from nvflare.apis.utils.analytix_utils import create_analytic_dxo
from nvflare.app_common.app_constant import AlgorithmConstants
from nvflare.app_common.executors.client_api.trainer_process import TrainerProcess, TrainerProcessGroup
from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor, ExecutionMode
from nvflare.app_common.executors.task_script_runner import TaskScriptRunner
from nvflare.client.api_spec import CLIENT_API_KEY, CLIENT_API_TYPE_KEY
from nvflare.client.cell.bootstrap import (
    BOOTSTRAP_FILE_ENV_VAR,
    BOOTSTRAP_SCHEMA_VERSION,
    TASK_API_TYPE,
    TASK_EXECUTION_MODE,
    BootstrapKey,
    write_bootstrap_config,
)
from nvflare.client.in_process.adapters import TaskInProcessAdapter
from nvflare.client.in_process.api import InProcessClientAPI
from nvflare.client.task_api import (
    TRAINER_BOOTSTRAP,
    _mark_progress,
    _read_progress,
    drain_trainer_analytics,
    read_trainer_result,
)
from nvflare.fuel.data_event.data_bus import DataBus
from nvflare.private.fed.app.client import task_trainer_process
from nvflare.private.fed.task_worker.protocol import TaskTrainerTerminationRequested
from nvflare.utils.job_launcher_utils import add_custom_dir_to_path
from nvflare.utils.process_utils import log_subprocess_output, popen_in_new_session, prepare_subprocess_command

CLIENT_TASK_CONTEXT_KEYS = {FLContextKey.CLIENT_NAME, FLContextKey.PROCESS_TYPE}


def result_wait_deadline(store, identity, timeout, finalization_timeout=30.0, *, observed_progress):
    """Bound phases on the CJ's clock, excluding worker-local artifact staging time.

    Worker monotonic timestamps have a different origin on another host. Keep
    first observations on the CJ for this attempt; only subtract timestamps
    from the same worker when computing its staging duration.
    """
    if _read_progress(store, identity, "script_finalized.json") is not None:
        return None
    started = _read_progress(store, identity, "result_wait_started.json")
    sent = _read_progress(store, identity, "script_result_sent.json")
    staging = _read_progress(store, identity, "result_staging_started.json")
    now = time.monotonic()
    if started is not None:
        started_here = observed_progress.setdefault("started", now)
    if sent is not None:
        sent_here = observed_progress.setdefault("sent", now)
    if staging is not None and sent is None:
        return None
    staging_seconds = sent - staging if staging is not None and sent is not None else 0
    deadlines = []
    if started is not None and timeout is not None:
        deadlines.append(started_here + timeout + staging_seconds)
    if sent is not None:
        deadlines.append(sent_here + finalization_timeout)
    return min(deadlines) if deadlines else None


def _check_task_input(shareable):
    dxo = from_shareable(shareable)
    if AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL in dxo.meta or (
        dxo.data_kind == DataKind.COLLECTION and AlgorithmConstants.SCAFFOLD_CTRL_GLOBAL in dxo.data
    ):
        raise ValueError("task lifetime does not restore SCAFFOLD client control variates; use job lifetime")


class _ClientAPITaskRunner:
    """Run one Client API assignment directly on the worker's main thread."""

    def __init__(
        self, executor, *, on_started=None, on_result=None, on_log=None, on_finished=None, checkpoint_paths=None
    ):
        self._context = executor._build_backend_context()
        self._on_started, self._on_result, self._on_log = on_started, on_result, on_log
        self._checkpoint_paths = checkpoint_paths
        self._on_finished = on_finished
        self._api = None
        self._runner = None
        self._executed = False

    def initialize(self, fl_ctx):
        context = self._context
        if (
            type(context.executor) is not ClientAPIExecutor
            or context.executor.execution_mode != ExecutionMode.IN_PROCESS
        ):
            raise RuntimeError("task lifetime supports the in_process ClientAPIExecutor only")
        if not context.task_script_path or not context.task_script_path.endswith(".py"):
            raise ValueError("task Client API requires a .py script")
        try:
            self._task_name = fl_ctx.get_prop(FLContextKey.TASK_NAME)
            if self._task_name == context.submit_model_task_name:
                raise ValueError("task lifetime does not support local-model submission; use job lifetime")
            metadata = context.build_task_metadata(fl_ctx.get_identity_name(), fl_ctx.get_job_id(), self._task_name)

            def log_handler(message):
                message["tag"] = message.pop("key")
                if self._on_log is not None:
                    self._on_log(create_analytic_dxo(**message))

            self._adapter = TaskInProcessAdapter(self._on_result, log_handler)
            self._api = InProcessClientAPI(metadata, adapter=self._adapter)
            self._api.init()
            if self._checkpoint_paths is not None:
                self._api.system_info()["task_checkpoint"] = dict(self._checkpoint_paths)
            self._api.configure_memory_management(context.memory_gc_rounds, context.cuda_empty_cache)
            self._runner = TaskScriptRunner(
                custom_dir=fl_ctx.get_workspace().get_app_custom_dir(fl_ctx.get_job_id()),
                script_path=context.task_script_path,
                script_args=context.task_script_args,
            )
        except BaseException:
            try:
                self.finalize(fl_ctx)
            except BaseException:
                logging.getLogger(__name__).exception("Task Client API cleanup failed during initialization")
            raise

    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        if self._executed or task_name != self._task_name or self._api is None:
            raise RuntimeError("task Client API runner accepts only its one assigned task")
        if abort_signal.triggered:
            raise RuntimeError("task Client API assignment was aborted")
        self._executed = True
        shareable.set_header(FLMetaKey.JOB_ID, fl_ctx.get_job_id())
        shareable.set_header(FLMetaKey.SITE_NAME, fl_ctx.get_identity_name())
        _check_task_input(shareable)
        self._adapter.stage_input(shareable)
        # The API owns the decoded model now. Worker stack frames retain this
        # Shareable until the script exits, so release its payload references.
        shareable.clear()
        DataBus().put_data(CLIENT_API_KEY, self._api)
        if self._on_started is not None:
            self._on_started()
        try:
            self._runner.run()
        except SystemExit as e:
            if e.code not in (None, 0):
                raise
        return self._adapter.get_result()

    def finalize(self, fl_ctx):
        api, self._api = self._api, None
        runner, self._runner = self._runner, None
        first_error = None
        try:
            if runner is not None:
                runner.release_runtime()
        except BaseException as error:
            first_error = error
        try:
            if api is not None:
                api.close()
        except BaseException as error:
            if first_error is None:
                first_error = error
            else:
                logging.getLogger(__name__).exception("Task Client API cleanup also failed")
        finally:
            bus = DataBus()
            if api is not None and bus.get_data(CLIENT_API_KEY) is api:
                bus.put_data(CLIENT_API_KEY, None)
        if first_error is not None:
            raise first_error
        on_finished, self._on_finished = self._on_finished, None
        if on_finished is not None:
            on_finished()


def bind_client_task_context(fl_ctx, identity, store, log, codecs=()):
    fl_ctx.set_prop(FLContextKey.CLIENT_NAME, identity.site_name, private=True, sticky=True)
    fl_ctx.set_prop(FLContextKey.PROCESS_TYPE, "client_task_worker", private=True, sticky=True)

    def capture_analytics(dxo):
        with fl_ctx.get_engine().operation():
            log(dxo.to_shareable())

    def on_log(message):
        message["tag"] = message.pop("key")
        # The external runner reports delivery failures on its supervising thread.
        log(create_analytic_dxo(**message).to_shareable())

    def save_result(shareable):
        with fl_ctx.get_engine().operation():
            _mark_progress(store, identity, "result_staging_started.json")
            reference = store.stage_result(identity, shareable)
            _mark_progress(store, identity, "script_result_sent.json")
            return reference

    def adapt_executor(executor):
        if type(executor) is not ClientAPIExecutor:
            return executor
        if log is None:
            raise RuntimeError("a Client API task worker requires a cell session to its Client Job")
        if executor.execution_mode == ExecutionMode.EXTERNAL_PROCESS:
            return _ExternalClientAPITaskRunner(executor, store, identity, codecs, on_log)
        return _ClientAPITaskRunner(
            executor,
            on_started=partial(_mark_progress, store, identity, "result_wait_started.json"),
            on_result=save_result,
            on_log=capture_analytics,
            on_finished=partial(_mark_progress, store, identity, "script_finalized.json"),
            checkpoint_paths=store.checkpoint_paths(identity),
        )

    return adapt_executor


class _TorchrunOptions(argparse.ArgumentParser):
    def error(self, message):
        # Command arguments can contain site-resolved secrets.
        raise ValueError(
            "unsupported torchrun command for task lifetime. Accepted launcher options are --standalone, "
            "--nnodes (1 or 1:1), --nproc-per-node (--nproc_per_node), --max-restarts (--max_restarts, 0 only), "
            "and --run-path (--run_path). Follow them with a .py script and its arguments. "
            "The task worker selects the rendezvous address and port."
        )


def _task_trainer_command(command, app_dir):
    argv = prepare_subprocess_command(command)
    executable = os.path.basename(argv[0])
    if executable == "torchrun":
        prefix, args = argv[:1], argv[1:]
    elif re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", executable):
        start = 2 if argv[1:2] == ["-u"] else 1
        if argv[start : start + 2] == ["-m", "torch.distributed.run"]:
            prefix, args = argv[: start + 2], argv[start + 2 :]
        elif len(argv) > start and argv[start].endswith(".py") and not argv[start].startswith("-"):
            return argv
        else:
            raise ValueError("external_process task lifetime requires a direct Python script or torchrun command")
    else:
        raise ValueError("external_process task lifetime requires a direct Python script or torchrun command")

    parser = _TorchrunOptions(add_help=False, allow_abbrev=False)
    parser.add_argument("--standalone", "--run-path", "--run_path", action="store_true")
    parser.add_argument("--nnodes", choices=("1", "1:1"), default="1")
    parser.add_argument("--max-restarts", "--max_restarts", choices=("0",), default="0")
    parser.add_argument("--nproc-per-node", "--nproc_per_node", default="1")
    parser.add_argument("script")
    parser.add_argument("script_args", nargs=argparse.REMAINDER)
    options = parser.parse_args(args)
    if not options.script.endswith(".py"):
        parser.error("script must be a .py file")
    # torchrun's default subprocess entry creates a new session for each rank.
    # --run-path uses spawned Python workers that stay in the group we supervise.
    return [
        *prefix,
        "--standalone",
        "--local-addr=127.0.0.1",
        "--nnodes=1",
        "--max-restarts=0",
        "--start-method=spawn",
        "--run-path",
        f"--nproc-per-node={options.nproc_per_node}",
        task_trainer_process.__file__,
        os.path.join(app_dir, options.script),
        *options.script_args,
    ]


class _ExternalClientAPITaskRunner(TrainerProcessGroup):
    logger = logging.getLogger(__name__)

    def __init__(self, executor, store, identity, codecs, on_log):
        self._context = executor._build_backend_context()
        self._store = store
        self._identity = identity
        self._codecs = codecs
        self._on_log = on_log

    def execute(self, task_name, shareable, fl_ctx, abort_signal):
        context = self._context
        identity = self._identity
        if context.launch_once or task_name == context.submit_model_task_name:
            raise ValueError("task workers require per-task external launch and do not support local-model submission")
        if abort_signal.triggered:
            raise RuntimeError("task Client API assignment was aborted")
        _check_task_input(shareable)
        # Rank 0 reads the immutable input itself. Drop the worker's decoded copy
        # before starting the ranks.
        shareable.clear()

        workspace = fl_ctx.get_workspace()
        app_dir = workspace.get_app_dir(identity.job_id)
        cmd = _task_trainer_command(context.command, app_dir)
        path = os.path.join(self._store.attempt_dir(identity), TRAINER_BOOTSTRAP)
        write_bootstrap_config(
            path,
            {
                BootstrapKey.SCHEMA_VERSION: BOOTSTRAP_SCHEMA_VERSION,
                BootstrapKey.EXECUTION_MODE: TASK_EXECUTION_MODE,
                BootstrapKey.MEMORY_GC_ROUNDS: context.memory_gc_rounds,
                BootstrapKey.CUDA_EMPTY_CACHE: context.cuda_empty_cache,
                "identity": identity.to_dict(),
                "metadata": context.build_task_metadata(identity.site_name, identity.job_id, task_name),
                "workspace_root": workspace.get_root_dir(),
                "max_payload_bytes": self._store.max_payload_bytes,
                "codecs": self._codecs,
            },
        )
        env = os.environ.copy()
        env[BOOTSTRAP_FILE_ENV_VAR] = path
        env[CLIENT_API_TYPE_KEY] = TASK_API_TYPE
        add_custom_dir_to_path(workspace.get_app_custom_dir(identity.job_id), env)
        return self._run_trainer(cmd, app_dir, env, abort_signal)

    def _run_trainer(self, cmd, app_dir, env, abort_signal):
        # Native launchers own cancellation of the enclosing allocation/Pod.
        # When the worker receives TERM, also unwind its local trainer group.
        termination_requested = False
        stop_analytics = threading.Event()
        trainer_finalized = threading.Event()
        analytics_done = Future()

        def request_termination(_signum, _frame):
            nonlocal termination_requested
            termination_requested = True

        def check_cancelled():
            if abort_signal.triggered:
                raise RuntimeError("external task trainer assignment was aborted")
            if termination_requested:
                raise TaskTrainerTerminationRequested("external task trainer was cancelled")

        def analytics_stopped():
            return stop_analytics.is_set() or termination_requested or abort_signal.triggered

        def forward_analytics():
            try:
                self._forward_analytics(analytics_stopped, trainer_finalized)
            except BaseException as error:
                analytics_done.set_exception(error)
            else:
                analytics_done.set_result(None)

        def check_active():
            check_cancelled()
            if analytics_done.done():
                analytics_done.result()

        handlers = {}
        trainer = TrainerProcess()
        log_thread = None
        try:
            if threading.current_thread() is threading.main_thread():
                for signum in (signal.SIGTERM, signal.SIGINT):
                    handlers[signum] = signal.signal(signum, request_termination)
            try:
                process = popen_in_new_session(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=app_dir, env=env
                )
                trainer.process, trainer.pgid = process, process.pid
                log_thread = threading.Thread(target=log_subprocess_output, args=(process, self.logger), daemon=True)
                log_thread.start()
                analytics_thread = threading.Thread(target=forward_analytics, name="task-analytics", daemon=True)
                analytics_thread.start()
                self._wait_for_trainer(trainer, check_active)
            except BaseException:
                stop_analytics.set()
                raise
            finally:
                if trainer.process is not None:
                    self._terminate_process_tree(trainer, self._context.stop_grace_period)
                if log_thread is not None:
                    log_thread.join(timeout=2.0)
                    if not log_thread.is_alive():
                        trainer.process.stdout.close()
            check_active()
            if self._process_group_alive(trainer):
                raise RuntimeError("external task trainer group did not exit after cleanup")
            result = read_trainer_result(self._store, self._identity)
            # Bound the remaining worker work with its execution deadline.
            _mark_progress(self._store, self._identity, "script_finalized.json")
            trainer_finalized.set()
            while not analytics_done.done():
                check_cancelled()
                analytics_thread.join(timeout=0.1)
            check_active()
            return result
        finally:
            # An in-flight request may still be waiting for its bounded Cell
            # reply on failure. Stop queued sends and let worker teardown close the session.
            stop_analytics.set()
            trainer_finalized.set()
            for signum, handler in handlers.items():
                signal.signal(signum, handler)

    def _forward_analytics(self, stopped, trainer_finalized):
        while not trainer_finalized.is_set() and not stopped():
            if not drain_trainer_analytics(self._store, self._identity, self._on_log, stopped):
                trainer_finalized.wait(0.1)
        if not stopped():
            # Snapshot the queue again after the producer group has exited.
            drain_trainer_analytics(self._store, self._identity, self._on_log, stopped)

    def _wait_for_trainer(self, trainer, check_active):
        deadline = None
        if self._context.launch_timeout is not None:
            deadline = time.monotonic() + self._context.launch_timeout
        exit_deadline = None
        while True:
            check_active()
            return_code = trainer.process.poll()
            if return_code is not None:
                if return_code:
                    raise RuntimeError(f"external task trainer group failed (exit code {return_code})")
                if not self._process_group_alive(trainer):
                    return
                # The multiprocessing resource tracker may exit just after
                # torchrun reaps the ranks and returns.
                now = time.monotonic()
                if exit_deadline is None:
                    exit_deadline = now + 5.0
                if now >= exit_deadline:
                    # The launcher succeeded. The caller settles remaining helpers.
                    return
            elif deadline is not None:
                if _read_progress(self._store, self._identity, "result_wait_started.json") is not None:
                    deadline = None
                elif time.monotonic() >= deadline:
                    raise TimeoutError("external task trainer did not initialize before launch_timeout")
            time.sleep(0.1)
