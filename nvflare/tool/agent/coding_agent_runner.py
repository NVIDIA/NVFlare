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

"""Run a coding agent CLI over stdin without a notebook dependency."""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import warnings
from collections.abc import Callable
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from pathlib import Path
from queue import Empty, Queue
from threading import Thread

from .coding_agent_auth import executable_path, redact, resolve_credentials, subprocess_env
from .coding_agent_harness import AgentHarness

_AGENT_TIMEOUT = 15 * 60


class AgentApprovalRequired(RuntimeError):
    """A non-interactive agent cannot continue without user approval."""


def _remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise subprocess.TimeoutExpired("agent", _AGENT_TIMEOUT)
    return seconds


def _stream_lines(process, prompt, deadline, stop_group, *, inbox=None):
    # Read concurrently so callers can receive idle ticks during quiet periods.
    lines = inbox if inbox is not None else Queue()

    def read_output():
        try:
            # Only the reader closes the stream. Closing it from the interrupt
            # handler can block on the read lock while a child holds the pipe.
            with process.stdout:
                for line in process.stdout:
                    lines.put(line)
        finally:
            lines.put(None)

    def send_prompt():
        # A CLI that never reads a large prompt must not block the deadline check.
        try:
            with suppress(BrokenPipeError), process.stdin:
                if isinstance(prompt, Queue):
                    # A duplex CLI needs stdin open until the final reply.
                    while (message := prompt.get()) is not None:
                        process.stdin.write(message)
                        process.stdin.flush()
                else:
                    process.stdin.write(prompt)
        except (OSError, UnicodeError):
            lines.put(RuntimeError("Could not send the prompt to the agent."))
        finally:
            lines.put(None)

    Thread(target=send_prompt, daemon=True).start()
    Thread(target=read_output, daemon=True).start()
    open_streams = 2
    while open_streams:
        # A child can keep writing to the pipe after the CLI exits. Stop the
        # group first so the reader can deliver even a final unterminated line.
        exited = process.poll() is not None
        if exited:
            stop_group()
        try:
            line = lines.get(timeout=min(1, _remaining(deadline)))
        except Empty:
            if exited:
                return
            yield ""
            continue
        if line is None:
            open_streams -= 1
        elif isinstance(line, Exception):
            raise line
        else:
            yield line


def _wait_for_group_exit(process, timeout):
    deadline = time.monotonic() + timeout
    while True:
        # Reap the leader before probing for children that outlived it.
        if process.poll() is not None:
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)


def _stop(process):
    if os.name != "posix":
        if process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        return

    # start_new_session makes the launched PID the group ID, even after the CLI exits.
    for sig, timeout in ((signal.SIGTERM, 2), (signal.SIGKILL, 2)):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        if _wait_for_group_exit(process, timeout):
            return
    # Some container init processes leave orphaned zombies in the group.
    warnings.warn(f"Could not confirm exit of process group {process.pid} after SIGKILL.", RuntimeWarning)


@contextmanager
def managed_process(command, **kwargs):
    """Own a CLI or job for one run. Stop remaining POSIX group members even on successful exit."""
    if os.name == "posix":
        # Start the guard first so a kernel restart during launch cannot orphan the command.
        guard = Path(__file__).resolve().with_name("_process_guard.py")
        command = (sys.executable, "-I", "-S", str(guard), str(os.getpid()), *command)
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        yield process
    finally:
        _stop(process)


def require_cli(harness: AgentHarness) -> str:
    """Pin the executable before changing the working directory or resolving credentials."""
    executable = shutil.which(harness.command[0], path=executable_path())
    if not executable:
        raise FileNotFoundError(f"Install the {harness.command[0]} CLI on the kernel host and check PATH.")
    return os.path.abspath(executable)


def _prepare_run(prompt, harness, project_dir, simulator_workspace):
    if not prompt.strip():
        raise ValueError("Enter a prompt before starting an agent.")
    project = Path(project_dir).expanduser().resolve()
    if not project.is_dir():
        raise NotADirectoryError(f"Choose an existing project folder. {project}")
    command = (require_cli(harness), *harness.command_for(project)[1:])
    env = subprocess_env()
    env.update({name: os.environ[name] for name in harness.config_env if name in os.environ})
    credentials = resolve_credentials(harness.name, harness.credential_provider)
    if redact(prompt, credentials) != prompt:
        raise ValueError("Remove credentials from the prompt before running the agent.")
    env.update(credentials)
    if simulator_workspace is not None:
        env["NVFLARE_SIMULATOR_WORKSPACE_ROOT"] = str(Path(simulator_workspace).expanduser().resolve())
    return command, project, env, credentials


def run_coding_agent(
    prompt: str,
    *,
    harness: AgentHarness,
    project_dir: str | Path,
    on_event: Callable[[str | None, str], None] | None = None,
    simulator_workspace: str | Path | None = None,
) -> str:
    """Send one prompt over stdin and return the last public response with known credentials masked.

    Only use trusted projects. Coding agents can run commands, edit files and send context to their provider.
    The default Codex command uses workspace-write and networking. Claude Code uses auto permission mode.
    The harness credential provider receives the selected harness name and returns per-run environment overrides.
    Use a trusted callback. Its values are passed to the agent process and can be inherited by children.
    An optional callback receives public (label, detail) events and a None label on idle ticks.
    Runs time out after 15 minutes. On POSIX, cleanup stops remaining processes in the CLI's group.
    """
    command, project, env, credentials = _prepare_run(prompt, harness, project_dir, simulator_workspace)

    def notify(label, detail=""):
        if on_event is not None:
            on_event(label, detail)

    # The export may contain private tool results. Keep it outside the project
    # and remove it after the process group stops, including on interruption.
    with tempfile.TemporaryDirectory() if harness.parse_export else nullcontext() as private:
        export = Path(private) / "events.json" if private else None
        return _run(command, project, prompt, env, credentials, harness, notify, export)


def _run(command, project, prompt, env, credentials, harness, notify, export):
    if export:
        command += ("--export", str(export))
    last_message = ""
    diagnostic = None
    incomplete = None

    def publish(events):
        nonlocal diagnostic, incomplete, last_message
        for label, detail in events:
            detail = redact(detail, credentials)
            if label == "Approval required":
                raise AgentApprovalRequired(detail)
            if label == "Running":
                detail = detail.partition("\n")[0][:220]
            if label == "Incomplete":
                # Keep retry state local to this process. A later complete
                # response supersedes it, but never clears a terminal Error.
                incomplete = detail
                continue
            if label == "Agent":
                incomplete = None
                if detail == last_message:
                    continue
                last_message = detail
            if label == "Error":
                diagnostic = detail
            notify(redact(label, credentials), detail)

    cli = managed_process(
        command,
        cwd=project,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    )
    deadline = time.monotonic() + _AGENT_TIMEOUT
    try:
        with ExitStack() as group:
            process = group.enter_context(cli)
            for line in _stream_lines(process, prompt, deadline, group.close):
                if not line:
                    notify(None, "")
                    continue
                try:
                    # A parser exception can contain private events or credentials.
                    events = [(str(label), str(detail)) for label, detail in harness.parse_line(line)]
                except Exception:
                    raise RuntimeError(
                        f"Could not parse {harness.name} output. Check the harness event format."
                    ) from None
                publish(events)
            process.wait(timeout=_remaining(deadline))
    except subprocess.TimeoutExpired:
        message = f"{harness.name} timed out after {_AGENT_TIMEOUT // 60} minutes. Review the project before retrying."
        notify("Stopped", message)
        raise TimeoutError(message) from None
    except BaseException:
        notify("Stopped")
        raise
    if export and not process.returncode and diagnostic is None:
        try:
            trace = json.loads(export.read_text(encoding="utf-8"))
            events = list(harness.parse_export(trace))
        except Exception:
            notify("Stopped")
            raise RuntimeError(f"Could not read the {harness.name} response. Check the CLI export format.") from None
        publish(events)
    if process.returncode or diagnostic is not None:
        notify("Stopped", diagnostic or "")
        reason = f"exited with status {process.returncode}" if process.returncode else "reported an error"
        hint = diagnostic or "Check sign-in and permissions."
        raise RuntimeError(f"{harness.name} {reason}. {hint}")

    if incomplete is not None:
        notify("Stopped", incomplete)
        raise RuntimeError(f"{harness.name} reported an error. {incomplete}")

    notify("Finished", "")
    return last_message
