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

"""One local Devin turn over the Agent Client Protocol (ACP)."""

import json
import subprocess
import tempfile
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from queue import Empty, Queue

from . import coding_agent_runner as runner
from .coding_agent_auth import redact
from .coding_agent_harness import _action


def interactive_devin(harness):
    """Use the same model and permission mode as the built-in print command."""
    args = harness.command
    mode = args[args.index("--permission-mode") + 1]
    model = args[args.index("--model") + 1]
    command = (
        args[0],
        "--respect-workspace-trust",
        "true",
        "--permission-mode",
        mode,
        "acp",
        "--process-model",
        "in-process",
        "--model",
        model,
    )
    return replace(harness, command=command, parse_export=None)


def _require_trust(project, env):
    # Devin 3000.17.27 accepts session/new in an untrusted folder even with the
    # trust flag. Require an existing grant before launching ACP. Never write it.
    data = Path(env.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    try:
        trusted = json.loads((data / "devin/cli/trusted_workspaces.json").read_text(encoding="utf-8"))
        paths = trusted.get("trusted_paths") if isinstance(trusted, dict) else None
        if data.is_absolute() and isinstance(paths, list) and any(str(p) in paths for p in (project, *project.parents)):
            return
    except (OSError, ValueError):
        pass
    raise runner.AgentApprovalRequired(
        "Could not verify Devin workspace trust. Run devin in the project or its parent folder and review the trust prompt."
    )


def _command(update, credentials):
    # Never approve a summary, abbreviated preview, hidden shell option or
    # credential. Show only the complete plain-text command Devin supplied.
    raw = update.get("rawInput") or {}
    if (
        update.get("kind") == "execute"
        and (update.get("_meta") or {}).get("cognition.ai/inferenceToolName") == "exec"
        and isinstance(raw, dict)
        and set(raw) == {"command"}
    ):
        command = raw["command"]
        if (
            isinstance(command, str)
            and command.strip()
            and len(command) <= 8192
            and redact(command, credentials) == command
            and all(c.isprintable() or c == "\n" for c in command)
        ):
            return command
    return None


def _matches_command(call, command):
    """An ACP partial update may omit fields, but it cannot change the reviewed action."""
    meta = call.get("_meta", {})
    return (
        command is not None
        and call.get("status", "pending") in ("pending", "in_progress")
        and call.get("name") in (None, "exec")  # ACP v1 treats a null name like an omitted name.
        and call.get("kind", "execute") == "execute"
        and isinstance(meta, dict)
        and meta.get("cognition.ai/inferenceToolName", "exec") == "exec"
        and call.get("rawInput", {"command": command}) == {"command": command}
    )


def _check_pending(line, session_id, key, command, mode):
    """Stop the turn if an update invalidates the decision currently on screen."""
    if not isinstance(line, str):
        raise RuntimeError("Devin disconnected while waiting for approval.")
    msg = json.loads(line)
    data = msg.get("params", {})
    if msg.get("method") != "session/update" or data.get("sessionId") != session_id:
        return
    event = data["update"]
    if event.get("toolCallId") == key and (
        event["sessionUpdate"] != "tool_call_update" or not _matches_command(event, command)
    ):
        raise runner.AgentApprovalRequired("Devin changed the pending tool call. No approval sent.")
    if event["sessionUpdate"] == "current_mode_update" and event["currentModeId"] != mode:
        raise RuntimeError("Devin changed permission mode during the run.")


def _permission(params, commands, approve, notify):
    # The request normally contains only a toolCallId. Authorize precisely
    # the command announced for that id, never a summary or a reusable rule.
    call = params["toolCall"]
    key = call["toolCallId"]
    command = commands.get(key)
    commands[key] = None  # A duplicate announcement cannot revive this id.
    options = {o["optionId"]: o["kind"] for o in params["options"]}
    if (
        _matches_command(call, command)
        and options.get("allow_once") == "allow_once"
        and len(options) == len(params["options"])
    ):
        if approve(command, params["sessionId"], key) is True:
            return {"outcome": "selected", "optionId": "allow_once"}
    else:
        notify("Denied", "Devin did not provide a reviewable one-time shell command.")
    if options.get("reject_once") == "reject_once":
        return {"outcome": "selected", "optionId": "reject_once"}
    return {"outcome": "cancelled"}


def _turn(lines, send, project, prompt, mode, credentials, notify, approve):
    # Send one request at a time. The server can send updates and permission
    # requests on the same stream before it returns the turn's final result.
    lines = iter(lines)
    session_id = None
    current_mode = None
    commands = {}
    response = []

    def update(event):
        nonlocal current_mode
        kind = event["sessionUpdate"]
        if kind == "current_mode_update":
            current_mode = event["currentModeId"]
        elif kind == "tool_call":
            response.clear()
            tool = (event.get("_meta") or {}).get("cognition.ai/inferenceToolName")
            notify(*_action(tool, event.get("rawInput")))
            key = event["toolCallId"]
            command = _command(event, credentials)
            if not isinstance(key, str) or not key or key in commands or not _matches_command(event, command):
                command = None
            commands[key] = command
        elif kind == "tool_call_update":
            key = event["toolCallId"]
            if not _matches_command(event, commands.get(key)):
                commands[key] = None
        elif kind == "agent_message_chunk" and event["content"].get("type") == "text":
            response.append(event["content"]["text"])

    def call(request_id, method, **params):
        send(id=request_id, method=method, params=params)
        for line in lines:
            if not line:
                notify(None, "")
                continue
            msg = json.loads(line)
            if msg.get("jsonrpc") != "2.0":
                raise ValueError
            if "method" not in msg:
                if msg.get("id") != request_id or "error" in msg:
                    raise RuntimeError(
                        "Devin could not complete the request. Check sign-in, workspace trust and CLI version."
                    )
                return msg["result"]

            data = msg.get("params", {})
            current = session_id and data.get("sessionId") == session_id
            if "id" in msg:
                if current and method == "session/prompt" and msg["method"] == "session/request_permission":
                    outcome = _permission(data, commands, approve, notify)
                    send(id=msg["id"], result={"outcome": outcome})
                else:
                    send(id=msg["id"], error={"code": -32601, "message": "Unsupported request"})
            elif current and msg["method"] == "session/update":
                update(data["update"])
                if method == "session/prompt" and current_mode != mode:
                    raise RuntimeError("Devin changed permission mode during the run.")
        raise RuntimeError("Devin disconnected. Check that your signed-in CLI supports devin acp.")

    if call(1, "initialize", protocolVersion=1, clientCapabilities={})["protocolVersion"] != 1:
        raise ValueError
    session = call(2, "session/new", cwd=str(project), mcpServers=[])
    session_id = session["sessionId"]
    if not session_id:
        raise ValueError
    current_mode = session["modes"]["currentModeId"]
    if current_mode != mode:
        # Some versions ignore --permission-mode for a new ACP session.
        call(3, "session/set_mode", sessionId=session_id, modeId=mode)
        if current_mode != mode:
            raise RuntimeError("Devin did not confirm the requested permission mode. No prompt was sent.")
    result = call(4, "session/prompt", sessionId=session_id, prompt=[{"type": "text", "text": prompt}])
    if result.get("stopReason") != "end_turn":
        raise RuntimeError("Devin stopped before completing the request.")
    return redact("".join(response), credentials)


def run_devin(prompt, harness, project, simulator_workspace, notify, approve, stopped):
    """Run one trusted session with an explicit one-shot approval callback."""
    command, project, env, credentials = runner._prepare_run(prompt, harness, project, simulator_workspace)
    _require_trust(project, env)
    mode = command[command.index("--permission-mode") + 1]
    deadline = time.monotonic() + runner._AGENT_TIMEOUT
    outgoing = Queue()

    def check():
        if stopped():
            raise runner.AgentApprovalRequired("You stopped Devin.")
        return runner._remaining(deadline)

    def send(**message):
        check()
        outgoing.put(json.dumps({"jsonrpc": "2.0", **message}) + "\n")

    def events(label, detail):
        notify(label, redact(detail, credentials))

    try:
        with (
            tempfile.TemporaryFile() as diagnostics,
            runner.managed_process(
                command,
                cwd=project,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                guard_stderr=diagnostics,
                text=True,
                encoding="utf-8",
            ) as process,
        ):
            inbox = Queue()
            deferred = deque()

            def confirm(command, session_id, key):
                # This request may itself have arrived during an earlier prompt.
                for line in deferred:
                    _check_pending(line, session_id, key, command, mode)

                def still_waiting():
                    if process.poll() is not None:
                        raise RuntimeError("Devin disconnected while waiting for approval.")
                    # The main ACP loop is paused inside the widget. Inspect new
                    # updates before honoring a click, then replay them in order.
                    while True:
                        check()
                        try:
                            line = inbox.get_nowait()
                        except Empty:
                            break
                        _check_pending(line, session_id, key, command, mode)
                        deferred.append(line)
                    return check()

                still_waiting()
                decision = approve(command, still_waiting)
                still_waiting()
                return decision

            def lines():
                stream = runner._stream_lines(process, outgoing, deadline, inbox=inbox)
                while True:
                    check()
                    line = deferred.popleft() if deferred else next(stream, None)
                    if line is None:
                        return
                    yield line

            try:
                answer = _turn(lines(), send, project, prompt, mode, credentials, events, confirm)
            finally:
                outgoing.put(None)  # ACP peers exit on EOF.
            # Allow time for the peer to exit and for both stages of POSIX group cleanup.
            status = process.wait(timeout=min(10, check()))
            if status or diagnostics.tell():
                raise RuntimeError(f"Devin exited with status {status}. Could not confirm process cleanup.")
            return answer
    except subprocess.TimeoutExpired:
        raise TimeoutError("Devin timed out. No further commands were approved.") from None
    except (ValueError, KeyError, TypeError, AttributeError):
        raise RuntimeError("Unexpected Devin response. Check your CLI version.") from None
