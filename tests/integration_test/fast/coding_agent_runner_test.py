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

import json
import os
import shutil
import signal
import sys
import time
from contextlib import nullcontext
from importlib.resources import files
from threading import Event

import psutil
import pytest

from nvflare.tool.agent import coding_agent_runner as runner
from nvflare.tool.agent.coding_agent_harness import AgentHarness
from nvflare.tool.agent.coding_agent_runner import run_coding_agent
from nvflare.tool.notebook.agent_activity import _terminal_command
from tests.process_test_utils import OwnedProcesses, process_running, run_owned_process
from tests.timing_utils import PROCESS_STARTUP_TIMEOUT, ThreadGroup, isolate_time, join_thread, wait_for

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups and shell")

_CHILD = """
import os, signal, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.write(int(sys.argv[1]), b"1")
signal.pause()
"""

_CLI = """
import os, signal, subprocess, sys
sys.stdin.read()
signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
reader, writer = os.pipe()
output = None if sys.argv[1] == "inherit" else subprocess.DEVNULL
child = subprocess.Popen([sys.executable, "-c", sys.argv[2], str(writer)],
                         pass_fds=(writer,), stdout=output, stderr=output)
os.close(writer)
if os.read(reader, 1):
    print(os.getpid(), child.pid, file=sys.stderr, flush=True)
if sys.argv[3] == "exit":
    signal.sigwait({signal.SIGUSR1})
    print("Complete", end="", flush=True)
else:
    child.wait()
"""


@pytest.mark.parametrize("stdout", ["inherit", "closed"])
@pytest.mark.parametrize("end", ["interrupt", "exit", "timeout"])
def test_cli_group_stops_before_final_status(tmp_path, monkeypatch, stdout, end):
    ready = Event()
    final = []
    if end == "timeout":
        clock = isolate_time(monkeypatch, runner)
        clock.monotonic = lambda: time.monotonic() + (runner._AGENT_TIMEOUT if ready.is_set() else 0)

    def on_event(label, detail):
        if label == "Running":
            leader, pid = map(int, detail.split())
            child = psutil.Process(pid)
            owner.identities.add(child)
            assert os.getpgid(child.pid) == os.getpgid(leader) != os.getpgrp()
            parent = psutil.Process(leader)
            owner.identities.add(parent)
            ready.set()
            if end == "interrupt":
                raise KeyboardInterrupt
            if end == "exit":
                parent.send_signal(signal.SIGUSR1)
        if label in ("Stopped", "Finished"):
            final.append((label, all(not process_running(p) for p in owner.identities)))

    def run():
        error = {"interrupt": KeyboardInterrupt, "timeout": TimeoutError}.get(end)
        with pytest.raises(error) if error else nullcontext():
            result = run_coding_agent("test", harness=harness, project_dir=tmp_path, on_event=on_event)
            assert result == "Complete"

    # On timeout, release any inherited pipe before joining the runner thread.
    with ThreadGroup() as workers, OwnedProcesses(grace=0.2) as owner:
        monkeypatch.setenv("NVFLARE_TEST_PROCESS_OWNER", owner.token)
        harness = AgentHarness(
            "local",
            (sys.executable, "-c", _CLI, stdout, _CHILD, end),
            lambda line: [("Agent" if line == "Complete" else "Running", line.strip())],
            config_env=("NVFLARE_TEST_PROCESS_OWNER",),
        )
        thread = workers.start(run)
        assert ready.wait(PROCESS_STARTUP_TIMEOUT), "Child did not install its signal handler"
        join_thread(thread, timeout=10)
        assert final == [("Finished" if end == "exit" else "Stopped", True)]


@pytest.mark.parametrize("cli_state", ["wait", "exit"])
def test_killed_kernel_leaves_no_agent_or_stubborn_child(tmp_path, cli_state):
    kernel = """
import signal, sys
from pathlib import Path
from nvflare.tool.agent.coding_agent_harness import AgentHarness
from nvflare.tool.agent.coding_agent_runner import run_coding_agent

def activity(label, detail):
    if label == "Running":
        Path(sys.argv[1]).write_text(detail + "\\n")

        # Hold the runner inside the callback, even if the CLI exits.
        signal.pause()

agent = AgentHarness("local", (sys.executable, "-c", sys.argv[2], "closed", sys.argv[3], sys.argv[4]),
                     lambda line: [("Running", line)], config_env=("NVFLARE_TEST_PROCESS_OWNER",))
run_coding_agent("test", harness=agent, project_dir=Path(sys.argv[1]).parent, on_event=activity)
"""
    ready = tmp_path / "ready"
    with OwnedProcesses(grace=0.2) as owner:
        process = owner.start([sys.executable, "-c", kernel, str(ready), _CLI, _CHILD, cli_state])
        wait_for(
            lambda: process.poll() is not None or (ready.exists() and ready.read_text().endswith("\n")),
            timeout=PROCESS_STARTUP_TIMEOUT,
        )
        assert process.poll() is None, "Kernel exited before its child was ready"
        agent, child = (psutil.Process(int(pid)) for pid in ready.read_text().split())
        owner.capture()
        assert {agent, child} <= owner.identities and child.ppid() == agent.pid
        if cli_state == "exit":
            agent.send_signal(signal.SIGUSR1)
            wait_for(lambda: not agent.is_running(), timeout=PROCESS_STARTUP_TIMEOUT)
            assert process.poll() is None  # The kernel is still in the callback.
        process.kill()  # No finally blocks or atexit handlers can run.
        process.wait(timeout=5)
        wait_for(lambda: all(not process_running(p) for p in owner.identities), timeout=10)


def test_terminal_command_isolates_environment_and_preserves_prompt(tmp_path):
    project = tmp_path / "learner's project"
    project.mkdir()
    workspace = project / "workspace"
    prompt = "Keep 'these quotes' and $(echo literal)\non separate lines."
    probe = """
import json, os, sys
print(json.dumps([os.getcwd(), sys.stdin.read(), os.environ.get("NVFLARE_SIMULATOR_WORKSPACE_ROOT"),
                  [k for k in ("DATABASE_URL", "ANTHROPIC_API_KEY", "CODEX_API_KEY") if k in os.environ]]))
"""
    command = _terminal_command((sys.executable, "-c", probe), project, prompt, workspace)
    shell = command + '\nprintf "%s\\n" "$PWD" "$NVFLARE_SIMULATOR_WORKSPACE_ROOT"'
    env = {
        "HOME": str(tmp_path),
        "PATH": os.defpath,
        "DATABASE_URL": "unrelated",
        "ANTHROPIC_API_KEY": "other-agent",
        "CODEX_API_KEY": "shell-key",
        "NVFLARE_SIMULATOR_WORKSPACE_ROOT": "original",
    }
    result = run_owned_process(["/bin/sh", "-ec", shell], cwd=tmp_path, env=env, timeout=60)
    assert result.returncode == 0, result.stderr
    output, cwd, root = result.stdout.splitlines()
    assert json.loads(output) == [str(project.resolve()), prompt, str(workspace.resolve()), []]
    assert cwd == str(tmp_path.resolve()) and root == "original"


def test_pi_guard_allows_sibling_skills_without_leaving_the_project(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("The optional Pi file guard requires Node.js")
    project = tmp_path / "project"
    skills = project / ".agents/skills"
    (skills / "nvflare-convert-pytorch").mkdir(parents=True)
    shared = skills / "nvflare-shared/references/conversion-common.md"
    shared.parent.mkdir(parents=True)
    shared.touch()
    (project / "link").symlink_to(tmp_path, target_is_directory=True)
    # The extension uses plain ES modules, so exercise its real tool hook without Pi or a model.
    guard = files("nvflare.tool.agent").joinpath("pi_scope.ts")
    (tmp_path / "guard.mjs").write_bytes(guard.read_bytes())
    probe = """
import assert from "node:assert/strict";
import install from "../guard.mjs";
let check;
install({on(name, callback) { assert.equal(name, "tool_call"); check = callback; }});
const shared = ".agents/skills/nvflare-convert-pytorch/../nvflare-shared/references/conversion-common.md";
for (const path of [shared, process.cwd() + "/" + shared]) {
    assert.equal(await check({toolName: "read", input: {path}}), undefined, path);
}
for (const path of ["../outside", "/etc/passwd", ".agents/../../outside", "link/file", "link/../file"]) {
    for (const toolName of ["read", "ls", "write", "edit"]) {
        assert.equal((await check({toolName, input: {path}}))?.block, true, path);
    }
}
"""
    result = run_owned_process([node, "--input-type=module", "-e", probe], cwd=project, timeout=60)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("change_pending, exit_code", [(None, 0), (None, 7), ("kind", 0), ("name", 0)])
def test_devin_permission_round_trip_and_cleanup(tmp_path, monkeypatch, change_pending, exit_code):
    """Exercise single-use decisions and invalidate a tool changed while the user is reviewing it."""
    from dataclasses import replace

    from nvflare.tool.agent.coding_agent_harness import DEVIN
    from nvflare.tool.agent.devin_acp import interactive_devin, run_devin

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    trust = tmp_path / "devin/cli/trusted_workspaces.json"
    trust.parent.mkdir(parents=True)
    trust.write_text(json.dumps({"trusted_paths": [str(tmp_path.resolve())]}))
    monkeypatch.setattr(runner, "_AGENT_TIMEOUT", 45)
    peer = r"""
import json, sys
from pathlib import Path
from tests.timing_utils import wait_for
def send(**msg):
    print(json.dumps(dict(jsonrpc='2.0', **msg)), flush=True)
def receive(method):
    req = json.loads(input())
    assert req['method'] == method
    return req['id']
send(id=receive('initialize'), result={'protocolVersion': 1})
send(id=receive('session/new'), result={'sessionId':'s','modes':{'currentModeId':'accept-edits'}})
turn = receive('session/prompt')
for i, decision in enumerate(('allow_once', 'reject_once')):
    call = dict(toolCallId=str(i))
    update = dict(sessionUpdate='tool_call', kind='execute', _meta={'cognition.ai/inferenceToolName':'exec'},
                  rawInput={'command':'echo '+str(i)}, **call)
    if i == 0:
        update["name"] = "exec"
    send(method='session/update', params=dict(sessionId='s', update=update))
    options = [dict(kind=o, optionId=o) for o in ('allow_once', 'allow_always', 'reject_once')]
    send(id=i, method='session/request_permission', params=dict(sessionId='s', toolCall=call, options=options))
    if sys.argv[1] != "keep":
        wait_for(Path("reviewing").is_file)
        update = dict(sessionUpdate="tool_call_update", **call)
        update[sys.argv[1]] = "delete" if sys.argv[1] == "kind" else "delete_file"
    else:
        update = dict(sessionUpdate="tool_call_update", status="in_progress", **call)
        if i == 0:
            update["name"] = "exec"
    send(method="session/update", params=dict(sessionId="s", update=update))
    result = json.loads(input())
    assert result['id'] == i and result['result']['outcome'] == dict(outcome='selected', optionId=decision)
send(method='session/update', params=dict(sessionId='s', update=dict(sessionUpdate='agent_message_chunk',
     content=dict(type='text', text='ok'))))
send(id=turn, result={'stopReason':'end_turn'})
sys.stdin.read()
print("private CLI output", file=sys.stderr)
sys.exit(int(sys.argv[2]))
"""
    harness = interactive_devin(DEVIN)
    action = change_pending or "keep"
    harness = replace(harness, command=(sys.executable, "-c", peer, action, str(exit_code), *harness.command[1:]))
    seen = []

    def approve(command, check):
        if change_pending:
            (tmp_path / "reviewing").touch()
            wait_for(lambda: check() <= 0, timeout=5, message="Pending approval was not invalidated")
        check()
        seen.append(command)
        return command == "echo 0"

    if change_pending:
        with pytest.raises(runner.AgentApprovalRequired, match="changed the pending tool"):
            run_devin("Test", harness, tmp_path, None, lambda *_: None, approve, lambda: False)
        assert not seen
        return
    if exit_code:
        with pytest.raises(RuntimeError, match="status 7") as error:
            run_devin("Test", harness, tmp_path, None, lambda *_: None, approve, lambda: False)
        assert "private" not in str(error.value)
    else:
        assert run_devin("Test", harness, tmp_path, None, lambda *_: None, approve, lambda: False) == "ok"
    assert seen == ["echo 0", "echo 1"]
