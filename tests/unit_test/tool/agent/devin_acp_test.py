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

"""Exercise Devin approvals without starting a CLI or making model requests."""

import json
import os
import subprocess
from unittest.mock import Mock

import pytest

from nvflare.tool.agent import devin_acp
from nvflare.tool.agent.coding_agent_runner import AgentApprovalRequired


def _message(**fields):
    return json.dumps({"jsonrpc": "2.0", **fields})


def _update(event_type, **event):
    return _message(
        method="session/update", params={"sessionId": "local", "update": {"sessionUpdate": event_type, **event}}
    )


def _start():
    return [
        _message(id=1, result={"protocolVersion": 1}),
        _message(id=2, result={"sessionId": "local", "modes": {"currentModeId": "accept-edits"}}),
    ]


def _command(text, *, name="exec", **kwargs):
    return _update(
        "tool_call",
        toolCallId="t",
        name=name,
        kind="execute",
        rawInput={"command": text, **kwargs},
        _meta={"cognition.ai/inferenceToolName": "exec"},
    )


def _ask(key="t", session="local", **kwargs):
    return _message(
        id=11,
        method="session/request_permission",
        params={
            "sessionId": session,
            "toolCall": {"toolCallId": key, **kwargs},
            "options": [{"optionId": k, "kind": k} for k in ("allow_always", "allow_once", "reject_once")],
        },
    )


def _run(events, approve, send, notify, mode="accept-edits", stop="end_turn"):
    return devin_acp._turn(
        [*_start(), *events, _message(id=4, result={"stopReason": stop})],
        send,
        "/project",
        "prompt",
        mode,
        {"KEY": "private-key"},
        notify,
        lambda command, session, key: approve(command),
    )


@pytest.mark.parametrize("decision, expected", [(True, "allow_once"), (False, "reject_once"), (None, "reject_once")])
def test_only_the_reviewed_command_can_be_approved_once(decision, expected):
    approve = Mock(return_value=decision)
    send, notify = Mock(), Mock()
    text = "printf '<test>'\nnvflare --version"
    result = _run(
        [
            _update("agent_thought_chunk", content={"type": "text", "text": "private thought"}),
            _command(text),
            _ask(),
            _ask(),
            _update("agent_message_chunk", content={"type": "text", "text": "done private-"}),
            _update("agent_message_chunk", content={"type": "text", "text": "key"}),
        ],
        approve,
        send,
        notify,
    )
    approve.assert_called_once_with(text)
    assert "private thought" not in str(notify.call_args_list)
    assert "private-key" not in result and result.startswith("done")
    answers = [c.kwargs["result"]["outcome"]["optionId"] for c in send.call_args_list if "result" in c.kwargs]
    assert answers == [expected, "reject_once"]


@pytest.mark.parametrize(
    "events",
    [
        [_ask()],
        [_command("echo private-key"), _ask()],
        [_command("echo \u202e reversed"), _ask()],
        [_command("x" * 8193), _ask()],
        [_command("echo ok", cwd="/elsewhere"), _ask()],
        [_command("echo ok"), _ask(key="other")],
        [_command("echo ok", name="delete_file"), _ask()],
        [_command("echo ok"), _ask(name="delete_file")],
        [_command("echo ok"), _ask(name="")],
        [_command("echo ok"), _ask(name=None, kind="delete")],
        [_command("echo ok"), _ask(name=None, rawInput={"command": "changed"})],
        [_command("echo ok"), _update("tool_call_update", toolCallId="t", name="delete_file"), _ask(name=None)],
        [_command("echo ok"), _update("tool_call_update", toolCallId="t", name="delete_file"), _ask()],
        [_command("echo ok"), _ask(_meta={"cognition.ai/inferenceToolName": "delete"})],
        [_command("echo ok"), _ask(kind="delete")],
        [_command("echo ok"), _ask(status="completed")],
        [_command("echo ok"), _command("echo replacement"), _ask()],
        [_command("echo ok"), _update("tool_call_update", toolCallId="t", kind="delete"), _ask()],
        [
            _command("echo ok"),
            _update("tool_call_update", toolCallId="t", _meta={"cognition.ai/inferenceToolName": "delete"}),
            _ask(),
        ],
        [_command("echo ok"), _ask(rawInput={"command": "different"})],
        [_command("echo ok"), _update("tool_call_update", toolCallId="t", rawInput={"command": "different"}), _ask()],
        [_command("echo ok"), _update("tool_call_update", toolCallId="t", status="completed"), _ask()],
    ],
)
def test_incomplete_or_changed_request_is_denied_without_prompting(events):
    approve, send, notify = Mock(), Mock(), Mock()
    _run(events, approve, send, notify)
    approve.assert_not_called()
    assert send.call_args.kwargs["result"]["outcome"] == {"outcome": "selected", "optionId": "reject_once"}
    assert "private-key" not in str(notify.call_args_list)


@pytest.mark.parametrize("name", ["exec", None])
def test_unchanged_shell_tool_can_still_request_permission(name):
    approve = Mock(return_value=True)
    send = Mock()
    fields = {
        "name": name,
        "kind": "execute",
        "rawInput": {"command": "echo ok"},
        "_meta": {"cognition.ai/inferenceToolName": "exec"},
    }
    _run(
        [
            _command("echo ok"),
            _update("tool_call_update", toolCallId="t", status="in_progress", name=name),
            _ask(**fields),
        ],
        approve,
        send,
        Mock(),
    )
    approve.assert_called_once_with("echo ok")
    assert send.call_args.kwargs["result"]["outcome"]["optionId"] == "allow_once"


def test_null_name_does_not_invalidate_a_reviewable_or_pending_command():
    approve = Mock(return_value=True)
    _run([_command("echo ok", name=None), _ask()], approve, Mock(), Mock())
    approve.assert_called_once_with("echo ok")
    line = _update("tool_call_update", toolCallId="t", name=None)
    devin_acp._check_pending(line, "local", "t", "echo ok", "accept-edits")


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "delete"},
        {"name": "delete_file"},
        {"rawInput": {"command": "echo other"}},
        {"_meta": {"cognition.ai/inferenceToolName": "read"}},
    ],
)
def test_changes_while_waiting_invalidate_only_the_pending_tool(change):
    line = _update("tool_call_update", toolCallId="t", **change)
    devin_acp._check_pending(line, "other", "t", "echo ok", "accept-edits")
    devin_acp._check_pending(line, "local", "u", "echo ok", "accept-edits")
    with pytest.raises(AgentApprovalRequired, match="No approval sent"):
        devin_acp._check_pending(line, "local", "t", "echo ok", "accept-edits")


def test_cross_session_requests_cannot_consume_an_approval():
    approve, send = Mock(), Mock()
    _run([_command("nvflare --version"), _ask(session="other")], approve, send, Mock())
    approve.assert_not_called()
    assert send.call_args.kwargs["error"]["code"] == -32601


def test_smart_needs_mode_confirmation_before_sending_prompt():
    send = Mock()
    with pytest.raises(RuntimeError, match="No prompt"):
        _run([_message(id=3, result={})], Mock(), send, Mock(), mode="smart")
    assert send.call_args.kwargs["method"] == "session/set_mode"
    _run(
        [_update("current_mode_update", currentModeId="smart"), _message(id=3, result={})],
        Mock(),
        send,
        Mock(),
        mode="smart",
    )
    assert send.call_args.kwargs["method"] == "session/prompt"


def test_incomplete_turn_never_returns_partial_text():
    with pytest.raises(RuntimeError, match="before completing"):
        _run(
            [_update("agent_message_chunk", content={"type": "text", "text": "partial"})],
            Mock(),
            Mock(),
            Mock(),
            stop="max_tokens",
        )


@pytest.mark.skipif(os.name != "posix", reason="POSIX guard")
@pytest.mark.parametrize("exit_status, warning", [(0, False), (1, False), (0, True)])
def test_devin_checks_guard_after_answer(tmp_path, monkeypatch, exit_status, warning):
    runner = devin_acp.runner
    command = ("devin", "--permission-mode", "accept-edits")
    monkeypatch.setattr(runner, "_prepare_run", Mock(return_value=(command, tmp_path, {}, {})))
    monkeypatch.setattr(devin_acp, "_require_trust", Mock())
    process = Mock()
    popen = Mock(return_value=process)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    replies = [*_start(), _message(id=4, result={"stopReason": "end_turn"})]
    stream = Mock(return_value=iter(replies))
    monkeypatch.setattr(runner, "_stream_lines", stream)

    def wait(timeout):
        outgoing = stream.call_args.args[1]
        assert [json.loads(outgoing.get_nowait())["id"] for _ in range(3)] == [1, 2, 4]
        assert outgoing.get_nowait() is None  # Send EOF before waiting for the peer to exit.
        assert 0 < timeout <= runner._AGENT_TIMEOUT
        diagnostics = popen.call_args.kwargs["stderr"]
        assert diagnostics != subprocess.DEVNULL
        if warning:
            diagnostics.write(b"private guard diagnostic")
        return exit_status

    process.wait.side_effect = wait
    args = ("Test", None, tmp_path, None, Mock(), Mock(), lambda: False)
    if exit_status or warning:
        with pytest.raises(RuntimeError, match="cleanup") as exc:
            devin_acp.run_devin(*args)
        assert "private" not in str(exc.value)
    else:
        assert devin_acp.run_devin(*args) == ""
    process.wait.assert_called_once()


def test_trust_requires_canonical_parent_not_just_prefix(tmp_path):
    trusted = tmp_path / "devin/cli/trusted_workspaces.json"
    trusted.parent.mkdir(parents=True)
    env = {"XDG_DATA_HOME": str(tmp_path)}
    for contents in ("bad", '{"trusted_paths": "all"}', json.dumps({"trusted_paths": [str(tmp_path / "ok")]})):
        trusted.write_text(contents)
        with pytest.raises(AgentApprovalRequired):
            devin_acp._require_trust(tmp_path / "ok-other", env)
    devin_acp._require_trust(tmp_path / "ok/child", env)
