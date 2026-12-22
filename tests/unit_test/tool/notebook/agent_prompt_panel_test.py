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

import io
import json
import sys
from dataclasses import replace
from html import escape
from unittest.mock import MagicMock, Mock

import pytest

from nvflare.tool.agent import coding_agent_harness
from nvflare.tool.agent import coding_agent_runner as runner
from nvflare.tool.notebook import CODEX, AgentHarness, agent_panel
from nvflare.tool.notebook import agent_prompt_panel as panel
from nvflare.tool.notebook import pi_sandbox


@pytest.fixture
def widgets(monkeypatch):
    widgets = Mock()
    widgets.Button.side_effect = lambda **kwargs: Mock(disabled=False, **kwargs)
    widgets.HTML.side_effect = lambda value="": Mock(value=value)
    widgets.Output.return_value = MagicMock()
    monkeypatch.setitem(sys.modules, "ipywidgets", widgets)
    monkeypatch.setitem(sys.modules, "IPython.display", Mock())
    return widgets


def test_activity_keeps_recent_actions_and_updates_elapsed_time_separately(widgets, tmp_path):
    activity = panel.Activity(CODEX, tmp_path, "Convert")
    for i in range(1000):
        activity.update("Running", f"action-{i}")
    feed = activity.view.value
    assert "995 earlier actions" in feed
    assert "action-993" not in feed and "action-994" in feed and "action-999" in feed
    elapsed = activity.elapsed.value
    activity.started -= 5
    activity.update()
    assert activity.view.value == feed and activity.elapsed.value != elapsed


def test_panel_only_runs_the_selected_harness_on_click(widgets, monkeypatch, tmp_path):
    credentials = Mock()
    demo = AgentHarness("demo", ("demo-cli", "--batch"), Mock(), label="Query demo", credential_provider=credentials)
    run = Mock(return_value="SELECT COUNT(*) FROM samples")
    monkeypatch.setattr(panel, "run_with_activity", run)
    results = []
    prompt = "Count the samples"
    agent_panel(prompt, tmp_path, harnesses=[CODEX, demo], on_result=results.append)
    hint, row, _, _ = widgets.VBox.call_args.args[0]
    assert "demo-cli --batch" in hint.value
    first, second = row.children
    assert [first.description, second.description] == ["Run with Codex", "Run with Query demo"]
    run.assert_not_called()
    credentials.assert_not_called()
    assert not results
    click = second.on_click.call_args.args[0]
    click(second)
    run.assert_called_once_with(prompt, harness=demo, project_dir=tmp_path.resolve())
    assert results == ["SELECT COUNT(*) FROM samples"]
    for button in (first, second):
        button.on_click.assert_called_with(click, remove=True)
        assert button.disabled and button not in row.children
    retry = row.children[0]
    assert not retry.disabled
    retry.on_click.call_args.args[0](retry)
    run.assert_called_with(prompt, harness=CODEX, project_dir=tmp_path.resolve())


def test_long_answer_is_displayed_in_full_without_a_callback(widgets, monkeypatch, tmp_path):
    response = "import torch\n" + "train()\n" * 700 + "print('<done>')"
    monkeypatch.setattr(panel, "require_cli", Mock(return_value="/bin/demo"))
    monkeypatch.setattr(panel, "run_coding_agent", Mock(return_value=response))
    display = sys.modules["IPython.display"]
    display.HTML = str
    agent_panel("Write the training script", tmp_path, harnesses=[CODEX])
    button = widgets.VBox.call_args.args[0][1].children[0]
    button.on_click.call_args.args[0](button)
    rendered = display.display.call_args.args[0]
    assert escape(response) in rendered
    assert "overflow:auto" in rendered


def test_credential_failure_stops_activity_and_allows_retry(widgets, monkeypatch, tmp_path, capsys):
    provider = Mock(side_effect=ValueError("private credential"))
    demo = AgentHarness("demo", ("demo-cli",), Mock(), credential_provider=provider)
    monkeypatch.setattr(panel, "require_cli", Mock(return_value="/bin/demo"))
    monkeypatch.setattr(panel, "Activity", Mock())
    on_result = Mock()
    agent_panel("Write a query", tmp_path, harnesses=[demo], on_result=on_result)
    provider.assert_not_called()
    row = widgets.VBox.call_args.args[0][1]
    (first,) = row.children
    first.on_click.call_args.args[0](first)
    provider.assert_called_once_with("demo")
    on_result.assert_not_called()
    panel.Activity.assert_not_called()
    text = capsys.readouterr().out
    assert "Could not obtain agent credentials" in text and "private credential" not in text
    assert row.children[0] is not first and not row.children[0].disabled


def test_reject_empty_harness_list(widgets, tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        agent_panel("Write a query", tmp_path, harnesses=[])


@pytest.mark.parametrize("custom_login", [False, True])
def test_devin_smart_requires_a_new_opt_in_after_each_attempt(widgets, tmp_path, monkeypatch, custom_login):
    invoke = Mock(side_effect=[runner.AgentApprovalRequired("Needs approval"), "done"])
    monkeypatch.setattr(panel, "run_with_activity", invoke)
    results = []
    harness = replace(panel.DEVIN, credential_provider=Mock()) if custom_login else panel.DEVIN
    agent_panel("Check version", tmp_path, harnesses=[harness], on_result=results.append)
    row = widgets.VBox.call_args.args[0][1]
    smart = widgets.Checkbox.return_value
    assert widgets.Checkbox.call_args.kwargs["value"] is False
    smart.value = True
    for mode in ("smart", "accept-edits"):
        (button,) = row.children
        button.on_click.call_args.args[0](button)
        chosen = invoke.call_args.kwargs["harness"]
        assert chosen.credential_provider is harness.credential_provider
        command = chosen.command
        assert command[command.index("--permission-mode") + 1] == mode
        assert command[command.index("--model") + 1] == "kimi-k3-low"
        assert command[command.index("--respect-workspace-trust") + 1] == "true"
        assert smart.value is False and not smart.disabled
        if mode == "smart":
            assert not results
    assert results == ["done"]


def test_devin_trust_failure_shows_one_actionable_message(widgets, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(runner.shutil, "which", Mock(return_value="/bin/devin"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(side_effect=AssertionError("untrusted project")))
    agent_panel("Convert", tmp_path, harnesses=[panel.DEVIN])
    button = widgets.VBox.call_args.args[0][1].children[0]
    button.on_click.call_args.args[0](button)
    runner.subprocess.Popen.assert_not_called()
    activity = sys.modules["IPython.display"].display.call_args_list[1].args[-1].value
    assert "Stopped" in activity
    output = activity + capsys.readouterr().out
    assert output.count("workspace trust") == 1 and "sign-in and permissions" not in output


def test_devin_custom_login_keeps_approval_controls(widgets, monkeypatch, tmp_path):
    provider = Mock(return_value={"DEVIN_API_KEY": "fake-key"})
    harness = replace(panel.DEVIN, credential_provider=provider)
    run = Mock(return_value="done")
    monkeypatch.setattr(panel, "require_cli", Mock(return_value="/bin/devin"))
    monkeypatch.setattr(panel, "run_devin", run)
    panel.run_with_activity("Test", harness=harness, project_dir=tmp_path)
    provider.assert_called_once_with("devin")
    chosen = run.call_args.args[1]
    assert "acp" in chosen.command and "-p" not in chosen.command
    assert "fake-key" not in str(chosen.command)
    assert chosen.credential_provider("devin") == provider.return_value


@pytest.mark.parametrize("response", ["", "SELECT 1"])
def test_no_response_or_callback_failure_preserves_run_status(widgets, monkeypatch, tmp_path, capsys, response):
    run = Mock(return_value=response)
    monkeypatch.setattr(panel, "run_with_activity", run)
    save = Mock(side_effect=ValueError("private connection string"))
    agent_panel("Draft a query", tmp_path, harnesses=[CODEX], on_result=save)
    button = widgets.VBox.call_args.args[0][1].children[0]
    button.on_click.call_args.args[0](button)
    text = capsys.readouterr().out
    assert "The agent finished" in text and "private connection string" not in text
    assert run.call_count == 1
    if response:
        save.assert_called_once_with(response)
        assert "result callback failed" in text
    else:
        save.assert_not_called()
        assert "without a text response" in text


def test_terminal_preview_explains_login_and_omits_credentials(widgets, monkeypatch, tmp_path):
    credentials = Mock(return_value={"DEMO_KEY": "callback-secret"})
    demo = AgentHarness("demo", ("demo-cli",), Mock(), credential_provider=credentials)
    monkeypatch.setattr(panel, "require_cli", Mock(return_value="/bin/demo"))
    monkeypatch.setattr(panel, "run_coding_agent", Mock(return_value=""))
    monkeypatch.setenv("DATABASE_URL", "unrelated-secret")
    panel.run_with_activity("Inspect <schema>", harness=demo, project_dir=tmp_path)
    terminal = sys.modules["IPython.display"].display.call_args.args[0].value
    assert "saved CLI login" in terminal and "omits API keys" in terminal
    assert "callback-secret" not in terminal and "unrelated-secret" not in terminal
    assert "Inspect &lt;schema&gt;" in terminal and "/bin/demo" in terminal
    credentials.assert_called_once_with("demo")


@pytest.mark.parametrize("session_key", [False, True])
def test_pi_terminal_example_requires_a_saved_login(widgets, monkeypatch, tmp_path, session_key):
    flags = ("-e", "NV_INFERENCE_HUB_API_KEY", "-e", "PI_CODING_AGENT_DIR=/tmp/private-profile")
    provider = Mock(return_value={"NV_INFERENCE_HUB_API_KEY": "private-key"})
    session = (flags, provider) if session_key else ((), None)
    monkeypatch.setattr(coding_agent_harness, "pi_session", Mock(return_value=session))
    monkeypatch.setattr(panel, "require_cli", Mock(return_value="/bin/sbx"))
    run = Mock(return_value="")
    monkeypatch.setattr(panel, "run_coding_agent", run)
    panel.run_with_activity("Convert", harness=pi_sandbox("course", tmp_path), project_dir=tmp_path)
    terminal, _, activity = sys.modules["IPython.display"].display.call_args.args
    assert "private-key" not in terminal.value + activity.value
    assert "private-profile" not in terminal.value + activity.value
    if session_key:
        assert "session key" in terminal.value and "unavailable" in terminal.value
        assert "See the terminal command" not in terminal.value and "/bin/sbx" not in terminal.value
        assert flags[-1] in run.call_args.kwargs["harness"].command
    else:
        assert "See the terminal command" in terminal.value and "/bin/sbx exec" in terminal.value


def test_enabled_buttons_detect_only_configured_commands_without_starting_them(widgets, monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("NVFLARE_NOTEBOOK_AGENTS", raising=False)
    monkeypatch.delenv("NVFLARE_PI_SANDBOX", raising=False)
    monkeypatch.delenv("NVFLARE_PI_WORKSPACE", raising=False)
    lookup = Mock(return_value="/bin/cli")
    monkeypatch.setattr(panel.shutil, "which", lookup)
    monkeypatch.setattr(panel, "run_with_activity", Mock())
    defaults = [agent.name for agent in panel.available_harnesses()]
    assert defaults == (["codex", "devin"] if panel.os.name == "posix" else ["codex"])
    assert "claude" not in [c.args[0] for c in lookup.call_args_list]
    monkeypatch.setenv("NVFLARE_NOTEBOOK_AGENTS", "claude, pi")
    assert panel.available_harnesses() == (panel.CLAUDE,)
    monkeypatch.setenv("NVFLARE_PI_SANDBOX", "course")
    monkeypatch.setenv("NVFLARE_PI_WORKSPACE", str(tmp_path))
    if panel.os.name == "posix":
        assert [agent.name for agent in panel.available_harnesses()] == ["claude", "pi"]
        assert lookup.call_args.args == ("sbx",)
        assert [h.name for h in panel.available_harnesses(tmp_path / "exercise")] == ["claude", "pi"]
        assert panel.available_harnesses(tmp_path.parent) == (panel.CLAUDE,)
    lookup.return_value = None
    agent_panel("Convert this", tmp_path)
    assert "No enabled agent" in capsys.readouterr().out
    panel.run_with_activity.assert_not_called()
    widgets.Button.assert_not_called()


@pytest.mark.parametrize(
    "reasons,expected",
    [
        (["stop"], ["Complete"]),
        (["error", "stop"], ["Complete"]),
        (["error", "error"], []),
        (["length"], []),
        (["error", "length"], []),
        (["length", "stop"], ["Complete"]),
        (["toolUse", "stop"], ["Complete"]),
        (["toolUse"], []),
        (["aborted"], []),
        ([], []),
    ],
)
def test_pi_callback_requires_complete_response(widgets, monkeypatch, tmp_path, capsys, reasons, expected):
    events = [{"type": "agent_start"}]
    for index, reason in enumerate(reasons):
        retry = index > 0 and reasons[index - 1] == "error"
        if retry:
            events.extend([{"type": "agent_end"}, {"type": "auto_retry_start"}, {"type": "agent_start"}])
        message = {
            "role": "assistant",
            "stopReason": reason,
            "content": [{"type": "text", "text": "Complete" if reason == "stop" else "SELECT COUNT(*) FROM"}],
            "errorMessage": "private provider details",
        }
        events.append({"type": "message_end", "message": message})
        if retry:
            # Pi 0.85 can report a successful retry even when its output was truncated.
            events.append({"type": "auto_retry_end", "success": reason != "error"})
    events.append({"type": "agent_settled"})
    stream = io.StringIO("".join(json.dumps(event) + "\n" for event in events))
    process = Mock(returncode=0, stdin=MagicMock(), stdout=stream)
    monkeypatch.setattr(runner, "_stop", Mock())
    monkeypatch.setattr(runner.shutil, "which", Mock(return_value="/bin/sbx"))
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    activity = Mock()
    monkeypatch.setattr(panel, "Activity", Mock(return_value=activity))
    results = []
    agent_panel("Draft a query", tmp_path, harnesses=[pi_sandbox("course", tmp_path)], on_result=results.append)
    button = widgets.VBox.call_args.args[0][1].children[0]
    button.on_click.call_args.args[0](button)
    assert results == expected
    labels = [event.args[0] for event in activity.update.call_args_list]
    assert labels[-1] == ("Finished" if expected else "Stopped")
    if expected:
        assert "Error" not in labels
    else:
        assert "Finished" not in labels
    output = capsys.readouterr().out + str(activity.update.call_args_list)
    assert "private provider details" not in output and "SELECT COUNT(*) FROM" not in output
    if reasons[-1:] == ["length"]:
        assert "output limit" in output


def test_devin_buttons_bind_one_exact_escaped_command(widgets, tmp_path):
    controls = panel.DevinApproval(tmp_path, Mock())
    decisions = []

    def choose(label):
        def check():
            html, _ = controls.request.children
            assert "&lt;input&gt;" in html.value and "<input>" not in html.value
            buttons = widgets.HBox.call_args.args[0]
            selected = next(b for b in buttons if b.description == label)
            if not selected.disabled:
                callback = selected.on_click.call_args.args[0]
                callback(selected)
                decisions.append(selected)
            return 1

        return controls.ask("echo '<input>'", check)

    assert choose("Allow once") is True
    assert choose("Deny") is False
    assert decisions[0] is not decisions[1]
    assert all(b.disabled for b in decisions)
    assert not controls.request.children
    controls.stop.on_click.call_args.args[0](controls.stop)
    assert controls.stopped.is_set()
    controls.close()


def test_devin_allow_all_is_revocable_and_limited_to_this_run(widgets, tmp_path):
    controls = panel.DevinApproval(tmp_path, Mock())

    def choose(label):
        def check():
            selected = next(b for b in widgets.HBox.call_args.args[0] if b.description == label)
            if not selected.disabled:
                selected.on_click.call_args.args[0](selected)
            return 1

        return controls.ask("echo review", check)

    assert choose("Allow all for this run")
    assert controls.automatic.layout.display == "flex"
    count = widgets.Button.call_count
    assert controls.ask("echo second", lambda: 1)
    assert widgets.Button.call_count == count
    controls.ask_each.on_click.call_args.args[0](controls.ask_each)
    assert controls.automatic.layout.display == "none"
    assert choose("Deny") is False
    assert choose("Allow all for this run")
    controls.close()
    assert not controls.allow_all.is_set()
    controls = panel.DevinApproval(tmp_path, Mock())
    assert choose("Deny") is False
    controls.close()
