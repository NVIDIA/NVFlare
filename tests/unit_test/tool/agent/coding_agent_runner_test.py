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
import os
import signal
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, Mock, call

import pytest

from nvflare.tool.agent import _process_guard
from nvflare.tool.agent import coding_agent_auth as auth
from nvflare.tool.agent import coding_agent_runner as runner
from nvflare.tool.agent.coding_agent_harness import CLAUDE, CODEX, DEVIN, AgentHarness, pi_sandbox, public_events
from tests.timing_utils import isolate_time


@pytest.fixture(autouse=True)
def isolate_cli(monkeypatch):
    monkeypatch.setattr(runner.shutil, "which", Mock(return_value="/mock/cli"))
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(side_effect=AssertionError("unexpected process")))
    monkeypatch.setattr(auth, "_session_keys", {})
    for variable in auth._CREDENTIALS:
        monkeypatch.delenv(variable, raising=False)


@pytest.mark.parametrize("provider,variable", [(CODEX, "CODEX_API_KEY"), (CLAUDE, "ANTHROPIC_API_KEY")])
def test_hidden_key_stays_out_of_arguments_and_output(tmp_path, provider, variable, monkeypatch):
    for name in auth._CREDENTIALS:
        monkeypatch.setenv(name, "old-key")
    monkeypatch.setattr(auth, "getpass", Mock(side_effect=["secret-key", ""]))
    process = Mock(
        returncode=0,
        stdin=io.StringIO(),
        stdout=io.StringIO('{"type":"result","result":"report secret-key old-key"}\n'),
    )
    popen = Mock(return_value=process)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    auth.use_api_key(provider.name)
    response = runner.run_coding_agent("Review train.py", harness=provider, project_dir=tmp_path)
    assert "secret-key" not in str(popen.call_args.args)
    env = popen.call_args.kwargs["env"]
    for name in auth._CREDENTIALS:
        assert env.get(name) == ("secret-key" if name == variable else None)
        assert os.environ[name] == "old-key"
    assert response == "report [redacted] [redacted]"
    auth.use_api_key(provider.name)
    assert auth.default_credentials(provider.name)[variable] == "old-key"


def test_auth_respects_login_and_codex_key_precedence(monkeypatch):
    assert auth.default_credentials("codex") == auth.default_credentials("claude") == {}
    monkeypatch.setenv("OPENAI_API_KEY", "fallback")
    assert auth.default_credentials("codex") == {"CODEX_API_KEY": "fallback"}
    monkeypatch.setenv("CODEX_API_KEY", "specific")
    assert auth.default_credentials("codex") == {"CODEX_API_KEY": "specific"}
    assert auth.default_credentials("claude") == {}
    assert set(auth._CREDENTIALS).isdisjoint(auth.subprocess_env())


def test_huggingface_offline_and_cache_settings_do_not_forward_credentials(monkeypatch, tmp_path):
    settings = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "true", "HF_HUB_CACHE": str(tmp_path)}
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_PATH", "HF_ENDPOINT"):
        monkeypatch.setenv(name, "private-value")
    env = auth.subprocess_env()
    assert settings.items() <= env.items()
    assert "private-value" not in env.values()


@pytest.mark.parametrize("override", [None, "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"])
@pytest.mark.parametrize("datasets_override", [False, True])
def test_hf_home_supplies_independent_cache_defaults(monkeypatch, tmp_path, override, datasets_override):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HF_HOME", "~/hf")
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "token"))
    monkeypatch.setenv("HF_TOKEN", "private-hub-token")
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE"):
        monkeypatch.delenv(name, raising=False)
    if override:
        monkeypatch.setenv(override, str(tmp_path / "custom"))
    if datasets_override:
        monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "custom-data"))

    env = auth.subprocess_env()
    assert {"HF_HOME", "HF_TOKEN", "HF_TOKEN_PATH"}.isdisjoint(env)
    assert env["HF_DATASETS_CACHE"] == str(tmp_path / ("custom-data" if datasets_override else "hf/datasets"))
    if override:
        assert env[override] == str(tmp_path / "custom")
        if override == "HUGGINGFACE_HUB_CACHE":
            assert "HF_HUB_CACHE" not in env
    else:
        assert env["HF_HUB_CACHE"] == str(tmp_path / "hf/hub")


def test_external_harness_uses_fresh_credentials_and_its_own_parser(monkeypatch, tmp_path):
    def parse(line):
        if line.startswith("response="):
            yield "Agent", line.split("=", 1)[1].strip()

    provider = Mock(side_effect=[{"OTHER_TOKEN": "one-token"}, {"OTHER_TOKEN": "two-token"}])
    harness = AgentHarness("other", ("other-cli", "--batch"), parse, credential_provider=provider)
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "unrelated")
    events = Mock()
    for token in ("one-token", "two-token"):
        process = Mock(
            returncode=0, stdin=MagicMock(), stdout=io.StringIO(f"private detail\nresponse=SELECT {token}\n")
        )
        popen = Mock(return_value=process)
        monkeypatch.setattr(runner.subprocess, "Popen", popen)
        result = runner.run_coding_agent("Generate a query", harness=harness, project_dir=tmp_path, on_event=events)
        assert result == "SELECT [redacted]"
        assert token not in str(events.call_args_list) and "private detail" not in str(events.call_args_list)
        assert popen.call_args.args[0][-2:] == (os.path.abspath("/mock/cli"), "--batch")
        assert popen.call_args.kwargs["cwd"] == tmp_path.resolve()
        env = popen.call_args.kwargs["env"]
        assert env["OTHER_TOKEN"] == token and not set(auth._CREDENTIALS).intersection(env)
        assert os.environ.get("OTHER_TOKEN") != token
        process.stdin.write.assert_called_once_with("Generate a query")
    assert provider.call_args_list == [call("other"), call("other")]


def test_credential_provider_failure_does_not_launch_or_expose_secret(tmp_path):
    harness = replace(CODEX, credential_provider=Mock(side_effect=ValueError("secret token")))
    with pytest.raises(RuntimeError, match="credentials") as error:
        runner.run_coding_agent("Run", harness=harness, project_dir=tmp_path)
    assert "secret token" not in str(error.value)
    runner.subprocess.Popen.assert_not_called()


def test_nonzero_exit_stops_before_success(tmp_path, monkeypatch):
    process = Mock(returncode=1, stdin=io.StringIO(), stdout=io.StringIO("sign in"))
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    events = Mock()
    with pytest.raises(RuntimeError, match="exited with status 1"):
        runner.run_coding_agent("Review", harness=CODEX, project_dir=tmp_path, on_event=events)
    assert events.call_args.args[0] == "Stopped"


def test_interrupt_terminates_and_reaps_guard(tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(runner, "_stream_lines", Mock(side_effect=KeyboardInterrupt))
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    with pytest.raises(KeyboardInterrupt):
        runner.run_coding_agent("Check PyTorch", harness=CLAUDE, project_dir=tmp_path)
    process.terminate.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=5)


@pytest.mark.skipif(os.name != "posix", reason="Process groups require POSIX")
def test_guard_escalates_when_a_child_outlives_the_cli(monkeypatch):
    process = Mock(pid=123)
    process.poll.return_value = 0
    clock = isolate_time(monkeypatch, _process_guard)
    clock.monotonic = Mock(side_effect=[0, 0, 3, 3])
    clock.sleep = Mock()
    kill = Mock(side_effect=[None, None, None, None, ProcessLookupError])
    monkeypatch.setattr(_process_guard.os, "killpg", kill)
    _process_guard._stop_group(process)
    assert kill.call_args_list == [
        call(123, signal.SIGTERM),
        call(123, 0),
        call(123, 0),
        call(123, signal.SIGKILL),
        call(123, 0),
    ]
    assert process.poll.call_count == 3


@pytest.mark.skipif(os.name != "posix", reason="Process groups require POSIX")
@pytest.mark.parametrize("next_probe", ["gone", "live", "denied"])
def test_guard_retries_denied_probe_until_the_original_deadline(monkeypatch, next_probe):
    process = Mock(pid=123, poll=Mock(return_value=0))
    clock = isolate_time(monkeypatch, _process_guard)
    clock.monotonic = Mock(side_effect=[0, 1, 2, 2])
    clock.sleep = Mock()
    outcome = {"gone": ProcessLookupError(), "live": None, "denied": PermissionError("still denied")}
    kill = Mock(side_effect=[None, PermissionError(), outcome[next_probe], None, ProcessLookupError()])
    monkeypatch.setattr(_process_guard.os, "killpg", kill)

    if next_probe == "denied":
        with pytest.raises(PermissionError, match="still denied"):
            _process_guard._stop_group(process)
    else:
        _process_guard._stop_group(process)

    expected = [call(123, signal.SIGTERM), call(123, 0), call(123, 0)]
    if next_probe == "live":
        expected.extend([call(123, signal.SIGKILL), call(123, 0)])
    assert kill.call_args_list == expected
    clock.sleep.assert_called_once()


@pytest.mark.skipif(os.name != "posix", reason="Process groups require POSIX")
def test_guard_propagates_denied_termination_signal(monkeypatch):
    kill = Mock(side_effect=PermissionError("signal denied"))
    monkeypatch.setattr(_process_guard.os, "killpg", kill)
    with pytest.raises(PermissionError, match="signal denied"):
        _process_guard._stop_group(Mock(pid=123))
    kill.assert_called_once_with(123, signal.SIGTERM)


@pytest.mark.skipif(os.name != "posix", reason="Process groups require POSIX")
def test_graceful_group_exit_does_not_send_sigkill(monkeypatch):
    process = Mock(pid=123)
    kill = Mock(side_effect=[None, ProcessLookupError])
    monkeypatch.setattr(_process_guard.os, "killpg", kill)
    _process_guard._stop_group(process)
    assert kill.call_args_list == [call(123, signal.SIGTERM), call(123, 0)]
    process.poll.assert_called_once_with()


@pytest.mark.parametrize("provider", [CODEX, CLAUDE])
def test_stream_sends_prompt_verbatim_and_reports_actions_before_exit(tmp_path, monkeypatch, provider):
    prompt = "--test\nUse only my prompt, including $(data) and 'quotes'."
    if provider is CODEX:
        event = {"type": "item.started", "item": {"type": "command_execution", "command": "python train.py"}}
    else:
        tool = {"type": "tool_use", "name": "Bash", "input": {"command": "python train.py"}}
        event = {"type": "assistant", "message": {"content": [tool]}}
    stream = io.StringIO(json.dumps(event) + "\n")
    process = Mock(returncode=0, stdin=MagicMock(), stdout=stream)
    popen = Mock(return_value=process)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    update = Mock()

    def check_activity(*, timeout):
        assert 0 < timeout <= runner._AGENT_TIMEOUT
        update.assert_called_with("Running", "python train.py")

    process.wait.side_effect = check_activity
    runner.run_coding_agent(prompt, harness=provider, project_dir=tmp_path, on_event=update)
    assert prompt not in str(popen.call_args.args)
    process.stdin.write.assert_called_once_with(prompt)
    assert popen.call_args.kwargs["stdin"] == subprocess.PIPE
    if os.name == "posix":
        assert popen.call_args.kwargs["stderr"] is None  # Guard diagnostics stay outside the event stream.
        assert "merge" in popen.call_args.args[0]
    assert ("--json" if provider is CODEX else "stream-json") in popen.call_args.args[0]


@pytest.mark.parametrize("stage", ["startup", "stream", "wait"])
def test_run_deadline_covers_startup_output_and_exit(tmp_path, monkeypatch, stage):
    clock = isolate_time(monkeypatch, runner)
    clock.monotonic = Mock(return_value=10)
    stop = Mock()
    monkeypatch.setattr(runner, "_stop", stop)
    process = Mock(stdin=io.StringIO(), stdout=io.StringIO("partial\n"), returncode=0)

    def launch(*args, **kwargs):
        clock.monotonic.return_value += runner._AGENT_TIMEOUT if stage == "startup" else 1
        return process

    def parse(line):
        if stage == "stream":
            clock.monotonic.return_value += runner._AGENT_TIMEOUT
        return [("Agent", line.strip())]

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    process.wait.side_effect = subprocess.TimeoutExpired("private command", 1)
    events = Mock()
    with pytest.raises(TimeoutError, match="timed out") as exc:
        runner.run_coding_agent("Run", harness=replace(CODEX, parse_line=parse), project_dir=tmp_path, on_event=events)
    stop.assert_called_once_with(process)
    assert events.call_args.args[0] == "Stopped" and "private command" not in str(exc.value)
    if stage == "wait":
        process.wait.assert_called_once_with(timeout=runner._AGENT_TIMEOUT - 1)
    else:
        process.wait.assert_not_called()


def test_stream_only_shows_public_messages_and_tool_metadata():
    blocks = [
        {"type": "thinking", "thinking": "private"},
        {"type": "text", "text": "Checking the client."},
        {"type": "tool_use", "name": "Write", "input": {"file_path": "client.py", "content": "private"}},
    ]
    assert list(public_events({"type": "assistant", "message": {"content": blocks}})) == [
        ("Agent", "Checking the client."),
        ("Write", "client.py"),
    ]
    assert not list(public_events({"type": "item.completed", "item": {"type": "reasoning", "text": "private"}}))


def test_custom_cli_does_not_receive_builtin_credentials_by_name(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_API_KEY", "private")
    harness = AgentHarness("codex", ("unrelated-cli",), Mock())
    process = Mock(returncode=0, stdin=io.StringIO(), stdout=io.StringIO())
    popen = Mock(return_value=process)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    runner.run_coding_agent("Run", harness=harness, project_dir=tmp_path)
    assert "CODEX_API_KEY" not in popen.call_args.kwargs["env"]


def test_parser_failure_keeps_private_output_out_of_events_and_errors(tmp_path, monkeypatch):
    def parse(line):
        if line.startswith("malformed"):
            raise ValueError(line)
        yield line.strip(), "Using temporary-token"

    harness = AgentHarness("demo", ("demo-cli",), parse, credential_provider=lambda name: {"TOKEN": "temporary-token"})
    process = Mock(stdin=io.StringIO(), stdout=io.StringIO("temporary-token\nmalformed private content\n"))
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    stop = Mock()
    monkeypatch.setattr(runner, "_stop", stop)
    events = Mock()
    with pytest.raises(RuntimeError, match="Could not parse demo output") as error:
        runner.run_coding_agent("Run", harness=harness, project_dir=tmp_path, on_event=events)
    assert "private content" not in str(error.value)
    assert events.call_args_list == [call("[redacted]", "Using [redacted]"), call("Stopped", "")]
    stop.assert_called_once_with(process)


@pytest.mark.parametrize(
    "options",
    [
        {"command": "demo-cli --batch"},
        {"command": ()},
        {"parse_line": None},
        {"credential_provider": "token"},
        {"skills_dir": "../outside"},
        {"skills_dir": "/outside"},
    ],
)
def test_invalid_harness_is_rejected_before_launch(options):
    with pytest.raises(ValueError):
        replace(CODEX, **options)
    runner.subprocess.Popen.assert_not_called()


def test_pins_cli_and_limits_inherited_environment(tmp_path, monkeypatch):
    installed = tmp_path / "bin" / "codex"
    monkeypatch.setattr(runner.shutil, "which", Mock(return_value=str(installed)))
    monkeypatch.setenv("PATH", os.pathsep.join([".", "", "project/bin", str(installed.parent)]))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "login"))
    monkeypatch.setenv("CODEX_API_KEY", "selected-token")
    unrelated = {"DATABASE_URL", "AWS_SECRET_ACCESS_KEY", "GH_TOKEN", "ANOTHER_APP_VAR", "CLAUDE_CONFIG_DIR"}
    for variable in unrelated:
        monkeypatch.setenv(variable, "unrelated-value")
    process = Mock(returncode=0, stdin=io.StringIO(), stdout=io.StringIO())
    launch = Mock(return_value=process)
    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    runner.run_coding_agent("Run", harness=CODEX, project_dir=tmp_path)
    cmd = launch.call_args.args[0]
    env = launch.call_args.kwargs["env"]
    assert cmd[-len(CODEX.command) :] == (str(installed), *CODEX.command[1:])
    assert env["PATH"] == runner.shutil.which.call_args.kwargs["path"]
    assert all(os.path.isabs(d) for d in env["PATH"].split(os.pathsep))
    assert env["CODEX_HOME"] == str(tmp_path / "login") and env["CODEX_API_KEY"] == "selected-token"
    assert unrelated.isdisjoint(env)
    assert {"CODEX_HOME", "CODEX_API_KEY", *unrelated}.isdisjoint(auth.subprocess_env())
    assert os.environ["DATABASE_URL"] == "unrelated-value"


def test_mask_before_truncating_command_or_returning_result(tmp_path, monkeypatch):
    secret = "private-" + "x" * 80
    agent = replace(CODEX, credential_provider=lambda _: {"CODEX_API_KEY": secret})
    command = "echo " + "a" * 180 + secret + " more\nhidden"
    lines = [
        {"type": "item.started", "item": {"type": "command_execution", "command": command}},
        {"type": "error", "message": "Reconnecting... 1/5"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "Done " + secret}},
        {"type": "turn.completed"},
    ]
    stream = io.StringIO("".join(json.dumps(event) + "\n" for event in lines))
    process = Mock(returncode=0, stdin=io.StringIO(), stdout=stream)
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    events = Mock()
    result = runner.run_coding_agent("Run", harness=agent, project_dir=tmp_path, on_event=events)
    assert result == "Done [redacted]"
    assert "private-" not in str(events.call_args_list)
    assert events.call_args_list[0] == call("Running", command.splitlines()[0].replace(secret, "[redacted]"))
    assert events.call_args_list[-1] == call("Finished", "")


@pytest.mark.parametrize(
    "event",
    [
        {"type": "turn.failed", "error": {"message": "failure"}},
        {"type": "result", "is_error": True, "result": "failure"},
    ],
)
def test_terminal_failure_stops_even_with_zero_exit(tmp_path, monkeypatch, event):
    process = Mock(returncode=0, stdin=io.StringIO(), stdout=io.StringIO(json.dumps(event)))
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    with pytest.raises(RuntimeError, match="reported an error"):
        runner.run_coding_agent("Run", harness=CODEX, project_dir=tmp_path)


def test_known_credential_in_prompt_is_rejected_before_launch(tmp_path):
    agent = replace(CODEX, credential_provider=lambda _: {"CODEX_API_KEY": "private-value"})
    with pytest.raises(ValueError, match="Remove credentials") as error:
        runner.run_coding_agent("Show private-value", harness=agent, project_dir=tmp_path)
    assert "private-value" not in str(error.value)
    runner.subprocess.Popen.assert_not_called()


def test_pi_runs_only_in_sandbox_and_omits_private_events(tmp_path, monkeypatch):
    project = tmp_path / "shared space"
    project.mkdir()
    pi = pi_sandbox("exercise", project)
    with pytest.raises(ValueError, match="workspace"):
        runner.run_coding_agent("Run", harness=pi, project_dir=tmp_path)
    runner.subprocess.Popen.assert_not_called()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    monkeypatch.setenv("DEVIN_API_KEY", "secret")
    monkeypatch.setenv("MOONSHOT_API_KEY", "secret")
    lines = [
        {"type": "agent_start"},
        {
            "type": "tool_execution_start",
            "toolName": "read",
            "args": {"path": ".agents/skills/nvflare-shared/SKILL.md"},
        },
        {"type": "tool_execution_end", "result": "private"},
        {"type": "message_end", "message": {"role": "user", "content": [{"type": "text", "text": "private"}]}},
        {
            "type": "message_end",
            "message": {
                "role": "assistant",
                "stopReason": "stop",
                "content": [{"type": "thinking", "thinking": "private"}, {"type": "text", "text": "Generated."}],
            },
        },
    ]
    process = Mock(returncode=0, stdin=MagicMock(), stdout=io.StringIO("".join(json.dumps(e) + "\n" for e in lines)))
    start = Mock(return_value=process)
    monkeypatch.setattr(runner.subprocess, "Popen", start)
    events = Mock()
    assert runner.run_coding_agent("Convert", harness=pi, project_dir=project, on_event=events) == "Generated."
    cmd = start.call_args.args[0]
    assert runner.shutil.which.call_args.args == ("sbx",)
    index = cmd.index(os.path.abspath("/mock/cli"))
    assert cmd[index + 1 : index + 6] == ("exec", "-i", "-w", str(project.resolve()), "exercise")
    assert cmd[cmd.index("--tools") + 1] == "read,ls,write,edit"
    assert cmd[-4:] == ("--model", "nvidia/moonshotai/kimi-k3", "--thinking", "low")
    assert "secret" not in str(start.call_args) and "private" not in str(events.call_args_list)
    process.stdin.write.assert_called_once_with("Convert")
    events.assert_any_call("Skill", "nvflare-shared")
    assert events.call_args == call("Finished", "")


def test_pi_cannot_fall_back_to_local_cli_or_change_models(tmp_path, monkeypatch):
    with pytest.raises(ValueError):
        pi_sandbox("--cloud", tmp_path)
    with pytest.raises(ValueError):
        pi_sandbox("course", Path.home())
    monkeypatch.setattr(
        runner.shutil, "which", Mock(side_effect=lambda name, path: None if name == "sbx" else "/bin/pi")
    )
    with pytest.raises(FileNotFoundError, match="sbx"):
        runner.run_coding_agent("Convert", harness=pi_sandbox("exercise", tmp_path), project_dir=tmp_path)
    runner.subprocess.Popen.assert_not_called()
    assert "--model" not in CODEX.command and "--model" not in CLAUDE.command


@pytest.mark.parametrize(
    "line, hint",
    [
        ("No API key found for nvidia-inference.", "API key"),
        (
            'Error: Unknown provider "nvidia-inference". Use --list-models to see available providers/models.',
            "provider",
        ),
    ],
)
def test_pi_startup_failure_identifies_sandbox_without_echoing_cli_output(tmp_path, monkeypatch, line, hint):
    output = '{"type":"session","cwd":"private"}\n' + line + "\nprivate login details\n"
    process = Mock(returncode=1, stdin=MagicMock(), stdout=io.StringIO(output))
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    events = Mock()
    with pytest.raises(RuntimeError) as error:
        runner.run_coding_agent("Run", harness=pi_sandbox("my-pi", tmp_path), project_dir=tmp_path, on_event=events)
    message = str(error.value)
    assert hint in message and "nvidia-inference" in message and "my-pi" in message
    assert "private" not in message and "private" not in str(events.call_args_list)
    assert events.call_args.args[0] == "Stopped"


@pytest.mark.parametrize("failure", ["error", "aborted"])
def test_pi_failed_turn_with_success_exit_never_displays_provider_error(tmp_path, monkeypatch, failure):
    event = {"type": "message_end", "message": {"role": "assistant", "stopReason": failure, "errorMessage": "private"}}
    process = Mock(returncode=0, stdin=MagicMock(), stdout=io.StringIO(json.dumps(event)))
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    events = Mock()
    with pytest.raises(RuntimeError, match="reported an error"):
        runner.run_coding_agent("Run", harness=pi_sandbox("course", tmp_path), project_dir=tmp_path, on_event=events)
    assert "private" not in str(events.call_args_list)
    assert events.call_args.args[0] == "Stopped"


def test_devin_approval_stops_before_retry_or_success(tmp_path, monkeypatch):
    warning = (
        "warning: rejected a tool call that requires confirmation. "
        "Running in non-interactive mode. Use private instructions."
    )
    process = Mock(stdin=MagicMock(), stdout=io.StringIO(warning + "\nprivate output\n"), returncode=0)
    process.poll.return_value = None
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=process))
    stop = Mock()
    monkeypatch.setattr(runner, "_stop", stop)
    events = Mock()
    with pytest.raises(runner.AgentApprovalRequired, match="Devin needs approval") as exc:
        runner.run_coding_agent("Check version", harness=DEVIN, project_dir=tmp_path, on_event=events)
    stop.assert_called_once_with(process)
    process.wait.assert_not_called()
    events.assert_called_once_with("Stopped", "")
    assert "private" not in str(exc.value)


@pytest.mark.parametrize("case", ["success", "quoted", "malformed", "incomplete", "untrusted", "interrupt"])
def test_devin_private_export_and_workspace_trust(tmp_path, monkeypatch, case):
    exports = []
    events = Mock()

    def launch(command, **kwargs):
        assert command[command.index("--model") + 1] == "kimi-k3-low"
        assert command[command.index("--respect-workspace-trust") + 1] == "true"
        assert command[command.index("--prompt-file") + 1] == "/dev/stdin"
        path = Path(command[command.index("--export") + 1])
        assert not path.is_relative_to(tmp_path)
        if os.name == "posix":
            assert path.parent.stat().st_mode & 0o077 == 0
        exports.append(path)
        steps = [
            {"source": "user", "message": "private"},
            {
                "source": "agent",
                "message": "private",
                "tool_calls": [
                    {"function_name": "skill", "arguments": {"skill": "nvflare-convert-pytorch", "extra": "private"}}
                ],
            },
        ]
        if case != "incomplete":
            steps.append({"source": "agent", "message": "Converted token-value", "reasoning": "private"})
        path.write_text("private" if case == "malformed" else json.dumps({"steps": steps}))
        denied = case == "untrusted"
        output = "untrusted workspace private" if denied else "private"
        if case == "quoted":
            output = 'The CLI documentation mentions "untrusted workspace".'
        return Mock(
            returncode=int(denied),
            stdin=MagicMock(),
            stdout=io.StringIO(output),
        )

    monkeypatch.setattr(runner.subprocess, "Popen", launch)
    if case == "interrupt":
        monkeypatch.setattr(runner, "_stream_lines", Mock(side_effect=KeyboardInterrupt))
        monkeypatch.setattr(runner, "_stop", Mock())
    cli = replace(DEVIN, credential_provider=lambda _: {"API_KEY": "token-value"})
    if case in ("success", "quoted"):
        result = runner.run_coding_agent("Convert", harness=cli, project_dir=tmp_path, on_event=events)
        assert result == "Converted [redacted]"
        events.assert_any_call("Skill", "nvflare-convert-pytorch")
    else:
        with pytest.raises(KeyboardInterrupt if case == "interrupt" else RuntimeError) as error:
            runner.run_coding_agent("Convert", harness=cli, project_dir=tmp_path, on_event=events)
        assert events.call_args.args[0] == "Stopped"
        assert "Converted" not in str(events.call_args_list)
    if case == "untrusted":
        assert "workspace trust" in str(events.call_args_list)
        assert "workspace trust" in str(error.value) and "sign-in" not in str(error.value)
        assert "private" not in str(error.value)
    assert "private" not in str(events.call_args_list)
    assert len(exports) == 1 and not exports[0].parent.exists()
