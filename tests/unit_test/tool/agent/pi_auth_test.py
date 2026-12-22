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
from unittest.mock import Mock

import pytest

from nvflare.tool.agent import pi_auth
from nvflare.tool.agent.coding_agent_auth import redact, subprocess_env
from nvflare.tool.agent.coding_agent_harness import pi_sandbox

KEY = "NV_INFERENCE_HUB_API_KEY"
SECRET = "private-test-value"


def status(ready=False, **extra):
    result = {"provider": "nvidia-inference", "status": "ready" if ready else "not_ready", **extra}
    return Mock(returncode=0 if ready else 1, stdout=json.dumps(result).encode())


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("NVFLARE_PI_SANDBOX", "course")
    monkeypatch.setenv("NVFLARE_PI_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("NVIDIA_API_KEY", "unrelated")
    monkeypatch.delenv(KEY, raising=False)
    monkeypatch.setattr(pi_auth, "_session", None)
    monkeypatch.setattr(pi_auth.shutil, "which", lambda name, path: "/bin/" + name)
    monkeypatch.setattr(pi_auth.getpass, "getpass", Mock(side_effect=AssertionError("unexpected key prompt")))
    monkeypatch.setattr(pi_auth.subprocess, "run", Mock())
    return Mock(
        returncode=0,
        stdout=json.dumps(
            {"sandboxes": [{"name": "course", "id": "original", "workspaces": [str(tmp_path)]}]}
        ).encode(),
    )


def test_pi_prefers_sandbox_login_without_requesting_or_sending_a_key(sandbox, tmp_path, monkeypatch):
    monkeypatch.setenv(KEY, SECRET)
    run = pi_auth.subprocess.run
    run.return_value = status(True)
    pi_auth.sign_in_to_pi()
    run.assert_called_once()
    command = run.call_args.args[0]
    assert "course" in command and "--no-refresh" in command and "--credentials" not in command
    assert SECRET not in str(run.call_args)
    assert pi_sandbox("course", tmp_path).credential_provider is None
    assert KEY not in subprocess_env() and SECRET not in redact(SECRET)


@pytest.mark.parametrize("source", ["host_env", "host_pi", "other_sandbox", "prompt", "broken_host", "host_oauth"])
def test_session_key_is_private_and_bound_to_selected_sandbox(source, sandbox, tmp_path, monkeypatch, capsys):
    run = pi_auth.subprocess.run
    steps = [status(), sandbox]
    if source == "host_env":
        monkeypatch.setenv(KEY, SECRET)
    elif source in ("prompt", "broken_host", "host_oauth"):
        steps.append(
            {
                "prompt": status(),
                "broken_host": Mock(returncode=1, stdout=b"invalid response"),
                "host_oauth": status(True, authType="oauth", credentials="unsupported"),
            }[source]
        )
        monkeypatch.setattr(pi_auth.getpass, "getpass", Mock(return_value=SECRET))
    else:
        steps.append(status(True, credentials=SECRET, authType="api_key"))
    created = Mock(returncode=0, stdout=b"/tmp/nvflare-pi.XyZ123")
    replaced = Mock(returncode=0, stdout=sandbox.stdout.replace(b"original", b"replaced"))
    run.side_effect = [*steps, created, sandbox, status(True), sandbox, replaced]
    pi_auth.sign_in_to_pi(from_sandbox="old-box" if source == "other_sandbox" else None)
    agent = pi_sandbox("course", tmp_path)
    assert pi_sandbox("other", tmp_path).credential_provider is None
    other = tmp_path / "other"
    other.mkdir()
    assert pi_sandbox("course", other).credential_provider is None
    assert agent.credential_provider("pi") == {KEY: SECRET}
    assert SECRET not in repr(agent) + repr(pi_auth._session) + capsys.readouterr().out
    assert KEY in agent.command and "PI_CODING_AGENT_DIR=/tmp/nvflare-pi.XyZ123" in agent.command
    assert KEY not in subprocess_env()
    for call in run.call_args_list:
        command = call.args[0]
        assert SECRET not in str(command) and SECRET.encode() not in call.kwargs["input"]
        assert "NVIDIA_API_KEY" not in call.kwargs["env"]
        if KEY in call.kwargs["env"]:
            assert "course" in command and KEY in command and "--credentials" not in command
        if "--credentials" in command:
            assert ("old-box" in command) == (source == "other_sandbox")
        if call.kwargs["input"]:
            config = json.loads(call.kwargs["input"])["providers"]["nvidia-inference"]
            assert config["apiKey"] == "$" + KEY and config["baseUrl"] == "https://inference-api.nvidia.com/v1"
    with pytest.raises(RuntimeError, match="changed"):
        agent.credential_provider("pi")


def test_pi_cancel_or_invalid_login_never_sends_a_key(sandbox, tmp_path, monkeypatch):
    run = pi_auth.subprocess.run
    monkeypatch.setattr(pi_auth.getpass, "getpass", Mock(return_value=""))
    run.side_effect = [status(), sandbox, status()]
    pi_auth.sign_in_to_pi()
    pi_auth.getpass.getpass.assert_called_once()
    assert pi_sandbox("course", tmp_path).credential_provider is None
    run.side_effect = [status(), sandbox, Mock(returncode=1, stdout=SECRET.encode())]
    with pytest.raises(RuntimeError) as error:
        pi_auth.sign_in_to_pi(from_sandbox="trusted")
    assert SECRET not in str(error.value)
    assert pi_sandbox("course", tmp_path).credential_provider is None


def test_pi_rejects_unexpected_mount_before_host_login(sandbox, tmp_path, monkeypatch):
    monkeypatch.setenv("NVFLARE_PI_WORKSPACE", str(tmp_path.parent))
    pi_auth.subprocess.run.side_effect = [status(), sandbox]
    with pytest.raises(RuntimeError, match="shared folder"):
        pi_auth.sign_in_to_pi()
    assert pi_auth.subprocess.run.call_count == 2


def _boxes(*, source="source-id", target="original", root):
    boxes = [
        {"name": "course", "id": target, "workspaces": [str(root)]},
        {"name": "other", "id": source},
    ]
    return Mock(returncode=0, stdout=json.dumps({"sandboxes": boxes}).encode())


@pytest.mark.parametrize("choice", ["source", "host", "typed"])
def test_login_panel_queries_only_the_requested_source(sandbox, tmp_path, monkeypatch, choice):
    boxes = _boxes(root=tmp_path.resolve())
    run = pi_auth.subprocess.run
    run.side_effect = [boxes, boxes, status(True, credentials=SECRET, authType="api_key")]
    monkeypatch.setattr(pi_auth, "_set_session", Mock())
    workspace = {"source": tmp_path.resolve(), "host": str(tmp_path), "typed": tmp_path / ".." / tmp_path.name}
    names, sign_in = pi_auth.pi_login_options("course", workspace[choice])
    assert names == ["other"] and run.call_count == 1
    assert run.call_args.args[0] == ["sbx", "ls", "--json"]
    if choice == "typed":
        sign_in(key=SECRET)
        assert run.call_count == 2
    else:
        sign_in(from_sandbox="other" if choice == "source" else None)
        assert run.call_count == 3
        args = run.call_args.args[0]
        assert "--credentials" in args and (("other" in args) == (choice == "source"))
    assert SECRET not in str(run.call_args_list)
    pi_auth._set_session.assert_called_once_with("sbx", "course", tmp_path.resolve(), "original", SECRET)


@pytest.mark.parametrize("change", ["source", "target", "mount", "selection"])
def test_changed_login_panel_never_fetches_or_forwards_a_key(sandbox, tmp_path, monkeypatch, change):
    root = tmp_path.resolve()
    changed = {change: "changed-id"} if change in ("source", "target") else {}
    run = pi_auth.subprocess.run
    run.side_effect = [_boxes(root=root), _boxes(root=root.parent if change == "mount" else root, **changed)]
    _, sign_in = pi_auth.pi_login_options("course", root)
    if change == "selection":
        monkeypatch.setenv("NVFLARE_PI_SANDBOX", "new-target")
    with pytest.raises(RuntimeError):
        sign_in(from_sandbox="other")
    assert all(call.args[0] == ["sbx", "ls", "--json"] for call in run.call_args_list)
    assert pi_auth._session is None
