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
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

wandb = pytest.importorskip("wandb")

from nvflare.apis.fl_constant import ProcessType
from nvflare.apis.workspace import Workspace
from nvflare.app_opt.tracking.wandb import wandb_receiver as subject


@pytest.fixture
def context(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_BASE_URL", raising=False)
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_IDENTITY_TOKEN_FILE", raising=False)
    monkeypatch.setenv("WANDB_CONFIG_DIR", str(tmp_path / "wandb-sdk"))
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    ctx = MagicMock()
    ctx.get_workspace.return_value = Workspace(str(tmp_path))
    ctx.get_peer_context.return_value = None
    ctx.get_prop.return_value = None
    ctx.get_process_type.return_value = ProcessType.SERVER_JOB
    ctx.get_engine.return_value.get_clients.return_value = [
        SimpleNamespace(name="site-1"),
        SimpleNamespace(name="site-2"),
    ]
    ctx.get_job_id.return_value = "job-1"
    return ctx


def args(**updates):
    return {"name": "test-run", "project": "test", "group": "test", "job_type": "train", **updates}


def approve(context, value, default=False):
    workspace = context.get_workspace()
    path = Path(workspace.get_site_config_dir()) / ("resources.json.default" if default else "resources.json")
    path.write_text(json.dumps({"wandb_base_urls": value}))


def capture_workers(monkeypatch):
    queues, processes = [], []

    def make_queue():
        queue = MagicMock()
        queues.append(queue)
        return queue

    def make_process(**kwargs):
        process = MagicMock()
        processes.append(process)
        return process

    monkeypatch.setattr(subject, "Queue", make_queue)
    monkeypatch.setattr(subject, "Process", make_process)
    monkeypatch.setattr(subject, "time", SimpleNamespace(time=lambda: 123, sleep=lambda _: None))
    return queues, processes


def test_default_backend_is_explicitly_pinned_to_sdk_default(context):
    config = subject.WandBReceiver(args())._get_wandb_args(context)
    assert config["settings"]["base_url"] == wandb.Settings().base_url
    assert config["settings"]["insecure_disable_ssl"] is False


@pytest.mark.parametrize("mode", ["online", "run", "offline", "disabled"])
@pytest.mark.parametrize("placement", [ProcessType.SERVER_JOB, ProcessType.CLIENT_JOB])
@pytest.mark.parametrize("key_present", [False, True])
def test_unapproved_backend_stops_before_login_queue_or_process(context, monkeypatch, mode, placement, key_present):
    context.get_process_type.return_value = placement
    if key_present:
        monkeypatch.setenv("WANDB_API_KEY", "a" * 40)
    login = MagicMock()
    queue = MagicMock()
    process = MagicMock()
    monkeypatch.setattr(subject, "_verify_backend", login)
    monkeypatch.setattr(subject, "Queue", queue)
    monkeypatch.setattr(subject, "Process", process)
    receiver = subject.WandBReceiver(args(settings={"base_url": "http://127.0.0.1:19999"}), mode=mode)
    with pytest.raises(ValueError, match="approval in site wandb_base_urls"):
        receiver.initialize(context)
    login.assert_not_called()
    queue.assert_not_called()
    process.assert_not_called()


def test_operator_environment_supplies_default_and_cannot_be_replaced_by_job(context, monkeypatch):
    monkeypatch.setenv("WANDB_BASE_URL", "https://trusted.example/")
    config = subject.WandBReceiver(args())._get_wandb_args(context)
    assert config["settings"]["base_url"] == "https://trusted.example"
    with pytest.raises(ValueError, match="approval"):
        subject.WandBReceiver(args(settings={"base_url": "https://other.example"}))._get_wandb_args(context)


def test_preflight_reads_port_specific_netrc_key_like_the_sdk(context, monkeypatch, tmp_path):
    key = "a" * 40
    netrc_file = tmp_path / "netrc"
    netrc_file.write_text(f"machine tracking.example:8443\n login user\n password {key}\n")
    netrc_file.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc_file))
    response = MagicMock(status_code=200)
    response.json.return_value = {"data": {"viewer": {"id": "user"}}}
    post = MagicMock(return_value=response)
    monkeypatch.setattr(subject.requests, "post", post)

    subject._verify_backend("https://tracking.example:8443")

    assert subject.requests.utils.get_netrc_auth("https://tracking.example:8443") is None
    assert post.call_args.kwargs["auth"] == ("api", key)
    assert post.call_args.kwargs["allow_redirects"] is False


def test_preflight_rejects_identity_tokens_before_http(context, monkeypatch):
    monkeypatch.setenv("WANDB_IDENTITY_TOKEN_FILE", "/tmp/unused-token")
    post = MagicMock()
    monkeypatch.setattr(subject.requests, "post", post)

    with pytest.raises(ValueError, match="cannot be verified"):
        subject._verify_backend("https://tracking.example")

    post.assert_not_called()


def test_preflight_does_not_use_hostname_key_for_custom_port(context, monkeypatch, tmp_path):
    key = "a" * 40
    netrc_file = tmp_path / "netrc"
    netrc_file.write_text(f"machine tracking.example\n login user\n password {key}\n")
    netrc_file.chmod(0o600)
    monkeypatch.setenv("NETRC", str(netrc_file))
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    post = MagicMock()
    monkeypatch.setattr(subject.requests, "post", post)

    # Requests finds the hostname entry, but the SDK does not use it for
    # a backend with an explicit nondefault port.
    assert subject.requests.utils.get_netrc_auth("https://tracking.example:8443") is not None
    with pytest.raises(ValueError, match="No W&B API key"):
        subject._verify_backend("https://tracking.example:8443")
    post.assert_not_called()


@pytest.mark.parametrize(
    "netrc_setting, filename",
    [("~/credentials.netrc", "credentials.netrc"), (None, "_netrc")],
)
def test_preflight_uses_sdk_netrc_path(context, monkeypatch, tmp_path, netrc_setting, filename):
    key = "a" * 40
    netrc_file = tmp_path / filename
    netrc_file.write_text(f"machine tracking.example:8443\n login user\n password {key}\n")
    netrc_file.chmod(0o600)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    if netrc_setting:
        monkeypatch.setenv("NETRC", netrc_setting)
    else:
        monkeypatch.delenv("NETRC", raising=False)
    response = MagicMock(status_code=200)
    response.json.return_value = {"data": {"viewer": {"id": "user"}}}
    post = MagicMock(return_value=response)
    monkeypatch.setattr(subject.requests, "post", post)

    subject._verify_backend("https://tracking.example:8443")
    assert post.call_args.kwargs["auth"] == ("api", key)


@pytest.mark.parametrize("default", [False, True])
def test_operator_approval_accepts_exact_backend_and_sdk_settings_objects(context, default):
    approve(context, ["https://tracking.example/"], default=default)
    settings = wandb.Settings(base_url="https://tracking.example")
    receiver = subject.WandBReceiver(args(settings=settings))
    result = receiver._get_wandb_args(context)
    assert result["settings"].base_url == "https://tracking.example"
    assert result["settings"] is not settings


@pytest.mark.parametrize(
    "url", ["https://tracking.example.evil", "http://tracking.example", "https://tracking.example/other"]
)
def test_approval_has_no_prefix_scheme_or_path_wildcards(context, url):
    approve(context, ["https://tracking.example"])
    with pytest.raises(ValueError, match="approval"):
        subject.WandBReceiver(args(settings={"base_url": url}))._get_wandb_args(context)


@pytest.mark.parametrize(
    "url",
    [
        "https://u:p@tracking.example",
        "file:///tmp/store",
        "https://tracking.example?q=1",
        "https://tracking.example/#x",
        "https://tracking.example\n",
        123,
    ],
)
def test_invalid_urls_fail_closed(context, url):
    with pytest.raises(ValueError):
        subject.WandBReceiver(args(settings={"base_url": url}))._get_wandb_args(context)


@pytest.mark.parametrize("value", ["https://tracking.example", [None], [False], [""], ["file:///tmp/store"], {}])
def test_malformed_operator_approval_fails_closed(context, value):
    approve(context, value)
    with pytest.raises(ValueError):
        subject.WandBReceiver(args())._get_wandb_args(context)


def test_job_resources_cannot_grant_backend_approval(context, tmp_path, monkeypatch):
    job = tmp_path / "job-1" / "app_server" / "config"
    job.mkdir(parents=True)
    (job / "resources.json").write_text(json.dumps({"wandb_base_urls": ["https://job.example"]}))
    (tmp_path / "local" / "resources.json").write_text("{}")
    (tmp_path / "local" / "resources.json.default").write_text(json.dumps({"wandb_base_urls": ["https://job.example"]}))
    monkeypatch.chdir(job)
    with pytest.raises(ValueError, match="approval"):
        subject.WandBReceiver(args(settings={"base_url": "https://job.example"}))._get_wandb_args(context)


@pytest.mark.parametrize(
    "setting,value",
    [
        ("http_proxy", "http://proxy.example"),
        ("https_proxy", "http://proxy.example"),
        ("x_proxies", {"http": "http://proxy.example"}),
        ("_proxies", {"https": "http://proxy.example"}),
        ("insecure_disable_ssl", True),
        ("insecure_disable_ssl", "false"),
    ],
)
def test_job_cannot_bypass_backend_policy_through_transport_overrides(context, setting, value):
    with pytest.raises(ValueError, match="proxies or disable TLS"):
        subject.WandBReceiver(args(settings={setting: value}))._get_wandb_args(context)


def test_approved_online_login_and_worker_init_use_same_destination(context, monkeypatch):
    approve(context, ["https://approved.example"])
    login = MagicMock()
    monkeypatch.setattr(subject, "_verify_backend", login)
    queues, processes = capture_workers(monkeypatch)
    original = args(settings={"base_url": "https://approved.example/"}, config={"learning_rate": 0.1})
    snapshot = deepcopy(original)
    receiver = subject.WandBReceiver(original, mode="online")
    receiver.initialize(context)
    login.assert_called_once_with("https://approved.example")
    assert len(queues) == len(processes) == 2
    first, second = [q.put.call_args.args[0].task_data for q in queues]
    assert first["settings"]["base_url"] == second["settings"]["base_url"] == "https://approved.example"
    assert first["name"] == "site-1-job-1-test-run"
    assert second["name"] == "site-2-job-1-test-run"
    assert first["config"]["client"] == "site-1"
    assert second["config"]["client"] == "site-2"
    assert original == snapshot
    for process in processes:
        process.start.assert_called_once()
    original["settings"]["base_url"] = "https://changed.example"
    assert first["settings"]["base_url"] == "https://approved.example"


@pytest.mark.parametrize(
    "failure, expected",
    [
        ("identity-token", "identity-token credentials cannot be verified"),
        ("timeout-setting", "WANDB_HTTP_TIMEOUT must be an integer"),
        ("timeout", "backend timed out"),
        ("rejected", "backend did not verify the API key"),
    ],
)
def test_preflight_logs_a_safe_offline_reason(context, monkeypatch, failure, expected):
    key = "a" * 40
    monkeypatch.setenv("WANDB_API_KEY", key)
    monkeypatch.setenv("WANDB_HTTP_TIMEOUT", "20")
    post = MagicMock(return_value=MagicMock(status_code=401))
    monkeypatch.setattr(subject.requests, "post", post)
    if failure == "identity-token":
        monkeypatch.setenv("WANDB_IDENTITY_TOKEN_FILE", "/tmp/unused-token")
    elif failure == "timeout-setting":
        monkeypatch.setenv("WANDB_HTTP_TIMEOUT", key)
    elif failure == "timeout":
        post.side_effect = subject.requests.Timeout(key)

    queues, _ = capture_workers(monkeypatch)
    receiver = subject.WandBReceiver(args(), mode="online")
    warning = MagicMock()
    monkeypatch.setattr(receiver, "log_warning", warning)
    receiver.initialize(context)

    warning.assert_called_once()
    message = warning.call_args.args[1]
    assert expected in message
    assert key not in message
    assert queues[0].put.call_args.args[0].task_data["mode"] == "offline"


def test_offline_mode_preserves_no_login_behavior(context, monkeypatch):
    login = MagicMock()
    monkeypatch.setattr(subject, "_verify_backend", login)
    queues, _ = capture_workers(monkeypatch)
    subject.WandBReceiver(args(), mode="offline").initialize(context)
    login.assert_not_called()
    assert queues[0].put.call_args.args[0].task_data["mode"] == "offline"


def test_settings_object_without_explicit_backend_inherits_site_default(context, monkeypatch):
    monkeypatch.setenv("WANDB_BASE_URL", "https://trusted.example")
    settings = wandb.Settings(init_timeout=3)
    result = subject.WandBReceiver(args(settings=settings))._get_wandb_args(context)
    assert result["settings"].base_url == "https://trusted.example"
    assert "base_url" in result["settings"].model_fields_set
    assert result["settings"].init_timeout == 3


@pytest.mark.parametrize("invalid_source", ["job-settings", "site-resources"])
def test_invalid_configuration_is_rejected_before_credentials_or_workers(context, monkeypatch, invalid_source):
    monkeypatch.setenv("WANDB_API_KEY", "a" * 40)
    login = MagicMock()
    monkeypatch.setattr(subject, "_verify_backend", login)
    queues, processes = capture_workers(monkeypatch)
    config = args()
    if invalid_source == "job-settings":
        config["settings"] = "https://unapproved.example"
        expected_error = "wandb_args.settings must be a dict or wandb.Settings"
    else:
        resources = Path(context.get_workspace().get_site_config_dir()) / "resources.json"
        resources.write_text(json.dumps([{"wandb_base_urls": ["https://unapproved.example"]}]))
        expected_error = "site resources must be a JSON object"
    receiver = subject.WandBReceiver(config, mode="online")
    with pytest.raises(ValueError, match=expected_error):
        receiver.initialize(context)
    login.assert_not_called()
    assert queues == processes == []
