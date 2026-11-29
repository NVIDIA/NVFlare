# Copyright (c) 2021-2026, NVIDIA CORPORATION.  All rights reserved.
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
import gzip
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nvflare.apis.fl_constant import FLContextKey, JobConstants, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_launcher_spec import JobLauncherSpec
from nvflare.apis.workspace import Workspace
from nvflare.app_common.job_launcher.client_process_launcher import ClientProcessJobLauncher
from nvflare.app_common.job_launcher.server_process_launcher import ServerProcessJobLauncher
from nvflare.fuel.sec.audit import AuditService
from nvflare.private.fed.client import client_executor
from nvflare.private.fed.client.client_engine import ClientEngine
from nvflare.private.fed.utils import audit_config, fed_utils
from nvflare.private.fed.utils.app_authz import AppAuthzService
from nvflare.private.fed.utils.audit_config import AUDIT_CONFIG_NAME, JOB_AUDIT_CONFIG_ENV, get_audit_retention_config
from nvflare.private.privacy_manager import PrivacyService


@pytest.fixture()
def site(tmp_path):
    workspace_dir = tmp_path / "workspace"
    (workspace_dir / "startup").mkdir(parents=True)
    (workspace_dir / "local").mkdir()
    retained_root = tmp_path / "retained"
    retained_root.mkdir()
    workspace = Workspace(str(workspace_dir), "site-1")
    path = Path(workspace.get_file_path_in_site_config(AUDIT_CONFIG_NAME))
    return workspace, retained_root, path


def _configure(root, path, **updates):
    path.write_text(json.dumps({"retained_root": str(root), "rotate_bytes": 512, **updates}), encoding="utf-8")


def test_legacy_mode_when_configuration_is_absent(site, monkeypatch):
    workspace, _, _ = site
    writer = Mock()
    monkeypatch.setattr(fed_utils.AuditService, "initialize", writer)
    fed_utils._initialize_audit(workspace)
    fed_utils._initialize_audit(workspace, "job-1")
    assert [call.args[0] for call in writer.call_args_list] == [
        workspace.get_audit_file_path(),
        workspace.get_audit_file_path("job-1"),
    ]
    assert all(not call.kwargs for call in writer.call_args_list)


def test_site_and_job_startup_use_retained_directories(site, monkeypatch):
    workspace, root, path = site
    _configure(root, path, compress=True)
    writer = Mock()
    cleanup = Mock()
    monkeypatch.setattr(fed_utils.AuditService, "initialize", writer)
    monkeypatch.setattr(fed_utils.MainProcessMonitor, "add_cleanup_cb", cleanup)

    fed_utils._initialize_audit(workspace)
    process_workspace = Workspace(workspace.get_root_dir(), workspace.site_name)
    monkeypatch.setenv(JOB_AUDIT_CONFIG_ENV, get_audit_retention_config(workspace).fingerprint())
    fed_utils._initialize_audit(process_workspace, "job-1")

    site_dir = root / "site-1" / "site"
    job_dir = root / "site-1" / "jobs" / "job-1"
    assert site_dir.is_dir()
    assert job_dir.is_dir()
    assert [call.args[0] for call in writer.call_args_list] == [
        str(site_dir / "audit.jsonl"),
        str(job_dir / "audit.jsonl"),
    ]
    assert all(call.kwargs == {"rotate_bytes": 512, "compress": True} for call in writer.call_args_list)
    cleanup.assert_called_once_with(fed_utils.security_close)


def test_site_config_is_fixed_across_workspace_instances(site):
    workspace, root, path = site
    _configure(root, path)
    first = get_audit_retention_config(workspace)
    _configure(root, path, rotate_bytes=1024, compress=True)
    next_workspace = Workspace(workspace.get_root_dir(), workspace.site_name)
    assert get_audit_retention_config(next_workspace) is first
    assert first.rotate_bytes == 512
    assert not first.compress


@pytest.mark.parametrize(
    "setting, value, match",
    [
        ("retained_root", "relative", "absolute directory"),
        ("rotate_bytes", 0, "positive integer"),
        ("rotate_bytes", -1, "positive integer"),
        ("rotate_bytes", True, "positive integer"),
        ("rotate_bytes", 1.5, "positive integer"),
        ("compress", "false", "true or false"),
        ("retention_days", 14, "expected only"),
    ],
)
def test_invalid_site_settings_fail_without_fallback(site, setting, value, match):
    workspace, root, path = site
    _configure(root, path, **{setting: value})
    with pytest.raises(ValueError, match=match):
        get_audit_retention_config(workspace)
    assert not list(root.iterdir())


def test_duplicate_settings_rejected(site):
    workspace, root, path = site
    path.write_text(
        '{"retained_root": ' + json.dumps(str(root)) + ', "rotate_bytes": 512, "rotate_bytes": 1024}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="valid audit configuration"):
        get_audit_retention_config(workspace)


def test_root_must_exist(site):
    workspace, root, path = site
    _configure(root / "missing", path)
    with pytest.raises(ValueError, match="existing writable directory"):
        get_audit_retention_config(workspace)


def test_declines_a_site_workspace_alias(site, tmp_path):
    workspace, _, path = site
    alias = tmp_path / "workspace-alias"
    alias.symlink_to(Path(workspace.get_root_dir()), target_is_directory=True)
    _configure(alias, path)
    with pytest.raises(ValueError, match="overlaps the site workspace"):
        get_audit_retention_config(workspace)


@pytest.mark.parametrize("attribute", ["result_root", "log_root", "audit_root"])
def test_declines_ancestors_of_managed_roots(site, attribute):
    workspace, root, path = site
    setattr(workspace, attribute, str(root / "managed"))
    _configure(root, path)
    with pytest.raises(ValueError, match="overlaps"):
        get_audit_retention_config(workspace)


def test_declines_site_directory_symlink(site, tmp_path):
    workspace, root, path = site
    outside = tmp_path / "outside"
    outside.mkdir()
    (root / workspace.site_name).symlink_to(outside, target_is_directory=True)
    _configure(root, path)
    config = get_audit_retention_config(workspace)
    with pytest.raises(ValueError, match="real directories"):
        config.directory("job-1", create=True)
    assert not list(outside.iterdir())


class _ExternalLauncher(JobLauncherSpec):
    def launch_job(self, job_meta, fl_ctx):
        pytest.fail("unsupported launcher must not be called")


@pytest.mark.parametrize("launcher_type", [ServerProcessJobLauncher, ClientProcessJobLauncher, _ExternalLauncher])
def test_launch_selection_requires_built_in_local_process(site, launcher_type):
    workspace, root, path = site
    _configure(root, path)

    launcher = launcher_type()
    engine = Mock()
    engine.new_context.side_effect = FLContext
    engine.fire_event.side_effect = lambda _, ctx: ctx.set_prop(FLContextKey.JOB_LAUNCHER, [launcher])
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace)
    fl_ctx.set_prop(ReservedKey.ENGINE, engine)

    if isinstance(launcher, _ExternalLauncher):
        with pytest.raises(ValueError, match="local process"):
            fed_utils.get_job_launcher({}, fl_ctx)
    else:
        assert fed_utils.get_job_launcher({}, fl_ctx) is launcher


def test_task_lifetime_is_rejected_before_launch(site, monkeypatch):
    workspace, root, path = site
    _configure(root, path)
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace)
    settings = Path(workspace.get_client_app_config_file_path("job-1"))
    settings.parent.mkdir(parents=True)
    settings.write_text('{"execution_lifetime": "task"}', encoding="utf-8")
    launcher = ClientProcessJobLauncher()
    launch_task = Mock()
    monkeypatch.setattr(client_executor, "launch_task_job", launch_task)

    with pytest.raises(ValueError, match="requires job lifetime"):
        client_executor.launch_job(launcher, {JobConstants.JOB_ID: "job-1"}, fl_ctx)
    launch_task.assert_not_called()


def test_job_launcher_binds_child_to_parent_settings(site, monkeypatch):
    workspace, root, path = site
    _configure(root, path)
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace)
    monkeypatch.setenv(JOB_AUDIT_CONFIG_ENV, "untrusted")
    launcher = ClientProcessJobLauncher()

    environment = launcher._job_environment({JobConstants.JOB_ID: "job-1"}, fl_ctx)
    expected = get_audit_retention_config(workspace).fingerprint()
    assert environment[JOB_AUDIT_CONFIG_ENV] == expected

    writer = Mock()
    monkeypatch.setattr(fed_utils.AuditService, "initialize", writer)
    with pytest.raises(ValueError, match="configuration changed"):
        fed_utils._initialize_audit(workspace, "job-1")
    writer.assert_not_called()


def test_client_redeploy_and_delete_run_preserve_retained_files(site, monkeypatch):
    workspace, root, path = site
    _configure(root, path, compress=True)
    monkeypatch.setattr(AuditService, "the_auditor", None)
    monkeypatch.setattr(AppAuthzService, "app_validator", None)
    monkeypatch.setattr(PrivacyService, "manager", None)
    job_id = "job-1"
    monkeypatch.setenv(JOB_AUDIT_CONFIG_ENV, get_audit_retention_config(workspace).fingerprint())

    try:
        fed_utils._initialize_audit(workspace, job_id)
        assert AuditService.add_event("actor", "job.test")
    finally:
        AuditService.close()

    directory = root / workspace.site_name / "jobs" / job_id
    (source,) = directory.glob("*.jsonl")
    compressed = source.with_suffix(".jsonl.gz")
    original = source.read_bytes()
    zipped = compressed.read_bytes()
    assert gzip.decompress(zipped) == original

    run_dir = Path(workspace.get_run_dir(job_id))
    run_dir.mkdir()
    old_file = run_dir / "old-app-file"
    old_file.write_text("old", encoding="utf-8")
    app = io.BytesIO()
    with zipfile.ZipFile(app, "w") as archive:
        archive.writestr("new-app-file", "new")

    engine = SimpleNamespace(
        args=SimpleNamespace(workspace=workspace.get_root_dir()),
        client_executor=client_executor.JobExecutor(Mock(), workspace.get_startup_kit_dir()),
        get_component=lambda _: None,
        new_context=FLContext,
    )

    assert ClientEngine.deploy_app(engine, "app", job_id, {}, workspace.site_name, app.getvalue()) == ""
    assert not old_file.exists()
    assert (Path(workspace.get_app_dir(job_id)) / "new-app-file").read_text(encoding="utf-8") == "new"
    assert source.read_bytes() == original
    assert compressed.read_bytes() == zipped

    ClientEngine.delete_run(engine, job_id)
    assert not run_dir.exists()
    assert source.read_bytes() == original
    assert compressed.read_bytes() == zipped


@pytest.mark.parametrize("deployment_name", ["poc", "poc.recipe-e6f271"])
@pytest.mark.parametrize("matches_project", [True, False])
def test_provisioned_deployment_overlap_is_checked(tmp_path, deployment_name, matches_project):
    deployment = tmp_path / deployment_name
    site_path = deployment / "example_project" / "prod_01" / "localhost"
    (site_path / "startup").mkdir(parents=True)
    (site_path / "startup" / "fed_server.json").write_text("{}", encoding="utf-8")
    (site_path / "local").mkdir()
    root = deployment / "retained"
    root.mkdir()
    project_name = "example_project" if matches_project else "unrelated_project"
    (deployment / "project.yml").write_text(
        f"name: {project_name}\nparticipants:\n  - name: localhost\n    type: server\n", encoding="utf-8"
    )
    workspace = Workspace(str(site_path), "server")
    _configure(root, site_path / "local" / AUDIT_CONFIG_NAME)

    if matches_project:
        with pytest.raises(ValueError, match="overlaps the POC or Recipe deployment workspace"):
            get_audit_retention_config(workspace)
    else:
        assert get_audit_retention_config(workspace).root == root


@pytest.mark.parametrize("provisioned", [True, False])
def test_retained_root_must_be_outside_other_deployments(site, tmp_path, provisioned):
    workspace, _, path = site
    other_deployment = tmp_path / "other-poc"
    other_site = other_deployment / "other_project" / "prod_00" / "site-2"
    (other_site / "startup").mkdir(parents=True)
    (other_site / "local").mkdir()
    if provisioned:
        (other_site / "startup" / "fed_client.json").write_text("{}", encoding="utf-8")
    (other_deployment / "project.yml").write_text(
        "name: other_project\nparticipants:\n  - name: site-2\n    type: client\n", encoding="utf-8"
    )
    retained_root = other_deployment / "data" / "retained"
    retained_root.mkdir(parents=True)
    _configure(retained_root, path)

    if provisioned:
        with pytest.raises(ValueError, match="overlaps the POC or Recipe deployment workspace"):
            get_audit_retention_config(workspace)
    else:
        assert get_audit_retention_config(workspace).root == retained_root


def test_switching_site_config_directory_keeps_parent_snapshot(site, tmp_path, monkeypatch):
    workspace, retained_root, settings_path = site
    local = settings_path.parent
    old_local = tmp_path / "old-local"
    new_local = tmp_path / "new-local"
    local.rename(old_local)
    new_local.mkdir()
    local.symlink_to(old_local, target_is_directory=True)
    _configure(retained_root, settings_path)
    config = get_audit_retention_config(workspace)
    parent_settings = config.fingerprint()

    _configure(retained_root, new_local / AUDIT_CONFIG_NAME, rotate_bytes=1024)
    local.unlink()
    local.symlink_to(new_local, target_is_directory=True)
    assert get_audit_retention_config(Workspace(workspace.get_root_dir(), workspace.site_name)) is config
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace)
    launcher = ClientProcessJobLauncher()
    env = launcher._job_environment({JobConstants.JOB_ID: "job-1"}, fl_ctx)
    assert env[JOB_AUDIT_CONFIG_ENV] == parent_settings

    # A new job process reads the current file without the parent's cached settings.
    monkeypatch.setattr(audit_config, "_read_site_config", audit_config._read_site_config.__wrapped__)
    monkeypatch.setenv(JOB_AUDIT_CONFIG_ENV, parent_settings)
    writer = Mock()
    monkeypatch.setattr(fed_utils.AuditService, "initialize", writer)
    with pytest.raises(ValueError, match="configuration changed"):
        fed_utils._initialize_audit(workspace, "job-1")
    writer.assert_not_called()


def test_job_with_retained_settings_requires_a_supported_launcher_marker(site, monkeypatch):
    workspace, retained_root, settings_path = site
    _configure(retained_root, settings_path)
    monkeypatch.delenv(JOB_AUDIT_CONFIG_ENV, raising=False)
    writer = Mock()
    monkeypatch.setattr(fed_utils.AuditService, "initialize", writer)
    with pytest.raises(ValueError, match="startup by the built-in local process job launcher"):
        fed_utils._initialize_audit(workspace, "job-1")
    writer.assert_not_called()
    assert not list(retained_root.iterdir())
