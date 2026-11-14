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

import logging
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLMetaKey
from nvflare.apis.fl_exception import UnsafeComponentError
from nvflare.apis.job_launcher_spec import JobReturnCode
from nvflare.app_opt.job_launcher.slurm import manager as manager_module
from nvflare.app_opt.job_launcher.slurm.config import (
    CONTAINER_RESOLV_CONF,
    SANDBOX_ROOT,
    CommandResult,
    JobResources,
    LaunchPlan,
    LookupStatus,
    QueryResult,
    SlurmConfig,
    SlurmLauncherError,
    SlurmProtocolError,
    SlurmRecord,
    SubmissionResult,
)
from nvflare.app_opt.job_launcher.slurm.manager import SlurmJobManager, _ensure_dir, _job_key, _job_name
from nvflare.app_opt.job_launcher.slurm.scheduler_client import _SlurmCliAdapter
from nvflare.fuel.common.exit_codes import ProcessExitCode
from nvflare.private.fed.server.fed_server import FederatedServer
from tests.timing_utils import isolate_time


def _command(returncode=0, stdout="42\n", stderr="", timed_out=False):
    return CommandResult(returncode, stdout, stderr, timed_out=timed_out)


def _query(status, *records):
    return QueryResult(status, records)


class Clock:
    def __init__(self, value=0.0):
        self.value = value

    def __call__(self):
        return self.value


class Adapter:
    def __init__(self):
        self.submission = SubmissionResult(_command(), "42")
        self.live = _query(LookupStatus.NOT_FOUND)
        self.accounting_id = _query(LookupStatus.NOT_FOUND)
        self.cancel_result = _query(LookupStatus.FOUND)
        self.probes = [_command(stdout="")]
        self.calls = []

    @staticmethod
    def _take(value):
        return value.pop(0) if isinstance(value, list) else value

    def submit(self, argv, timeout):
        self.calls.append(("submit", argv, timeout))
        self.submitted_batch = Path(argv[-1]).read_text(encoding="utf-8")
        return self._take(self.submission)

    def active_by_id(self, job_id, job_name, marker, timeout):
        self.calls.append(("live", job_name, marker, job_id, timeout))
        return self._take(self.live)

    def accounting_by_id(self, job_id, job_name, timeout):
        self.calls.append(("accounting_id", job_id, job_name, timeout))
        return self._take(self.accounting_id)

    def cancel(self, job_id, timeout):
        self.calls.append(("cancel", job_id, timeout))
        return self._take(self.cancel_result)

    def cancel_suffix(self, job_id, suffix, timeout):
        self.calls.append(("cancel_suffix", job_id, suffix))
        return self.cancel_result

    def accounting_probe(self, timeout):
        self.calls.append(("probe", timeout))
        return self._take(self.probes)


def _record(job_id="42", state="RUNNING", **kwargs):
    return SlurmRecord(job_id, state, **kwargs)


def _config(tmp_path, submit_timeout=30, query_timeout=10, cancel_timeout=10):
    return SlurmConfig(
        workspace_path=str(tmp_path),
        sandbox="none",
        python_path="/usr/bin/python3",
        executables={name: f"/usr/bin/{name}" for name in ("sbatch", "squeue", "sacct", "scancel")},
        submit_timeout=submit_timeout,
        query_timeout=query_timeout,
        cancel_timeout=cancel_timeout,
        poll_interval=0.01,
        pending_timeout=5,
    )


def _manager(tmp_path, adapter=None, monotonic=None, **config_kwargs):
    adapter = adapter or Adapter()
    monotonic = monotonic or Clock()
    manager = SlurmJobManager(
        _config(tmp_path, **config_kwargs),
        logging.getLogger("slurm-manager-test"),
        adapter=adapter,
        monotonic_clock=monotonic,
    )
    manager.jobs_dir = str(tmp_path / ".nvflare_slurm" / "jobs")
    for path in (tmp_path / ".nvflare_slurm", Path(manager.jobs_dir)):
        _ensure_dir(str(path))
    manager._initialized = True
    return manager


def _plan(tmp_path, pending_timeout=5, setup="", sandbox="none", image=None):
    run_dir = tmp_path / "job-1"
    run_dir.mkdir(exist_ok=True)
    (tmp_path / "startup").mkdir(exist_ok=True)
    (tmp_path / "local").mkdir(exist_ok=True)
    return LaunchPlan(
        job_id="job-1",
        site_name="site-1",
        run_dir=str(run_dir),
        exe_module="worker.module",
        module_args=("-n", "job-1"),
        resources=JobResources(pending_timeout=pending_timeout),
        directives={},
        sandbox=sandbox,
        image=image,
        setup=setup,
        study_env={},
        study_secret_env={},
        mounts=(),
        python_path="/usr/bin/python3",
        python_env="",
        forward_env=(),
    )


def _runtime_workspace(tmp_path):
    workspace = tmp_path / "workspace"
    (workspace / "startup").mkdir(parents=True)
    (workspace / "local").mkdir()
    workspace.chmod(0o700)
    return workspace


@pytest.mark.parametrize("state, restartable", [("TIMEOUT", True), ("NODE_FAIL", False), ("CANCELLED", False)])
def test_restart_requires_settled_allocation_and_known_termination(tmp_path, state, restartable):
    adapter = Adapter()
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state=state, exit_signal=9))
    handle = _manager(tmp_path, adapter).launch(_plan(tmp_path))
    handle.wait()
    assert handle.can_restart() is restartable


def test_timeout_does_not_restart_while_allocation_is_still_visible(tmp_path):
    clock = Clock()
    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record(state="TIMEOUT"))
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="TIMEOUT", exit_signal=9))
    handle = _manager(tmp_path, adapter, monotonic=clock).launch(_plan(tmp_path))
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert not handle.can_restart()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    clock.value = 7
    assert handle.poll() == ProcessExitCode.INFRASTRUCTURE_ERROR
    assert handle.can_restart()


def test_missing_accounting_never_proves_restart_safety(tmp_path):
    clock = Clock()
    handle = _manager(tmp_path, monotonic=clock).launch(_plan(tmp_path))
    for i in range(5):
        clock.value = i * 7
        handle.poll()
    assert handle.terminal_result == ProcessExitCode.INFRASTRUCTURE_ERROR
    assert not handle.can_restart()


def _make_slurm_commands(path):
    path.mkdir(parents=True)
    commands = {}
    for name in ("sbatch", "squeue", "sacct", "scancel"):
        command = path / name
        command.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
        command.chmod(0o700)
        commands[name] = str(command)
    return commands


def _runtime_config(workspace, executables):
    return SlurmConfig(
        workspace_path=str(workspace),
        sandbox="none",
        python_path="/usr/bin/python3",
        executables=executables,
    )


def _bootstrap_adapter(monkeypatch):
    adapter = MagicMock()
    adapter.accounting_probe.return_value = _command(stdout="")
    factory = MagicMock(return_value=adapter)
    monkeypatch.setattr(manager_module, "_SlurmCliAdapter", factory)
    return factory


def test_initialize_resolves_runtime_path_once(tmp_path, monkeypatch):
    workspace = _runtime_workspace(tmp_path)
    commands = _make_slurm_commands(tmp_path / "runtime-bin")
    monkeypatch.setenv("PATH", str(tmp_path / "runtime-bin"))
    factory = _bootstrap_adapter(monkeypatch)
    configured = {name: None for name in commands}
    manager = SlurmJobManager(_runtime_config(workspace, configured), logging.getLogger("runtime-resolution"))

    manager.initialize()
    manager.initialize()

    factory.assert_called_once()
    assert manager.config.executables == commands
    assert Path(manager.jobs_dir) == workspace / ".nvflare_slurm" / "jobs"


@pytest.mark.parametrize("configured", [None, "not_executable"])
def test_initialize_rejects_missing_or_non_executable_runtime_command(tmp_path, monkeypatch, configured):
    workspace = _runtime_workspace(tmp_path)
    monkeypatch.setenv("PATH", "")
    executables = {name: None for name in ("sbatch", "squeue", "sacct", "scancel")}
    if configured is not None:
        command = tmp_path / configured
        command.write_text("not executable", encoding="utf-8")
        executables["sbatch"] = str(command)
    manager = SlurmJobManager(_runtime_config(workspace, executables), logging.getLogger("runtime-resolution"))

    message = "not found on the parent runtime PATH" if configured is None else "not an executable regular file"
    with pytest.raises(UnsafeComponentError, match=message):
        manager.initialize()


def test_initialize_rejects_insecure_workspace(tmp_path):
    workspace = _runtime_workspace(tmp_path)
    workspace.chmod(0o750)
    manager = SlurmJobManager(_runtime_config(workspace, {}), logging.getLogger("workspace-permissions"))

    with pytest.raises(UnsafeComponentError, match="must not grant group/world permissions"):
        manager.initialize()


def test_initialize_rejects_noncanonical_workspace(tmp_path):
    workspace = _runtime_workspace(tmp_path)
    link = tmp_path / "workspace-link"
    link.symlink_to(workspace, target_is_directory=True)
    manager = SlurmJobManager(_runtime_config(link, {}), logging.getLogger("workspace-path"))

    with pytest.raises(UnsafeComponentError, match="must be a canonical real directory"):
        manager.initialize()


def test_initialize_rejects_workspace_owned_by_another_user(tmp_path, monkeypatch):
    workspace = _runtime_workspace(tmp_path)
    current_uid = os.geteuid()
    monkeypatch.setattr(manager_module.os, "geteuid", lambda: current_uid + 1)
    manager = SlurmJobManager(_runtime_config(workspace, {}), logging.getLogger("workspace-owner"))

    with pytest.raises(UnsafeComponentError, match="must be owned by current uid"):
        manager.initialize()


def test_initialize_rejects_symlinked_runtime_directory(tmp_path):
    workspace = _runtime_workspace(tmp_path)
    (workspace / "startup").rmdir()
    real_startup = tmp_path / "startup"
    real_startup.mkdir()
    (workspace / "startup").symlink_to(real_startup)
    manager = SlurmJobManager(_runtime_config(workspace, {}), logging.getLogger("workspace-layout"))

    with pytest.raises(UnsafeComponentError, match="runtime startup must be a real directory"):
        manager.initialize()


def test_initialize_rejects_missing_runtime_directory(tmp_path):
    workspace = _runtime_workspace(tmp_path)
    (workspace / "local").rmdir()
    manager = SlurmJobManager(_runtime_config(workspace, {}), logging.getLogger("workspace-layout"))

    with pytest.raises(UnsafeComponentError, match="runtime local must be a real directory"):
        manager.initialize()


def test_parent_restart_reresolves_cluster_managed_symlink(tmp_path, monkeypatch):
    workspace = _runtime_workspace(tmp_path)
    version_one = _make_slurm_commands(tmp_path / "slurm-23.02")
    version_two = _make_slurm_commands(tmp_path / "slurm-24.11")
    current = tmp_path / "current"
    current.symlink_to(tmp_path / "slurm-23.02", target_is_directory=True)
    configured = {name: str(current / name) for name in version_one}
    factory = _bootstrap_adapter(monkeypatch)
    config = _runtime_config(workspace, configured)

    first = SlurmJobManager(config, logging.getLogger("runtime-resolution-v1"))
    first.initialize()
    current.unlink()
    current.symlink_to(tmp_path / "slurm-24.11", target_is_directory=True)
    second = SlurmJobManager(config, logging.getLogger("runtime-resolution-v2"))
    second.initialize()

    assert first.config.executables == version_one
    assert second.config.executables == version_two
    assert factory.call_count == 2


def test_launch_returns_handle_with_deterministic_identity(tmp_path):
    adapter = Adapter()
    manager = _manager(tmp_path, adapter)

    handle = manager.launch(_plan(tmp_path))

    assert handle.job_id == "42"
    assert handle.nvflare_job_id == "job-1"
    assert manager._handles[handle.nvflare_job_id] is handle
    assert manager._marker(handle.nvflare_job_id) == "nvfl:job-1"
    assert Path(manager.jobs_dir) == tmp_path / ".nvflare_slurm" / "jobs"
    assert Path(handle.job_dir).name == _job_key("job-1")
    assert Path(handle.job_dir).parent == Path(manager.jobs_dir)
    assert Path(handle.job_dir, "batch.sh").is_file()
    assert not Path(handle.job_dir, SANDBOX_ROOT).exists()
    submit_argv = adapter.calls[0][1]
    assert f"--job-name={handle.job_name}" in submit_argv
    assert handle.job_name == _job_name("site-1", _job_key("job-1"))
    assert f"--output={_plan(tmp_path).run_dir}/slurm-%j.out" in submit_argv
    assert adapter.calls[0][0] == "submit"


def test_job_name_distinguishes_sites_running_the_same_job():
    job_key = _job_key("job-1")
    first = _job_name("site-1", job_key)
    second = _job_name("site-2", job_key)

    assert first == f"nvfl-site-1-{job_key[:8]}"
    assert first != second


def test_job_name_limits_site_name_length():
    job_name = _job_name("s" * 100, _job_key("job-1"))

    assert job_name == f"nvfl-{'s' * 32}-{_job_key('job-1')[:8]}"


def test_pyxis_node_group_writes_node_script_and_mounts_job_artifacts(tmp_path):
    manager = _manager(tmp_path)
    plan = replace(
        _plan(tmp_path, sandbox="pyxis"),
        image="/images/python.sqsh",
        resources=JobResources(nodes=2, pending_timeout=5),
        additional_node_command=("python3", "-m", "trainer"),
        node_app_dir=str(tmp_path / "job-1" / "app_site-1"),
    )

    handle = manager.launch(plan)

    node_script = Path(handle.job_dir, "node.sh")
    assert node_script.is_file()
    assert os.access(node_script, os.X_OK)
    assert "python3 -m trainer" in node_script.read_text(encoding="utf-8")
    batch = Path(handle.job_dir, "batch.sh").read_text(encoding="utf-8")
    assert f"{handle.job_dir}:{handle.job_dir}:ro" in batch
    assert f"{Path(handle.job_dir, 'startup')}:{tmp_path / 'startup'}:ro" in batch


def test_sandbox_gets_keyless_staged_startup_kit(tmp_path):
    startup = tmp_path / "startup"
    startup.mkdir()
    for name in ("rootCA.pem", "client.crt", "client.key"):
        (startup / name).write_text(name)
    adapter = Adapter()
    manager = _manager(tmp_path, adapter)

    handle = manager.launch(_plan(tmp_path, sandbox="apptainer", image="/image.sif"))

    staged = Path(handle.job_dir, "startup")
    assert sorted(p.name for p in staged.iterdir()) == ["client.crt", "rootCA.pem"]
    assert f"{staged}:{tmp_path / 'startup'}:ro" in adapter.submitted_batch
    assert f"{tmp_path / 'startup'}:{tmp_path / 'startup'}:ro" not in adapter.submitted_batch


def test_sandbox_gets_local_without_the_site_dataset_configuration(tmp_path):
    local = tmp_path / "local"
    (local / "custom").mkdir(parents=True)
    (local / "custom" / "helper.py").write_text("VALUE = 1")
    (local / "resources.json").write_text("{}")
    (local / "datasets.yaml").write_text("format_version: 1\nstudies: {}\n")  # covers every Study
    adapter = Adapter()
    manager = _manager(tmp_path, adapter)

    handle = manager.launch(_plan(tmp_path, sandbox="apptainer", image="/image.sif"))

    staged = Path(handle.job_dir, "local")
    assert sorted(p.name for p in staged.iterdir()) == ["custom", "resources.json"]
    assert (staged / "custom" / "helper.py").read_text() == "VALUE = 1"
    assert f"{staged}:{local}:ro" in adapter.submitted_batch
    assert f"{local}:{local}:ro" not in adapter.submitted_batch


def test_submission_uses_site_timeout(tmp_path):
    adapter = Adapter()

    _manager(tmp_path, adapter, submit_timeout=47).launch(_plan(tmp_path))

    assert adapter.calls[0][2] == 47


def test_stale_job_artifacts_block_relaunch(tmp_path):
    manager = _manager(tmp_path)
    stale = Path(manager.jobs_dir, _job_key("job-1"))
    stale.mkdir()

    with pytest.raises(SlurmLauncherError, match="stale Slurm artifacts"):
        manager.launch(_plan(tmp_path))


@pytest.mark.parametrize(
    "submission",
    [
        SubmissionResult(_command(returncode=None, stdout="42\n", timed_out=True), "42"),
        SubmissionResult(_command(stdout="site plugin output\n42\n")),
        SubmissionResult(_command(returncode=1, stdout="", stderr="invalid time")),
        SubmissionResult(_command(returncode=None, stdout="")),
    ],
)
def test_submission_uncertainty_fails_and_cleans_artifacts(tmp_path, submission):
    adapter = Adapter()
    adapter.submission = submission
    manager = _manager(tmp_path, adapter)

    with pytest.raises(SlurmLauncherError, match="valid job ID"):
        manager.launch(_plan(tmp_path))

    assert not os.listdir(manager.jobs_dir)
    assert not manager._handles


def test_unparsed_accepted_job_cannot_start_after_artifact_cleanup(tmp_path):
    adapter = Adapter()
    adapter.submission = SubmissionResult(_command(stdout="site plugin output\n42\n"))
    manager = _manager(tmp_path, adapter)
    setup_marker = tmp_path / "setup-ran"

    with pytest.raises(SlurmLauncherError, match="valid job ID"):
        manager.launch(_plan(tmp_path, setup=f"touch {setup_marker}"))

    spooled_batch = tmp_path / "spooled-unparsed-job.sh"
    spooled_batch.write_text(adapter.submitted_batch, encoding="utf-8")
    spooled_batch.chmod(0o700)
    process = subprocess.run([str(spooled_batch)], capture_output=True, text=True)
    assert process.returncode != 0
    assert "secret file is unavailable" in process.stderr
    assert not setup_marker.exists()


def test_submit_exception_fails_and_cleans_artifacts(tmp_path):
    adapter = Adapter()
    manager = _manager(tmp_path, adapter)

    def fail_submit(argv, timeout):
        raise RuntimeError("connection lost")

    adapter.submit = fail_submit
    with pytest.raises(SlurmLauncherError, match="submission failed"):
        manager.launch(_plan(tmp_path))

    assert not os.listdir(manager.jobs_dir)
    assert not manager._handles


@pytest.mark.parametrize("cancel_error", [None, RuntimeError("controller unavailable")])
def test_cluster_suffix_is_cancelled_once_and_fails_launch(tmp_path, cancel_error):
    adapter = Adapter()
    adapter.submission = SubmissionResult(_command(stdout="42;remote\n"), "42", "remote")
    adapter.cancel_suffix = MagicMock(side_effect=cancel_error, return_value=adapter.cancel_result)
    manager = _manager(tmp_path, adapter)

    with pytest.raises(SlurmLauncherError, match="multi-cluster"):
        manager.launch(_plan(tmp_path))

    adapter.cancel_suffix.assert_called_once_with("42", "remote", timeout=10.0)
    assert not os.listdir(manager.jobs_dir)
    assert not manager._handles


def test_running_allocation_remains_unknown(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record())
    handle = _manager(tmp_path, adapter).launch(_plan(tmp_path))

    assert handle.poll() == JobReturnCode.UNKNOWN
    assert not any(call[0] == "accounting_id" for call in adapter.calls)


def test_query_and_cancel_commands_use_site_timeouts(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record())
    manager = _manager(tmp_path, adapter, query_timeout=23, cancel_timeout=19)
    handle = manager.launch(_plan(tmp_path))

    handle.terminate()

    live_call = next(call for call in adapter.calls if call[0] == "live")
    cancel_call = next(call for call in adapter.calls if call[0] == "cancel")
    assert live_call[4] == 23
    assert cancel_call[2] == 19

    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="CANCELLED"))
    assert handle.poll() == JobReturnCode.ABORTED
    accounting_call = next(call for call in adapter.calls if call[0] == "accounting_id")
    assert accounting_call[3] == 23


def test_handle_monitors_only_its_returned_id_when_job_name_is_shared(tmp_path):
    results = []
    calls = []

    def run_command(argv, timeout):
        calls.append(argv)
        return results.pop(0)

    scheduler = _SlurmCliAdapter(
        _config(tmp_path).executables,
        os.getuid(),
        logging.getLogger("slurm-shared-job-name-test"),
        runner=run_command,
    )
    manager = _manager(tmp_path, scheduler)
    job_name = _job_name("site-1", _job_key("job-1"))
    marker = "nvfl:job-1"
    results.extend(
        [
            _command(stdout="42\n"),
            _command(
                stdout=(
                    f"41|RUNNING|{scheduler.uid}|old-marker|{job_name}\n"
                    f"42|RUNNING|{scheduler.uid}|{marker}|{job_name}\n"
                )
            ),
        ]
    )

    handle = manager.launch(_plan(tmp_path))

    assert handle.job_id == "42"
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert any(f"--name={job_name}" in argv for argv in calls)


def test_terminal_accounting_cleans_job_artifacts_and_leaves_generic_rc_file(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(
        LookupStatus.FOUND,
        _record(state="COMPLETED", exit_status=0, exit_signal=0),
    )
    manager = _manager(tmp_path, adapter)
    plan = _plan(tmp_path)
    rc_file = Path(plan.run_dir, FLMetaKey.PROCESS_RC_FILE)
    rc_file.write_text("0\n", encoding="utf-8")
    handle = manager.launch(plan)

    assert handle.poll() == JobReturnCode.SUCCESS
    assert not os.path.exists(handle.job_dir)
    assert not manager._handles
    assert rc_file.read_text(encoding="utf-8") == "0\n"


def test_infrastructure_terminal_state_is_an_infrastructure_error(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="TIMEOUT"))
    handle = _manager(tmp_path, adapter).launch(_plan(tmp_path))

    assert handle.poll() == ProcessExitCode.INFRASTRUCTURE_ERROR


def test_reportable_derived_step_exit_code_is_preserved(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(
        LookupStatus.FOUND,
        _record(state="FAILED", exit_status=15, derived_exit_status=ProcessExitCode.EXCEPTION),
    )
    handle = _manager(tmp_path, adapter).launch(_plan(tmp_path))

    assert handle.poll() == ProcessExitCode.EXCEPTION


def test_terminal_cleanup_restores_access_to_pyxis_mount_directories(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="COMPLETED"))
    manager = _manager(tmp_path, adapter)
    handle = manager.launch(_plan(tmp_path, sandbox="pyxis"))
    sandbox_root = Path(handle.job_dir, SANDBOX_ROOT)
    for name in ("local", "startup", "job-1"):
        mount_dir = sandbox_root / name
        mount_dir.mkdir()
        os.chmod(mount_dir, 0)

    assert handle.poll() == JobReturnCode.SUCCESS
    assert not os.path.exists(handle.job_dir)


def test_terminal_cleanup_removes_read_only_folders_of_the_staged_local_copy(tmp_path):
    read_only = tmp_path / "local" / "custom" / "pkg"
    read_only.mkdir(parents=True)
    (read_only / "helper.py").write_text("VALUE = 1")
    os.chmod(read_only, 0o500)  # copied with its permissions
    adapter = Adapter()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="COMPLETED"))
    manager = _manager(tmp_path, adapter)
    try:
        handle = manager.launch(_plan(tmp_path, sandbox="apptainer", image="/image.sif"))
        assert Path(handle.job_dir, "local", "custom", "pkg", "helper.py").is_file()

        assert handle.poll() == JobReturnCode.SUCCESS
        assert not os.path.exists(handle.job_dir)
    finally:
        os.chmod(read_only, 0o700)


def test_apptainer_startup_and_resolver_mounts_use_compute_node_paths(tmp_path, monkeypatch):
    parent_target = "/run/parent-specific/resolv.conf"
    realpath = os.path.realpath

    def parent_realpath(path):
        return parent_target if path == CONTAINER_RESOLV_CONF else realpath(path)

    monkeypatch.setattr(manager_module.os.path, "realpath", parent_realpath)
    adapter = Adapter()
    manager = _manager(tmp_path, adapter)

    handle = manager.launch(_plan(tmp_path, sandbox="apptainer", image="/image.sif"))

    assert f"{Path(handle.job_dir, 'startup')}:{tmp_path / 'startup'}:ro" in adapter.submitted_batch
    assert f"{CONTAINER_RESOLV_CONF}:{CONTAINER_RESOLV_CONF}:ro" in adapter.submitted_batch
    assert parent_target not in adapter.submitted_batch


def test_terminal_squeue_row_moves_directly_to_accounting(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record(state="CANCELLED"))
    adapter.accounting_id = _query(
        LookupStatus.FOUND,
        _record(state="CANCELLED", exit_status=0, exit_signal=0),
    )
    manager = _manager(tmp_path, adapter)
    handle = manager.launch(_plan(tmp_path))

    assert handle.poll() == ProcessExitCode.INFRASTRUCTURE_ERROR
    assert not os.path.exists(handle.job_dir)
    assert not any(call[0] == "cancel" for call in adapter.calls)


@pytest.mark.parametrize(
    ("stop_method", "expected_result"),
    [("terminate", JobReturnCode.ABORTED), ("_terminate_for_heartbeat_cleanup", JobReturnCode.SUCCESS)],
    ids=["user_abort", "heartbeat_cleanup"],
)
def test_clean_completion_preserves_stop_intent(tmp_path, stop_method, expected_result):
    clock = Clock()
    adapter = Adapter()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.NOT_FOUND)
    manager = _manager(tmp_path, adapter, monotonic=clock)
    handle = manager.launch(_plan(tmp_path))
    getattr(handle, stop_method)()

    adapter.accounting_id = _query(
        LookupStatus.FOUND,
        _record(state="COMPLETED", exit_status=0, exit_signal=0),
    )
    clock.value = 7

    assert handle.poll() == expected_result
    assert not os.path.exists(handle.job_dir)


def test_user_abort_is_the_only_cancelled_result_mapped_to_aborted(tmp_path):
    clock = Clock()
    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record())
    manager = _manager(tmp_path, adapter, monotonic=clock)
    handle = manager.launch(_plan(tmp_path))

    handle.terminate()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(
        LookupStatus.FOUND,
        _record(state="CANCELLED", exit_status=0, exit_signal=0),
    )
    clock.value = 7

    assert handle.poll() == JobReturnCode.ABORTED


@pytest.mark.parametrize("state", ["PENDING", "REQUEUE_HOLD", "SPECIAL_EXIT"])
def test_pending_timeout_starts_with_first_live_pending_observation(tmp_path, state):
    clock = Clock()
    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record(state=state))
    manager = _manager(tmp_path, adapter, monotonic=clock)
    handle = manager.launch(_plan(tmp_path, pending_timeout=5))

    assert handle.poll() == JobReturnCode.UNKNOWN
    assert not handle.cancel_requested
    clock.value = 6
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.cancel_requested
    assert not handle.user_abort
    assert any(call[0] == "cancel" for call in adapter.calls)


def test_requeued_job_is_refused_by_batch_guard(tmp_path):
    adapter = Adapter()
    adapter.live = [
        _query(LookupStatus.FOUND, _record(state="REQUEUED")),
        _query(LookupStatus.NOT_FOUND),
    ]
    adapter.accounting_id = _query(
        LookupStatus.FOUND,
        _record(state="FAILED", exit_status=101),
    )
    manager = _manager(tmp_path, adapter)
    handle = manager.launch(_plan(tmp_path))

    assert "SLURM_RESTART_COUNT" in adapter.submitted_batch
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert not any(call[0] == "cancel" for call in adapter.calls)
    assert handle.poll() == ProcessExitCode.EXCEPTION


def test_framework_termination_path_handles_job_without_slurm_system_end_sweep(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record())
    manager = _manager(tmp_path, adapter)
    handle = manager.launch(_plan(tmp_path))
    server = object.__new__(FederatedServer)
    server.engine = MagicMock()
    order = []

    def stop_all_jobs():
        handle.terminate()
        order.append("terminate")

    def fire_event(event_type, _fl_ctx):
        order.append(event_type)
        manager.shutdown()

    server.engine.stop_all_jobs.side_effect = stop_all_jobs
    server.engine.fire_event.side_effect = fire_event
    with patch("nvflare.private.fed.server.fed_server.BaseServer.fl_shutdown"):
        server.fl_shutdown()

    assert order == ["terminate", EventType.SYSTEM_END]
    assert manager._handles[handle.nvflare_job_id] is handle
    assert len([call for call in adapter.calls if call[0] == "cancel"]) == 1
    with pytest.raises(SlurmLauncherError, match="shutting down"):
        manager.launch(_plan(tmp_path))


def test_scheduler_outage_never_synthesizes_terminal_state(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.UNAVAILABLE)
    manager = _manager(tmp_path, adapter)
    handle = manager.launch(_plan(tmp_path))

    assert handle.poll() == JobReturnCode.UNKNOWN
    assert manager._handles[handle.nvflare_job_id] is handle


def test_accounting_outage_does_not_consume_healthy_miss_budget(tmp_path):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.UNAVAILABLE)
    handle = _manager(tmp_path, adapter).launch(_plan(tmp_path))

    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.accounting_misses == 0


def test_poll_protocol_error_leaves_handle_non_terminal(tmp_path):
    adapter = Adapter()
    manager = _manager(tmp_path, adapter)
    handle = manager.launch(_plan(tmp_path))
    adapter.active_by_id = MagicMock(side_effect=SlurmProtocolError("malformed squeue row"))

    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.terminal_result is None


def test_wait_polls_until_accounting_reports_terminal(tmp_path):
    adapter = Adapter()
    adapter.live = [
        _query(LookupStatus.FOUND, _record()),
        _query(LookupStatus.NOT_FOUND),
    ]
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="COMPLETED"))
    handle = _manager(tmp_path, adapter).launch(_plan(tmp_path))

    assert handle.wait() is None
    assert handle.terminal_result == JobReturnCode.SUCCESS


@pytest.fixture
def bounded_slurm_wait(tmp_path):
    clock, adapter = Clock(), Adapter()
    manager = _manager(tmp_path, adapter, monotonic=clock)
    manager.config = replace(manager.config, poll_interval=10.0)
    handle = manager.launch(_plan(tmp_path))
    waits = []

    def advance(timeout):
        waits.append(timeout)
        assert len(waits) < 50, "Slurm completion observation never yielded"
        clock.value += timeout

    with patch.object(handle.condition, "wait", side_effect=advance):
        yield clock, adapter, manager, handle


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("outage", ["scheduler", "accounting"])
def test_wait_yields_during_slurm_outage_then_recovers(bounded_slurm_wait, cancelled, outage):
    clock, adapter, manager, handle = bounded_slurm_wait
    adapter.live = _query(LookupStatus.UNAVAILABLE if outage == "scheduler" else LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.UNAVAILABLE)
    if cancelled:
        handle.terminate()
    with pytest.raises(TimeoutError):
        handle.wait()
    assert clock.value == 60.0
    assert manager._handles["job-1"] is handle
    assert Path(handle.job_dir).is_dir()
    assert handle.terminal_result is None
    assert handle.accounting_misses == 0
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="CANCELLED" if cancelled else "COMPLETED"))
    handle.wait()
    assert handle.poll() == (JobReturnCode.ABORTED if cancelled else JobReturnCode.SUCCESS)
    assert not manager._handles


@pytest.mark.parametrize("outage_after_live", [False, True])
def test_wait_keeps_observing_confirmed_live_slurm_jobs(bounded_slurm_wait, outage_after_live):
    clock, adapter, _manager, handle = bounded_slurm_wait

    def observe(*_args, **_kwargs):
        if clock.value < 180:
            return _query(LookupStatus.FOUND, _record())
        return _query(LookupStatus.UNAVAILABLE if outage_after_live else LookupStatus.NOT_FOUND)

    adapter.active_by_id = observe
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="COMPLETED"))
    if outage_after_live:
        with pytest.raises(TimeoutError):
            handle.wait()
        assert clock.value == 230.0
        assert handle.terminal_result is None
    else:
        handle.wait()
        assert clock.value == 180.0
        assert handle.poll() == JobReturnCode.SUCCESS


def test_slurm_cancellation_does_not_renew_window_for_a_surviving_allocation(bounded_slurm_wait):
    clock, adapter, manager, handle = bounded_slurm_wait
    adapter.live = _query(LookupStatus.FOUND, _record())
    handle.terminate()
    with pytest.raises(TimeoutError):
        handle.wait()
    assert clock.value == 60.0
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert manager._handles["job-1"] is handle
    assert sum(call[0] == "cancel" for call in adapter.calls) == 1


def test_cached_slurm_liveness_hint_tracks_errors_and_cancellation(bounded_slurm_wait):
    _clock, adapter, _manager, handle = bounded_slurm_wait
    assert handle.last_observation_is_live() is False
    adapter.live = _query(LookupStatus.FOUND, _record())
    assert handle.poll() == JobReturnCode.UNKNOWN
    reads = len(adapter.calls)
    assert handle.last_observation_is_live() is True
    assert len(adapter.calls) == reads
    adapter.live = _query(LookupStatus.UNAVAILABLE)
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.last_observation_is_live() is False
    adapter.live = _query(LookupStatus.FOUND, _record())
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.last_observation_is_live() is True
    handle._request_cancel()
    assert handle.last_observation_is_live() is False


def test_server_monitor_reports_pending_slurm_cleanup_then_retires(bounded_slurm_wait, monkeypatch, tmp_path):
    import threading

    from nvflare.apis.fl_constant import RunProcessKey
    from nvflare.private.fed.server.server_engine import ServerEngine

    _clock, adapter, manager, handle = bounded_slurm_wait
    adapter.live = _query(LookupStatus.UNAVAILABLE)
    timing = isolate_time(monkeypatch, "nvflare.private.fed.server.server_engine")
    info = {RunProcessKey.JOB_HANDLE: handle, RunProcessKey.PROCESS_FINISHED: True}
    engine = ServerEngine.__new__(ServerEngine)
    engine.lock, engine.logger, engine.engine_info = threading.Lock(), MagicMock(), MagicMock()
    engine.run_processes, engine.exception_run_processes = {"job-1": info}, {}
    engine.job_completion_times = {}
    engine._remove_run_processes("job-1", max_wait=0)

    def recover(_interval):
        assert engine.run_processes["job-1"] is info
        assert manager._handles["job-1"] is handle
        assert not info.get(RunProcessKey.PROCESS_EXITED, False)
        adapter.live = _query(LookupStatus.NOT_FOUND)
        adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="CANCELLED"))

    timing.sleep = MagicMock(side_effect=recover)
    with patch("nvflare.private.fed.server.server_engine.get_return_code", side_effect=lambda *args: handle.poll()):
        engine.wait_for_complete(str(tmp_path), "job-1", handle)
    timing.sleep.assert_called_once_with(1.0)
    assert "job-1" not in engine.run_processes
    assert handle.poll() == JobReturnCode.ABORTED
    engine.logger.warning.assert_called_once()


def test_five_spaced_healthy_accounting_misses_are_infrastructure_failure(tmp_path):
    clock = Clock()
    adapter = Adapter()
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.NOT_FOUND)
    manager = _manager(tmp_path, adapter, monotonic=clock)
    handle = manager.launch(_plan(tmp_path))

    for index in range(4):
        clock.value = index * 6
        assert handle.poll() == JobReturnCode.UNKNOWN
    clock.value = 24

    assert handle.poll() == ProcessExitCode.INFRASTRUCTURE_ERROR
    assert not os.path.exists(handle.job_dir)
    assert not manager._handles


def test_duplicate_live_handle_is_rejected_in_memory(tmp_path):
    adapter = Adapter()
    manager = _manager(tmp_path, adapter)
    manager.launch(_plan(tmp_path))

    with pytest.raises(SlurmLauncherError, match="already has a live Slurm handle"):
        manager.launch(_plan(tmp_path))

    assert len([call for call in adapter.calls if call[0] == "submit"]) == 1


@pytest.mark.parametrize(
    "probes, succeeds",
    [
        ([_command(stdout="")], True),
        ([_command(returncode=1), _command(stdout="")], True),
        ([_command(returncode=1), _command(returncode=1), _command(returncode=1)], False),
    ],
)
def test_accounting_probe_is_required_and_briefly_retried(tmp_path, monkeypatch, probes, succeeds):
    adapter = Adapter()
    adapter.probes = probes
    manager = _manager(tmp_path, adapter)
    monkeypatch.setattr("nvflare.app_opt.job_launcher.slurm.manager.time.sleep", lambda _: None)

    if succeeds:
        manager._require_accounting()
    else:
        with pytest.raises(UnsafeComponentError, match="slurmdbd"):
            manager._require_accounting()


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.app_opt.job_launcher.slurm.manager",
    )


def test_real_slurm_handle_cancel_observation_fits_default_parent_cleanup_bound(tmp_path):
    import threading

    from nvflare.apis.fl_constant import RunProcessKey
    from nvflare.private.fed.client.client_executor import _RUN_STATE_KEY, JobExecutor, _PendingJobHandle, _RunState
    from tests.timing_utils import ThreadGroup

    adapter = Adapter()
    manager = _manager(tmp_path, adapter)
    manager.config = replace(manager.config, poll_interval=10.0)
    waiting = threading.Event()
    completed = threading.Event()
    results = []
    active = adapter.active_by_id

    def query(*args, **kwargs):
        result = active(*args, **kwargs)
        if sum(call[0] == "live" for call in adapter.calls) == 2:
            waiting.set()  # Cancellation and the first wait query saw the allocation alive.
        return result

    adapter.active_by_id = query
    adapter.live = [
        _query(LookupStatus.FOUND, _record()),
        _query(LookupStatus.FOUND, _record()),
        _query(LookupStatus.NOT_FOUND),
    ]
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="CANCELLED"))
    handle = manager.launch(_plan(tmp_path))
    pending = _PendingJobHandle()
    pending.attach(handle)
    executor = JobExecutor(MagicMock(), str(tmp_path / "startup"))
    assert executor.job_launch_cleanup_timeout == handle.poll_interval == 10.0
    state = _RunState(monitor_args=(executor.client, "job-1", None, None, None, str(tmp_path), MagicMock()))
    executor.run_processes["job-1"] = {RunProcessKey.JOB_HANDLE: pending, _RUN_STATE_KEY: state}

    def cleanup():
        results.append(executor._cleanup_failed_launch("job-1", pending))
        completed.set()

    try:
        with ThreadGroup() as threads:
            try:
                threads.start(cleanup)
                assert waiting.wait(5)
                # Completion watchdog, not a scheduler-release deadline. The former
                # 10s wait cannot pass this guard; cancellation should requery in 1s.
                assert completed.wait(5)
                assert results == [True]
                assert handle.terminal_result == JobReturnCode.ABORTED
                assert not manager._handles
                assert not Path(handle.job_dir).exists()
            finally:
                # Drive genuine terminal scheduler evidence to wake the real handle,
                # including when testing the old implementation's long wait.
                adapter.live = _query(LookupStatus.NOT_FOUND)
                handle.accounting_last_query = float("-inf")
                handle.poll()
    finally:
        state.handoff.set()
        if state.monitor and state.monitor.ident:
            state.monitor.join(5)
            assert not state.monitor.is_alive()
        if pending.cancel_call and pending.cancel_call.thread.ident:
            pending.cancel_call.thread.join(5)
            assert not pending.cancel_call.thread.is_alive()


def test_cancel_fast_polling_backs_off_without_synthesizing_settlement(tmp_path):
    clock = Clock()
    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record(state="COMPLETING"))
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="CANCELLED"))
    manager = _manager(tmp_path, adapter, monotonic=clock)
    manager.config = replace(manager.config, poll_interval=10.0)
    handle = manager.launch(_plan(tmp_path))
    waits = []
    query_times = []
    active = adapter.active_by_id

    def query(*args, **kwargs):
        query_times.append(clock.value)
        return active(*args, **kwargs)

    class PolicyCondition:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def notify_all(self):
            pass

        def wait(self, timeout):
            waits.append(timeout)
            assert len(waits) <= 15, "cancellation polling never returned to poll_interval"
            clock.value += timeout
            # A repeated cancellation request must not refresh the fast window.
            handle._request_cancel()
            assert handle.terminal_result is None
            assert manager._handles["job-1"] is handle
            if clock.value >= 30:
                adapter.live = _query(LookupStatus.NOT_FOUND)

    adapter.active_by_id = query
    handle.condition = PolicyCondition()
    handle.terminate()
    handle.wait()
    assert waits == [1.0] * 10 + [10.0, 10.0]
    assert query_times[-3:] == [10.0, 20.0, 30.0]
    assert len(query_times) == 14  # Includes terminate()'s initial query.
    assert sum(call[0] == "cancel" for call in adapter.calls) == 1
    assert handle.terminal_result == JobReturnCode.ABORTED
    assert not manager._handles


def test_cancel_request_wakes_a_handle_already_waiting_at_normal_poll_interval(tmp_path):
    import threading

    from tests.timing_utils import ThreadGroup

    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record())
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="CANCELLED"))
    manager = _manager(tmp_path, adapter)
    manager.config = replace(manager.config, poll_interval=10.0)
    handle = manager.launch(_plan(tmp_path))
    waiting = threading.Event()
    finished = threading.Event()

    class ObservedCondition(threading.Condition):
        def wait(self, timeout=None):
            # The caller holds this condition lock. A concurrent cancel cannot
            # acquire it until super().wait() atomically releases it to wait.
            waiting.set()
            return super().wait(timeout)

    handle.condition = ObservedCondition()

    def observe():
        handle.wait()
        finished.set()

    with ThreadGroup() as threads:
        try:
            threads.start(observe)
            assert waiting.wait(5)
            adapter.live = _query(LookupStatus.NOT_FOUND)
            handle._request_cancel(user_abort=True)
            assert finished.wait(5)
            assert handle.terminal_result == JobReturnCode.ABORTED
        finally:
            adapter.live = _query(LookupStatus.NOT_FOUND)
            handle.accounting_last_query = float("-inf")
            handle.poll()  # Native terminal evidence also wakes the waiter on failure.


@pytest.mark.parametrize("raises", [False, True], ids=["unavailable", "exception"])
def test_cancellation_retries_until_accepted_then_only_observes(tmp_path, raises):
    adapter = Adapter()
    adapter.live = _query(LookupStatus.FOUND, _record(state="RUNNING"))
    manager = _manager(tmp_path, adapter)
    handle = manager.launch(_plan(tmp_path))
    attempts = []

    def cancel(job_id, timeout):
        attempts.append((job_id, timeout))
        if len(attempts) == 1:
            if raises:
                raise RuntimeError("transient scancel failure")
            return _query(LookupStatus.UNAVAILABLE)
        if len(attempts) == 2:
            return _query(LookupStatus.UNAVAILABLE)
        return _query(LookupStatus.FOUND)

    adapter.cancel = cancel
    if raises:
        with pytest.raises(RuntimeError, match="transient scancel failure"):
            handle.terminate()
    else:
        handle.terminate()
    assert not handle.cancel_accepted
    handle.poll()
    assert not handle.cancel_accepted
    handle.poll()
    assert handle.cancel_accepted
    assert len(attempts) == 3
    adapter.live = _query(LookupStatus.FOUND, _record(state="COMPLETING"))
    for _ in range(5):
        handle.terminate()
        assert handle.poll() == JobReturnCode.UNKNOWN
    assert len(attempts) == 3
    assert manager._handles["job-1"] is handle
    assert handle.terminal_result is None
    adapter.live = _query(LookupStatus.NOT_FOUND)
    adapter.accounting_id = _query(LookupStatus.FOUND, _record(state="CANCELLED"))
    assert handle.poll() == JobReturnCode.ABORTED
    assert not manager._handles
