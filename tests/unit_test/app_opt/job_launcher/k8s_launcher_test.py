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

import copy
import json
import logging
import os
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

try:
    import kubernetes.utils.quantity as _k8s_quantity
except ImportError:
    _k8s_quantity = None

_k8s_mock = ModuleType("kubernetes")
_k8s_client = ModuleType("kubernetes.client")
_k8s_config = ModuleType("kubernetes.config")
_k8s_rest = ModuleType("kubernetes.client.rest")
_k8s_api = ModuleType("kubernetes.client.api")
_k8s_core = ModuleType("kubernetes.client.api.core_v1_api")


class _FakeApiException(Exception):
    def __init__(self, status=None, reason=None, http_resp=None):
        self.status = status
        self.reason = reason


_k8s_rest.ApiException = _FakeApiException
_k8s_client.Configuration = MagicMock()  # instance so .set_default() is auto-mocked
_k8s_client.rest = _k8s_rest
_k8s_client.api = _k8s_api
_k8s_core.CoreV1Api = MagicMock
_k8s_api.core_v1_api = _k8s_core
_k8s_mock.config = _k8s_config
_k8s_mock.client = _k8s_client

_K8S_MODULES = {
    "kubernetes": _k8s_mock,
    "kubernetes.config": _k8s_config,
    "kubernetes.client": _k8s_client,
    "kubernetes.client.rest": _k8s_rest,
    "kubernetes.client.api": _k8s_api,
    "kubernetes.client.api.core_v1_api": _k8s_core,
}

if _k8s_quantity is not None:
    _K8S_MODULES["kubernetes.utils.quantity"] = _k8s_quantity


@pytest.fixture(autouse=True)
def _isolate_kubernetes_modules(monkeypatch):
    # The SDK is imported lazily by the resident launcher. Keep these stubs
    # local to its tests so other backends can use the real SDK utilities.
    # Restore only SDK entries: restoring all of sys.modules evicts lazily
    # imported NVFlare modules but leaves stale references on their packages.
    for name, module in _K8S_MODULES.items():
        monkeypatch.setitem(sys.modules, name, module)


from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, JobConstants, ReservedKey, RunProcessKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.job_launcher_spec import JobProcessArgs, JobProcessEnv, JobReturnCode
from nvflare.apis.workspace import Workspace
from nvflare.app_opt.job_launcher.k8s_launcher import (
    CJ_SETTLEMENT_FINALIZER,
    JOB_RETURN_CODE_MAPPING,
    POD_STATE_MAPPING,
    WORKSPACE_MOUNT_PATH,
    ClientK8sJobLauncher,
    JobState,
    K8sJobHandle,
    PodPhase,
    _job_args_dict,
    job_pod_name,
    job_workspace_subpath,
    site_name_to_rfc1123,
    study_dataset_volume_name,
    task_security_context,
    uuid4_to_rfc1123,
)
from nvflare.app_opt.job_launcher.workspace_cell_transfer import ENV_WORKSPACE_OWNER_FQCN, ENV_WORKSPACE_TRANSFER_TOKEN
from nvflare.fuel.common.exit_codes import ProcessExitCode
from tests.timing_utils import isolate_time

_DEFAULT_DATA_VOLUME_NAME = study_dataset_volume_name("study-a", "training")

_DEFAULT_VOLUME_MOUNT_LIST = [
    {"name": "workspace-job", "mountPath": WORKSPACE_MOUNT_PATH},
    {"name": "startup-kit", "mountPath": f"{WORKSPACE_MOUNT_PATH}/startup", "readOnly": True},
    {"name": _DEFAULT_DATA_VOLUME_NAME, "mountPath": "/data/study-a/training", "readOnly": True},
]

_DEFAULT_VOLUME_LIST = [
    {"name": "workspace-job", "emptyDir": {}},
    {"name": "startup-kit", "secret": {"secretName": f"nvflare-job-startup-{site_name_to_rfc1123('site1')}"}},
    {"name": _DEFAULT_DATA_VOLUME_NAME, "persistentVolumeClaim": {"claimName": "data-pvc"}},
]


def _make_job_config(**overrides):
    cfg = {
        "name": "test-job-123",
        "image": "nvflare/nvflare:test",
        "container_name": "container-test-job-123",
        "command": "nvflare.private.fed.app.client.worker_process",
        "volume_mount_list": _DEFAULT_VOLUME_MOUNT_LIST,
        "volume_list": _DEFAULT_VOLUME_LIST,
        "module_args": {"-m": "val_m", "-w": "val_w"},
        "set_list": ["key1=val1", "key2=val2"],
        "resources": {"limits": {"nvidia.com/gpu": 1}},
    }
    cfg.update(overrides)
    return cfg


def _make_api_instance():
    return MagicMock()


def _model_secret_deletion(api, secret):
    """Default API boundary: accepted UID-fenced DELETE makes the Secret absent.

    Individual fault cases override the DELETE side effect to retain finalizers,
    lose replies or fail requests. Clearing that fault restores this behavior.
    """
    api.read_namespaced_secret.return_value = secret

    def delete(**kwargs):
        if kwargs["body"]["preconditions"]["uid"] != secret.metadata.uid:
            raise _FakeApiException(status=409)
        api.read_namespaced_secret.side_effect = _FakeApiException(status=404)

    api.delete_namespaced_secret = Mock(wraps=delete)


def _make_condition(type_, status, reason=None, message=None):
    condition = Mock()
    condition.type = type_
    condition.status = status
    condition.reason = reason
    condition.message = message
    return condition


def _make_waiting_container_status(reason, message=None):
    waiting = Mock()
    waiting.reason = reason
    waiting.message = message
    state = Mock()
    state.waiting = waiting
    container_status = Mock()
    container_status.state = state
    return container_status


def _make_terminated_container_status(name, exit_code):
    container_status = Mock(state=Mock(terminated=Mock(exit_code=exit_code)))
    container_status.name = name
    return container_status


def _make_pod_response(phase=PodPhase.PENDING.value, conditions=None, node_name=None, container_statuses=None):
    resp = Mock()
    resp.metadata.uid = "cj-uid"
    resp.metadata.finalizers = []
    resp.spec = SimpleNamespace(
        node_name=node_name or "node-1",
        containers=[SimpleNamespace(name="container-test-job-123")],
        init_containers=[],
        ephemeral_containers=[],
    )
    resp.status.reason = None
    resp.status.ephemeral_container_statuses = []
    terminal = phase in ("Succeeded", "Failed")
    if terminal:
        conditions = conditions or [_make_condition("PodReadyToStartContainers", "False")]
        if container_statuses is None:
            container_statuses = [
                _make_terminated_container_status("container-test-job-123", 0 if phase == "Succeeded" else 9)
            ]
    resp.status.phase = phase
    resp.status.conditions = conditions or []
    resp.status.node_name = node_name
    resp.status.container_statuses = container_statuses or []
    resp.status.init_container_statuses = []
    return resp


def _make_resource_pending_pod(resource="cpu"):
    return _make_pod_response(
        conditions=[
            _make_condition(
                "PodScheduled",
                "False",
                "Unschedulable",
                f"0/1 nodes are available: 1 Insufficient {resource}.",
            )
        ]
    )


def _make_container_creating_pod():
    return _make_pod_response(
        node_name="node-1",
        conditions=[_make_condition("PodScheduled", "True")],
        container_statuses=[_make_waiting_container_status("ContainerCreating")],
    )


def _make_event(reason, message=None, event_type="Warning", last_timestamp=None):
    event = Mock()
    event.reason = reason
    event.message = message
    event.type = event_type
    event.last_timestamp = last_timestamp
    return event


def _make_event_list(events):
    event_list = Mock()
    event_list.items = events
    return event_list


def _set_pod_events(api, events):
    event_list = _make_event_list(events)
    api.list_namespaced_event.return_value = event_list


def _make_handle(job_id="job-1", api=None, cfg=None, **kwargs):
    if api is None:
        api = _make_api_instance()
    if cfg is None:
        cfg = _make_job_config()
    handle = K8sJobHandle(job_id, api, cfg, **kwargs)
    handle.job_id = job_id
    handle.pod_uid = "cj-uid"
    return handle


# ---------------------------------------------------------------------------
# uuid4_to_rfc1123
# ---------------------------------------------------------------------------
class TestUuid4ToRfc1123:
    def test_lowercase(self):
        assert uuid4_to_rfc1123("ABCD-1234") == "abcd-1234"

    def test_strips_invalid_chars(self):
        assert uuid4_to_rfc1123("abc_def.ghi") == "abcdefghi"

    def test_prefixes_leading_digit(self):
        result = uuid4_to_rfc1123("1234-abcd")
        assert result[0] == "j"
        assert result == "j1234-abcd"

    def test_strips_trailing_hyphens(self):
        assert uuid4_to_rfc1123("abc-") == "abc"

    def test_strips_trailing_hyphen_exposed_by_truncation(self):
        # 62 'a's followed by '-' followed by more chars: truncation exposes the hyphen
        name = "a" * 62 + "-" + "b" * 10
        result = uuid4_to_rfc1123(name)
        assert not result.endswith("-"), f"trailing hyphen in {result!r}"
        assert len(result) == 62

    def test_truncates_to_63_chars(self):
        long_str = "a" * 100
        assert len(uuid4_to_rfc1123(long_str)) == 63

    def test_typical_uuid_gets_prefixed(self):
        result = uuid4_to_rfc1123("550e8400-e29b-41d4-a716-446655440000")
        assert result == "j550e8400-e29b-41d4-a716-446655440000"

    def test_letter_leading_uuid_no_prefix(self):
        result = uuid4_to_rfc1123("abcd1234-e29b-41d4-a716-446655440000")
        assert result == "abcd1234-e29b-41d4-a716-446655440000"

    def test_empty_string(self):
        assert uuid4_to_rfc1123("") == ""


class TestSiteNameToRfc1123:
    def test_site_name_collision_gets_distinct_suffixes(self):
        assert site_name_to_rfc1123("site#1") != site_name_to_rfc1123("site1")


class TestJobPodName:
    def test_includes_site_suffix(self):
        pod_name = job_pod_name("job-123", "site-1")
        assert pod_name == f"job-123-{site_name_to_rfc1123('site-1', max_length=20)}"

    def test_same_job_id_has_distinct_pods_for_different_sites(self):
        assert job_pod_name("job-123", "server") != job_pod_name("job-123", "client")

    def test_truncates_to_k8s_label_limit(self):
        pod_name = job_pod_name("j" + "a" * 100, "site-1")
        assert len(pod_name) == 63
        assert not pod_name.endswith("-")


# ---------------------------------------------------------------------------
# Mapping tables
# ---------------------------------------------------------------------------
class TestPodStateMapping:
    def test_all_phases_mapped(self):
        for phase in PodPhase:
            assert phase.value in POD_STATE_MAPPING

    def test_pending_maps_to_starting(self):
        assert POD_STATE_MAPPING[PodPhase.PENDING.value] == JobState.STARTING

    def test_running_maps_to_running(self):
        assert POD_STATE_MAPPING[PodPhase.RUNNING.value] == JobState.RUNNING

    def test_succeeded_maps_to_succeeded(self):
        assert POD_STATE_MAPPING[PodPhase.SUCCEEDED.value] == JobState.SUCCEEDED

    def test_failed_maps_to_terminated(self):
        assert POD_STATE_MAPPING[PodPhase.FAILED.value] == JobState.TERMINATED


class TestJobReturnCodeMapping:
    def test_all_job_states_mapped(self):
        for state in JobState:
            assert state in JOB_RETURN_CODE_MAPPING

    def test_succeeded_maps_to_success(self):
        assert JOB_RETURN_CODE_MAPPING[JobState.SUCCEEDED] == JobReturnCode.SUCCESS

    def test_terminated_maps_to_aborted(self):
        assert JOB_RETURN_CODE_MAPPING[JobState.TERMINATED] == JobReturnCode.ABORTED

    def test_running_maps_to_unknown(self):
        assert JOB_RETURN_CODE_MAPPING[JobState.RUNNING] == JobReturnCode.UNKNOWN


# ---------------------------------------------------------------------------
# K8sJobHandle
# ---------------------------------------------------------------------------
class TestK8sJobHandle:
    # -- construction ---------------------------------------------------------
    def test_init_raises_on_missing_command(self):
        cfg = _make_job_config()
        del cfg["command"]
        with pytest.raises(ValueError, match="command"):
            K8sJobHandle("job-1", _make_api_instance(), cfg)

    def test_init_raises_on_empty_command(self):
        cfg = _make_job_config(command="")
        with pytest.raises(ValueError, match="command"):
            K8sJobHandle("job-1", _make_api_instance(), cfg)

    def test_stuck_count_starts_at_zero(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg, timeout=30)
        assert handle._stuck_count == 0

    def test_pending_timeout_is_independent_from_launch_timeout(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg, timeout=30)
        assert handle._pending_timeout_secs == 120
        assert handle.pending_timeout == 120

    def test_pending_timeout_secs_uses_pending_timeout_when_no_timeout(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg, timeout=None)
        assert handle._pending_timeout_secs == 120

    def test_pending_timeout_secs_uses_custom_pending_timeout(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg, timeout=None, pending_timeout=60)
        assert handle._pending_timeout_secs == 60

    # -- manifest -------------------------------------------------------------
    def test_manifest_metadata_name(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        assert handle.get_manifest()["metadata"]["name"] == "test-job-123"

    def test_manifest_container_image(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert container["image"] == "nvflare/nvflare:test"

    def test_manifest_container_name(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert container["name"] == "container-test-job-123"

    def test_manifest_raises_on_missing_image(self):
        cfg = _make_job_config()
        del cfg["image"]
        with pytest.raises(ValueError, match="image"):
            K8sJobHandle("job-1", _make_api_instance(), cfg)

    def test_manifest_raises_on_empty_image(self):
        cfg = _make_job_config(image="")
        with pytest.raises(ValueError, match="image"):
            K8sJobHandle("job-1", _make_api_instance(), cfg)

    def test_manifest_default_container_name(self):
        cfg = _make_job_config()
        del cfg["container_name"]
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert container["name"] == "nvflare_job"

    def test_manifest_template_prefers_nvflare_job_over_unnamed_first_container(self):
        cfg = _make_job_config()
        del cfg["container_name"]
        pod_manifest_template = {
            "apiVersion": "v1",
            "kind": "Pod",
            "spec": {
                "containers": [
                    {"image": "sidecar:v1"},
                    {"name": "nvflare_job", "image": "template-image"},
                ]
            },
        }

        handle = K8sJobHandle("job-1", _make_api_instance(), cfg, pod_manifest_template=pod_manifest_template)

        containers = handle.get_manifest()["spec"]["containers"]
        assert containers[0] == {"image": "sidecar:v1"}
        assert containers[1]["name"] == "nvflare_job"
        assert containers[1]["image"] == "nvflare/nvflare:test"
        assert containers[1]["command"] == ["/usr/local/bin/python"]
        assert "nvflare.private.fed.app.client.worker_process" in containers[1]["args"]

    def test_manifest_restart_policy(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        assert handle.get_manifest()["spec"]["restartPolicy"] == "Never"

    def test_manifest_image_pull_secrets(self):
        cfg = _make_job_config(image_pull_secrets=["job-regcred", "site.registry.example.com"])
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        assert handle.get_manifest()["spec"]["imagePullSecrets"] == [
            {"name": "job-regcred"},
            {"name": "site.registry.example.com"},
        ]

    def test_manifest_volumes(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        volumes = handle.get_manifest()["spec"]["volumes"]
        assert len(volumes) == 3
        vol_map = {v["name"]: v for v in volumes}
        assert "emptyDir" in vol_map["workspace-job"]
        assert "secret" in vol_map["startup-kit"]
        assert vol_map[_DEFAULT_DATA_VOLUME_NAME]["persistentVolumeClaim"]["claimName"] == "data-pvc"

    def test_manifest_volume_mounts(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert container["volumeMounts"] == _DEFAULT_VOLUME_MOUNT_LIST

    def test_manifest_args_contain_command(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        args = handle.get_manifest()["spec"]["containers"][0]["args"]
        assert "-u" in args
        assert "-m" in args
        assert "nvflare.private.fed.app.client.worker_process" in args

    def test_manifest_args_contain_module_args(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        args = handle.get_manifest()["spec"]["containers"][0]["args"]
        assert "val_m" in args
        assert "val_w" in args

    def test_manifest_args_contain_set_list(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        args = handle.get_manifest()["spec"]["containers"][0]["args"]
        assert "--set" in args
        assert "key1=val1" in args
        assert "key2=val2" in args

    def test_manifest_no_set_list(self):
        cfg = _make_job_config()
        cfg["set_list"] = None
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        args = handle.get_manifest()["spec"]["containers"][0]["args"]
        assert "--set" not in args

    def test_manifest_none_module_args_skipped(self):
        cfg = _make_job_config(module_args={"-a": "keep", "-b": None})
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        args = handle.get_manifest()["spec"]["containers"][0]["args"]
        assert "-a" in args
        assert "keep" in args
        assert "-b" not in args

    def test_manifest_non_string_module_arg_values_are_stringified(self):
        cfg = _make_job_config(module_args={"-p": 8080, "-n": 42})
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        args = handle.get_manifest()["spec"]["containers"][0]["args"]
        assert "8080" in args
        assert "42" in args
        assert all(isinstance(a, str) for a in args), "all container args must be str"

    def test_manifest_missing_module_args_produces_empty_args_list(self):
        cfg = _make_job_config()
        cfg["module_args"] = None
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        assert handle.get_manifest()["spec"]["containers"][0]["args"] == [
            "-u",
            "-m",
            cfg["command"],
            "--set",
            *cfg["set_list"],
        ]

    def test_manifest_gpu_resources(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert container["resources"]["limits"]["nvidia.com/gpu"] == 1

    def test_manifest_resources_passed_through_unconditionally(self):
        cfg = _make_job_config(resources={"limits": {"cpu": "500m"}})

        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert container["resources"] == {"limits": {"cpu": "500m"}}

    def test_manifest_no_gpu_resources(self):
        cfg = _make_job_config(resources={"limits": {}})

        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert container["resources"] == {"limits": {}}

    def test_manifest_no_resources_key(self):
        cfg = _make_job_config()
        del cfg["resources"]
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert "resources" not in container

    # -- PYTHONPATH env var ---------------------------------------------------

    def test_manifest_pythonpath_set_when_app_custom_folder_present(self):
        cfg = _make_job_config(env={"PYTHONPATH": "/custom/app"})
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert "env" in container
        env_map = {e["name"]: e["value"] for e in container["env"]}
        assert env_map["PYTHONPATH"] == "/custom/app"

    def test_manifest_pythonpath_value_is_string(self):
        cfg = _make_job_config(env={"PYTHONPATH": "/my/custom"})
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        env_map = {e["name"]: e["value"] for e in container["env"]}
        assert isinstance(env_map["PYTHONPATH"], str)

    def test_manifest_no_env_when_app_custom_folder_empty_string(self):
        cfg = _make_job_config(env={"PYTHONPATH": ""})
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert "env" not in container

    def test_manifest_no_env_when_no_env_key(self):
        cfg = _make_job_config()
        handle = K8sJobHandle("job-1", _make_api_instance(), cfg)
        container = handle.get_manifest()["spec"]["containers"][0]
        assert "env" not in container

    def test_get_manifest_returns_independent_copy(self):
        handle = K8sJobHandle("job-1", _make_api_instance(), _make_job_config())
        manifest = handle.get_manifest()
        # Mutate the returned copy at every mutable level
        manifest["metadata"]["name"] = "MUTATED"
        manifest["spec"]["containers"][0]["image"] = "MUTATED"
        manifest["spec"]["volumes"].clear()
        # Internal state must be unchanged
        internal = handle.pod_manifest
        assert internal["metadata"]["name"] == "test-job-123"
        assert internal["spec"]["containers"][0]["image"] == "nvflare/nvflare:test"
        assert len(internal["spec"]["volumes"]) > 0

    # -- poll -----------------------------------------------------------------
    def test_poll_returns_unknown_when_running(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        assert handle.poll() == JobReturnCode.UNKNOWN

    def test_poll_returns_success_when_succeeded(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.SUCCEEDED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        assert handle.poll() == JobReturnCode.SUCCESS

    def test_poll_returns_aborted_when_failed(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.FAILED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        assert handle.poll() == JobReturnCode.ABORTED

    def test_poll_uses_terminal_state_if_set(self):
        api = _make_api_instance()
        handle = _make_handle(api=api)
        handle.terminal_state = JobState.TERMINATED
        handle._resources_released = True
        assert handle.poll() == JobReturnCode.ABORTED
        api.read_namespaced_pod.assert_not_called()

    def test_poll_removes_workspace_job_on_terminal_state(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.SUCCEEDED.value)
        api.read_namespaced_pod.return_value = resp
        ws_transfer = Mock()
        handle = _make_handle(api=api, workspace_transfer=ws_transfer, workspace_job_id="job-raw")
        assert handle.poll() == JobReturnCode.SUCCESS
        ws_transfer.remove_job.assert_called_once_with("job-raw")

    # -- terminate ------------------------------------------------------------
    @pytest.mark.parametrize(
        "error", [None, _FakeApiException(status=404), _FakeApiException(status=500), ConnectionError()]
    )
    def test_terminate_keeps_ownership_until_shutdown(self, error):
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_pod_response(phase="Running")
        api.delete_namespaced_pod.side_effect = error
        transfer = Mock()
        handle = _make_handle(api=api, workspace_transfer=transfer, workspace_job_id="job-raw")
        owner = handle.task_owner = Mock()
        handle.credential_secret_name = "credentials"
        handle.terminate()
        api.delete_namespaced_pod.assert_called_once_with(
            name="job-1", namespace="default", body={"preconditions": {"uid": "cj-uid"}}, _request_timeout=10.0
        )
        assert handle.terminal_state is None
        assert handle.poll() == JobReturnCode.UNKNOWN
        owner.close.assert_called()
        owner.release.assert_not_called()
        transfer.remove_job.assert_not_called()
        api.delete_namespaced_secret.assert_not_called()
        assert handle.credential_secret_name == "credentials"

    @pytest.mark.parametrize("namespace,pod_name", [("default", "job-1-site-1"), ("custom-ns", "job-1")])
    def test_terminate_uses_exact_pod_identity(self, namespace, pod_name):
        handle = _make_handle(namespace=namespace, pod_name=pod_name)
        handle.terminate()
        handle.api_instance.delete_namespaced_pod.assert_called_once_with(
            name=pod_name, namespace=namespace, body={"preconditions": {"uid": "cj-uid"}}, _request_timeout=10.0
        )

    # -- _query_phase ---------------------------------------------------------
    def test_query_phase_returns_none_on_api_error(self):
        api = _make_api_instance()
        api.read_namespaced_pod.side_effect = _FakeApiException(status=500, reason="Error")
        handle = _make_handle(api=api)
        assert handle._query_phase() is None

    def test_query_phase_returns_none_on_generic_exception(self):
        api = _make_api_instance()
        api.read_namespaced_pod.side_effect = RuntimeError("connection lost")
        handle = _make_handle(api=api)
        assert handle._query_phase() is None

    def test_query_phase_keeps_missing_pod_unconfirmed(self):
        api = _make_api_instance()
        api.read_namespaced_pod.side_effect = _FakeApiException(status=404, reason="Not Found")
        handle = _make_handle(api=api)

        assert handle._query_phase() is None
        assert handle.terminal_state is None

    def test_query_phase_tolerates_launched_pod_without_status(self):
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = SimpleNamespace(
            metadata=SimpleNamespace(uid="cj-uid"), spec=SimpleNamespace(node_name="node-1"), status=None
        )
        handle = _make_handle(api=api)
        handle.pod_uid = "cj-uid"

        assert handle._query_phase() is None

    def test_pod_removed_without_shutdown_evidence_remains_unconfirmed(self):
        api = _make_api_instance()
        api.read_namespaced_pod.side_effect = _FakeApiException(status=404, reason="Not Found")
        handle = _make_handle(api=api)

        assert handle.poll() == JobReturnCode.UNKNOWN

    def test_pod_missing_during_requested_termination_is_not_shutdown_evidence(self):
        # The monitor can read 404 while terminate() is still deleting the Pod.
        api = _make_api_instance()
        api.read_namespaced_pod.side_effect = _FakeApiException(status=404, reason="Not Found")
        handle = _make_handle(api=api)
        polled_during_delete = []
        api.delete_namespaced_pod.side_effect = lambda **_kwargs: polled_during_delete.append(handle.poll())

        handle.terminate()

        assert polled_during_delete == [JobReturnCode.UNKNOWN]
        assert handle.poll() == JobReturnCode.UNKNOWN

    def test_query_phase_uses_pod_name_when_supplied(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        api.read_namespaced_pod.return_value = resp
        handle = K8sJobHandle("job-1", api, _make_job_config(), pod_name="job-1-site-1")
        handle.pod_uid = "cj-uid"
        assert handle._query_phase() == PodPhase.RUNNING.value
        api.read_namespaced_pod.assert_called_once_with(name="job-1-site-1", namespace="default", _request_timeout=10.0)

    def test_query_phase_returns_none_when_phase_missing(self):
        api = _make_api_instance()
        resp = Mock()
        resp.status.phase = None
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        assert handle._query_phase() is None

    # -- _stuck_in_pending ----------------------------------------------------
    def test_stuck_in_pending_returns_true_at_pending_timeout(self):
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), pending_timeout=5)
        assert handle._stuck_in_pending(PodPhase.PENDING.value, now=0) is False
        assert handle._stuck_in_pending(PodPhase.PENDING.value, now=5) is True

    def test_stuck_in_pending_returns_false_before_pending_timeout(self):
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), pending_timeout=5)
        assert handle._stuck_in_pending(PodPhase.PENDING.value, now=0) is False
        assert handle._stuck_in_pending(PodPhase.PENDING.value, now=4.9) is False

    def test_stuck_in_pending_returns_true_immediately_when_pending_timeout_zero(self):
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), pending_timeout=0)
        assert handle._stuck_in_pending(PodPhase.PENDING.value, now=0) is True

    def test_stuck_in_pending_returns_false_for_non_pending(self):
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), timeout=5)
        handle._stuck_count = 9999
        assert handle._stuck_in_pending(PodPhase.RUNNING.value) is False

    def test_stuck_in_pending_resets_count_on_non_pending(self):
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), timeout=5)
        handle._stuck_count = 3
        handle._stuck_in_pending(PodPhase.RUNNING.value)
        assert handle._stuck_count == 0

    def test_stuck_in_pending_increments_count(self):
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), timeout=100)
        initial = handle._stuck_count
        handle._stuck_in_pending(PodPhase.PENDING.value)
        assert handle._stuck_count == initial + 1

    def test_stuck_in_pending_ignores_unobserved_phase(self):
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), timeout=None, pending_timeout=2)
        handle._pending_since = 0
        handle._stuck_count = 1

        assert handle._stuck_in_pending(None) is False
        assert handle._pending_since == 0
        assert handle._stuck_count == 1

    def test_stuck_in_pending_does_not_count_unknown(self):
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), timeout=None, pending_timeout=2)

        assert handle._stuck_in_pending(PodPhase.UNKNOWN.value, now=0) is False
        assert handle._stuck_in_pending(PodPhase.UNKNOWN.value, now=2) is False

    def test_stuck_in_pending_returns_false_when_under_max(self):
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), timeout=None, pending_timeout=100)
        assert handle._stuck_in_pending(PodPhase.PENDING.value) is False

    def test_stuck_in_pending_never_fires_when_pending_timeout_none(self):
        # pending_timeout=None with timeout=None disables resource-shortage stuck detection.
        api = _make_api_instance()
        handle = K8sJobHandle("job-1", api, _make_job_config(), timeout=None, pending_timeout=None)
        assert handle._pending_timeout_secs is None
        # Drive _stuck_count very high — must not raise and must return False
        handle._stuck_count = 10_000
        assert handle._stuck_in_pending(PodPhase.PENDING.value) is False
        assert handle._stuck_in_pending(PodPhase.UNKNOWN.value) is False

    # -- wait -----------------------------------------------------------------
    def test_wait_returns_immediately_if_terminal_state_set(self):
        api = _make_api_instance()
        handle = _make_handle(api=api)
        handle.terminal_state = JobState.TERMINATED
        handle._resources_released = True
        handle.wait()
        api.read_namespaced_pod.assert_not_called()

    def test_wait_is_bounded_when_pod_disappears_without_shutdown(self):
        handle = _make_handle()
        handle.api_instance.read_namespaced_pod.side_effect = _FakeApiException(status=404)
        with _launcher_clock() as clock, pytest.raises(TimeoutError):
            handle.wait()
        assert clock.now == 60
        assert handle.terminal_state is None

    def test_wait_persists_succeeded_terminal_state(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.SUCCEEDED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        handle.wait()
        assert handle.terminal_state == JobState.SUCCEEDED

    def test_wait_persists_terminated_terminal_state(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.FAILED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        handle.wait()
        assert handle.terminal_state == JobState.TERMINATED

    @pytest.mark.parametrize(
        "exit_code",
        [
            ProcessExitCode.EXCEPTION,
            ProcessExitCode.UNSAFE_COMPONENT,
            ProcessExitCode.CONFIG_ERROR,
            ProcessExitCode.INFRASTRUCTURE_ERROR,
        ],
    )
    def test_wait_preserves_deliberate_process_exit_code(self, exit_code):
        api = _make_api_instance()
        resp = _make_pod_response(
            phase=PodPhase.FAILED.value,
            container_statuses=[_make_terminated_container_status("container-test-job-123", exit_code)],
        )
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)

        handle.wait()

        assert handle.poll() == exit_code

    def test_wait_reports_sigkill_as_execution_error(self):
        api = _make_api_instance()
        resp = _make_pod_response(
            phase=PodPhase.FAILED.value,
            container_statuses=[_make_terminated_container_status("container-test-job-123", 137)],
        )
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)

        handle.wait()

        assert handle.poll() == JobReturnCode.EXECUTION_ERROR

    def test_wait_poll_consistent_after_wait(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.SUCCEEDED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        handle.wait()
        assert handle.poll() == JobReturnCode.SUCCESS

    def test_wait_removes_workspace_job_on_terminal_state(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.SUCCEEDED.value)
        api.read_namespaced_pod.return_value = resp
        ws_transfer = Mock()
        handle = _make_handle(api=api, workspace_transfer=ws_transfer, workspace_job_id="job-raw")
        handle.wait()
        ws_transfer.remove_job.assert_called_once_with("job-raw")

    def test_wait_retains_pending_pod_after_pending_timeout(self):
        handle = _make_handle(pending_timeout=0)
        handle.api_instance.read_namespaced_pod.return_value = _make_resource_pending_pod()
        with _launcher_clock() as clock, pytest.raises(TimeoutError):
            handle.wait()
        assert clock.now == 60
        handle.api_instance.delete_namespaced_pod.assert_called_once()
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION
        assert handle.poll() == JobReturnCode.UNKNOWN

    def test_terminate_releases_workspace_once_after_shutdown(self):
        transfer = Mock()
        handle = _make_handle(workspace_transfer=transfer, workspace_job_id="job-raw")
        handle.terminate()
        transfer.remove_job.assert_not_called()
        handle.api_instance.read_namespaced_pod.return_value = _exited_cj(handle)
        handle.wait()
        handle.terminate()
        assert handle.poll() == JobReturnCode.ABORTED
        transfer.remove_job.assert_called_once_with("job-raw")

    def test_poll_honors_preserved_return_code_when_observed_state_becomes_terminal(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.FAILED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        resp.status.container_statuses = [
            _make_terminated_container_status("container-test-job-123", JobReturnCode.EXCEPTION)
        ]
        handle.terminal_return_code = JobReturnCode.EXCEPTION

        assert handle.poll() == JobReturnCode.EXCEPTION
        assert handle.terminal_state == JobState.TERMINATED

    def test_poll_deletes_pending_pod_immediately_when_pending_timeout_zero(self):
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_resource_pending_pod()
        handle = _make_handle(api=api, pending_timeout=0)

        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

        api.delete_namespaced_pod.assert_called_once()
        assert handle._termination_requested
        assert handle.terminal_state is None

    def test_poll_terminates_on_image_pull_backoff(self):
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_pod_response(
            node_name="node-1",
            conditions=[_make_condition("PodScheduled", "True")],
            container_statuses=[
                _make_waiting_container_status(
                    "ImagePullBackOff",
                    "Back-off pulling image",
                )
            ],
        )
        handle = _make_handle(api=api, pending_timeout=120)

        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

        api.delete_namespaced_pod.assert_called_once()
        assert handle._termination_requested
        assert handle.terminal_state is None

    # -- enter_states ---------------------------------------------------------
    def test_enter_states_returns_true_when_state_matches(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        assert handle.enter_states([JobState.RUNNING]) is True

    def test_enter_states_accepts_single_state(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.SUCCEEDED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        assert handle.enter_states(JobState.SUCCEEDED) is True

    def test_enter_states_returns_false_on_timeout(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.PENDING.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api, timeout=0)
        assert handle.enter_states([JobState.RUNNING]) is False

    def test_enter_states_terminates_on_timeout(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.PENDING.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api, timeout=0)
        handle.enter_states([JobState.RUNNING])
        api.delete_namespaced_pod.assert_called_once()
        assert handle._termination_requested
        assert handle.terminal_state is None

    def test_enter_states_timeout_poll_returns_exception(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.PENDING.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api, timeout=0)
        handle.enter_states([JobState.RUNNING])
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_deletes_pending_pod_after_pending_timeout(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0, 1.0, 2.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_resource_pending_pod()
        handle = _make_handle(
            api=api,
            timeout=None,
            pending_timeout=2,
            namespace="nvflare-test",
            pod_name="pending-resource-pod",
        )

        assert handle.enter_states([JobState.RUNNING]) is False

        assert api.read_namespaced_pod.call_count == 3
        api.delete_namespaced_pod.assert_called_once_with(
            name="pending-resource-pod",
            namespace="nvflare-test",
            body={"preconditions": {"uid": "cj-uid"}},
            _request_timeout=10.0,
        )
        assert handle._termination_requested
        assert handle.terminal_state is None
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_deletes_pending_pod_immediately_when_pending_timeout_zero(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_resource_pending_pod()
        handle = _make_handle(api=api, timeout=None, pending_timeout=0)

        assert handle.enter_states([JobState.RUNNING]) is False

        api.read_namespaced_pod.assert_called_once()
        api.delete_namespaced_pod.assert_called_once()
        assert handle._termination_requested
        assert handle.terminal_state is None
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_uses_event_resource_shortage_for_pending_timeout(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_pod_response()
        _set_pod_events(
            api,
            [_make_event("FailedScheduling", "0/1 nodes are available: 1 Insufficient nvidia.com/gpu.")],
        )
        handle = _make_handle(api=api, timeout=None, pending_timeout=0)

        assert handle.enter_states([JobState.RUNNING]) is False

        api.list_namespaced_event.assert_called_once_with(
            namespace="default",
            field_selector="involvedObject.name=job-1",
            _request_timeout=10.0,
        )
        api.delete_namespaced_pod.assert_called_once()
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_terminates_on_non_resource_scheduling_failure(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_pod_response(
            conditions=[
                _make_condition(
                    "PodScheduled",
                    "False",
                    "Unschedulable",
                    "0/1 nodes are available: pod has unbound immediate PersistentVolumeClaims.",
                )
            ]
        )
        handle = _make_handle(api=api, timeout=0, pending_timeout=120)

        assert handle.enter_states([JobState.RUNNING]) is False

        api.read_namespaced_pod.assert_called_once()
        api.delete_namespaced_pod.assert_called_once()
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_terminates_on_non_resource_failed_scheduling_event(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_pod_response()
        _set_pod_events(
            api,
            [_make_event("FailedScheduling", "0/1 nodes are available: pod did not match node affinity.")],
        )
        handle = _make_handle(api=api, timeout=None, pending_timeout=120)

        assert handle.enter_states([JobState.RUNNING]) is False

        api.delete_namespaced_pod.assert_called_once()
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_uses_latest_scheduling_event(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_pod_response()
        _set_pod_events(
            api,
            [
                _make_event(
                    "FailedScheduling",
                    "0/1 nodes are available: 1 Insufficient cpu.",
                    last_timestamp="2026-01-01T00:00:00Z",
                ),
                _make_event(
                    "FailedScheduling",
                    "0/1 nodes are available: pod did not match node affinity.",
                    last_timestamp="2026-01-01T00:01:00Z",
                ),
            ],
        )
        handle = _make_handle(api=api, timeout=None, pending_timeout=None)

        assert handle.enter_states([JobState.RUNNING]) is False

        api.delete_namespaced_pod.assert_called_once()
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_ignores_non_warning_failed_scheduling_event(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0, 1.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        running_resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        api.read_namespaced_pod.side_effect = [_make_pod_response(), running_resp]
        _set_pod_events(
            api,
            [_make_event("FailedScheduling", "non-warning scheduling event", event_type="Normal")],
        )
        handle = _make_handle(api=api, timeout=10, pending_timeout=0)

        assert handle.enter_states([JobState.RUNNING]) is True

        api.delete_namespaced_pod.assert_not_called()

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_waits_on_unrecognized_container_waiting_reason(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0, 1.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        unknown_waiting = _make_pod_response(
            node_name="node-1",
            conditions=[_make_condition("PodScheduled", "True")],
            container_statuses=[_make_waiting_container_status("ContainerStatusUnknown")],
        )
        running_resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        api.read_namespaced_pod.side_effect = [unknown_waiting, running_resp]
        handle = _make_handle(api=api, timeout=10, pending_timeout=0)

        assert handle.enter_states([JobState.RUNNING]) is True

        api.delete_namespaced_pod.assert_not_called()

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_terminates_on_recent_scheduled_warning_event(self, mock_time):
        mock_time.time.side_effect = [10.0, 10.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_container_creating_pod()
        _set_pod_events(
            api,
            [_make_event("FailedMount", "Unable to attach or mount volumes", last_timestamp=9.0)],
        )
        handle = _make_handle(api=api, timeout=None, pending_timeout=120)

        assert handle.enter_states([JobState.RUNNING]) is False

        api.delete_namespaced_pod.assert_called_once()
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_terminates_on_persistent_scheduled_warning_event(self, mock_time):
        mock_time.time.side_effect = [100.0, 100.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_container_creating_pod()
        _set_pod_events(
            api,
            [_make_event("FailedMount", "Unable to attach or mount volumes", last_timestamp=80.0)],
        )
        handle = _make_handle(api=api, timeout=None, pending_timeout=120)

        assert handle.enter_states([JobState.RUNNING]) is False

        api.delete_namespaced_pod.assert_called_once()
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_ignores_stale_scheduled_warning_event(self, mock_time):
        mock_time.time.side_effect = [120.0, 120.0, 121.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        running_resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        api.read_namespaced_pod.side_effect = [_make_container_creating_pod(), running_resp]
        _set_pod_events(
            api,
            [_make_event("FailedMount", "Unable to attach or mount volumes", last_timestamp=1.0)],
        )
        handle = _make_handle(api=api, timeout=20, pending_timeout=0)

        assert handle.enter_states([JobState.RUNNING]) is True

        api.delete_namespaced_pod.assert_not_called()

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_ignores_event_api_failure_for_normal_startup_delay(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0, 1.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        running_resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        api.read_namespaced_pod.side_effect = [_make_container_creating_pod(), running_resp]
        api.list_namespaced_event.side_effect = _FakeApiException(status=500, reason="Internal")
        handle = _make_handle(api=api, timeout=10, pending_timeout=0)

        assert handle.enter_states([JobState.RUNNING]) is True

        api.delete_namespaced_pod.assert_not_called()

    def test_enter_states_returns_false_on_terminal_pod_phase(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.FAILED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        assert handle.enter_states([JobState.RUNNING]) is False
        assert handle.terminal_state == JobState.TERMINATED

    def test_enter_states_returns_false_on_succeeded_when_waiting_for_running(self):
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.SUCCEEDED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api)
        assert handle.enter_states([JobState.RUNNING]) is False
        assert handle.terminal_state == JobState.SUCCEEDED

    def test_enter_states_is_bounded_when_pod_disappears(self):
        api = _make_api_instance()
        api.read_namespaced_pod.side_effect = _FakeApiException(status=404, reason="Not Found")
        handle = _make_handle(api=api, timeout=0, pending_timeout=120)

        assert handle.enter_states([JobState.RUNNING]) is False
        assert handle._termination_requested
        assert handle.terminal_state is None
        api.delete_namespaced_pod.assert_called_once()

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_terminates_immediately_on_unknown_phase(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_pod_response(phase=PodPhase.UNKNOWN.value)
        handle = _make_handle(api=api, timeout=None, pending_timeout=2)

        assert handle.enter_states([JobState.RUNNING]) is False
        assert handle._termination_requested
        assert handle.terminal_state is None
        assert api.read_namespaced_pod.call_count == 1
        api.delete_namespaced_pod.assert_called_once()
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time.sleep")
    def test_enter_states_does_not_count_api_errors_as_pending(self, mock_sleep):
        api = _make_api_instance()
        pending_resp = _make_resource_pending_pod()
        running_resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        api.read_namespaced_pod.side_effect = [
            pending_resp,
            _FakeApiException(status=500, reason="Internal"),
            running_resp,
        ]
        handle = _make_handle(api=api, timeout=None, pending_timeout=2)

        assert handle.enter_states([JobState.RUNNING]) is True
        assert handle._stuck_count == 0
        assert api.read_namespaced_pod.call_count == 3
        api.delete_namespaced_pod.assert_not_called()

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_pauses_pending_timeout_clock_across_api_errors(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0, 1.0, 2.0, 3.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        pending_resp = _make_resource_pending_pod()
        api.read_namespaced_pod.side_effect = [
            pending_resp,
            _FakeApiException(status=500, reason="Internal"),
            pending_resp,
            pending_resp,
        ]
        handle = _make_handle(api=api, timeout=None, pending_timeout=2)

        assert handle.enter_states([JobState.RUNNING]) is False

        assert api.read_namespaced_pod.call_count == 4
        api.delete_namespaced_pod.assert_called_once()
        assert handle._termination_requested
        assert handle.terminal_state is None
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_pauses_event_resource_pending_clock_across_event_api_errors(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0, 1.0, 5.0, 10.0, 11.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        running_resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        api.read_namespaced_pod.side_effect = [
            _make_pod_response(),
            _make_pod_response(),
            _make_pod_response(),
            _make_pod_response(),
            running_resp,
        ]
        api.list_namespaced_event.side_effect = [
            _make_event_list([_make_event("FailedScheduling", "0/1 nodes are available: 1 Insufficient cpu.")]),
            _FakeApiException(status=500, reason="Internal"),
            _FakeApiException(status=500, reason="Internal"),
            _make_event_list([_make_event("FailedScheduling", "0/1 nodes are available: 1 Insufficient cpu.")]),
        ]
        handle = _make_handle(api=api, timeout=None, pending_timeout=2)

        assert handle.enter_states([JobState.RUNNING]) is True

        assert api.read_namespaced_pod.call_count == 5
        api.delete_namespaced_pod.assert_not_called()

    def test_scheduled_pod_event_api_failure_resets_resource_pending_timer(self):
        api = _make_api_instance()
        api.list_namespaced_event.side_effect = _FakeApiException(status=500, reason="Internal")
        handle = _make_handle(api=api, timeout=None, pending_timeout=10)

        assert handle._handle_starting_pod(_make_resource_pending_pod(), PodPhase.PENDING.value, now=0) is False
        assert handle._pending_since == 0

        assert handle._handle_starting_pod(_make_container_creating_pod(), PodPhase.PENDING.value, now=5) is False

        assert handle._pending_since is None
        assert handle._pending_timer_paused_at is None
        api.delete_namespaced_pod.assert_not_called()

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_expires_event_resource_pending_after_event_api_recovery(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0, 1.0, 5.0, 10.0, 11.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_pod_response()
        api.list_namespaced_event.side_effect = [
            _make_event_list([_make_event("FailedScheduling", "0/1 nodes are available: 1 Insufficient cpu.")]),
            _FakeApiException(status=500, reason="Internal"),
            _FakeApiException(status=500, reason="Internal"),
            _make_event_list([_make_event("FailedScheduling", "0/1 nodes are available: 1 Insufficient cpu.")]),
            _make_event_list([_make_event("FailedScheduling", "0/1 nodes are available: 1 Insufficient cpu.")]),
        ]
        handle = _make_handle(api=api, timeout=None, pending_timeout=2)

        assert handle.enter_states([JobState.RUNNING]) is False

        assert api.read_namespaced_pod.call_count == 5
        api.delete_namespaced_pod.assert_called_once()
        assert handle._termination_requested
        assert handle.terminal_state is None
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION

    def test_enter_states_raises_on_invalid_state(self):
        handle = _make_handle()
        with pytest.raises(ValueError, match="expect job_states_to_enter"):
            handle.enter_states(["not_a_state"])

    # -- enter_states: wall-clock timeout branch ------------------------------
    # The pod is scheduled but still creating its container. Pending-resource
    # detection does not fire, so these tests cover the wall-clock timeout branch.

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_wall_clock_timeout_returns_false(self, mock_time):
        mock_time.time.side_effect = [0.0, 100.0]  # start=0, check=100 → 100 > timeout=10
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_container_creating_pod()
        handle = _make_handle(api=api, timeout=10)
        assert handle.enter_states([JobState.RUNNING]) is False

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_wall_clock_timeout_calls_terminate_and_sets_terminal_state(self, mock_time):
        mock_time.time.side_effect = [0.0, 100.0]
        mock_time.sleep = Mock()
        api = _make_api_instance()
        api.read_namespaced_pod.return_value = _make_container_creating_pod()
        handle = _make_handle(api=api, timeout=10)
        handle.enter_states([JobState.RUNNING])
        api.delete_namespaced_pod.assert_called_once()
        assert handle._termination_requested
        assert handle.terminal_state is None

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_wall_clock_not_fired_when_timeout_none(self, mock_time):
        # With timeout=None the wall-clock guard (self.timeout is not None) is
        # unconditionally False; the loop exits through the terminal-phase path.
        mock_time.time.return_value = 9999.0
        mock_time.sleep = Mock()
        api = _make_api_instance()
        resp = _make_pod_response(phase=PodPhase.SUCCEEDED.value)
        api.read_namespaced_pod.return_value = resp
        handle = _make_handle(api=api, timeout=None)
        handle.enter_states([JobState.RUNNING])
        api.delete_namespaced_pod.assert_not_called()

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_enter_states_wall_clock_not_fired_before_elapsed(self, mock_time):
        # First iteration: time not yet elapsed → wall-clock skipped, loop continues.
        # Second iteration: pod completes → exits via terminal-phase path, no terminate().
        mock_time.time.side_effect = [0.0, 0.5, 1.0]  # start=0, first check=0.5 < timeout=10
        mock_time.sleep = Mock()
        api = _make_api_instance()
        resp_creating = _make_container_creating_pod()
        resp_succeeded = _make_pod_response(phase=PodPhase.SUCCEEDED.value)
        api.read_namespaced_pod.side_effect = [resp_creating, resp_succeeded]
        handle = _make_handle(api=api, timeout=10)
        result = handle.enter_states([JobState.RUNNING])
        assert result is False
        api.delete_namespaced_pod.assert_not_called()
        assert handle.terminal_state == JobState.SUCCEEDED


# ---------------------------------------------------------------------------
# _job_args_dict helper
# ---------------------------------------------------------------------------
class TestJobArgsDict:
    def test_basic(self):
        job_args = {
            "workspace": ("-w", "/workspace"),
            "job_id": ("-j", "job-1"),
        }
        result = _job_args_dict(job_args, ["workspace", "job_id"])
        assert result == {"-w": "/workspace", "-j": "job-1"}

    def test_skips_missing_keys(self):
        job_args = {"workspace": ("-w", "/workspace")}
        result = _job_args_dict(job_args, ["workspace", "missing_key"])
        assert result == {"-w": "/workspace"}

    def test_empty_args(self):
        assert _job_args_dict({}, ["a", "b"]) == {}

    def test_empty_arg_names(self):
        assert _job_args_dict({"workspace": ("-w", "/workspace")}, []) == {}


# ---------------------------------------------------------------------------
# K8sJobLauncher handle_event
# ---------------------------------------------------------------------------
def _make_k8s_launcher_patches(patch_open=True):
    # kubernetes is imported inside launch_job (not at module level), so we rely
    # on the sys.modules stubs scoped by this module's fixture. builtins.open is
    # patched so no file is read. CoreV1Api on the
    # already-stubbed _k8s_core module is patched with patch.object so each
    # test gets a fresh, controllable mock and the original stub is restored.
    # WorkspaceTransferManager is patched so tests don't register real CellNet handlers.
    patches = [
        patch.object(_k8s_core, "CoreV1Api"),
        patch("nvflare.app_opt.job_launcher.k8s_launcher.WorkspaceTransferManager"),
    ]
    if patch_open:
        patches.insert(0, patch("builtins.open", create=True))
    return patches


def _enter_patches(patches):
    mocks = [p.start() for p in patches]
    return mocks


def _exit_patches(patches):
    for p in patches:
        p.stop()


def _setup_launcher(launcher_cls):
    # K8sJobLauncher.__init__ only stores parameters; kubernetes config is
    # loaded lazily inside launch_job, so no mocks are needed here.
    return launcher_cls(
        config_file_path="/fake/kube/config",
    )


class TestK8sJobLauncherHandleEvent:
    def test_always_adds_launcher_on_before_job_launch(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        patches = _make_k8s_launcher_patches()
        _mock_open, _mock_core_cls, _mock_ws_cls, *_ = _enter_patches(patches)
        try:
            launcher = _setup_launcher(ClientK8sJobLauncher)
            fl_ctx = FLContext()
            job_meta = {JobMetaKey.JOB_LAUNCHER_SPEC.value: {"site-1": {"k8s": {"image": "nvflare/custom:v1"}}}}
            fl_ctx.set_prop(FLContextKey.JOB_META, job_meta, private=True, sticky=False)
            fl_ctx.set_prop(ReservedKey.IDENTITY_NAME, "site-1", private=False, sticky=True)

            launcher.handle_event(EventType.BEFORE_JOB_LAUNCH, fl_ctx)

            launchers = fl_ctx.get_prop(FLContextKey.JOB_LAUNCHER)
            assert launchers is not None
            assert launcher in launchers
        finally:
            _exit_patches(patches)

    def test_adds_launcher_even_without_image_in_meta(self):
        # Launcher selection is a site policy (resources.json), not a job decision.
        # K8sJobLauncher always registers; launch_job raises if no image is configured.
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        patches = _make_k8s_launcher_patches()
        _mock_open, _mock_core_cls, _mock_ws_cls, *_ = _enter_patches(patches)
        try:
            launcher = _setup_launcher(ClientK8sJobLauncher)
            fl_ctx = FLContext()
            job_meta = {}
            fl_ctx.set_prop(FLContextKey.JOB_META, job_meta, private=True, sticky=False)
            fl_ctx.set_prop(ReservedKey.IDENTITY_NAME, "site-1", private=False, sticky=True)

            launcher.handle_event(EventType.BEFORE_JOB_LAUNCH, fl_ctx)

            launchers = fl_ctx.get_prop(FLContextKey.JOB_LAUNCHER)
            assert launchers is not None
            assert launcher in launchers
        finally:
            _exit_patches(patches)


# ---------------------------------------------------------------------------
# K8sJobLauncher __init__
# ---------------------------------------------------------------------------
class TestK8sJobLauncherInit:
    def test_init_stores_parameters(self):
        # __init__ only stores params; kubernetes config is loaded
        # lazily inside launch_job, so no mocks are needed.
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        launcher = ClientK8sJobLauncher(
            config_file_path="/fake/kube/config",
            timeout=60,
            namespace="test-ns",
            image_pull_secrets=["job-regcred"],
        )

        assert launcher.timeout == 60
        assert launcher.namespace == "test-ns"
        assert launcher.workspace_mount_path == WORKSPACE_MOUNT_PATH
        assert launcher.image_pull_secrets == ["job-regcred"]

    def test_init_stores_custom_workspace_mount_path(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        launcher = ClientK8sJobLauncher(
            config_file_path="/fake/kube/config",
            workspace_mount_path="/mnt/data/nvflare",
        )

        assert launcher.workspace_mount_path == "/mnt/data/nvflare"

    def test_init_rejects_empty_workspace_mount_path(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        with pytest.raises(ValueError, match="workspace_mount_path"):
            ClientK8sJobLauncher(
                config_file_path="/fake/kube/config",
                workspace_mount_path="",
            )

    def test_init_rejects_non_string_workspace_mount_path(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        with pytest.raises(ValueError, match="workspace_mount_path"):
            ClientK8sJobLauncher(
                config_file_path="/fake/kube/config",
                workspace_mount_path=1,
            )

    def test_init_rejects_removed_study_data_pvc_file_path(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        with pytest.raises(TypeError, match="study_data_pvc_file_path"):
            ClientK8sJobLauncher(
                config_file_path="/fake/kube/config",
                study_data_pvc_file_path="/fake/study_data.yaml",
            )

    def test_init_rejects_empty_ephemeral_storage(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        with pytest.raises(ValueError, match="ephemeral_storage"):
            ClientK8sJobLauncher(
                config_file_path="/fake/kube/config",
                ephemeral_storage="",
            )

    def test_init_rejects_non_string_ephemeral_storage(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        with pytest.raises(ValueError, match="ephemeral_storage"):
            ClientK8sJobLauncher(
                config_file_path="/fake/kube/config",
                ephemeral_storage=1,
            )

    @pytest.mark.parametrize("pending_timeout", [-1, "1", True])
    def test_init_rejects_invalid_pending_timeout(self, pending_timeout):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        with pytest.raises(ValueError, match="pending_timeout"):
            ClientK8sJobLauncher(
                config_file_path="/fake/kube/config",
                pending_timeout=pending_timeout,
            )

    @pytest.mark.parametrize(
        "image_pull_secrets",
        ["job-regcred", [""], ["  "], [7]],
    )
    def test_init_rejects_invalid_image_pull_secrets(self, image_pull_secrets):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        with pytest.raises(ValueError, match="image_pull_secrets"):
            ClientK8sJobLauncher(
                config_file_path="/fake/kube/config",
                image_pull_secrets=image_pull_secrets,
            )


# ---------------------------------------------------------------------------
# ClientK8sJobLauncher.get_module_args
# ---------------------------------------------------------------------------
class TestClientK8sJobLauncherGetModuleArgs:
    def test_returns_dict(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        patches = _make_k8s_launcher_patches()
        _mock_open, _mock_core_cls, _mock_ws_cls, *_ = _enter_patches(patches)
        try:
            launcher = _setup_launcher(ClientK8sJobLauncher)
            fl_ctx = FLContext()
            job_args = {
                JobProcessArgs.WORKSPACE: ("-w", "/workspace"),
                JobProcessArgs.JOB_ID: ("-j", "job-1"),
                JobProcessArgs.PARENT_URL: ("-p", "stcp://site-1:8102"),
                JobProcessArgs.PARENT_CONN_SEC: ("--parent_conn_sec", "mtls"),
            }
            fl_ctx.set_prop(FLContextKey.JOB_PROCESS_ARGS, job_args, private=True, sticky=False)

            result = launcher.get_module_args("job-1", fl_ctx)
            assert isinstance(result, dict)
            assert result.get("-w") == "/workspace"
            assert result["-p"] == "stcp://site-1:8102"
            assert result["--parent_conn_sec"] == "mtls"
        finally:
            _exit_patches(patches)

    def test_raises_when_no_args(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        patches = _make_k8s_launcher_patches()
        _mock_open, _mock_core_cls, _mock_ws_cls, *_ = _enter_patches(patches)
        try:
            launcher = _setup_launcher(ClientK8sJobLauncher)
            fl_ctx = FLContext()
            with pytest.raises(RuntimeError, match="job_process_args"):
                launcher.get_module_args("job-1", fl_ctx)
        finally:
            _exit_patches(patches)


# ---------------------------------------------------------------------------
# ServerK8sJobLauncher.get_module_args
# ---------------------------------------------------------------------------
class TestServerK8sJobLauncherGetModuleArgs:
    def test_returns_dict(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ServerK8sJobLauncher

        patches = _make_k8s_launcher_patches()
        _mock_open, _mock_core_cls, _mock_ws_cls, *_ = _enter_patches(patches)
        try:
            launcher = _setup_launcher(ServerK8sJobLauncher)
            fl_ctx = FLContext()
            job_args = {
                JobProcessArgs.WORKSPACE: ("-w", "/workspace"),
                JobProcessArgs.JOB_ID: ("-j", "job-1"),
                JobProcessArgs.ROOT_URL: ("--root_url", "https://server:8003"),
                JobProcessArgs.PARENT_URL: ("-p", "stcp://nvflare-server:8102"),
                JobProcessArgs.PARENT_CONN_SEC: ("--parent_conn_sec", "mtls"),
            }
            fl_ctx.set_prop(FLContextKey.JOB_PROCESS_ARGS, job_args, private=True, sticky=False)

            result = launcher.get_module_args("job-1", fl_ctx)
            assert isinstance(result, dict)
            assert result.get("-w") == "/workspace"
            assert result["-p"] == "stcp://nvflare-server:8102"
            assert result["--parent_conn_sec"] == "mtls"
        finally:
            _exit_patches(patches)

    def test_raises_when_no_args(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ServerK8sJobLauncher

        patches = _make_k8s_launcher_patches()
        _mock_open, _mock_core_cls, _mock_ws_cls, *_ = _enter_patches(patches)
        try:
            launcher = _setup_launcher(ServerK8sJobLauncher)
            fl_ctx = FLContext()
            with pytest.raises(RuntimeError, match="job_process_args"):
                launcher.get_module_args("job-1", fl_ctx)
        finally:
            _exit_patches(patches)


# ---------------------------------------------------------------------------
# K8sJobLauncher launch_job — integration-style happy path
# ---------------------------------------------------------------------------

_WORKER_MODULE = "nvflare.private.fed.app.client.worker_process"
_JOB_UUID = "550e8400-e29b-41d4-a716-446655440000"
_EXPECTED_JOB_ID = uuid4_to_rfc1123(_JOB_UUID)
_EXPECTED_POD_NAME = job_pod_name(_EXPECTED_JOB_ID, "site-1")


def _make_launch_job_meta(
    site_name="site-1", image="nvflare/nvflare:latest", gpu=None, study=None, ephemeral_storage=None
):
    k8s_spec = {"image": image}
    if gpu is not None:
        k8s_spec["num_of_gpus"] = gpu
    if ephemeral_storage is not None:
        k8s_spec["ephemeral_storage"] = ephemeral_storage
    meta = {
        JobConstants.JOB_ID: _JOB_UUID,
        JobMetaKey.JOB_LAUNCHER_SPEC.value: {site_name: {"k8s": k8s_spec}},
    }
    if study is not None:
        meta[JobMetaKey.STUDY.value] = study
    return meta


def _make_launch_fl_ctx(
    site_name="site-1",
    set_items=None,
    app_custom_folder="",
    workspace_arg="/var/tmp/nvflare/workspace",
    workspace="/fake/workspace",
    secure_mode=False,
):
    fl_ctx = FLContext()
    fl_ctx.set_prop(ReservedKey.IDENTITY_NAME, site_name, private=False, sticky=True)
    fl_ctx.set_prop(FLContextKey.SECURE_MODE, secure_mode, private=True, sticky=True)
    job_args = {
        JobProcessArgs.EXE_MODULE: ("-m", _WORKER_MODULE),
        JobProcessArgs.WORKSPACE: ("-w", workspace_arg),
        JobProcessArgs.JOB_ID: ("-n", "job-abc"),
    }
    fl_ctx.set_prop(FLContextKey.JOB_PROCESS_ARGS, job_args, private=True, sticky=False)
    args_obj = Mock()
    args_obj.workspace = workspace
    args_obj.set = set_items
    fl_ctx.set_prop(FLContextKey.ARGS, args_obj, private=False, sticky=False)
    workspace_obj = Mock()
    workspace_obj.get_app_custom_dir.return_value = app_custom_folder
    workspace_obj.get_startup_kit_dir.return_value = "/fake/startup"
    workspace_obj.get_site_config_dir.return_value = "/fake/local"
    workspace_obj.get_run_dir.return_value = "/fake/run"
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace_obj, private=True, sticky=False)
    engine = Mock()
    engine.cell = Mock()
    fl_ctx.set_prop(ReservedKey.ENGINE, engine, private=True, sticky=False)
    return fl_ctx


class TestK8sJobLauncherLaunchJob:
    """Integration-style tests that exercise the full launch_job() code path.

    The kubernetes API is mocked but the rest of the code — uuid sanitization,
    manifest construction, enter_states polling, and handle construction — runs
    for real.  read_namespaced_pod is primed to return Running immediately so
    enter_states returns True on the first iteration without sleeping.
    """

    def _setup(
        self,
        patches,
        namespace="test-ns",
        default_python_path=None,
        ephemeral_storage=None,
        workspace_mount_path=None,
        image_pull_secrets=None,
        pending_timeout=None,
        config_file_path="/fake/kube/config",
    ):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        mock_open, mock_core_cls, mock_transfer_cls, *_ = _enter_patches(patches)
        self.mock_open = mock_open
        mock_api = MagicMock()
        mock_api.create_namespaced_pod.return_value.metadata.uid = "cj-uid"
        mock_api.create_namespaced_pod.return_value.metadata.finalizers = [CJ_SETTLEMENT_FINALIZER]
        mock_api.create_namespaced_secret.return_value.metadata.uid = "cred-uid"
        mock_api.replace_namespaced_secret.return_value.metadata.uid = "cred-uid"
        mock_core_cls.return_value = mock_api
        self.mock_transfer_cls = mock_transfer_cls
        mock_transfer = MagicMock()
        mock_transfer_cls.get_or_create.return_value = mock_transfer
        mock_transfer.owner_fqcn = "site-1.parent"
        mock_transfer.add_job.return_value = "transfer-token"
        self.mock_transfer = mock_transfer
        launcher_kwargs = {
            "config_file_path": config_file_path,
            "namespace": namespace,
            "default_python_path": default_python_path,
        }
        if ephemeral_storage is not None:
            launcher_kwargs["ephemeral_storage"] = ephemeral_storage
        if workspace_mount_path is not None:
            launcher_kwargs["workspace_mount_path"] = workspace_mount_path
        if image_pull_secrets is not None:
            launcher_kwargs["image_pull_secrets"] = image_pull_secrets
        if pending_timeout is not None:
            launcher_kwargs["pending_timeout"] = pending_timeout
        launcher = ClientK8sJobLauncher(**launcher_kwargs)
        return launcher, mock_api

    def _prime_running(self, mock_api):
        mock_api.create_namespaced_pod.return_value.metadata.uid = "cj-uid"
        resp = _make_pod_response(phase=PodPhase.RUNNING.value)
        mock_api.read_namespaced_pod.return_value = resp

    # -- return value ---------------------------------------------------------

    def test_returns_k8s_job_handle(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import K8sJobHandle

        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            handle = launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            assert isinstance(handle, K8sJobHandle)
        finally:
            _exit_patches(patches)

    def test_incluster_config_is_loaded_when_config_file_path_is_none(self):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        captured = {}

        class FakeConfiguration:
            def get_default_copy(self):
                return self

            @staticmethod
            def set_default(configuration):
                captured["configuration"] = configuration

        patches = _make_k8s_launcher_patches()
        patches.extend(
            [
                patch.object(_k8s_config, "load_incluster_config", create=True),
                patch.object(_k8s_client, "Configuration", FakeConfiguration),
            ]
        )
        _mock_open, mock_core_cls, mock_transfer_cls, mock_load_incluster_config, *_ = _enter_patches(patches)
        try:
            mock_api = MagicMock()
            mock_core_cls.return_value = mock_api
            mock_transfer = MagicMock()
            mock_transfer_cls.get_or_create.return_value = mock_transfer
            mock_transfer.owner_fqcn = "site-1.parent"
            mock_transfer.add_job.return_value = "transfer-token"
            self._prime_running(mock_api)

            launcher = ClientK8sJobLauncher(
                config_file_path=None,
                namespace="test-ns",
            )
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())

            mock_load_incluster_config.assert_called_once()
            assert isinstance(captured["configuration"], FakeConfiguration)
        finally:
            _exit_patches(patches)

    def test_request_timeout_is_not_multiplied_by_sdk_transport_retries(self):
        patches = _make_k8s_launcher_patches()
        patches.append(patch.object(_k8s_client, "Configuration"))
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            assert _k8s_client.Configuration.set_default.call_args.args[0].retries == 0
        finally:
            _exit_patches(patches)

    def test_handle_preserves_job_id_and_tracks_pod_name(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            handle = launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            assert handle.job_id == _EXPECTED_JOB_ID
            assert handle.pod_name == _EXPECTED_POD_NAME
            mock_api.read_namespaced_pod.assert_called_once_with(
                name=_EXPECTED_POD_NAME, namespace="test-ns", _request_timeout=10.0
            )
        finally:
            _exit_patches(patches)

    def test_terminal_state_is_none_after_clean_launch(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            handle = launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            assert handle.terminal_state is None
        finally:
            _exit_patches(patches)

    def test_handle_uses_launcher_pending_timeout_by_default(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, pending_timeout=30)
        self._prime_running(mock_api)
        try:
            handle = launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            assert handle.pending_timeout == 30
        finally:
            _exit_patches(patches)

    def test_handle_uses_job_pending_timeout_override(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, pending_timeout=30)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"]["pending_timeout"] = 0
            handle = launcher.launch_job(meta, _make_launch_fl_ctx())
            assert handle.pending_timeout == 0
        finally:
            _exit_patches(patches)

    def test_handle_uses_job_pending_timeout_null_override(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, pending_timeout=30)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"]["pending_timeout"] = None
            handle = launcher.launch_job(meta, _make_launch_fl_ctx())
            assert handle.pending_timeout is None
        finally:
            _exit_patches(patches)

    def test_rejects_invalid_job_pending_timeout_override(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, pending_timeout=30)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"]["pending_timeout"] = -1
            with pytest.raises(RuntimeError, match="pending_timeout"):
                launcher.launch_job(meta, _make_launch_fl_ctx())
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    # -- API call -------------------------------------------------------------

    def test_create_namespaced_pod_called_once(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            mock_api.create_namespaced_pod.assert_called_once()
        finally:
            _exit_patches(patches)

    def test_create_namespaced_pod_uses_launcher_namespace(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, namespace="prod-ns")
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            assert mock_api.create_namespaced_pod.call_args.kwargs["namespace"] == "prod-ns"
        finally:
            _exit_patches(patches)

    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_launch_job_pending_timeout_zero_deletes_pending_pod_immediately(self, mock_time):
        mock_time.time.side_effect = [0.0, 0.0]
        mock_time.sleep = Mock()
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        mock_api.read_namespaced_pod.return_value = _make_resource_pending_pod()
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"]["pending_timeout"] = 0
            handle = launcher.launch_job(meta, _make_launch_fl_ctx())

            assert handle.terminal_state is None
            assert handle.terminal_return_code == JobReturnCode.EXCEPTION
            mock_api.read_namespaced_pod.assert_called_once_with(
                name=_EXPECTED_POD_NAME, namespace="test-ns", _request_timeout=10.0
            )
            mock_api.delete_namespaced_pod.assert_called_once_with(
                name=_EXPECTED_POD_NAME,
                namespace="test-ns",
                body={"preconditions": {"uid": "cj-uid"}},
                _request_timeout=10.0,
            )
        finally:
            _exit_patches(patches)

    @pytest.mark.parametrize("abort_before_publish", [False, True], ids=["pending", "before_publish"])
    @patch("nvflare.app_opt.job_launcher.k8s_launcher.time")
    def test_abort_deletes_unscheduled_cj_before_pending_timeout(self, mock_time, abort_before_publish):
        from nvflare.private.fed.client.client_engine import ClientEngine
        from nvflare.private.fed.client.client_executor import JobExecutor, _PendingJobHandle
        from nvflare.private.fed.client.client_status import ClientStatus

        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, pending_timeout=120)
        mock_api.read_namespaced_pod.return_value = _make_resource_pending_pod()
        mock_time.time.return_value = 0.0
        executor = JobExecutor(client=MagicMock(), startup="startup")
        pending = _PendingJobHandle()
        executor.run_processes[_JOB_UUID] = {
            RunProcessKey.JOB_HANDLE: pending,
            RunProcessKey.STATUS: ClientStatus.STARTING,
        }

        def abort(_seconds=None):
            ClientEngine.abort_app(SimpleNamespace(client_executor=executor), _JOB_UUID)
            mock_api.delete_namespaced_pod.assert_called_once()

        def register(handle):
            heartbeat_cleanup = pending.attach(handle)
            if heartbeat_cleanup is not None:
                executor.abort_app(_JOB_UUID, heartbeat_cleanup=heartbeat_cleanup)

        context = _make_launch_fl_ctx()
        context.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, register, private=True, sticky=False)
        mock_time.sleep.side_effect = abort
        try:
            if abort_before_publish:
                executor.abort_app(_JOB_UUID)
            handle = launcher.launch_job(_make_launch_job_meta(), context)
            assert handle.poll() == JobReturnCode.UNKNOWN
            mock_api.delete_namespaced_pod.assert_called_once_with(
                name=_EXPECTED_POD_NAME,
                namespace="test-ns",
                body={"preconditions": {"uid": "cj-uid"}},
                _request_timeout=10.0,
            )
            self.mock_transfer.remove_job.assert_not_called()
            if abort_before_publish:
                mock_time.sleep.assert_not_called()
            else:
                mock_time.sleep.assert_called_once()
        finally:
            _exit_patches(patches)

    # -- pod manifest: identity fields ----------------------------------------

    def test_pod_manifest_name_includes_site_to_avoid_namespace_collisions(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["metadata"]["name"] == _EXPECTED_POD_NAME
        finally:
            _exit_patches(patches)

    def test_pod_manifest_image_from_job_meta(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(image="myrepo/myimage:v2"), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["containers"][0]["image"] == "myrepo/myimage:v2"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_restart_policy_never(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["restartPolicy"] == "Never"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_image_pull_secrets_from_launcher_config(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, image_pull_secrets=["job-regcred", "mirror-regcred"])
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["imagePullSecrets"] == [
                {"name": "job-regcred"},
                {"name": "mirror-regcred"},
            ]
        finally:
            _exit_patches(patches)

    def test_pod_manifest_uses_study_runtime_pod_template(self, tmp_path):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        pod_dir = tmp_path / "local" / "pod_specs"
        pod_dir.mkdir(parents=True)
        pod_file = pod_dir / "study-a-pod.yaml"
        pod_file.write_text(
            """
apiVersion: v1
kind: Pod
metadata:
  name: template-name
  labels:
    from-template: "true"
spec:
  serviceAccountName: custom-sa
  restartPolicy: Always
  nodeSelector:
    accelerator: gpu
  imagePullSecrets:
    - name: template-regcred
  volumes:
    - name: template-volume
      emptyDir: {}
    - name: workspace-job
      emptyDir:
        sizeLimit: old
    - name: startup-kit
      secret:
        secretName: old-startup-secret
  containers:
    - name: nvflare_job
      image: template-image
      imagePullPolicy: IfNotPresent
      env:
        - name: KEEP_ME
          value: "yes"
        - name: NVFL_WORKSPACE_TRANSFER_TOKEN
          value: old-token
      volumeMounts:
        - name: template-volume
          mountPath: /template
        - name: workspace-job
          mountPath: /old-workspace
        - name: startup-kit
          mountPath: /old-startup
          readOnly: false
      resources:
        limits:
          cpu: "999"
    - name: sidecar
      image: sidecar:v1
""",
            encoding="utf-8",
        )
        (tmp_path / "local" / "study_runtime.yaml").write_text(
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    pod_template: pod_specs/study-a-pod.yaml\n"
            "    datasets:\n"
            "      training:\n"
            "        source: study-train-pvc\n"
            "        mode: ro\n",
            encoding="utf-8",
        )

        patches = _make_k8s_launcher_patches(patch_open=False)
        mock_core_cls, mock_transfer_cls, *_ = _enter_patches(patches)
        try:
            mock_api = MagicMock()
            mock_core_cls.return_value = mock_api
            mock_transfer = MagicMock()
            mock_transfer_cls.get_or_create.return_value = mock_transfer
            mock_transfer.owner_fqcn = "site-1.parent"
            mock_transfer.add_job.return_value = "transfer-token"
            self._prime_running(mock_api)

            launcher = ClientK8sJobLauncher(
                config_file_path="/fake/kube/config",
                namespace="test-ns",
                default_python_path="/usr/bin/python3",
                image_pull_secrets=["job-regcred"],
            )
            meta = _make_launch_job_meta(image="repo/nvflare-job:v2", study="study-a", ephemeral_storage="8Gi")
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"].update({"cpu": "2", "memory": "8Gi"})

            launcher.launch_job(meta, _make_launch_fl_ctx(workspace=str(tmp_path)))

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["metadata"]["name"] == _EXPECTED_POD_NAME
            assert manifest["metadata"]["labels"] == {"from-template": "true"}
            assert manifest["spec"]["serviceAccountName"] == "custom-sa"
            assert manifest["spec"]["nodeSelector"] == {"accelerator": "gpu"}
            assert manifest["spec"]["restartPolicy"] == "Never"
            assert manifest["spec"]["imagePullSecrets"] == [
                {"name": "template-regcred"},
                {"name": "job-regcred"},
            ]

            volume_map = {v["name"]: v for v in manifest["spec"]["volumes"]}
            training_volume = study_dataset_volume_name("study-a", "training")
            assert "template-volume" in volume_map
            assert volume_map["workspace-job"]["emptyDir"]["sizeLimit"] == "8Gi"
            assert volume_map["startup-kit"]["secret"]["secretName"] == "nvflare-job-startup-site-1-f505dccd"
            assert volume_map[training_volume]["persistentVolumeClaim"]["claimName"] == "study-train-pvc"

            job_container = manifest["spec"]["containers"][0]
            assert job_container["name"] == f"container-{_EXPECTED_JOB_ID}"
            assert job_container["image"] == "repo/nvflare-job:v2"
            assert job_container["command"] == ["/usr/bin/python3"]
            assert job_container["imagePullPolicy"] == "IfNotPresent"
            assert _WORKER_MODULE in job_container["args"]
            assert manifest["spec"]["containers"][1] == {"name": "sidecar", "image": "sidecar:v1"}

            mount_map = {m["name"]: m for m in job_container["volumeMounts"]}
            assert mount_map["template-volume"] == {"name": "template-volume", "mountPath": "/template"}
            assert mount_map["workspace-job"]["mountPath"] == WORKSPACE_MOUNT_PATH
            assert mount_map["startup-kit"]["mountPath"] == f"{WORKSPACE_MOUNT_PATH}/startup"
            assert mount_map["startup-kit"]["readOnly"] is True
            assert mount_map[training_volume] == {
                "name": training_volume,
                "mountPath": "/data/study-a/training",
                "readOnly": True,
            }

            env_map = {e["name"]: e.get("value") for e in job_container["env"]}
            assert env_map["KEEP_ME"] == "yes"
            assert env_map[ENV_WORKSPACE_OWNER_FQCN] == "site-1.parent"
            # the template's literal transfer-token env is replaced by the credential-Secret ref
            token_entry = next(e for e in job_container["env"] if e["name"] == ENV_WORKSPACE_TRANSFER_TOKEN)
            assert "value" not in token_entry
            assert token_entry["valueFrom"]["secretKeyRef"]["key"] == ENV_WORKSPACE_TRANSFER_TOKEN

            resources = job_container["resources"]
            assert resources["limits"]["cpu"] == "2"
            assert resources["limits"]["memory"] == "8Gi"
            assert resources["requests"]["ephemeral-storage"] == "8Gi"
        finally:
            _exit_patches(patches)

    def _setup_v2(self, patches, tmp_path, study_runtime_text, pod_templates=None):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        local_dir = tmp_path / "local"
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "study_runtime.yaml").write_text(study_runtime_text, encoding="utf-8")
        for rel_path, text in (pod_templates or {}).items():
            template_path = local_dir / rel_path
            template_path.parent.mkdir(parents=True, exist_ok=True)
            template_path.write_text(text, encoding="utf-8")
        mock_core_cls, mock_transfer_cls, *_ = _enter_patches(patches)
        mock_api = MagicMock()
        mock_core_cls.return_value = mock_api
        self.mock_transfer_cls = mock_transfer_cls
        mock_transfer = MagicMock()
        mock_transfer_cls.get_or_create.return_value = mock_transfer
        mock_transfer.owner_fqcn = "site-1.parent"
        mock_transfer.add_job.return_value = "transfer-token"
        self.mock_transfer = mock_transfer
        launcher = ClientK8sJobLauncher(config_file_path="/fake/kube/config", namespace="test-ns")
        self._prime_running(mock_api)
        return launcher, mock_api

    def test_pod_manifest_uses_study_runtime_template_without_datasets(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    pod_template: study-a-pod.yaml\n",
            pod_templates={
                "study-a-pod.yaml": (
                    "apiVersion: v1\n"
                    "kind: Pod\n"
                    "spec:\n"
                    "  serviceAccountName: custom-sa\n"
                    "  containers:\n"
                    "    - name: nvflare_job\n"
                    "      image: template-image\n"
                )
            },
        )
        try:
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path)))

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["serviceAccountName"] == "custom-sa"
            volume_names = {v["name"] for v in manifest["spec"]["volumes"]}
            mount_names = {m["name"] for m in manifest["spec"]["containers"][0]["volumeMounts"]}
            assert volume_names == {"workspace-job", "startup-kit"}
            assert mount_names == {"workspace-job", "startup-kit"}
        finally:
            _exit_patches(patches)

    def test_pod_template_namespace_mismatch_uses_launcher_namespace(self, tmp_path, caplog):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    pod_template: study-a-pod.yaml\n",
            pod_templates={
                "study-a-pod.yaml": (
                    "apiVersion: v1\n"
                    "kind: Pod\n"
                    "metadata:\n"
                    "  namespace: template-ns\n"
                    "spec:\n"
                    "  containers:\n"
                    "    - name: nvflare_job\n"
                    "      image: template-image\n"
                )
            },
        )
        try:
            with caplog.at_level(logging.WARNING):
                launcher.launch_job(
                    _make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["metadata"]["namespace"] == "test-ns"
            assert mock_api.create_namespaced_pod.call_args.kwargs["namespace"] == "test-ns"
            assert (
                "job pod is launched in namespace 'test-ns' instead of metadata.namespace 'template-ns'" in caplog.text
            )
        finally:
            _exit_patches(patches)

    def test_pod_template_edits_take_effect_on_next_launch(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        first_template = (
            "apiVersion: v1\n"
            "kind: Pod\n"
            "spec:\n"
            "  serviceAccountName: first-sa\n"
            "  containers:\n"
            "    - name: nvflare_job\n"
            "      image: template-image\n"
        )
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    pod_template: study-a-pod.yaml\n",
            pod_templates={"study-a-pod.yaml": first_template},
        )
        try:
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path)))
            (tmp_path / "local" / "study-a-pod.yaml").write_text(
                first_template.replace("first-sa", "second-sa"), encoding="utf-8"
            )
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path)))

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["serviceAccountName"] == "second-sa"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_uses_builtin_template_when_study_runtime_missing_study(self, tmp_path, caplog):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\nstudies:\n  other-study:\n    pod_template: other-pod.yaml\n",
            pod_templates={
                "other-pod.yaml": (
                    "apiVersion: v1\n"
                    "kind: Pod\n"
                    "spec:\n"
                    "  serviceAccountName: custom-sa\n"
                    "  containers:\n"
                    "    - name: nvflare_job\n"
                    "      image: template-image\n"
                )
            },
        )
        try:
            with caplog.at_level(logging.WARNING):
                launcher.launch_job(
                    _make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert "serviceAccountName" not in manifest["spec"]
            assert manifest["spec"]["containers"][0]["image"] == "nvflare/nvflare:latest"
            assert "has no entry for study 'study-a'" in caplog.text
        finally:
            _exit_patches(patches)

    def test_pod_manifest_rejects_non_pod_template(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    pod_template: job.yaml\n",
            pod_templates={"job.yaml": "apiVersion: batch/v1\nkind: Job\nmetadata:\n  name: not-a-pod\n"},
        )
        try:
            with pytest.raises(ValueError, match="kind: Pod"):
                launcher.launch_job(
                    _make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )
            mock_api.create_namespaced_pod.assert_not_called()
            self.mock_transfer_cls.get_or_create.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_pod_manifest_inline_pod_template(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    pod_template:\n"
            "      spec:\n"
            "        serviceAccountName: inline-sa\n"
            "        nodeSelector:\n"
            "          accelerator: gpu\n",
        )
        try:
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path)))

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["serviceAccountName"] == "inline-sa"
            assert manifest["spec"]["nodeSelector"] == {"accelerator": "gpu"}
            assert manifest["spec"]["restartPolicy"] == "Never"
        finally:
            _exit_patches(patches)

    def test_study_runtime_env_and_secret_env_emitted(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    env:\n"
            "      DB_HOST: postgres.svc\n"
            "    secret_env:\n"
            "      DB_PASSWORD: {source: study-db, key: password}\n",
        )
        try:
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path)))

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            env_items = {e["name"]: e for e in manifest["spec"]["containers"][0]["env"]}
            assert env_items["DB_HOST"]["value"] == "postgres.svc"
            # launcher-owned transfer token rides the credential Secret alongside the study entries
            token_ref = env_items[ENV_WORKSPACE_TRANSFER_TOKEN]["valueFrom"]["secretKeyRef"]
            assert token_ref["key"] == ENV_WORKSPACE_TRANSFER_TOKEN
            assert env_items["DB_PASSWORD"]["valueFrom"] == {"secretKeyRef": {"name": "study-db", "key": "password"}}
            assert "value" not in env_items["DB_PASSWORD"]
        finally:
            _exit_patches(patches)

    def test_study_runtime_secret_mounts_add_secret_volumes(self, tmp_path):
        from nvflare.app_opt.job_launcher.k8s_launcher import study_secret_volume_name

        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    secret_mounts:\n"
            "      db-ca:\n"
            "        source: study-db-ca\n"
            "        mount_path: /var/run/nvflare/secrets/db-ca\n"
            "        mode: ro\n"
            "        items:\n"
            "          ca.crt: ca.crt\n"
            "      api-token:\n"
            "        source: study-api-token\n"
            "        mount_path: /var/run/nvflare/secrets/api\n",
        )
        try:
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path)))

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            volume_map = {v["name"]: v for v in manifest["spec"]["volumes"]}
            mount_map = {m["name"]: m for m in manifest["spec"]["containers"][0]["volumeMounts"]}
            ca_volume = study_secret_volume_name("study-a", "db-ca")
            token_volume = study_secret_volume_name("study-a", "api-token")
            assert volume_map[ca_volume]["secret"] == {
                "secretName": "study-db-ca",
                "items": [{"key": "ca.crt", "path": "ca.crt"}],
            }
            assert volume_map[token_volume]["secret"] == {"secretName": "study-api-token"}
            assert mount_map[ca_volume] == {
                "name": ca_volume,
                "mountPath": "/var/run/nvflare/secrets/db-ca",
                "readOnly": True,
            }
            assert mount_map[token_volume]["readOnly"] is True
        finally:
            _exit_patches(patches)

    def test_study_container_image_used_when_job_meta_has_none(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    container:\n      image: registry.example.com/study:v9\n",
        )
        try:
            launcher.launch_job(
                _make_launch_job_meta(image=None, study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
            )

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["containers"][0]["image"] == "registry.example.com/study:v9"
        finally:
            _exit_patches(patches)

    def test_job_meta_image_wins_over_study_container_image(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    container:\n      image: registry.example.com/study:v9\n",
        )
        try:
            launcher.launch_job(
                _make_launch_job_meta(image="repo/job-image:v1", study="study-a"),
                _make_launch_fl_ctx(workspace=str(tmp_path)),
            )

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["containers"][0]["image"] == "repo/job-image:v1"
        finally:
            _exit_patches(patches)

    def test_missing_image_error_mentions_study_runtime(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(patches, tmp_path, "format_version: 2\nstudies: {}\n")
        try:
            with pytest.raises(RuntimeError, match="container.image"):
                launcher.launch_job(
                    _make_launch_job_meta(image=None, study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_study_runtime_datasets_without_template_add_pvc_volumes(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    datasets:\n"
            "      training:\n"
            "        source: study-train-pvc\n"
            "        mode: ro\n",
        )
        try:
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path)))

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            training_volume = study_dataset_volume_name("study-a", "training")
            volume_map = {v["name"]: v for v in manifest["spec"]["volumes"]}
            mount_map = {m["name"]: m for m in manifest["spec"]["containers"][0]["volumeMounts"]}
            assert volume_map[training_volume]["persistentVolumeClaim"]["claimName"] == "study-train-pvc"
            assert mount_map[training_volume] == {
                "name": training_volume,
                "mountPath": "/data/study-a/training",
                "readOnly": True,
            }
        finally:
            _exit_patches(patches)

    @pytest.mark.parametrize("with_runtime_file", [False, True])
    def test_rejects_legacy_study_data_file(self, tmp_path, with_runtime_file):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches, tmp_path, "format_version: 2\nstudies: {}\n" if with_runtime_file else "format_version: 2\n"
        )
        if not with_runtime_file:
            (tmp_path / "local" / "study_runtime.yaml").unlink()
        (tmp_path / "local" / "study_data.yaml").write_text("study-a: {}\n", encoding="utf-8")
        try:
            with pytest.raises(RuntimeError, match="no longer supported"):
                launcher.launch_job(
                    _make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_multi_container_template_without_main_marker_fails(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    pod_template: multi.yaml\n"
            "    env:\n"
            "      DB_HOST: postgres.svc\n",
            pod_templates={
                "multi.yaml": (
                    "apiVersion: v1\n"
                    "kind: Pod\n"
                    "spec:\n"
                    "  containers:\n"
                    "    - name: trainer\n"
                    "      image: a\n"
                    "    - name: sidecar\n"
                    "      image: b\n"
                )
            },
        )
        try:
            with pytest.raises(ValueError, match="mark the main container"):
                launcher.launch_job(
                    _make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_container_image_with_unmarked_multi_container_template_fails(self, tmp_path):
        # the site-default image must not land on a fallback-selected sidecar
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    container:\n"
            "      image: registry.example.com/study:v9\n"
            "    pod_template: multi.yaml\n",
            pod_templates={
                "multi.yaml": (
                    "apiVersion: v1\n"
                    "kind: Pod\n"
                    "spec:\n"
                    "  containers:\n"
                    "    - name: log-forwarder\n"
                    "      image: a\n"
                    "    - name: trainer\n"
                    "      image: b\n"
                )
            },
        )
        try:
            with pytest.raises(ValueError, match="mark the main container"):
                launcher.launch_job(
                    _make_launch_job_meta(image=None, study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_docker_kwargs_rejected_on_k8s(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    docker_kwargs:\n      shm_size: 8g\n",
        )
        try:
            with pytest.raises(ValueError, match="Docker-only"):
                launcher.launch_job(
                    _make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_multi_container_template_without_main_container_fails(self, tmp_path):
        # Credential secret_env refs are attached to every job, so a multi-container
        # template must name its main container instead of silently repurposing
        # containers[0] (a sidecar) as the job+credential container.
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\nstudies:\n  study-a:\n    pod_template: multi.yaml\n",
            pod_templates={
                "multi.yaml": (
                    "apiVersion: v1\n"
                    "kind: Pod\n"
                    "spec:\n"
                    "  containers:\n"
                    "    - name: trainer\n"
                    "      image: a\n"
                    "    - name: sidecar\n"
                    "      image: b\n"
                )
            },
        )
        try:
            with pytest.raises(ValueError, match="mark the main container"):
                launcher.launch_job(
                    _make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_secret_env_merges_onto_template_main_container(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    pod_template: multi.yaml\n"
            "    secret_env:\n"
            "      DB_PASSWORD: {source: study-db, key: password}\n",
            pod_templates={
                "multi.yaml": (
                    "apiVersion: v1\n"
                    "kind: Pod\n"
                    "spec:\n"
                    "  containers:\n"
                    "    - name: nvflare_job\n"
                    "      image: a\n"
                    "      env:\n"
                    "        - name: KEEP_ME\n"
                    "          value: 'yes'\n"
                    "        - name: DB_PASSWORD\n"
                    "          value: template-plaintext\n"
                    "    - name: sidecar\n"
                    "      image: b\n"
                )
            },
        )
        try:
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path)))

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            trainer = manifest["spec"]["containers"][0]
            assert trainer["name"] == f"container-{_EXPECTED_JOB_ID}"
            env_items = {e["name"]: e for e in trainer["env"]}
            assert env_items["KEEP_ME"]["value"] == "yes"
            # the typed secret_env entry replaces the template's plaintext entry by name
            assert env_items["DB_PASSWORD"]["valueFrom"] == {"secretKeyRef": {"name": "study-db", "key": "password"}}
            assert "value" not in env_items["DB_PASSWORD"]
            sidecar = manifest["spec"]["containers"][1]
            assert "env" not in sidecar
        finally:
            _exit_patches(patches)

    def test_secret_env_must_not_override_launcher_owned_env(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    secret_env:\n"
            "      NVFL_WORKSPACE_TRANSFER_TOKEN: {source: study-db, key: token}\n",
        )
        try:
            with pytest.raises(ValueError, match="launcher-owned"):
                launcher.launch_job(
                    _make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path))
                )
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    # -- pod manifest: container args -----------------------------------------

    def test_pod_manifest_container_args_contain_worker_module(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            args = manifest["spec"]["containers"][0]["args"]
            assert "-u" in args
            assert "-m" in args
            assert _WORKER_MODULE in args
        finally:
            _exit_patches(patches)

    def test_pod_manifest_set_list_propagated_from_args(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            fl_ctx = _make_launch_fl_ctx(set_items=["lr=0.01", "epochs=5", "cj_launch_id=physical-1"])
            launcher.launch_job(_make_launch_job_meta(), fl_ctx)
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            args = manifest["spec"]["containers"][0]["args"]
            assert "--set" in args
            assert "lr=0.01" in args
            assert "epochs=5" in args
            assert "cj_launch_id=physical-1" in args
        finally:
            _exit_patches(patches)

    def test_pod_manifest_no_set_list_when_args_not_set(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            args = manifest["spec"]["containers"][0]["args"]
            assert "--set" not in args
        finally:
            _exit_patches(patches)

    # -- pod manifest: volumes ------------------------------------------------

    def test_pod_manifest_volume_structure(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            volumes = manifest["spec"]["volumes"]
            vol_map = {v["name"]: v for v in volumes}
            # workspace uses ephemeral emptyDir (no shared PVC)
            assert "emptyDir" in vol_map["workspace-job"]
            # startup/ delivered via Secret
            assert "secret" in vol_map["startup-kit"]
            # no study in meta means no study-data mounts
            assert len(volumes) == 2
        finally:
            _exit_patches(patches)

    def test_pod_manifest_uses_custom_workspace_mount_path(self):
        patches = _make_k8s_launcher_patches()
        workspace_mount_path = "/mnt/data/nvflare"
        launcher, mock_api = self._setup(patches, workspace_mount_path=workspace_mount_path)
        self._prime_running(mock_api)
        try:
            app_custom_folder = f"/fake/workspace/{_JOB_UUID}/app_site-1/custom"
            fl_ctx = _make_launch_fl_ctx(app_custom_folder=app_custom_folder, workspace_arg=workspace_mount_path)
            launcher.launch_job(_make_launch_job_meta(), fl_ctx)
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            container = manifest["spec"]["containers"][0]
            mount_map = {m["name"]: m for m in container["volumeMounts"]}
            env_map = {e["name"]: e.get("value") for e in container["env"]}

            assert mount_map["workspace-job"]["mountPath"] == workspace_mount_path
            assert mount_map["startup-kit"] == {
                "name": "startup-kit",
                "mountPath": f"{workspace_mount_path}/startup",
                "readOnly": True,
            }
            assert env_map["PYTHONPATH"] == f"{workspace_mount_path}/{_JOB_UUID}/app_site-1/custom"
            assert container["args"][container["args"].index("-w") + 1] == workspace_mount_path
        finally:
            _exit_patches(patches)

    def test_pod_manifest_ephemeral_storage_uses_launcher_default(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, ephemeral_storage="3Gi")
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            vol_map = {v["name"]: v for v in manifest["spec"]["volumes"]}
            resources = manifest["spec"]["containers"][0]["resources"]
            assert vol_map["workspace-job"]["emptyDir"]["sizeLimit"] == "3Gi"
            assert resources["requests"]["ephemeral-storage"] == "3Gi"
            assert resources["limits"]["ephemeral-storage"] == "3Gi"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_ephemeral_storage_from_launcher_spec(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, ephemeral_storage="3Gi")
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(ephemeral_storage="8Gi"), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            vol_map = {v["name"]: v for v in manifest["spec"]["volumes"]}
            resources = manifest["spec"]["containers"][0]["resources"]
            assert vol_map["workspace-job"]["emptyDir"]["sizeLimit"] == "8Gi"
            assert resources["requests"]["ephemeral-storage"] == "8Gi"
            assert resources["limits"]["ephemeral-storage"] == "8Gi"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_ephemeral_storage_null_uses_launcher_default(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, ephemeral_storage="3Gi")
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"]["ephemeral_storage"] = None
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            vol_map = {v["name"]: v for v in manifest["spec"]["volumes"]}
            resources = manifest["spec"]["containers"][0]["resources"]
            assert vol_map["workspace-job"]["emptyDir"]["sizeLimit"] == "3Gi"
            assert resources["requests"]["ephemeral-storage"] == "3Gi"
            assert resources["limits"]["ephemeral-storage"] == "3Gi"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_rejects_non_string_ephemeral_storage_from_launcher_spec(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, ephemeral_storage="3Gi")
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta(ephemeral_storage=1)
            with pytest.raises(RuntimeError, match="ephemeral_storage"):
                launcher.launch_job(meta, _make_launch_fl_ctx())
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_pod_manifest_ephemeral_storage_from_default_launcher_spec(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, ephemeral_storage="3Gi")
        self._prime_running(mock_api)
        try:
            meta = {
                JobConstants.JOB_ID: _JOB_UUID,
                JobMetaKey.JOB_LAUNCHER_SPEC.value: {
                    "default": {"k8s": {"image": "nvflare/nvflare:latest", "ephemeral_storage": "4Gi"}},
                    "site-1": {"k8s": {}},
                },
            }
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            vol_map = {v["name"]: v for v in manifest["spec"]["volumes"]}
            resources = manifest["spec"]["containers"][0]["resources"]
            assert vol_map["workspace-job"]["emptyDir"]["sizeLimit"] == "4Gi"
            assert resources["requests"]["ephemeral-storage"] == "4Gi"
            assert resources["limits"]["ephemeral-storage"] == "4Gi"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_uses_study_dataset_pvcs(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  study-a:\n"
            "    datasets:\n"
            "      training: {source: study-train-pvc, mode: ro}\n"
            "      output: {source: study-output-pvc, mode: rw}\n",
        )
        try:
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx(workspace=str(tmp_path)))
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            vol_map = {v["name"]: v for v in manifest["spec"]["volumes"]}
            mount_map = {m["mountPath"]: m for m in manifest["spec"]["containers"][0]["volumeMounts"]}
            training_volume = study_dataset_volume_name("study-a", "training")
            output_volume = study_dataset_volume_name("study-a", "output")
            assert vol_map[training_volume]["persistentVolumeClaim"]["claimName"] == "study-train-pvc"
            assert vol_map[output_volume]["persistentVolumeClaim"]["claimName"] == "study-output-pvc"
            assert mount_map["/data/study-a/training"] == {
                "name": training_volume,
                "mountPath": "/data/study-a/training",
                "readOnly": True,
            }
            assert mount_map["/data/study-a/output"] == {
                "name": output_volume,
                "mountPath": "/data/study-a/output",
                "readOnly": False,
            }
        finally:
            _exit_patches(patches)

    def test_pod_manifest_omits_data_pvc_when_no_study_in_job_meta(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            vol_names = {v["name"] for v in manifest["spec"]["volumes"]}
            mount_names = {m["name"] for m in manifest["spec"]["containers"][0]["volumeMounts"]}
            assert vol_names == {"workspace-job", "startup-kit"}
            assert mount_names == {"workspace-job", "startup-kit"}
        finally:
            _exit_patches(patches)

    def test_pod_manifest_uses_default_study_mapping_when_present(self, tmp_path):
        patches = _make_k8s_launcher_patches(patch_open=False)
        launcher, mock_api = self._setup_v2(
            patches,
            tmp_path,
            "format_version: 2\n"
            "studies:\n"
            "  default:\n"
            "    datasets:\n"
            "      training: {source: default-train-pvc, mode: ro}\n",
        )
        try:
            launcher.launch_job(_make_launch_job_meta(study="default"), _make_launch_fl_ctx(workspace=str(tmp_path)))
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            vol_map = {v["name"]: v for v in manifest["spec"]["volumes"]}
            mount_map = {m["mountPath"]: m for m in manifest["spec"]["containers"][0]["volumeMounts"]}
            training_volume = study_dataset_volume_name("default", "training")
            assert vol_map[training_volume]["persistentVolumeClaim"]["claimName"] == "default-train-pvc"
            assert mount_map["/data/default/training"] == {
                "name": training_volume,
                "mountPath": "/data/default/training",
                "readOnly": True,
            }
        finally:
            _exit_patches(patches)

    def test_pod_manifest_omits_data_pvc_without_study_runtime_file(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(study="study-a"), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            vol_names = {v["name"] for v in manifest["spec"]["volumes"]}
            mount_names = {m["name"] for m in manifest["spec"]["containers"][0]["volumeMounts"]}
            assert vol_names == {"workspace-job", "startup-kit"}
            assert mount_names == {"workspace-job", "startup-kit"}
        finally:
            _exit_patches(patches)

    # -- pod manifest: GPU resources ------------------------------------------

    def test_pod_manifest_includes_gpu_limit_when_specified(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(gpu=2), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "2"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_gpu_limit_from_flat_resource_spec(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.RESOURCE_SPEC.value] = {"site-1": {"num_of_gpus": 2}}
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "2"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_python_path_from_launcher_spec_overrides_default(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches, default_python_path="/usr/bin/python")
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"]["python_path"] = "/opt/conda/bin/python"
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["containers"][0]["command"] == ["/opt/conda/bin/python"]
        finally:
            _exit_patches(patches)

    def test_pod_manifest_gpu_limit_from_legacy_nested_resource_spec(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            meta = {
                JobConstants.JOB_ID: _JOB_UUID,
                JobMetaKey.RESOURCE_SPEC.value: {
                    "site-1": {"k8s": {"image": "nvflare/nvflare:latest", "num_of_gpus": 2}}
                },
            }
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "2"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_launcher_spec_gpu_overrides_flat_resource_spec_gpu(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta(gpu=3)
            meta[JobMetaKey.RESOURCE_SPEC.value] = {"site-1": {"num_of_gpus": 2}}
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert manifest["spec"]["containers"][0]["resources"]["limits"]["nvidia.com/gpu"] == "3"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_flat_gpu_ignored_when_resource_spec_has_mode_keys(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.RESOURCE_SPEC.value] = {"site-1": {"k8s": {"image": "unused"}, "num_of_gpus": 2}}
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            assert "nvidia.com/gpu" not in manifest["spec"]["containers"][0]["resources"]["limits"]
        finally:
            _exit_patches(patches)

    def test_pod_manifest_omits_gpu_limit_when_not_specified(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            resources = manifest["spec"]["containers"][0]["resources"]
            assert "nvidia.com/gpu" not in resources.get("limits", {})
        finally:
            _exit_patches(patches)

    def test_pod_manifest_cpu_memory_limits_from_launcher_spec(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"].update({"cpu": "500m", "memory": "2Gi"})
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            limits = manifest["spec"]["containers"][0]["resources"]["limits"]
            assert limits["cpu"] == "500m"
            assert limits["memory"] == "2Gi"
            assert "nvidia.com/gpu" not in limits
        finally:
            _exit_patches(patches)

    def test_pod_manifest_portable_cpu_memory_request_and_limit(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.RESOURCE_SPEC.value] = {
                "@default": {"num_of_cpus": 2, "memory": "8Gi"},
                "site-1": {"num_of_cpus": 4},
            }
            launcher.launch_job(meta, _make_launch_fl_ctx())
            resources = mock_api.create_namespaced_pod.call_args.kwargs["body"]["spec"]["containers"][0]["resources"]
            assert resources["requests"]["cpu"] == "4"
            assert resources["limits"]["cpu"] == "4"
            assert resources["requests"]["memory"] == "8Gi"
            assert resources["limits"]["memory"] == "8Gi"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_gpu_and_cpu_combined(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta(gpu=2)
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"].update({"cpu": "1000m", "memory": "4Gi"})
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            limits = manifest["spec"]["containers"][0]["resources"]["limits"]
            assert limits["nvidia.com/gpu"] == "2"
            assert limits["cpu"] == "1000m"
            assert limits["memory"] == "4Gi"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_cpu_memory_mirrored_to_requests(self):
        # AKS deployment safeguards require explicit cpu/memory requests.
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"].update({"cpu": "500m", "memory": "2Gi"})
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            resources = manifest["spec"]["containers"][0]["resources"]
            assert resources["requests"]["cpu"] == "500m"
            assert resources["requests"]["memory"] == "2Gi"
            assert resources["limits"]["cpu"] == "500m"
            assert resources["limits"]["memory"] == "2Gi"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_cpu_request_override(self):
        # cpu_request / memory_request allow request < limit (burstable QoS).
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            meta = _make_launch_job_meta()
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"].update(
                {"cpu": "2000m", "cpu_request": "500m", "memory": "8Gi", "memory_request": "2Gi"}
            )
            launcher.launch_job(meta, _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            resources = manifest["spec"]["containers"][0]["resources"]
            assert resources["limits"]["cpu"] == "2000m"
            assert resources["requests"]["cpu"] == "500m"
            assert resources["limits"]["memory"] == "8Gi"
            assert resources["requests"]["memory"] == "2Gi"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_gpu_mirrored_to_requests(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(gpu=2), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            resources = manifest["spec"]["containers"][0]["resources"]
            assert resources["requests"]["nvidia.com/gpu"] == "2"
            assert resources["limits"]["nvidia.com/gpu"] == "2"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_no_cpu_memory_requests_when_not_specified(self):
        # When cpu/memory are absent from launcher_spec, requests has only ephemeral-storage.
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            requests = manifest["spec"]["containers"][0]["resources"]["requests"]
            assert "cpu" not in requests
            assert "memory" not in requests
            assert "ephemeral-storage" in requests
        finally:
            _exit_patches(patches)

    # -- workspace object guard -----------------------------------------------

    def test_raises_when_workspace_object_missing(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            fl_ctx = _make_launch_fl_ctx()
            fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, None, private=True, sticky=False)
            with pytest.raises(RuntimeError, match="workspace"):
                launcher.launch_job(_make_launch_job_meta(), fl_ctx)
        finally:
            _exit_patches(patches)

    # -- pod manifest: PYTHONPATH env var -------------------------------------

    def test_pod_manifest_pythonpath_env_set_when_custom_folder_present(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            app_custom_folder = f"/fake/workspace/{_JOB_UUID}/app_site-1/custom"
            fl_ctx = _make_launch_fl_ctx(app_custom_folder=app_custom_folder)
            launcher.launch_job(_make_launch_job_meta(), fl_ctx)
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            container = manifest["spec"]["containers"][0]
            assert "env" in container
            env_map = {e["name"]: e.get("value") for e in container["env"]}
            assert env_map["PYTHONPATH"] == f"{WORKSPACE_MOUNT_PATH}/{_JOB_UUID}/app_site-1/custom"
        finally:
            _exit_patches(patches)

    def test_pod_manifest_rejects_custom_folder_outside_workspace(self):
        patches = _make_k8s_launcher_patches()
        launcher, _mock_api = self._setup(patches)
        self._prime_running(_mock_api)
        try:
            fl_ctx = _make_launch_fl_ctx(app_custom_folder=f"/tmp/fake/workspace/{_JOB_UUID}/app_site-1/custom")
            with pytest.raises(RuntimeError, match="custom folder .* is not under workspace"):
                launcher.launch_job(_make_launch_job_meta(), fl_ctx)
        finally:
            _exit_patches(patches)

    def test_pod_manifest_no_pythonpath_when_no_custom_folder(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx(app_custom_folder=""))
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            container = manifest["spec"]["containers"][0]
            env_map = {e["name"]: e.get("value") for e in container.get("env", [])}
            assert "PYTHONPATH" not in env_map
        finally:
            _exit_patches(patches)

    def test_pod_manifest_sets_workspace_owner_fqcn_env(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            env_entries = {e["name"]: e for e in manifest["spec"]["containers"][0].get("env", [])}
            assert env_entries[ENV_WORKSPACE_OWNER_FQCN]["value"] == "site-1.parent"
            # the transfer token rides the credential Secret, never a literal pod env value
            token_entry = env_entries[ENV_WORKSPACE_TRANSFER_TOKEN]
            assert "value" not in token_entry
            assert token_entry["valueFrom"]["secretKeyRef"]["key"] == ENV_WORKSPACE_TRANSFER_TOKEN
        finally:
            _exit_patches(patches)

    def test_launch_job_debug_log_does_not_include_transfer_token(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            with patch.object(launcher.logger, "debug") as debug_log:
                launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            assert debug_log.called
            logged_text = " ".join(str(part) for part in debug_log.call_args.args)
            assert "transfer-token" not in logged_text
            assert ENV_WORKSPACE_TRANSFER_TOKEN not in logged_text
        finally:
            _exit_patches(patches)

    def test_launch_job_uses_get_or_create_with_cell(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            fl_ctx = _make_launch_fl_ctx()
            owner_cell = fl_ctx.get_engine().cell

            launcher.launch_job(_make_launch_job_meta(), fl_ctx)

            self.mock_transfer_cls.get_or_create.assert_called_once_with(owner_cell)
            self.mock_transfer.add_job.assert_called_once_with(_JOB_UUID, "/fake/workspace", "default")
        finally:
            _exit_patches(patches)

    def test_launch_job_transfers_the_jobs_study_part_of_the_dataset_configuration(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        self._prime_running(mock_api)
        try:
            launcher.launch_job(_make_launch_job_meta(study="oncology"), _make_launch_fl_ctx())

            self.mock_transfer.add_job.assert_called_once_with(_JOB_UUID, "/fake/workspace", "oncology")
        finally:
            _exit_patches(patches)

    # -- create_namespaced_pod failure paths ----------------------------------

    def test_network_error_on_create_retains_handle_and_resources(self):
        """Retain a lost create reply initially, then reconcile a never-admitted launch."""
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        mock_api.create_namespaced_pod.side_effect = ConnectionError("network unreachable")
        try:
            with _launcher_clock() as clock:
                handle = launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
                assert isinstance(handle, K8sJobHandle)
                assert handle.terminal_state is None
                assert handle.poll() == JobReturnCode.UNKNOWN
                assert handle.terminal_return_code == JobReturnCode.EXCEPTION
                self.mock_transfer.remove_job.assert_not_called()
                mock_api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
                mock_api.read_namespaced_secret.side_effect = _FakeApiException(status=404)
                clock.now = 60
                handle.wait()
                assert handle.poll() == JobReturnCode.EXCEPTION
                self.mock_transfer.remove_job.assert_called_once_with(_JOB_UUID)
        finally:
            _exit_patches(patches)

    def test_network_error_on_create_does_not_call_terminate_api(self):
        """Without a known UID, cancellation must wait for launch reconciliation."""
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        mock_api.create_namespaced_pod.side_effect = ConnectionError("network unreachable")
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            mock_api.delete_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_network_error_on_create_does_not_call_enter_states(self):
        """enter_states must not be reached when pod creation fails."""
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        mock_api.create_namespaced_pod.side_effect = ConnectionError("network unreachable")
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            # read_namespaced_pod is the backing call for _query_phase / enter_states
            mock_api.read_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_startup_secret_failure_removes_transfer_record(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            with patch.object(launcher, "_ensure_startup_secret", side_effect=OSError("boom")):
                with pytest.raises(OSError, match="boom"):
                    launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())
            self.mock_transfer.remove_job.assert_called_once_with(_JOB_UUID)
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_ensure_startup_secret_replaces_when_create_conflicts(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            launcher.core_v1 = mock_api
            mock_api.create_namespaced_secret.side_effect = _FakeApiException(status=409, reason="Conflict")
            mock_api.read_namespaced_secret.return_value = SimpleNamespace(
                metadata=SimpleNamespace(labels={}, resource_version="7"), data={}
            )

            secret_name = launcher._ensure_startup_secret("site-1", "/fake/startup")

            assert secret_name == f"nvflare-job-startup-{site_name_to_rfc1123('site-1')}"
            mock_api.create_namespaced_secret.assert_called_once()
            mock_api.replace_namespaced_secret.assert_called_once()
            mock_api.read_namespaced_secret.assert_called_once()
            assert mock_api.replace_namespaced_secret.call_args.kwargs["body"]["metadata"]["resourceVersion"] == "7"
        finally:
            _exit_patches(patches)


# ---------------------------------------------------------------------------
# Volume mount list shape (tested via _DEFAULT_VOLUME_MOUNT_LIST defined above)
# ---------------------------------------------------------------------------
class TestVolumeMountList:
    def test_data_mount_is_read_only(self):
        data_mount = next(m for m in _DEFAULT_VOLUME_MOUNT_LIST if m["name"] == _DEFAULT_DATA_VOLUME_NAME)
        assert data_mount["readOnly"] is True

    def test_workspace_always_writable(self):
        ws_mount = next(m for m in _DEFAULT_VOLUME_MOUNT_LIST if m["name"] == "workspace-job")
        assert "readOnly" not in ws_mount

    def test_startup_kit_is_read_only(self):
        startup_mount = next(m for m in _DEFAULT_VOLUME_MOUNT_LIST if m["name"] == "startup-kit")
        assert startup_mount["readOnly"] is True

    def test_mount_paths(self):
        ws_mount = next(m for m in _DEFAULT_VOLUME_MOUNT_LIST if m["name"] == "workspace-job")
        data_mount = next(m for m in _DEFAULT_VOLUME_MOUNT_LIST if m["name"] == _DEFAULT_DATA_VOLUME_NAME)
        assert ws_mount["mountPath"] == "/var/tmp/nvflare/workspace"
        assert data_mount["mountPath"] == "/data/study-a/training"


# ---------------------------------------------------------------------------
# Pod-level security context
# ---------------------------------------------------------------------------
class TestJobHandleSecurityContext:
    def _make_handle_with_sec(self, security_context=None):
        cfg = _make_job_config()
        if security_context is not None:
            cfg["security_context"] = security_context
        return _make_handle(cfg=cfg, namespace="test")

    def test_no_security_context_by_default(self):
        handle = self._make_handle_with_sec()
        manifest = handle.get_manifest()
        assert "securityContext" not in manifest["spec"]

    def test_security_context_applied(self):
        ctx = {"seLinuxOptions": {"type": "spc_t"}}
        handle = self._make_handle_with_sec(security_context=ctx)
        manifest = handle.get_manifest()
        assert manifest["spec"]["securityContext"] == ctx

    def test_security_context_empty_dict_not_applied(self):
        handle = self._make_handle_with_sec(security_context={})
        manifest = handle.get_manifest()
        assert "securityContext" not in manifest["spec"]


# ---------------------------------------------------------------------------
# Credential transport — per-job Secret + env valueFrom secretKeyRef
# ---------------------------------------------------------------------------

_CREDENTIAL_ENV = {
    "NVFLARE_JOB_AUTH_TOKEN": "secret-token",
    "NVFLARE_JOB_TOKEN_SIGNATURE": "secret-signature",
    "NVFLARE_JOB_SSID": "secret-ssid",
}

_EXPECTED_CRED_SECRET_NAME = f"nvflare-cred-{_EXPECTED_POD_NAME}"


def _make_cred_fl_ctx(secure_mode=False):
    fl_ctx = _make_launch_fl_ctx(secure_mode=secure_mode)
    fl_ctx.get_prop(FLContextKey.JOB_PROCESS_ARGS).update(
        {
            JobProcessArgs.AUTH_TOKEN: ("-t", "secret-token"),
            JobProcessArgs.TOKEN_SIGNATURE: ("-ts", "secret-signature"),
            JobProcessArgs.SSID: ("-d", "secret-ssid"),
        }
    )
    return fl_ctx


def _cred_secret_bodies(mock_api):
    return [
        c.kwargs["body"]
        for c in mock_api.create_namespaced_secret.call_args_list
        if c.kwargs["body"]["metadata"]["name"].startswith("nvflare-cred-")
    ]


class TestK8sCredentialTransport:
    def _setup(self, patches):
        launcher, mock_api = TestK8sJobLauncherLaunchJob._setup(self, patches)
        TestK8sJobLauncherLaunchJob._prime_running(self, mock_api)
        created_pod = Mock()
        created_pod.metadata.uid = "pod-uid-123"
        created_pod.metadata.finalizers = [CJ_SETTLEMENT_FINALIZER]
        mock_api.read_namespaced_pod.return_value.metadata.uid = "pod-uid-123"
        mock_api.create_namespaced_pod.return_value = created_pod
        _model_secret_deletion(
            mock_api,
            SimpleNamespace(
                metadata=SimpleNamespace(
                    uid="cred-uid", owner_references=[SimpleNamespace(kind="Pod", uid="pod-uid-123")]
                )
            ),
        )
        return launcher, mock_api

    @pytest.mark.parametrize(("cert_name", "key_name"), [("client.crt", "client.key"), ("server.crt", "server.key")])
    def test_startup_secret_never_ships_private_keys(self, tmp_path, cert_name, key_name, startup_ca):
        from nvflare.app_opt.job_launcher.k8s_launcher import ClientK8sJobLauncher

        startup_dir = tmp_path / "startup"
        startup_dir.mkdir()
        for name in ("rootCA.pem", cert_name, key_name, "job_ca.key", "fed_client.json"):
            (startup_dir / name).write_text(name)
        (startup_dir / "rootCA.pem").write_bytes(startup_ca)
        launcher = ClientK8sJobLauncher(config_file_path=None)
        launcher.core_v1 = MagicMock()

        launcher._ensure_startup_secret("site-1", str(startup_dir))

        body = launcher.core_v1.create_namespaced_secret.call_args.kwargs["body"]
        assert set(body["data"]) == {"rootCA.pem", cert_name, "fed_client.json"}

    def test_job_credential_rides_credential_secret(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        launcher._ensure_startup_secret = MagicMock(return_value="nvflare-job-startup-site-1")
        try:
            with (
                patch(
                    "nvflare.app_opt.job_launcher.k8s_launcher.require_job_cert", return_value=("job.crt", "job.key")
                ),
                patch(
                    "nvflare.app_opt.job_launcher.k8s_launcher.read_job_cert",
                    return_value=(b"JOB-CERT-PEM", b"JOB-KEY-PEM"),
                ),
            ):
                launcher.launch_job(_make_launch_job_meta(), _make_cred_fl_ctx(secure_mode=True))

            (body,) = _cred_secret_bodies(mock_api)
            assert body["stringData"] == {
                **_CREDENTIAL_ENV,
                ENV_WORKSPACE_TRANSFER_TOKEN: "transfer-token",
                JobProcessEnv.JOB_CERT: "JOB-CERT-PEM",
                JobProcessEnv.JOB_KEY: "JOB-KEY-PEM",
            }

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            env_by_name = {item["name"]: item for item in manifest["spec"]["containers"][0]["env"]}
            for env_name in (JobProcessEnv.JOB_CERT, JobProcessEnv.JOB_KEY):
                ref = env_by_name[env_name]["valueFrom"]["secretKeyRef"]
                assert ref == {"name": _EXPECTED_CRED_SECRET_NAME, "key": env_name}
            assert "JOB-KEY-PEM" not in str(manifest)
        finally:
            _exit_patches(patches)

    def test_secure_job_without_credential_is_refused(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            with pytest.raises(RuntimeError, match="no job credential"):
                launcher.launch_job(_make_launch_job_meta(), _make_cred_fl_ctx(secure_mode=True))

            mock_api.create_namespaced_secret.assert_not_called()
            mock_api.create_namespaced_pod.assert_not_called()
        finally:
            _exit_patches(patches)

    def test_non_secure_job_launches_without_credential(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        launcher._ensure_startup_secret = MagicMock(return_value="nvflare-job-startup-site-1")
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_cred_fl_ctx())

            (body,) = _cred_secret_bodies(mock_api)
            assert JobProcessEnv.JOB_CERT not in body["stringData"]
            assert JobProcessEnv.JOB_KEY not in body["stringData"]
        finally:
            _exit_patches(patches)

    def test_secret_created_and_pod_references_it_without_values(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_cred_fl_ctx())

            (body,) = _cred_secret_bodies(mock_api)
            assert body["metadata"] == {"name": _EXPECTED_CRED_SECRET_NAME, "namespace": "test-ns"}
            assert body["type"] == "Opaque"
            assert body["stringData"] == {**_CREDENTIAL_ENV, ENV_WORKSPACE_TRANSFER_TOKEN: "transfer-token"}

            manifest = mock_api.create_namespaced_pod.call_args.kwargs["body"]
            env_by_name = {item["name"]: item for item in manifest["spec"]["containers"][0]["env"]}
            for env_name in list(_CREDENTIAL_ENV) + [ENV_WORKSPACE_TRANSFER_TOKEN]:
                ref = env_by_name[env_name]["valueFrom"]["secretKeyRef"]
                assert ref == {"name": _EXPECTED_CRED_SECRET_NAME, "key": env_name}
            assert "secret-" not in str(manifest)
            assert "transfer-token" not in str(manifest)
            assert not {"-t", "-ts", "-d"} & set(manifest["spec"]["containers"][0]["args"])
        finally:
            _exit_patches(patches)

    def test_secret_owner_reference_patched_after_pod_create(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_cred_fl_ctx())

            patch_call = mock_api.patch_namespaced_secret.call_args
            assert patch_call.kwargs["name"] == _EXPECTED_CRED_SECRET_NAME
            assert patch_call.kwargs["body"]["metadata"]["ownerReferences"] == [
                {"apiVersion": "v1", "kind": "Pod", "name": _EXPECTED_POD_NAME, "uid": "pod-uid-123"}
            ]
            call_names = [name for name, _args, _kwargs in mock_api.mock_calls]
            assert call_names.index("create_namespaced_pod") < call_names.index("patch_namespaced_secret")
        finally:
            _exit_patches(patches)

    def test_no_bootstrap_credentials_secret_carries_only_transfer_token(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            launcher.launch_job(_make_launch_job_meta(), _make_launch_fl_ctx())

            (body,) = _cred_secret_bodies(mock_api)
            assert body["stringData"] == {ENV_WORKSPACE_TRANSFER_TOKEN: "transfer-token"}
        finally:
            _exit_patches(patches)

    def test_handle_deletes_secret_at_terminal_state(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            handle = launcher.launch_job(_make_launch_job_meta(), _make_cred_fl_ctx())
            assert handle.credential_secret_name == _EXPECTED_CRED_SECRET_NAME
            mock_api.delete_namespaced_secret.assert_not_called()

            succeeded = _exited_cj(handle, exit_code=0)
            mock_api.read_namespaced_pod.return_value = succeeded
            assert handle.poll() == JobReturnCode.SUCCESS

            mock_api.delete_namespaced_secret.assert_called_once_with(
                name=_EXPECTED_CRED_SECRET_NAME,
                namespace="test-ns",
                body={"preconditions": {"uid": "cred-uid"}},
                _request_timeout=10.0,
            )
            assert handle.credential_secret_name is None
            handle.poll()
            mock_api.delete_namespaced_secret.assert_called_once()
        finally:
            _exit_patches(patches)

    def test_terminate_deletes_secret(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            handle = launcher.launch_job(_make_launch_job_meta(), _make_cred_fl_ctx())
            handle.terminate()
            mock_api.delete_namespaced_secret.assert_not_called()
            mock_api.read_namespaced_pod.return_value = _exited_cj(handle)
            handle.wait()
            mock_api.delete_namespaced_secret.assert_called_once_with(
                name=_EXPECTED_CRED_SECRET_NAME,
                namespace="test-ns",
                body={"preconditions": {"uid": "cred-uid"}},
                _request_timeout=10.0,
            )
        finally:
            _exit_patches(patches)

    def test_launch_failure_before_pod_create_deletes_secret(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            mock_api.create_namespaced_pod.side_effect = _FakeApiException(status=403, reason="quota")
            handle = launcher.launch_job(_make_launch_job_meta(), _make_cred_fl_ctx())
            assert handle.terminal_state is JobState.TERMINATED
            mock_api.delete_namespaced_secret.assert_called_once_with(
                name=_EXPECTED_CRED_SECRET_NAME,
                namespace="test-ns",
                body={"preconditions": {"uid": "cred-uid"}},
                _request_timeout=10.0,
            )
        finally:
            _exit_patches(patches)

    @pytest.mark.parametrize("fault", ["python-path", "manifest"])
    def test_pre_handle_validation_failure_never_creates_credentials(self, fault):
        patches = _make_k8s_launcher_patches()
        launcher, api = self._setup(patches)
        meta = _make_launch_job_meta()
        if fault == "python-path":
            meta[JobMetaKey.JOB_LAUNCHER_SPEC.value]["site-1"]["k8s"]["python_path"] = ""
        try:
            with patch("nvflare.app_opt.job_launcher.k8s_launcher.build_pod_manifest") as manifest:
                manifest.side_effect = ValueError("invalid Pod manifest")
                expected = "python_path" if fault == "python-path" else "invalid Pod manifest"
                with pytest.raises((RuntimeError, ValueError), match=expected):
                    launcher.launch_job(meta, _make_cred_fl_ctx())
            assert _cred_secret_bodies(api) == []
            api.delete_namespaced_secret.assert_not_called()
            api.create_namespaced_pod.assert_not_called()
            self.mock_transfer.remove_job.assert_called_once_with(_JOB_UUID)
        finally:
            _exit_patches(patches)

    @pytest.mark.parametrize(
        "create_error",
        [ConnectionError("credential-error-value-canary"), _FakeApiException(500, "secret-api-value-canary")],
    )
    def test_uncertain_secret_create_keeps_owner_without_guessing_secret_uid(self, create_error, caplog):
        patches = _make_k8s_launcher_patches()
        launcher, api = self._setup(patches)

        def create_secret(namespace, body):
            if body["metadata"]["name"] == _EXPECTED_CRED_SECRET_NAME:
                raise create_error
            return SimpleNamespace(metadata=SimpleNamespace(uid="startup-secret"))

        api.create_namespaced_secret.side_effect = create_secret
        api.read_namespaced_secret.return_value = SimpleNamespace(
            metadata=SimpleNamespace(uid="unowned-secret", owner_references=[])
        )
        context = _make_cred_fl_ctx()
        published = []
        context.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, published.append, private=True, sticky=False)
        try:
            handle = launcher.launch_job(_make_launch_job_meta(), context)
            assert published == [handle]
            assert handle.credential_secret_name == _EXPECTED_CRED_SECRET_NAME
            assert handle.credential_secret_uid is None
            with _launcher_clock(), pytest.raises(TimeoutError):
                handle.wait()
            api.delete_namespaced_secret.assert_not_called()
            api.create_namespaced_pod.assert_not_called()
            api.read_namespaced_pod.assert_not_called()
            self.mock_transfer.remove_job.assert_not_called()
            # Only confirmed absence can retire an unidentifiable Secret automatically.
            api.read_namespaced_secret.side_effect = _FakeApiException(status=404)
            handle.wait()
            assert handle.poll() == JobReturnCode.EXCEPTION
            self.mock_transfer.remove_job.assert_called_once_with(_JOB_UUID)
            assert "credential-error-value-canary" not in caplog.text
            assert "secret-api-value-canary" not in caplog.text
            assert _EXPECTED_CRED_SECRET_NAME not in caplog.text
            warnings = [
                r.getMessage() for r in caplog.records if "credential Secret ownership unconfirmed" in r.getMessage()
            ]
            assert len(warnings) == 1
            assert handle.job_id in warnings[0]
            assert handle.pod_name in warnings[0]
            assert handle._launch_id in warnings[0]
            assert "failed to launch job" in caplog.text
            assert ("HTTP 500" if getattr(create_error, "status", None) else "ConnectionError") in caplog.text
        finally:
            _exit_patches(patches)

    @pytest.mark.parametrize(("create_status", "replace_status"), [(403, None), (422, None), (409, 403)])
    def test_rejected_secret_write_fails_launch_without_pending_credential_cleanup(self, create_status, replace_status):
        patches = _make_k8s_launcher_patches()
        launcher, api = self._setup(patches)

        def create_secret(namespace, body):
            if body["metadata"]["name"] == _EXPECTED_CRED_SECRET_NAME:
                raise _FakeApiException(create_status)
            return SimpleNamespace(metadata=SimpleNamespace(uid="startup-secret"))

        api.create_namespaced_secret.side_effect = create_secret
        api.replace_namespaced_secret.side_effect = _FakeApiException(replace_status)
        api.read_namespaced_secret.side_effect = _FakeApiException(status=403)
        context = _make_cred_fl_ctx()
        published = []
        context.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, published.append, private=True, sticky=False)
        try:
            handle = launcher.launch_job(_make_launch_job_meta(), context)
            assert published == [handle]
            assert handle.poll() == JobReturnCode.EXCEPTION
            api.create_namespaced_pod.assert_not_called()
            api.read_namespaced_secret.assert_not_called()
            api.delete_namespaced_secret.assert_not_called()
            self.mock_transfer.remove_job.assert_called_once_with(_JOB_UUID)
        finally:
            _exit_patches(patches)

    def test_replace_404_falls_back_to_create(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            launcher.core_v1 = mock_api
            mock_api.create_namespaced_secret.side_effect = [
                _FakeApiException(status=409, reason="Conflict"),
                None,
            ]
            mock_api.replace_namespaced_secret.side_effect = _FakeApiException(status=404, reason="Gone")

            name = launcher._create_or_replace_secret("nvflare-cred-x", {"stringData": {"k": "v"}})

            assert name == "nvflare-cred-x"
            assert mock_api.create_namespaced_secret.call_count == 2
        finally:
            _exit_patches(patches)

    def test_secret_replaced_on_conflict_and_owner_patch_failure_is_non_fatal(self):
        patches = _make_k8s_launcher_patches()
        launcher, mock_api = self._setup(patches)
        try:
            mock_api.create_namespaced_secret.side_effect = _FakeApiException(status=409, reason="Conflict")
            mock_api.patch_namespaced_secret.side_effect = _FakeApiException(status=403, reason="Forbidden")
            mock_api.read_namespaced_secret.return_value = SimpleNamespace(
                metadata=SimpleNamespace(labels={}, resource_version="1"), data={}
            )

            handle = launcher.launch_job(_make_launch_job_meta(), _make_cred_fl_ctx())

            replaced = [c.kwargs["name"] for c in mock_api.replace_namespaced_secret.call_args_list]
            assert _EXPECTED_CRED_SECRET_NAME in replaced
            assert isinstance(handle, K8sJobHandle)
            assert handle.terminal_state is None
        finally:
            _exit_patches(patches)


@pytest.fixture(autouse=True)
def _isolate_module_clocks(monkeypatch):
    isolate_time(
        monkeypatch,
        "nvflare.app_opt.job_launcher.k8s_launcher",
    )


_TASK_JOB_ID = "4df684c0-d73d-4e7e-83d6-e4e8d0171532"
_TASK_SITE = "site-1"


def _task_profile(pvc_root, persist_resident_workspaces=True):
    return ClientK8sJobLauncher(
        config_file_path=None,
        namespace="site",
        job_workspace_pvc="existing-pvc",
        job_workspace_pvc_root=str(pvc_root),
        persist_resident_workspaces=persist_resident_workspaces,
        run_as_user=max(os.getuid(), 1),
        run_as_group=max(os.getgid(), 1),
    )


def _mock_job_workspace_owner(monkeypatch, launcher, job_id=_TASK_JOB_ID):
    # Unit-test the valid PVC profile independently of the host runner's UID.
    # The separate ownership-guard tests continue to use real filesystem IDs.
    real_stat = os.stat
    directory = os.path.join(launcher.job_workspace_pvc_root, job_workspace_subpath(job_id, _TASK_SITE))

    def stat(path, *args, **kwargs):
        info = real_stat(path, *args, **kwargs)
        if os.fspath(path) == directory:
            fields = list(info)
            fields[4] = launcher.job_security_context["runAsUser"]
            return os.stat_result(fields)
        return info

    monkeypatch.setattr(os, "stat", stat)


def _exited_cj(handle, sandbox_down=True, exit_code=137):
    return SimpleNamespace(
        metadata=SimpleNamespace(uid=handle.pod_uid, deletion_timestamp=None, finalizers=[], resource_version="1"),
        spec=SimpleNamespace(
            node_name="node-1",
            containers=[SimpleNamespace(name=handle._job_container_name)],
            init_containers=[],
            ephemeral_containers=[],
        ),
        status=SimpleNamespace(
            phase="Succeeded" if exit_code == 0 else "Failed",
            reason="Error",
            conditions=[SimpleNamespace(type="PodReadyToStartContainers", status="False" if sandbox_down else "True")],
            container_statuses=[_make_terminated_container_status(handle._job_container_name, exit_code)],
            init_container_statuses=[],
            ephemeral_container_statuses=[],
        ),
    )


def _setup_cp_submission(tmp_path, monkeypatch, lifetime, extension="json"):
    (tmp_path / "startup").mkdir()
    (tmp_path / "local").mkdir()
    config = tmp_path / _TASK_JOB_ID / f"app_{_TASK_SITE}" / "config"
    config.mkdir(parents=True)
    (config / f"config_fed_client.{extension}").write_text(json.dumps({"execution_lifetime": lifetime}))
    workspace = Workspace(str(tmp_path), site_name=_TASK_SITE)
    fl_ctx = FLContext()
    fl_ctx.set_prop(ReservedKey.IDENTITY_NAME, _TASK_SITE, private=False, sticky=True)
    fl_ctx.set_prop(ReservedKey.ENGINE, SimpleNamespace(cell=Mock()), private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.SECURE_MODE, False, private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, private=True, sticky=False)
    fl_ctx.set_prop(FLContextKey.ARGS, SimpleNamespace(workspace=str(tmp_path), set=[]), private=True, sticky=False)
    fl_ctx.set_prop(
        FLContextKey.JOB_PROCESS_ARGS,
        {
            JobProcessArgs.EXE_MODULE: ("-m", "nvflare.private.fed.app.client.worker_process"),
            JobProcessArgs.WORKSPACE: ("-w", "/var/tmp/nvflare/workspace"),
            JobProcessArgs.JOB_ID: ("-n", _TASK_JOB_ID),
        },
        private=True,
        sticky=False,
    )
    pvc_root = tmp_path / "mounted-pvc"
    pvc_root.mkdir()
    launcher = _task_profile(pvc_root)
    _mock_job_workspace_owner(monkeypatch, launcher)
    (tmp_path / "local" / "resources.json").write_text(
        json.dumps(
            {
                "components": [
                    {
                        "path": "nvflare.app_opt.job_launcher.k8s_launcher.ClientK8sJobLauncher",
                        "args": {
                            "namespace": "site",
                            "job_workspace_pvc": "existing-pvc",
                            "job_workspace_pvc_root": str(pvc_root),
                            "run_as_user": max(os.getuid(), 1),
                            "run_as_group": max(os.getgid(), 1),
                        },
                    }
                ],
                "task_execution": {
                    "launcher": {
                        "path": "nvflare.app_opt.task_launcher.k8s_launcher.K8sTaskLauncher",
                        "args": {
                            "namespace": "site",
                            "image": "site/worker",
                            "environment": {"DATASET_DIR": "/fallback", "API_TOKEN": "fallback"},
                            "workspace_root": "/var/tmp/nvflare/workspace",
                            "workspace_pvc": "existing-pvc",
                            "worker_service_account": "task-no-api",
                            "run_as_user": max(os.getuid(), 1),
                            "run_as_group": max(os.getgid(), 1),
                        },
                    }
                },
            }
        )
    )
    launcher._prepare_workspace_subpath = Mock(wraps=launcher._prepare_workspace_subpath)
    api = launcher.core_v1 = Mock()
    _model_secret_deletion(api, SimpleNamespace(metadata=SimpleNamespace(uid="cred-uid")))
    api.create_namespaced_pod.return_value.metadata.uid = "cj-uid-1"
    api.create_namespaced_pod.return_value.metadata.finalizers = [CJ_SETTLEMENT_FINALIZER]
    api.read_namespaced_pod.return_value = SimpleNamespace(
        metadata=SimpleNamespace(uid="cj-uid-1"), status=SimpleNamespace(phase="Running")
    )
    launcher.startup_secret_name = "federation-a.site-1"

    def create_credentials(*_args):
        if launcher._ensure_job_credential_secret.call_count > 1:
            api.read_namespaced_secret.side_effect = None
        return "cj-credentials", "cred-uid"

    launcher._ensure_job_credential_secret = Mock(side_effect=create_credentials)
    launcher._own_credential_secret = Mock()
    meta = {
        JobConstants.JOB_ID: _TASK_JOB_ID,
        "launcher_spec": {_TASK_SITE: {"k8s": {"image": "site/image", "num_of_gpus": 2}}},
    }
    return launcher, fl_ctx, meta, pvc_root


def _launch_cp_job(launcher, meta, fl_ctx):
    # Import the actual target explicitly; this test also runs without collecting task-service tests.
    from nvflare.app_opt.task_launcher import k8s_task_service

    with (
        patch("nvflare.app_opt.job_launcher.k8s_launcher.WorkspaceTransferManager") as transfer,
        patch.object(k8s_task_service, "K8sTaskService") as service,
    ):
        transfer.get_or_create.return_value.owner_fqcn = "site-parent"
        transfer.get_or_create.return_value.add_job.return_value = "transfer-token"
        service.get_or_create.return_value.add_job.return_value.lock = __import__("threading").Lock()
        handle = launcher.launch_job(meta, fl_ctx)
    return handle, service, transfer


@pytest.mark.parametrize("lifetime", ["job", "task"])
@pytest.mark.parametrize("extension", ["json", "json.default"])
@pytest.mark.parametrize("budgets", ["defaults", "native_compute", "portable_compute", "cj_gpu"])
@pytest.mark.parametrize("create_status, cleanup_status", [(None, None), (403, None), (500, None), (None, 503)])
def test_cp_submission_uses_shared_jobs_pvc_for_both_lifetimes(
    tmp_path, monkeypatch, lifetime, extension, budgets, create_status, cleanup_status
):
    if lifetime == "task" and _k8s_quantity is None:
        pytest.skip("Kubernetes quantity parser is required for the task backend binding")
    launcher, fl_ctx, meta, pvc_root = _setup_cp_submission(tmp_path, monkeypatch, lifetime, extension)
    api = launcher.core_v1
    if create_status:
        from kubernetes.client.rest import ApiException

        api.create_namespaced_pod.side_effect = ApiException(status=create_status)
    if budgets != "defaults":
        if budgets == "portable_compute":
            meta["resource_spec"] = {"@default": {"num_of_cpus": 2, "memory": "4Gi", "num_of_gpus": 2}}
            del meta["launcher_spec"][_TASK_SITE]["k8s"]["num_of_gpus"]
        else:
            meta["launcher_spec"][_TASK_SITE]["k8s"].update(cpu="2", memory="4Gi")
        if lifetime == "task":
            from nvflare.utils.job_launcher_utils import normalize_cj_resource_spec

            meta["cj_resource_spec"] = {
                "@default": {"num_of_cpus": 0.5, "memory": "1Gi", "num_of_gpus": 1 if budgets == "cj_gpu" else 0}
            }
            normalize_cj_resource_spec(meta, {_TASK_SITE})

    handle, service, transfer = _launch_cp_job(launcher, meta, fl_ctx)
    manifest = api.create_namespaced_pod.call_args.kwargs["body"]
    assert handle.get_manifest() == manifest
    if create_status:
        directory = pvc_root / job_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)
        assert directory.exists() == (create_status == 500)
        assert handle.terminal_return_code == JobReturnCode.EXCEPTION
        return
    assert (handle.task_owner is not None) == (lifetime == "task")
    # An active CJ cannot authorize replacement, even on a persistent volume.
    assert handle.can_restart() is False
    spec = manifest["spec"]
    container = spec["containers"][0]
    assert (
        next(volume for volume in spec["volumes"] if volume["name"] == "startup-kit")["secret"]["secretName"]
        == "federation-a.site-1"
    )
    workspace_volume = next(volume for volume in spec["volumes"] if volume["name"] == "workspace-job")
    workspace_mount = next(mount for mount in container["volumeMounts"] if mount["name"] == "workspace-job")
    assert workspace_volume == {"name": "workspace-job", "persistentVolumeClaim": {"claimName": "existing-pvc"}}
    assert workspace_mount["subPath"] == job_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)
    assert spec["automountServiceAccountToken"] is False
    assert spec["securityContext"] == task_security_context(max(os.getuid(), 1), max(os.getgid(), 1))
    assert container["securityContext"]["allowPrivilegeEscalation"] is False
    if lifetime == "job":
        assert container["resources"]["requests"]["nvidia.com/gpu"] == "2"
        assert "serviceAccountName" not in spec
    else:
        from nvflare.app_opt.job_launcher.k8s_launcher import ENV_CJ_POD_IP

        address = [item for item in container["env"] if item["name"] == ENV_CJ_POD_IP]
        assert address == [
            {
                "name": ENV_CJ_POD_IP,
                "valueFrom": {"fieldRef": {"apiVersion": "v1", "fieldPath": "status.podIP"}},
            }
        ]
        cj_requests = container["resources"]["requests"]
        assert cj_requests["cpu"] == ("0.25" if budgets == "defaults" else "0.5")
        assert cj_requests["memory"] == ("512Mi" if budgets == "defaults" else "1Gi")
        if budgets == "cj_gpu":
            assert cj_requests["nvidia.com/gpu"] == "1"
        else:
            assert "nvidia.com/gpu" not in cj_requests
            assert "nvidia.com/gpu" not in container["resources"]["limits"]
            environment = {item["name"]: item.get("value") for item in container["env"]}
            assert environment["CUDA_VISIBLE_DEVICES"] == ""
            assert environment["NVIDIA_VISIBLE_DEVICES"] == "none"
        backend = service.get_or_create.return_value.add_job.call_args.args[0]
        assert backend.startup_secret_name == "federation-a.site-1"
        compute_requests = backend._job_binding[2]["requests"]
        assert compute_requests["nvidia.com/gpu"] == "2"
        if budgets != "defaults":
            assert compute_requests["cpu"] == "2"
            assert compute_requests["memory"] == "4Gi"
        assert spec["serviceAccountName"] == "task-no-api"
    # Existing credential ownership and workspace-transfer mechanisms are retained.
    launcher._own_credential_secret.assert_called_once()
    transfer.get_or_create.return_value.add_job.assert_called_once_with(_TASK_JOB_ID, str(tmp_path), "default")
    launcher._prepare_workspace_subpath.assert_called_once_with(_TASK_JOB_ID, _TASK_SITE, None)
    job_dir = pvc_root / workspace_mount["subPath"]
    (job_dir / "committed-checkpoint").write_bytes(b"persist across CJ deletion")
    (tmp_path / "cp-private-state").write_bytes(b"private")
    assert not (job_dir / "cp-private-state").exists()
    from nvflare.app_opt.job_launcher.workspace_cell_transfer import ENV_PERSISTENT_WORKSPACE, WORKSPACE_READY_FILE

    assert {item["name"]: item.get("value") for item in container["env"]}[ENV_PERSISTENT_WORKSPACE] == "1"
    (job_dir / WORKSPACE_READY_FILE).touch()
    api.read_namespaced_pod.return_value = _exited_cj(handle)
    if handle.task_owner is not None:
        handle.task_owner.backend.cleanup_timeout = 0.01
        handle.task_owner.thread.is_alive.return_value = False
    handle.wait()
    assert handle.can_restart()
    old_handle = handle
    fl_ctx.set_prop(FLContextKey.JOB_RESTART_HANDLE, old_handle, private=True, sticky=False)
    api.read_namespaced_pod.return_value = SimpleNamespace(
        metadata=SimpleNamespace(uid="cj-uid-2"), status=SimpleNamespace(phase="Running")
    )
    api.create_namespaced_pod.return_value.metadata.uid = "cj-uid-2"
    api.read_namespaced_pod.return_value.metadata.uid = "cj-uid-2"
    if cleanup_status:
        api.delete_namespaced_pod.side_effect = _FakeApiException(status=cleanup_status)
    with (
        patch("nvflare.app_opt.job_launcher.k8s_launcher.WorkspaceTransferManager", transfer),
        patch("nvflare.app_opt.task_launcher.k8s_task_service.K8sTaskService", service),
    ):
        handle = launcher.launch_job(meta, fl_ctx)
    assert handle.pod_uid == "cj-uid-2"
    assert handle.pod_name != old_handle.pod_name
    api.delete_namespaced_pod.assert_called_once_with(
        name=old_handle.pod_name,
        namespace=old_handle.namespace,
        body={"preconditions": {"uid": old_handle.pod_uid}},
        _request_timeout=10.0,
    )
    assert handle.workspace_reservation == old_handle.workspace_reservation
    assert handle.pod_manifest["spec"]["volumes"] == spec["volumes"]
    assert handle.pod_manifest["spec"]["containers"][0]["volumeMounts"] == container["volumeMounts"]
    assert launcher._ensure_job_credential_secret.call_args_list[0].args[0] != (
        launcher._ensure_job_credential_secret.call_args_list[1].args[0]
    )
    assert (job_dir / "committed-checkpoint").read_bytes() == b"persist across CJ deletion"
    api.delete_namespaced_pod.side_effect = None
    handle.terminate()
    assert (job_dir / "committed-checkpoint").read_bytes() == b"persist across CJ deletion"
    with pytest.raises(ValueError, match="already exists"):
        launcher._prepare_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)
    assert (job_dir / "committed-checkpoint").read_bytes() == b"persist across CJ deletion"


@pytest.mark.parametrize("lifetime, cj_image_override", [("job", True), ("task", True), ("task", False)])
def test_cp_routes_study_runtime_to_the_pod_running_training(
    tmp_path, monkeypatch, caplog, lifetime, cj_image_override
):
    from nvflare.apis.task_launcher_spec import TaskLaunchRequest
    from nvflare.app_opt.task_launcher.k8s_launcher import SETTLEMENT_FINALIZER, WORKER_MODULE
    from nvflare.private.fed.task_worker.config_vars import ENV_WORKER_CONFIG_VARS
    from nvflare.private.fed.task_worker.protocol import TaskAttemptIdentity, WorkerBootstrap, write_bootstrap
    from tests.k8s_task_test_utils import PodApi

    if lifetime == "task" and _k8s_quantity is None:
        pytest.skip("Kubernetes quantity parser is required for the task backend binding")
    launcher, fl_ctx, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, lifetime)
    if not cj_image_override:
        del meta["launcher_spec"][_TASK_SITE]["k8s"]["image"]
    meta[JobMetaKey.STUDY.value] = "study-a"
    (tmp_path / "local" / "study_runtime.yaml").write_text(
        """
format_version: 2
studies:
  study-a:
    container: {image: site/study-worker}
    datasets:
      training: {source: training-pvc, mode: ro}
      output: {source: output-pvc, mode: rw}
    env:
      DATASET_DIR: /data/study-a/training
      "LABEL$(DATASET_DIR)": custom-label
    secret_env:
      API_TOKEN: {source: study-auth, key: token}
    secret_mounts:
      bundle:
        source: study-files
        mount_path: /run/study
        items: {ca.pem: trust.pem}
    pod_template:
      spec:
        nodeSelector: {pool: coordinators}
        containers: [{name: nvflare_job}]
    worker_pod_template: worker.yaml
"""
    )
    (tmp_path / "local" / "worker.yaml").write_text(
        """
apiVersion: v1
kind: Pod
metadata:
  name: unused-name
  namespace: wrong-namespace
  finalizers: [example.com/template-finalizer]
  labels: {workload: training, nvflare.nvidia.com/attempt: unused-attempt}
  annotations:
    example.com/monitor: "true"
    nvflare.nvidia.com/task-identity: unused-identity
spec:
  nodeSelector: {pool: gpu}
  affinity:
    nodeAffinity:
      preferredDuringSchedulingIgnoredDuringExecution:
        - weight: 1
          preference:
            matchExpressions: [{key: capacity, operator: In, values: [spot]}]
  tolerations: [{key: gpu, operator: Exists, effect: NoSchedule}]
  priorityClassName: training
  imagePullSecrets: [{name: training-registry}]
  restartPolicy: Always
  automountServiceAccountToken: true
  serviceAccountName: unused-account
  containers:
    - name: template
      image: unused-image
      command: [unused-command]
      workingDir: /unused-directory
      ports: [{name: metrics, containerPort: 9090}]
      securityContext: {privileged: true}
"""
    )
    with caplog.at_level("INFO", logger=launcher.logger.name):
        handle, service, _ = _launch_cp_job(launcher, meta, fl_ctx)
    cj_spec = handle.pod_manifest["spec"]
    cj = cj_spec["containers"][0]
    assert cj_spec["nodeSelector"] == {"pool": "coordinators"}
    assert "affinity" not in cj_spec and "tolerations" not in cj_spec
    assert "workload" not in handle.pod_manifest["metadata"].get("labels", {})
    assert cj["image"] == ("site/image" if cj_image_override else "site/study-worker")
    assert ("Using study image site/study-worker for the task-mode CJ" in caplog.text) == (not cj_image_override)

    if lifetime == "task":
        assert {v["name"] for v in cj_spec["volumes"]} == {"workspace-job", "startup-kit"}
        assert {m["name"] for m in cj["volumeMounts"]} == {"workspace-job", "startup-kit"}
        cj_env = {e["name"]: e for e in cj["env"]}
        assert set(cj_env).isdisjoint({"DATASET_DIR", "API_TOKEN"})
        deferred_names = cj_env[ENV_WORKER_CONFIG_VARS]["value"]
        assert "$(" not in deferred_names
        assert json.loads(deferred_names) == ["DATASET_DIR", "LABEL$(DATASET_DIR)"]
        backend = service.get_or_create.return_value.add_job.call_args.args[0]
        api = backend.core_v1 = PodApi()
        identity = TaskAttemptIdentity(_TASK_JOB_ID, _TASK_SITE, "task", "train", "attempt")
        cwd = backend.workspace_root
        bootstrap = WorkerBootstrap(identity, cwd + "/artifacts", cwd, {"path": "unused.Compute"})
        os.mkdir(os.path.join(backend.storage_root, "artifacts"))
        write_bootstrap(os.path.join(backend.storage_root, "bootstrap.json"), bootstrap)
        request = TaskLaunchRequest(
            identity.job_id,
            identity.site_name,
            identity.task_id,
            identity.attempt_id,
            ("/cj/python", "-m", WORKER_MODULE, "--bootstrap", cwd + "/bootstrap.json", "--parent_pid", "123"),
            cwd=cwd,
        )
        backend.launch_task(request)
        spec = api.manifest["spec"]
        container = spec["containers"][0]
        assert len(spec["containers"]) == 1
        assert {"hostNetwork", "hostPID", "hostIPC", "initContainers", "ephemeralContainers"}.isdisjoint(spec)
        assert spec["restartPolicy"] == "Never"
        assert spec["automountServiceAccountToken"] is False
        assert spec["serviceAccountName"] == "task-no-api"
        metadata = api.manifest["metadata"]
        assert metadata["name"].startswith("nvft-")
        assert metadata["namespace"] == "site"
        assert metadata["finalizers"] == [SETTLEMENT_FINALIZER]
        assert metadata["labels"]["workload"] == "training"
        assert metadata["labels"]["nvflare.nvidia.com/attempt"] != "unused-attempt"
        assert metadata["annotations"]["example.com/monitor"] == "true"
        assert json.loads(metadata["annotations"]["nvflare.nvidia.com/task-identity"]) == list(request.identity)
        assert container["command"] == ["/usr/local/bin/python"]
        assert container["workingDir"] == cwd
        assert container["ports"] == [{"name": "metrics", "containerPort": 9090}]
        assert not container["securityContext"].get("privileged")
        assert spec["priorityClassName"] == "training"
        assert spec["imagePullSecrets"] == [{"name": "training-registry"}]
        subpath = job_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)
        assert {m["mountPath"]: m["subPath"] for m in container["volumeMounts"] if m["name"] == "workspace"} == {
            cwd: subpath,
            cwd + "/local": subpath + "/local",
        }
        assert container["image"] == "site/study-worker"
        assert {"name": ENV_WORKER_CONFIG_VARS, "value": deferred_names} in container["env"]
        assert spec["nodeSelector"] == {"pool": "gpu"}
        preference = spec["affinity"]["nodeAffinity"]["preferredDuringSchedulingIgnoredDuringExecution"][0]
        assert preference["preference"]["matchExpressions"] == [
            {"key": "capacity", "operator": "In", "values": ["spot"]}
        ]
        assert spec["tolerations"] == [{"key": "gpu", "operator": "Exists", "effect": "NoSchedule"}]
    else:
        spec, container = cj_spec, cj
        service.get_or_create.assert_not_called()

    volumes = {v["name"]: v for v in spec["volumes"]}
    mounts = {m["mountPath"]: m for m in container["volumeMounts"]}
    for name, read_only in (("training", True), ("output", False)):
        mount = mounts[f"/data/study-a/{name}"]
        assert mount["readOnly"] is read_only
        claim = {"claimName": f"{name}-pvc"}
        if lifetime == "task" and read_only:
            claim["readOnly"] = True
        assert volumes[mount["name"]]["persistentVolumeClaim"] == claim
    secret_mount = mounts["/run/study"]
    assert secret_mount["readOnly"] is True
    assert volumes[secret_mount["name"]]["secret"] == {
        "secretName": "study-files",
        "items": [{"key": "ca.pem", "path": "trust.pem"}],
    }
    assert {"name": "DATASET_DIR", "value": "/data/study-a/training"} in container["env"]
    assert [e for e in container["env"] if e["name"] == "API_TOKEN"] == [
        {"name": "API_TOKEN", "valueFrom": {"secretKeyRef": {"name": "study-auth", "key": "token"}}}
    ]


@pytest.mark.parametrize(
    "study_config, error",
    [
        ("datasets: {training: {source: existing-pvc, mode: ro}}", "jobs PVC"),
        (
            f"secret_mounts: {{bundle: {{source: data, mount_path: /{os.path.realpath('/var/tmp/nvflare/workspace/local')}}}}}",
            "overlaps the worker workspace",
        ),
        ("secret_env: {NVIDIA_VISIBLE_DEVICES: {source: config, key: gpu}}", "reserved names"),
        ("worker_pod_template: {spec: {hostNetwork: true}}", "one isolated container"),
        ("worker_pod_template: {spec: {containers: [{}, {}]}}", "one isolated container"),
        ("worker_pod_template: {spec: {containers: [{env: {}}]}}", "cannot configure spec.containers[0].env"),
        (
            "worker_pod_template: {metadata: {annotations: "
            "{container.apparmor.security.beta.kubernetes.io/nvflare-task: unconfined}}}",
            "cannot configure legacy security annotations",
        ),
        (
            "worker_pod_template: {spec: {containers: [{ports: [{containerPort: 9090, hostPort: 9090}]}]}}",
            "cannot publish ports on the host",
        ),
        (
            "worker_pod_template: {spec: {volumes: [{name: extra, persistentVolumeClaim: {claimName: existing-pvc}}]}}",
            "cannot configure spec.volumes",
        ),
        (
            "worker_pod_template: {spec: {containers: [{volumeMounts: [{name: workspace, mountPath: /elsewhere}]}]}}",
            "cannot configure spec.containers[0].volumeMounts",
        ),
    ],
)
def test_invalid_study_worker_settings_prevent_cj_submission(tmp_path, monkeypatch, caplog, study_config, error):
    launcher, fl_ctx, meta, pvc_root = _setup_cp_submission(tmp_path, monkeypatch, "task")
    meta[JobMetaKey.STUDY.value] = "study-a"
    (tmp_path / "local" / "study_runtime.yaml").write_text(
        f"format_version: 2\nstudies:\n  study-a:\n    {study_config}\n"
    )

    handle, service, _ = _launch_cp_job(launcher, meta, fl_ctx)
    assert handle.terminal_return_code == JobReturnCode.EXCEPTION
    assert error in caplog.text
    launcher.core_v1.delete_namespaced_secret.assert_called_once_with(
        name="cj-credentials", namespace="site", body={"preconditions": {"uid": "cred-uid"}}, _request_timeout=10.0
    )
    service.get_or_create.assert_not_called()
    launcher.core_v1.create_namespaced_pod.assert_not_called()
    assert not (pvc_root / job_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)).exists()


def _initialized_cj(tmp_path):
    from nvflare.app_opt.job_launcher.workspace_cell_transfer import WORKSPACE_READY_FILE

    handle = _make_handle(workspace_job_id="job-1")
    handle.pod_uid = "cj-uid"
    handle._settlement_finalizer_observed = True
    info = tmp_path.stat()
    handle.workspace_reservation = (str(tmp_path), info.st_dev, info.st_ino)
    (tmp_path / WORKSPACE_READY_FILE).touch()
    return handle


def _monitored_cj(tmp_path, sandbox_down=True):
    """A CJ whose monitor has observed its terminal Pod, with or without sandbox teardown."""
    handle = _initialized_cj(tmp_path)
    handle.api_instance.read_namespaced_pod.return_value = _exited_cj(handle, sandbox_down=sandbox_down)
    handle.poll()
    return handle


def _removed_after(*pods):
    """Pod reads that return each observation once and 404 from then on."""
    remaining = list(pods)

    def read(**_kwargs):
        if remaining:
            return remaining.pop(0)
        raise _FakeApiException(status=404, reason="Not Found")

    return read


@contextmanager
def _launcher_clock(on_sleep=None):
    """Replace the launcher's clock: time moves only when the launcher sleeps or a test sets clock.now."""
    with patch("nvflare.app_opt.job_launcher.k8s_launcher.time") as clock:
        clock.now = 0

        def sleep(seconds):
            clock.now += seconds
            if clock.sleep.call_count > 120:
                pytest.fail("launcher exceeded its bounded observation budget")
            if on_sleep:
                on_sleep(clock)

        clock.time.side_effect = lambda: clock.now
        clock.monotonic.side_effect = lambda: clock.now
        clock.sleep.side_effect = sleep
        yield clock


def _monitor_cj(handle, tmp_path, on_pending=None, allocated_resource=None, resource_manager=None):
    """Run CP's CJ monitor to completion; return the replacement launches and the reported outcome."""
    from nvflare.apis.job_launcher_spec import JobHandleSpec
    from nvflare.private.fed.client.client_executor import (
        _RESTART_KEY,
        _RUN_STATE_KEY,
        JobExecutor,
        _JobRestart,
        _RunState,
    )
    from nvflare.private.fed.client.client_status import ClientStatus

    client, ctx = MagicMock(), _make_launch_fl_ctx()
    executor = JobExecutor(client, "startup")
    executor.max_cj_restart_failures = 3
    executor.run_processes["job-1"] = {
        RunProcessKey.JOB_HANDLE: handle,
        RunProcessKey.STATUS: ClientStatus.STARTED,
        _RESTART_KEY: _JobRestart(Mock(), {}, {}),
    }
    replacement = MagicMock(spec=JobHandleSpec)
    replacement.poll.return_value = JobReturnCode.SUCCESS

    def launch(_job_id, _restart, pending, fl_ctx):
        assert fl_ctx.get_prop(FLContextKey.JOB_RESTART_HANDLE) is handle
        pending.attach(replacement)

    executor._launch_job = Mock(side_effect=launch)
    if on_pending:
        state = _RunState()
        state.wake = Mock()
        state.wake.wait.side_effect = lambda _interval: on_pending(executor)
        executor.run_processes["job-1"][_RUN_STATE_KEY] = state
    # An abrupt CJ exit leaves no process.rc in CP's separate private workspace.
    executor._wait_child_process_finish(
        client, "job-1", allocated_resource, None, resource_manager, str(tmp_path / "cp"), ctx
    )
    assert not executor.run_processes
    assert ctx.get_prop(FLContextKey.JOB_RESTART_HANDLE) is None
    return executor._launch_job.call_count, client.send_request_before_shutdown.call_args.kwargs["request"].payload


def test_cp_observation_recovers_before_the_healthy_cj_finishes(tmp_path):
    from nvflare.private.fed.client.client_executor import _RUN_STATE_KEY, _RunPhase
    from nvflare.private.fed.client.client_status import ClientStatus

    handle = _initialized_cj(tmp_path)
    owner = handle.task_owner = Mock()
    _credential_for(handle)
    api = handle.api_instance
    api.read_namespaced_pod.side_effect = _FakeApiException(status=503)
    state, recovered = {}, []
    resources = Mock()

    def live_read(**_kwargs):
        state["observed_live"] = True
        return _make_pod_response(phase="Running")

    def restore_api(executor):
        state["executor"] = executor
        api.read_namespaced_pod.side_effect = live_read

    def inspect_recovery(_clock):
        if not state.pop("observed_live", False):
            return
        executor = state["executor"]
        status = executor.check_status("job-1")
        try:
            start_status = executor.check_start_app("job-1")
        except RuntimeError:
            start_status = None
        executor.get_run_processes_keys()
        recovered.append(
            (
                status,
                start_status,
                executor.run_processes["job-1"][_RUN_STATE_KEY].phase,
                owner.release.called,
                resources.free_resources.called,
            )
        )
        api.read_namespaced_pod.side_effect = None
        api.read_namespaced_pod.return_value = _exited_cj(handle, exit_code=0)

    with _launcher_clock(on_sleep=inspect_recovery):
        launches, _outcome = _monitor_cj(
            handle, tmp_path, on_pending=restore_api, allocated_resource={"gpu": 1}, resource_manager=resources
        )
    assert len(recovered) == 1
    status, start_status, phase, owner_released, admission_released = recovered[0]
    assert "pending" not in status
    assert start_status == ClientStatus.STARTED
    assert phase == _RunPhase.MONITORING
    assert not owner_released and not admission_released
    assert launches == 0
    owner.release.assert_called_once()
    resources.free_resources.assert_called_once()


@pytest.fixture
def recoverable_cj(tmp_path):
    return _monitored_cj(tmp_path)


@pytest.mark.parametrize("task_mode", [False, True], ids=["resident", "task"])
@pytest.mark.parametrize(
    "exit_code, cancelled, restart_expected",
    [
        (0, False, False),
        (1, False, True),
        (9, False, False),
        (101, False, True),
        (102, False, False),
        (103, False, False),
        (104, False, True),
        (137, False, True),
        (143, False, True),
        (137, True, False),
    ],
)
def test_cp_monitor_recovers_confirmed_cj_failures(tmp_path, task_mode, exit_code, cancelled, restart_expected):
    from nvflare.private.defs import JobOutcomeMsgKey

    handle = _initialized_cj(tmp_path)
    handle.api_instance.read_namespaced_pod.return_value = _exited_cj(handle, exit_code=exit_code)
    if task_mode:
        handle.task_owner = Mock()
        handle.task_owner.backend.cleanup_timeout = 1
        handle.task_owner.thread.is_alive.return_value = False
    if cancelled:
        handle.terminate()

    launches, outcome = _monitor_cj(handle, tmp_path)
    assert launches == int(restart_expected)
    assert outcome[JobOutcomeMsgKey.CODE] == (9 if cancelled else 0 if restart_expected else exit_code)


@pytest.mark.parametrize("task_mode", [False, True], ids=["resident", "task"])
@pytest.mark.parametrize("shutdown_observed", [True, False], ids=["shutdown-observed", "shutdown-unobserved"])
def test_cp_monitor_replaces_a_removed_cj_only_after_observing_its_shutdown(tmp_path, task_mode, shutdown_observed):
    # A Pod removed outside FLARE is never an abort. It is replaced only when CP
    # observed the kubelet's shutdown evidence before the Pod object disappeared.
    from nvflare.private.defs import JobOutcomeMsgKey
    from nvflare.private.fed.client.client_executor import REPORTABLE_JOB_FAILURES

    handle = _initialized_cj(tmp_path)
    observed = [_exited_cj(handle)] if shutdown_observed else []
    handle.api_instance.read_namespaced_pod.side_effect = _removed_after(*observed)
    if task_mode:
        handle.task_owner = Mock()
        handle.task_owner.backend.cleanup_timeout = 1
        handle.task_owner.thread.is_alive.return_value = False

    launches, outcome = _monitor_cj(handle, tmp_path)
    assert launches == int(shutdown_observed)
    if shutdown_observed:
        assert outcome[JobOutcomeMsgKey.CODE] == JobReturnCode.SUCCESS
    else:
        assert outcome[JobOutcomeMsgKey.CODE] == ProcessExitCode.INFRASTRUCTURE_ERROR
        assert outcome[JobOutcomeMsgKey.REASON] == REPORTABLE_JOB_FAILURES[ProcessExitCode.INFRASTRUCTURE_ERROR]
    handle.api_instance.delete_namespaced_pod.assert_not_called()


def _evicted_cj(handle, sandbox_down=True, exit_code=137):
    pod = _exited_cj(handle, sandbox_down=sandbox_down, exit_code=exit_code or 137)
    pod.status.reason = "Evicted"
    if exit_code is None:
        running = SimpleNamespace(name=handle._job_container_name, state=SimpleNamespace(terminated=None))
        pod.status.container_statuses = [running]
    return pod


@pytest.mark.parametrize("cause", ["deletion", "disruption", "eviction"])
@pytest.mark.parametrize("exit_code", [137, 143, None, ProcessExitCode.CONFIG_ERROR])
def test_external_pod_disruption_preserves_outcome_class(cause, exit_code):
    handle = _make_handle()
    pod = _exited_cj(handle, exit_code=exit_code or 137)
    if cause == "deletion":
        pod.metadata.deletion_timestamp = "2026-12-09T00:00:00Z"
    elif cause == "disruption":
        pod.status.conditions.append(_make_condition("DisruptionTarget", "True"))
    else:
        pod.status.reason = "Evicted"
    if exit_code is None:
        pod.status.container_statuses = [
            SimpleNamespace(name=handle._job_container_name, state=SimpleNamespace(terminated=None))
        ]
    handle.api_instance.read_namespaced_pod.return_value = pod
    expected = (
        ProcessExitCode.CONFIG_ERROR
        if exit_code == ProcessExitCode.CONFIG_ERROR
        else ProcessExitCode.INFRASTRUCTURE_ERROR
    )
    result = handle.poll()
    assert handle.terminal_return_code == expected
    assert result == (JobReturnCode.UNKNOWN if exit_code is None else expected)


@pytest.mark.parametrize("disruption_condition", [None, "False"])
def test_unmarked_container_failure_stays_application_error(disruption_condition):
    handle = _make_handle()
    pod = _exited_cj(handle, exit_code=137)
    if disruption_condition is not None:
        pod.status.conditions.append(_make_condition("DisruptionTarget", disruption_condition))
    handle.api_instance.read_namespaced_pod.return_value = pod
    assert handle.poll() == JobReturnCode.EXECUTION_ERROR


@pytest.mark.parametrize("completed", [True, False])
def test_external_deletion_preserves_success_and_requested_abort(completed):
    handle = _make_handle()
    pod = _exited_cj(handle, exit_code=0 if completed else 143)
    pod.metadata.deletion_timestamp = "2026-12-09T00:00:00Z"
    pod.status.conditions.append(_make_condition("DisruptionTarget", "True"))
    if not completed:
        handle.terminate()
    handle.api_instance.read_namespaced_pod.return_value = pod
    assert handle.poll() == (JobReturnCode.SUCCESS if completed else JobReturnCode.ABORTED)


@pytest.mark.parametrize("recoverable", [True, False], ids=["recoverable", "uninitialized-workspace"])
@pytest.mark.parametrize("first_exit", [None, 137, 143], ids=["container-running", "sigkill", "sigterm"])
def test_cp_monitor_treats_an_evicted_cj_as_lost_infrastructure(tmp_path, recoverable, first_exit):
    # The kubelet reports Failed/Evicted before it stops the container, so CP's first
    # read may or may not carry the signal exit. The outcome must not depend on which.
    from itertools import chain, repeat

    from nvflare.app_opt.job_launcher.workspace_cell_transfer import WORKSPACE_READY_FILE
    from nvflare.private.defs import JobOutcomeMsgKey

    handle = _initialized_cj(tmp_path)
    first = _evicted_cj(handle, sandbox_down=False, exit_code=first_exit)
    settled = _evicted_cj(handle, exit_code=first_exit or 137)
    handle.api_instance.read_namespaced_pod.side_effect = chain([first], repeat(settled))
    if not recoverable:
        (tmp_path / WORKSPACE_READY_FILE).unlink()

    launches, outcome = _monitor_cj(handle, tmp_path)
    assert launches == int(recoverable)
    assert outcome[JobOutcomeMsgKey.CODE] == (
        JobReturnCode.SUCCESS if recoverable else ProcessExitCode.INFRASTRUCTURE_ERROR
    )
    handle.api_instance.delete_namespaced_pod.assert_not_called()


@pytest.mark.parametrize(
    "exit_code, cancelled, expected",
    [(ProcessExitCode.CONFIG_ERROR, False, ProcessExitCode.CONFIG_ERROR), (137, True, JobReturnCode.ABORTED)],
    ids=["flare-exit-code", "flare-stop"],
)
def test_cp_monitor_keeps_what_flare_knows_about_an_evicted_cj(tmp_path, exit_code, cancelled, expected):
    from nvflare.private.defs import JobOutcomeMsgKey

    handle = _initialized_cj(tmp_path)
    handle.api_instance.read_namespaced_pod.return_value = _evicted_cj(handle, exit_code=exit_code)
    if cancelled:
        handle.terminate()

    launches, outcome = _monitor_cj(handle, tmp_path)
    assert launches == 0
    assert outcome[JobOutcomeMsgKey.CODE] == expected


@pytest.mark.parametrize("fault", ["ephemeral", "uninitialized", "node-lost", "different-uid", "cancelled"])
def test_recovery_requires_durable_initialized_workspace_and_confirmed_cj(recoverable_cj, tmp_path, fault):
    from nvflare.app_opt.job_launcher.workspace_cell_transfer import WORKSPACE_READY_FILE

    handle = recoverable_cj
    pod = handle.api_instance.read_namespaced_pod.return_value
    if fault == "ephemeral":
        handle.workspace_reservation = None
    elif fault == "uninitialized":
        (tmp_path / WORKSPACE_READY_FILE).unlink()
    elif fault == "node-lost":
        pod.status.reason = "NodeLost"
    elif fault == "different-uid":
        pod.metadata.uid = "replacement"
    else:
        handle.terminate()
    assert handle.can_restart() is False


@pytest.mark.parametrize("shutdown_observed", [True, False])
def test_recovery_after_pod_removal_requires_previously_observed_shutdown(tmp_path, shutdown_observed):
    # The monitor saw the terminal Pod with or without sandbox teardown; the
    # recovery reread then finds the Pod gone. A 404 alone must not authorize restart.
    handle = _monitored_cj(tmp_path, sandbox_down=shutdown_observed)
    handle.api_instance.read_namespaced_pod.side_effect = _FakeApiException(status=404, reason="Not Found")
    assert handle.can_restart() is shutdown_observed


@pytest.mark.parametrize("api_recovers", [True, False])
def test_recovery_keeps_observing_through_api_errors_within_cleanup_bound(recoverable_cj, api_recovers):
    # An API outage is neither proof of shutdown nor a reason to give up early.
    # Evidence seen before the outage still needs a definitive read to be used.
    handle = recoverable_cj
    pod = handle.api_instance.read_namespaced_pod.return_value
    outage = _FakeApiException(status=503, reason="Service Unavailable")
    handle.api_instance.read_namespaced_pod.side_effect = [outage, pod] if api_recovers else outage
    with _launcher_clock() as clock:
        assert handle.can_restart() is api_recovers
    # A resident CJ gets the default 60-second bound.
    assert clock.now == (1 if api_recovers else 60)


@pytest.mark.parametrize("second_read", ["late-success", "error"])
def test_recovery_is_bounded_by_the_cleanup_timeout(recoverable_cj, second_read):
    # Neither a Pod read nor a poll sleep may outlast the bound, and a read that
    # only succeeds after it does not authorize replacement.
    handle = recoverable_cj
    owner = handle.task_owner = Mock()
    owner.backend.cleanup_timeout = 1.5
    owner.thread.is_alive.return_value = False
    pod = handle.api_instance.read_namespaced_pod.return_value
    request_timeouts = []
    with _launcher_clock() as clock:

        def read(_request_timeout, **_kwargs):
            request_timeouts.append(_request_timeout)
            if len(request_timeouts) == 1 or second_read == "error":
                raise _FakeApiException(status=503, reason="Service Unavailable")
            clock.now = 5
            return pod

        handle.api_instance.read_namespaced_pod.side_effect = read
        assert handle.can_restart() is False
    assert request_timeouts == [1.5, 0.5]
    sleeps = [call.args[0] for call in clock.sleep.call_args_list]
    assert sleeps == ([1] if second_read == "late-success" else [1, 0.5])


@pytest.mark.parametrize("outcome", ["settled", "timeout", "cancelled"])
@pytest.mark.parametrize("order", ["worker-first", "cj-first", "together"])
def test_recovery_waits_for_cj_sandbox_and_cp_owned_tasks(tmp_path, outcome, order):
    handle = _monitored_cj(tmp_path, sandbox_down=order == "cj-first")
    owner = handle.task_owner = Mock()
    owner.backend.cleanup_timeout = 5
    owner.thread.is_alive.return_value = order != "worker-first"
    pod = handle.api_instance.read_namespaced_pod.return_value

    def advance(clock):
        if outcome == "settled":
            pod.status.conditions[0].status = "False"
            owner.thread.is_alive.return_value = False
        elif outcome == "cancelled":
            handle.terminate()
        else:
            clock.now = 60

    with _launcher_clock(on_sleep=advance) as clock:
        assert handle.can_restart() == (outcome == "settled")
        clock.sleep.assert_called_once()


@pytest.mark.parametrize("runner_uid", [0, 1000], ids=["root-runner", "nonroot-runner"])
def test_recovery_cannot_adopt_a_replaced_workspace(tmp_path, monkeypatch, recoverable_cj, runner_uid):
    with patch.object(os, "getuid", return_value=runner_uid), patch.object(os, "getgid", return_value=runner_uid):
        launcher = _task_profile(tmp_path)
    _mock_job_workspace_owner(monkeypatch, launcher, job_id="job-1")
    subpath = launcher._prepare_workspace_subpath("job-1", _TASK_SITE)
    directory = tmp_path / subpath
    info = directory.stat()
    recoverable_cj.workspace_reservation = (str(directory), info.st_dev, info.st_ino)
    assert launcher._prepare_workspace_subpath("job-1", _TASK_SITE, recoverable_cj) == subpath
    directory.rename(directory.with_name("old"))
    directory.mkdir()
    with pytest.raises(ValueError, match="differs"):
        launcher._prepare_workspace_subpath("job-1", _TASK_SITE, recoverable_cj)


@pytest.mark.parametrize("fault", ["sidecar", "host", "missing-volume", "wrong-mount", "unknown-lifetime"])
def test_unsupported_cj_profiles_fail_before_submission(tmp_path, fault):
    path = tmp_path / "client.json"
    path.write_text(json.dumps({"execution_lifetime": "other" if fault == "unknown-lifetime" else "task"}))
    workspace = SimpleNamespace(get_client_app_config_file_path=lambda _: str(path))
    manifest = {
        "spec": {
            "volumes": [{"name": "workspace-job", "emptyDir": {}}],
            "containers": [
                {"name": "cj", "volumeMounts": [{"name": "workspace-job", "mountPath": "/var/tmp/nvflare/workspace"}]}
            ],
        }
    }
    if fault == "sidecar":
        manifest["spec"]["containers"].append({"name": "sidecar"})
    elif fault == "host":
        manifest["spec"]["hostPID"] = True
    elif fault == "missing-volume":
        manifest["spec"]["volumes"] = []
    elif fault == "wrong-mount":
        manifest["spec"]["containers"][0]["volumeMounts"][0]["mountPath"] = "/other"
    with pytest.raises(ValueError):
        launcher = _task_profile(tmp_path)
        context = Mock()
        context.get_prop.return_value = workspace
        lifetime = launcher.get_execution_lifetime({JobConstants.JOB_ID: _TASK_JOB_ID}, context)
        launcher.prepare_job_manifest(
            copy.deepcopy(manifest), _TASK_JOB_ID, _TASK_SITE, workspace, execution_lifetime=lifetime
        )


def test_subpaths_are_site_and_job_scoped_without_raw_path_components():
    paths = {
        job_workspace_subpath(job, site) for job in (_TASK_JOB_ID, "../other") for site in (_TASK_SITE, "site/other")
    }
    assert len(paths) == 4
    assert all(path.startswith("nvflare-tasks/") and ".." not in path for path in paths)


@pytest.mark.parametrize("uid,gid", [(0, 1000), (1000, 0), (True, 1000), (1000, "1000")])
def test_profile_requires_numeric_nonroot_filesystem_identity(uid, gid):
    with pytest.raises(ValueError, match="explicit positive numeric ID"):
        task_security_context(uid, gid)


def test_cp_creates_fresh_owned_subpath_without_reusing_retained_workspace(tmp_path):
    launcher = _task_profile(tmp_path)
    if os.getuid() == 0:
        with pytest.raises(ValueError, match="same nonroot numeric UID"):
            launcher._prepare_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)
        return
    subpath = launcher._prepare_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)
    directory = tmp_path / subpath
    assert directory.is_dir()
    assert directory.stat().st_uid == os.getuid()
    (directory / "retained-result").write_bytes(b"do not discard")
    with pytest.raises(ValueError, match="retained job/site data cannot be reused"):
        launcher._prepare_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)
    assert (directory / "retained-result").read_bytes() == b"do not discard"


def test_cp_rejects_unmounted_pvc_or_replaced_parent(tmp_path):
    launcher = _task_profile(tmp_path / "unmounted")
    with pytest.raises(ValueError, match="already be mounted"):
        launcher._prepare_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)
    (tmp_path / "outside").mkdir()
    (tmp_path / "nvflare-tasks").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="real directory"):
        _task_profile(tmp_path)._prepare_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)


@pytest.mark.parametrize(
    "missing",
    ["job_workspace_pvc", "job_workspace_pvc_root", "run_as_user", "run_as_group"],
)
def test_client_task_settings_must_be_complete(missing):
    settings = {
        "job_workspace_pvc": "existing-pvc",
        "job_workspace_pvc_root": "/cp/task-pvc",
        "run_as_user": 1000,
        "run_as_group": 1000,
    }
    settings.pop(missing)
    with pytest.raises(ValueError, match="together"):
        ClientK8sJobLauncher(config_file_path=None, **settings)


@pytest.mark.parametrize("phase", ["Unknown", "Pending"])
def test_never_started_task_cj_is_terminated_and_cp_owner_retains_cleanup(phase):
    api = Mock()
    api.read_namespaced_pod.return_value = SimpleNamespace(
        metadata=SimpleNamespace(uid="cj-uid"),
        status=SimpleNamespace(
            phase=phase,
            conditions=[SimpleNamespace(type="PodScheduled", status="True")],
            container_statuses=[
                SimpleNamespace(
                    state=SimpleNamespace(waiting=SimpleNamespace(reason="ImagePullBackOff", message="pull failed"))
                )
            ],
        ),
    )
    handle = _make_handle(api=api)
    owner = handle.task_owner = Mock()
    with _launcher_clock(), pytest.raises(TimeoutError):
        handle.wait()
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.terminal_return_code == JobReturnCode.EXCEPTION
    owner.close.assert_called()
    owner.release.assert_not_called()
    api.delete_namespaced_pod.assert_called_once()


def test_resident_persistence_is_an_explicit_site_choice(tmp_path):
    launcher = _task_profile(tmp_path, persist_resident_workspaces=False)
    manifest = {"spec": {"volumes": [{"name": "workspace-job", "emptyDir": {}}]}}
    launcher.prepare_job_manifest(manifest, _TASK_JOB_ID, _TASK_SITE, None, execution_lifetime="job")
    assert manifest["spec"]["volumes"][0] == {"name": "workspace-job", "emptyDir": {}}
    assert not (tmp_path / job_workspace_subpath(_TASK_JOB_ID, _TASK_SITE)).exists()


def test_persistent_profile_preserves_site_security_context(tmp_path, monkeypatch):
    launcher = _task_profile(tmp_path)
    _mock_job_workspace_owner(monkeypatch, launcher)
    manifest = {
        "spec": {
            "securityContext": {
                "seccompProfile": {"type": "RuntimeDefault"},
                "supplementalGroups": [2000],
                "runAsUser": 0,
            },
            "volumes": [{"name": "workspace-job", "emptyDir": {}}],
            "containers": [
                {
                    "name": "cj",
                    "securityContext": {"readOnlyRootFilesystem": True, "privileged": True},
                    "volumeMounts": [{"name": "workspace-job", "mountPath": launcher.workspace_mount_path}],
                }
            ],
        }
    }
    launcher.prepare_job_manifest(manifest, _TASK_JOB_ID, _TASK_SITE, None, execution_lifetime="job")
    assert manifest["spec"]["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert manifest["spec"]["securityContext"]["supplementalGroups"] == [2000]
    assert manifest["spec"]["securityContext"]["runAsUser"] == launcher.job_security_context["runAsUser"]
    security = manifest["spec"]["containers"][0]["securityContext"]
    assert security["readOnlyRootFilesystem"] is True
    assert security["privileged"] is False


@pytest.mark.parametrize("replacement", ["empty", "data", "symlink", "other-inode"])
def test_failed_submission_cleanup_only_removes_the_fresh_empty_directory(tmp_path, replacement):
    launcher = _task_profile(tmp_path)
    directory = tmp_path / "fresh"
    directory.mkdir()
    info = directory.stat()
    if replacement == "data":
        (directory / "checkpoint").write_text("retain")
    elif replacement == "symlink":
        directory.rmdir()
        target = tmp_path / "target"
        target.mkdir()
        directory.symlink_to(target, target_is_directory=True)
    elif replacement == "other-inode":
        directory.rename(tmp_path / "original")
        directory.mkdir()
    launcher._discard_empty_workspace(str(directory), info.st_dev, info.st_ino)
    assert directory.exists() == (replacement != "empty")


@pytest.fixture
def startup_ca():
    import datetime

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "test-federation")])
    now = datetime.datetime.now(datetime.timezone.utc)
    return (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .sign(key, hashes.SHA256())
        .public_bytes(serialization.Encoding.PEM)
    )


@pytest.mark.parametrize("name", [None, "federation-a.site-1", "a" * 253])
@pytest.mark.parametrize("launcher_name", ["ClientK8sJobLauncher", "ServerK8sJobLauncher"])
def test_startup_secret_name_defaults_or_uses_site_override(tmp_path, startup_ca, name, launcher_name):
    from nvflare.app_opt.job_launcher.k8s_launcher import _STARTUP_FEDERATION_LABEL

    (tmp_path / "rootCA.pem").write_bytes(startup_ca)
    import nvflare.app_opt.job_launcher.k8s_launcher as launchers

    launcher = getattr(launchers, launcher_name)(config_file_path=None, startup_secret_name=name)
    launcher.core_v1 = Mock()
    actual = launcher._ensure_startup_secret("server", str(tmp_path))
    assert actual == (name or f"nvflare-job-startup-{site_name_to_rfc1123('server')}")
    body = launcher.core_v1.create_namespaced_secret.call_args.kwargs["body"]
    assert body["metadata"]["name"] == actual
    assert len(body["metadata"]["labels"][_STARTUP_FEDERATION_LABEL]) == 52


@pytest.mark.parametrize("name", ["", "Bad", "-bad", "bad-", "a..b", ".bad", "bad.", "a_b", "a/b", "a" * 254, 3])
def test_startup_secret_name_rejects_invalid_dns_names(name):
    with pytest.raises(ValueError, match="startup_secret_name"):
        ClientK8sJobLauncher(config_file_path=None, startup_secret_name=name)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("same_federation", [False, True])
def test_startup_secret_replacement_checks_federation_and_resource_version(
    tmp_path, startup_ca, legacy, same_federation
):
    startup = tmp_path / "startup"
    startup.mkdir()
    (startup / "rootCA.pem").write_bytes(startup_ca)
    launcher = ClientK8sJobLauncher(config_file_path=None)
    api = launcher.core_v1 = Mock()
    launcher._ensure_startup_secret("server", str(startup))
    first = copy.deepcopy(api.create_namespaced_secret.call_args.kwargs["body"])
    api.create_namespaced_secret.side_effect = _FakeApiException(status=409)
    labels = {} if legacy else first["metadata"]["labels"]
    api.read_namespaced_secret.return_value = SimpleNamespace(
        metadata=SimpleNamespace(labels=labels, resource_version="42"), data=first["data"]
    )
    # A new trust root is a different federation even with identical participant names.
    if not same_federation:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec

        original = x509.load_pem_x509_certificate(startup_ca)
        key = ec.generate_private_key(ec.SECP256R1())
        import datetime

        now = datetime.datetime.now(datetime.timezone.utc)
        other = (
            x509.CertificateBuilder()
            .subject_name(original.subject)
            .issuer_name(original.issuer)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now)
            .not_valid_after(now + datetime.timedelta(days=1))
            .sign(key, hashes.SHA256())
            .public_bytes(serialization.Encoding.PEM)
        )
        (startup / "rootCA.pem").write_bytes(other)
        with pytest.raises(ValueError, match="different federation"):
            launcher._ensure_startup_secret("server", str(startup))
        api.replace_namespaced_secret.assert_not_called()
    else:
        (startup / "fed_client.json").write_text('{"changed":true}')
        launcher._ensure_startup_secret("server", str(startup))
        replacement = api.replace_namespaced_secret.call_args.kwargs["body"]
        assert replacement["metadata"]["resourceVersion"] == "42"
        assert replacement["metadata"]["labels"] == first["metadata"]["labels"]
        assert "fed_client.json" in replacement["data"]


@pytest.mark.parametrize("race", ["read_404", "replace_404", "replace_409"])
def test_startup_secret_conflicts_do_not_bypass_ownership_checks(tmp_path, race):
    launcher = ClientK8sJobLauncher(config_file_path=None)
    api = launcher.core_v1 = Mock()
    api.create_namespaced_secret.side_effect = [_FakeApiException(status=409), None]
    api.read_namespaced_secret.return_value = SimpleNamespace(
        metadata=SimpleNamespace(labels={}, resource_version="1"),
        data={},
    )
    if race == "read_404":
        api.read_namespaced_secret.side_effect = _FakeApiException(status=404)
    else:
        api.replace_namespaced_secret.side_effect = _FakeApiException(status=404 if race == "replace_404" else 409)
        if race == "replace_404":
            api.read_namespaced_secret.side_effect = [
                api.read_namespaced_secret.return_value,
                _FakeApiException(status=404),
            ]
    if race == "replace_409":
        with pytest.raises(_FakeApiException):
            launcher._ensure_startup_secret("server", str(tmp_path))
        assert api.create_namespaced_secret.call_count == 1
    else:
        launcher._ensure_startup_secret("server", str(tmp_path))
        assert api.create_namespaced_secret.call_count == 2
        assert "resourceVersion" not in api.create_namespaced_secret.call_args.kwargs["body"]["metadata"]


def test_kubernetes_cj_profile_uses_shared_resource_lifetime_classifier(tmp_path):
    launcher = _task_profile(tmp_path)
    context = Mock()
    context.get_identity_name.return_value = "site-1"
    workspace = context.get_prop.return_value
    workspace.get_client_app_config_file_path.return_value = "unused.json"
    with (
        patch(
            "nvflare.app_opt.job_launcher.k8s_launcher.ConfigService.load_config_dict",
            return_value={"execution_lifetime": "task"},
        ),
        patch(
            "nvflare.app_opt.job_launcher.k8s_launcher.get_client_execution_lifetime", return_value="job"
        ) as classify,
    ):
        assert launcher.get_execution_lifetime({JobConstants.JOB_ID: "job"}, context) == "job"
    classify.assert_called_once_with({"execution_lifetime": "task"})


def test_startup_secret_without_observed_version_cannot_be_overwritten(tmp_path):
    launcher = ClientK8sJobLauncher(config_file_path=None)
    api = launcher.core_v1 = Mock()
    api.create_namespaced_secret.side_effect = _FakeApiException(status=409)
    api.read_namespaced_secret.return_value = SimpleNamespace(
        metadata=SimpleNamespace(labels={}, resource_version=None), data={}
    )
    with pytest.raises(ValueError, match="resourceVersion"):
        launcher._ensure_startup_secret("server", str(tmp_path))
    api.replace_namespaced_secret.assert_not_called()


@pytest.mark.parametrize("profile", ["unchanged", "legacy", "changed"])
def test_concurrent_same_federation_launches_share_the_startup_secret(tmp_path, startup_ca, profile):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    (tmp_path / "rootCA.pem").write_bytes(startup_ca)
    launcher = ClientK8sJobLauncher(config_file_path=None)
    api = launcher.core_v1 = Mock()
    launcher._ensure_startup_secret("server", str(tmp_path))
    stored = copy.deepcopy(api.create_namespaced_secret.call_args.kwargs["body"])
    stored["metadata"]["resourceVersion"] = "1"
    if profile == "legacy":
        stored["metadata"]["labels"] = {}
    elif profile == "changed":
        (tmp_path / "fed_server.json").write_text('{"updated":true}')
    api.create_namespaced_secret.side_effect = _FakeApiException(status=409)
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    reads = 0

    def read(**kwargs):
        nonlocal reads
        with lock:
            snapshot = copy.deepcopy(stored)
            reads += 1
            initial = reads <= 2
        if initial:
            barrier.wait(timeout=5)
        return SimpleNamespace(
            metadata=SimpleNamespace(
                labels=snapshot["metadata"]["labels"], resource_version=snapshot["metadata"]["resourceVersion"]
            ),
            data=snapshot["data"],
        )

    def replace(*, body, **kwargs):
        nonlocal stored
        with lock:
            if body["metadata"]["resourceVersion"] != stored["metadata"]["resourceVersion"]:
                raise _FakeApiException(status=409)
            stored = copy.deepcopy(body)
            stored["metadata"]["resourceVersion"] = str(int(stored["metadata"]["resourceVersion"]) + 1)

    api.read_namespaced_secret.side_effect = read
    api.replace_namespaced_secret.side_effect = replace
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(launcher._ensure_startup_secret, "server", str(tmp_path)) for _ in range(2)]
        names = [future.result(timeout=10) for future in futures]
    assert names[0] == names[1]
    assert stored["metadata"]["resourceVersion"] == ("1" if profile == "unchanged" else "2")
    if profile == "unchanged":
        api.replace_namespaced_secret.assert_not_called()
    else:
        assert api.replace_namespaced_secret.call_count == 2


def test_startup_secret_conflict_revalidates_federation_before_retry(tmp_path):
    from nvflare.app_opt.job_launcher.k8s_launcher import _STARTUP_FEDERATION_LABEL

    launcher = ClientK8sJobLauncher(config_file_path=None)
    api = launcher.core_v1 = Mock()
    api.create_namespaced_secret.side_effect = _FakeApiException(status=409)
    api.read_namespaced_secret.side_effect = [
        SimpleNamespace(metadata=SimpleNamespace(labels={}, resource_version="1"), data={}),
        SimpleNamespace(
            metadata=SimpleNamespace(labels={_STARTUP_FEDERATION_LABEL: "another-federation"}, resource_version="2"),
            data={},
        ),
    ]
    api.replace_namespaced_secret.side_effect = _FakeApiException(status=409)
    with pytest.raises(ValueError, match="different federation"):
        launcher._ensure_startup_secret("server", str(tmp_path))
    api.replace_namespaced_secret.assert_called_once()


@pytest.mark.parametrize("launcher_name", ["ClientK8sJobLauncher", "ServerK8sJobLauncher"])
@pytest.mark.parametrize("site_name", ["site-1", "Site-1"])
def test_public_job_startup_secret_preserves_deployment_staged_kit(tmp_path, startup_ca, launcher_name, site_name):
    import nvflare.app_opt.job_launcher.k8s_launcher as launchers
    from nvflare.tool.deploy.k8s_stage import _build_volume_bundle, _default_k8_stage_resource_names, _secret_manifest

    (tmp_path / "rootCA.pem").write_bytes(startup_ca)
    (tmp_path / "fed_client.json").write_text("{}")
    (tmp_path / "client.key").write_bytes(b"site-private-key-canary")
    staged = _build_volume_bundle(tmp_path)
    _, cp_secret_name = _default_k8_stage_resource_names(tmp_path, {"siteName": site_name})
    cp_secret = _secret_manifest(cp_secret_name, "site", staged["data"])
    original = copy.deepcopy(cp_secret)
    secrets = {cp_secret_name: cp_secret}

    def create(namespace, body):
        name = body["metadata"]["name"]
        if name in secrets:
            raise _FakeApiException(status=409)
        secrets[name] = copy.deepcopy(body)

    launcher = getattr(launchers, launcher_name)(config_file_path=None, namespace="site")
    api = launcher.core_v1 = Mock()
    api.create_namespaced_secret.side_effect = create
    job_secret_name = launcher._ensure_startup_secret(site_name, str(tmp_path))

    assert job_secret_name != cp_secret_name
    assert secrets[cp_secret_name] == original
    # CP's projected keys and private kit are unchanged; jobs mount only public files.
    for item in staged["items"]:
        assert secrets[cp_secret_name]["data"][item["key"]] == original["data"][item["key"]]
    assert set(secrets[job_secret_name]["data"]) == {"rootCA.pem", "fed_client.json"}
    api.read_namespaced_secret.assert_not_called()
    api.replace_namespaced_secret.assert_not_called()


@pytest.mark.parametrize("operation", ["handle_cleanup", "owner_reference"])
def test_secret_failure_logs_omit_api_response_contents(caplog, operation):
    canary = "credential-body-canary"
    api = Mock()
    api.delete_namespaced_secret.side_effect = RuntimeError(canary)
    api.patch_namespaced_secret.side_effect = RuntimeError(canary)
    if operation == "handle_cleanup":
        handle = _make_handle(api=api)
        handle.credential_secret_name = "credential-name-canary"
        handle.credential_secret_uid = "credential-uid"
        api.read_namespaced_secret.return_value = SimpleNamespace(metadata=SimpleNamespace(uid="credential-uid"))
        handle._delete_credential_secret()
        api.delete_namespaced_secret.assert_called_once()
    else:
        launcher = ClientK8sJobLauncher(config_file_path=None)
        launcher.core_v1 = api
        launcher._own_credential_secret("credential-name-canary", "pod", Mock())
    assert "Secret" in caplog.text
    assert canary not in caplog.text
    assert "credential-name-canary" not in caplog.text


def test_startup_override_refuses_deployment_private_kit(tmp_path, startup_ca):
    from nvflare.tool.deploy.k8s_stage import _build_volume_bundle

    (tmp_path / "rootCA.pem").write_bytes(startup_ca)
    (tmp_path / "client.key").write_bytes(b"site-private-key-canary")
    staged = _build_volume_bundle(tmp_path)
    launcher = ClientK8sJobLauncher(config_file_path=None, startup_secret_name="cp-private-kit")
    api = launcher.core_v1 = Mock()
    api.create_namespaced_secret.side_effect = _FakeApiException(status=409)
    api.read_namespaced_secret.return_value = SimpleNamespace(
        metadata=SimpleNamespace(labels={}, resource_version="42"), data=staged["data"]
    )
    with pytest.raises(ValueError, match="unique startup_secret_name"):
        launcher._ensure_startup_secret(_TASK_SITE, str(tmp_path))
    api.replace_namespaced_secret.assert_not_called()


def _credential_for(handle, uid="secret-uid", owner_uid=None):
    handle.credential_secret_name = "job-credentials"
    secret = SimpleNamespace(
        metadata=SimpleNamespace(
            uid=uid, owner_references=[SimpleNamespace(kind="Pod", uid=owner_uid or handle.pod_uid)]
        )
    )
    _model_secret_deletion(handle.api_instance, secret)
    return secret


@pytest.mark.parametrize("fault", ["running", "sandbox", "container", "sidecar", "node-lost"])
def test_cj_cancellation_requires_exact_uid_and_complete_shutdown(tmp_path, fault):
    handle = _initialized_cj(tmp_path)
    owner = handle.task_owner = Mock()
    transfer = handle.workspace_transfer = Mock()
    _credential_for(handle)
    pod = _exited_cj(handle)
    if fault == "running":
        pod.status.phase = "Running"
    elif fault == "sandbox":
        pod.status.conditions[0].status = "True"
    elif fault == "container":
        pod.status.container_statuses = []
    elif fault == "sidecar":
        pod.spec.ephemeral_containers = [SimpleNamespace(name="debugger")]
    elif fault == "node-lost":
        pod.status.reason = "NodeLost"
    api = handle.api_instance
    api.read_namespaced_pod.return_value = pod
    handle.terminate()
    with _launcher_clock() as clock, pytest.raises(TimeoutError):
        handle.wait()
    assert clock.now == 60
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.pod_uid == "cj-uid"
    assert handle.credential_secret_name == "job-credentials"
    owner.release.assert_not_called()
    transfer.remove_job.assert_not_called()
    api.delete_namespaced_secret.assert_not_called()
    api.patch_namespaced_pod.assert_not_called()
    assert api.delete_namespaced_pod.call_args.kwargs["body"] == {"preconditions": {"uid": "cj-uid"}}


@pytest.mark.parametrize("error", [_FakeApiException(status=503), ConnectionError("API outage")])
def test_cj_cleanup_retries_failed_delete_and_settles_after_wait_bound(tmp_path, error):
    handle = _initialized_cj(tmp_path)
    owner = handle.task_owner = Mock()
    transfer = handle.workspace_transfer = Mock()
    _credential_for(handle)
    api = handle.api_instance
    api.read_namespaced_pod.return_value = _make_pod_response(phase="Running")
    api.delete_namespaced_pod.side_effect = error
    handle.terminate()
    with _launcher_clock(), pytest.raises(TimeoutError):
        handle.wait()
    owner.release.assert_not_called()
    transfer.remove_job.assert_not_called()
    deletes = api.delete_namespaced_pod.call_count
    api.delete_namespaced_pod.side_effect = None
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert api.delete_namespaced_pod.call_count == deletes + 1
    api.read_namespaced_pod.return_value = _exited_cj(handle)
    handle.wait()
    handle.wait()
    assert handle.poll() == JobReturnCode.ABORTED
    owner.release.assert_called_once()
    transfer.remove_job.assert_called_once_with("job-1")
    api.delete_namespaced_secret.assert_called_once_with(
        name="job-credentials",
        namespace="default",
        body={"preconditions": {"uid": "secret-uid"}},
        _request_timeout=10.0,
    )


@pytest.mark.parametrize("exit_code", [0, ProcessExitCode.CONFIG_ERROR])
@pytest.mark.parametrize("error", [_FakeApiException(status=503), ConnectionError()])
def test_cj_credential_cleanup_retries_without_changing_application_outcome(tmp_path, exit_code, error):
    handle = _initialized_cj(tmp_path)
    owner = handle.task_owner = Mock()
    transfer = handle.workspace_transfer = Mock()
    _credential_for(handle)
    api = handle.api_instance
    api.read_namespaced_pod.return_value = _exited_cj(handle, exit_code=exit_code)
    api.delete_namespaced_secret.side_effect = error
    with _launcher_clock(), pytest.raises(TimeoutError):
        handle.wait()
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.credential_secret_uid == "secret-uid"
    assert handle.credential_secret_name == "job-credentials"
    owner.release.assert_not_called()
    transfer.remove_job.assert_not_called()
    # The Pod may be GC'd after its proven shutdown. Secret cleanup is still owned.
    api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
    api.delete_namespaced_secret.side_effect = None
    handle.wait()
    assert handle.poll() == exit_code
    handle.terminate()
    assert handle.poll() == exit_code
    api.delete_namespaced_pod.assert_not_called()
    owner.release.assert_called_once()
    transfer.remove_job.assert_called_once()


def test_cj_cleanup_does_not_delete_replaced_or_foreign_credentials(tmp_path):
    handle = _initialized_cj(tmp_path)
    secret = _credential_for(handle)
    api = handle.api_instance
    api.read_namespaced_pod.return_value = _exited_cj(handle, exit_code=0)
    secret.metadata.owner_references[0].uid = "foreign-pod"
    assert handle.poll() == JobReturnCode.UNKNOWN
    api.delete_namespaced_secret.assert_not_called()
    secret.metadata.owner_references[0].uid = handle.pod_uid
    api.delete_namespaced_secret.side_effect = ConnectionError()
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.credential_secret_uid == "secret-uid"
    api.delete_namespaced_secret.reset_mock()
    secret.metadata.uid = "replacement-secret"
    assert handle.poll() == JobReturnCode.SUCCESS
    api.delete_namespaced_secret.assert_not_called()


@pytest.mark.parametrize(
    "patch_error", [None, _FakeApiException(status=403), _FakeApiException(status=409), ConnectionError()]
)
def test_cj_releases_only_its_finalizer_after_shutdown(tmp_path, caplog, patch_error):
    handle = _initialized_cj(tmp_path)
    transfer = handle.workspace_transfer = Mock()
    api = handle.api_instance
    pod = _exited_cj(handle, exit_code=0)
    pod.metadata.finalizers = [CJ_SETTLEMENT_FINALIZER, "site.example/retain"]
    pod.metadata.resource_version = "42"
    api.read_namespaced_pod.return_value = pod
    if patch_error is not None:
        patch_error.args = ("sensitive-finalizer-response-canary",)
    api.patch_namespaced_pod.side_effect = patch_error
    assert handle.poll() == (JobReturnCode.UNKNOWN if patch_error else JobReturnCode.SUCCESS)
    body = api.patch_namespaced_pod.call_args.kwargs["body"]
    assert body == [
        {"op": "test", "path": "/metadata/uid", "value": "cj-uid"},
        {"op": "test", "path": "/metadata/resourceVersion", "value": "42"},
        {"op": "test", "path": "/metadata/finalizers", "value": pod.metadata.finalizers},
        {"op": "replace", "path": "/metadata/finalizers", "value": ["site.example/retain"]},
    ]
    if patch_error:
        transfer.remove_job.assert_not_called()
        assert f"{handle.namespace}/{handle.pod_name}" in caplog.text
        assert handle.pod_uid in caplog.text
        assert "sensitive-finalizer-response-canary" not in caplog.text
        status = getattr(patch_error, "status", None)
        assert (f"HTTP {status}" if status is not None else type(patch_error).__name__) in caplog.text
        if status == 403:
            assert "parent service account's 'patch' permission on 'pods'" in caplog.text
        api.patch_namespaced_pod.side_effect = None
        handle.wait()
    assert handle.poll() == JobReturnCode.SUCCESS
    transfer.remove_job.assert_called_once()


def test_cj_manifest_retains_existing_finalizers():
    template = {"metadata": {"finalizers": ["site.example/retain"]}, "spec": {"containers": [{}]}}
    handle = _make_handle(pod_manifest_template=template)
    assert handle.get_manifest()["metadata"]["finalizers"] == ["site.example/retain", CJ_SETTLEMENT_FINALIZER]
    assert template["metadata"]["finalizers"] == ["site.example/retain"]


@pytest.mark.parametrize(
    "metadata", [{"annotations": None}, {"finalizers": None}, {"annotations": None, "finalizers": None}]
)
def test_cj_manifest_accepts_null_ownership_metadata(metadata):
    template = {"metadata": metadata, "spec": {"containers": [{}]}}
    handle = _make_handle(pod_manifest_template=template)
    manifest = handle.get_manifest()
    assert manifest["metadata"]["annotations"]["nvflare.nvidia.com/cj-launch"] == handle._launch_id
    assert manifest["metadata"]["finalizers"] == [CJ_SETTLEMENT_FINALIZER]
    assert all(value is None for value in metadata.values())


@pytest.mark.parametrize("finalizers", [None, []])
def test_cj_admission_stripped_finalizer_cancels_and_retains_owner(tmp_path, monkeypatch, caplog, finalizers):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.return_value.metadata.finalizers = finalizers
    handle, service, transfer = _launch_cp_job(launcher, meta, context)
    owner = service.get_or_create.return_value.add_job.return_value
    assert handle._termination_requested
    assert handle.terminal_return_code == JobReturnCode.EXCEPTION
    assert "admission removed the CJ settlement finalizer" in caplog.text
    api.delete_namespaced_pod.assert_called_once_with(
        name=handle.pod_name, namespace="site", body={"preconditions": {"uid": handle.pod_uid}}, _request_timeout=10.0
    )
    api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
    with _launcher_clock(), pytest.raises(TimeoutError):
        handle.wait()
    owner.release.assert_not_called()
    transfer.get_or_create.return_value.remove_job.assert_not_called()
    api.delete_namespaced_secret.assert_not_called()
    assert "Pod record is missing before shutdown was observed" in caplog.text
    assert caplog.text.count("Pod record is missing before shutdown was observed") == 1
    api.read_namespaced_pod.side_effect = None
    api.read_namespaced_pod.return_value = _exited_cj(handle)
    handle.wait()
    assert handle.poll() == JobReturnCode.EXCEPTION
    owner.release.assert_called_once()
    transfer.get_or_create.return_value.remove_job.assert_called_once_with(_TASK_JOB_ID)


def test_cj_lost_create_reply_checks_finalizer_when_its_uid_is_found(tmp_path, monkeypatch, caplog):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = ConnectionError()
    handle, service, _ = _launch_cp_job(launcher, meta, context)
    pod = _make_pod_response(phase="Running")
    pod.metadata.annotations = handle.get_manifest()["metadata"]["annotations"]
    api.read_namespaced_pod.return_value = pod
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle.pod_uid == pod.metadata.uid
    assert "admission removed the CJ settlement finalizer" in caplog.text
    service.get_or_create.return_value.add_job.return_value.release.assert_not_called()


@pytest.mark.parametrize("lifetime", ["job", "task"])
@pytest.mark.parametrize("missing", ["404", "replacement"])
@pytest.mark.parametrize("secret_replaced", [False, True])
def test_operator_release_retries_credentials_without_restarting_or_touching_replacements(
    tmp_path, monkeypatch, caplog, lifetime, missing, secret_replaced
):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, lifetime)
    handle, service, transfer = _launch_cp_job(launcher, meta, context)
    assert handle._settlement_finalizer_observed
    owner = service.get_or_create.return_value.add_job.return_value if lifetime == "task" else None
    api = launcher.core_v1
    original_uid = handle.pod_uid
    pod = _make_pod_response(phase="Failed")
    pod.status.container_statuses = []
    pod.metadata.uid = original_uid
    pod.status.reason = "NodeLost"
    pod.metadata.finalizers = [CJ_SETTLEMENT_FINALIZER]
    api.read_namespaced_pod.return_value = pod
    # Neither a long node outage nor removal of the finalizer while the original
    # record still exists grants release. No runtime shutdown is fabricated.
    with _launcher_clock() as clock:
        clock.now = 3600
        with pytest.raises(TimeoutError):
            handle.wait()
        assert clock.now == 3660
    pod.metadata.finalizers = []
    assert handle.poll() == JobReturnCode.UNKNOWN
    handle.terminate()
    if missing == "404":
        api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
    else:
        pod.metadata.uid = "replacement-pod"
    secret = _credential_for(handle)
    handle.credential_secret_uid = secret.metadata.uid
    api.delete_namespaced_secret.side_effect = _FakeApiException(status=503)
    with _launcher_clock(), pytest.raises(TimeoutError):
        handle.wait()
    assert handle._operator_released and not handle._shutdown_confirmed
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert not handle.can_restart()
    assert handle.pod_uid == original_uid
    assert handle.credential_secret_uid == "secret-uid"
    transfer.get_or_create.return_value.remove_job.assert_not_called()
    if owner is not None:
        owner.release.assert_not_called()
    assert caplog.text.count("accepting operator release") == 1
    api.patch_namespaced_pod.assert_not_called()
    assert all(
        c.kwargs["body"] == {"preconditions": {"uid": original_uid}} for c in api.delete_namespaced_pod.call_args_list
    )
    api.delete_namespaced_secret.reset_mock(side_effect=True)
    if secret_replaced:
        secret.metadata.uid = "replacement-secret"
    else:
        _model_secret_deletion(api, secret)
    handle.wait()
    assert handle.poll() == ProcessExitCode.INFRASTRUCTURE_ERROR
    if secret_replaced:
        api.delete_namespaced_secret.assert_not_called()
    else:
        assert api.delete_namespaced_secret.call_args.kwargs["body"] == {"preconditions": {"uid": "secret-uid"}}
    transfer.get_or_create.return_value.remove_job.assert_called_once_with(_TASK_JOB_ID)
    if owner is not None:
        owner.release.assert_called_once()


@pytest.mark.parametrize("exit_code", [0, ProcessExitCode.CONFIG_ERROR])
def test_operator_release_preserves_previously_observed_application_outcome(tmp_path, exit_code):
    handle = _initialized_cj(tmp_path)
    api = handle.api_instance
    api.read_namespaced_pod.return_value = _exited_cj(handle, sandbox_down=False, exit_code=exit_code)
    assert handle.poll() == JobReturnCode.UNKNOWN
    api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
    handle.wait()
    assert handle.poll() == exit_code
    assert not handle._shutdown_confirmed
    assert not handle.can_restart()


def test_lost_create_reply_verifies_finalizer_before_operator_release(tmp_path, monkeypatch):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = ConnectionError()
    handle, service, _ = _launch_cp_job(launcher, meta, context)
    assert not handle._settlement_finalizer_observed
    pod = _make_pod_response(phase="Running")
    pod.metadata.annotations = handle.get_manifest()["metadata"]["annotations"]
    pod.metadata.finalizers = [CJ_SETTLEMENT_FINALIZER]
    api.read_namespaced_pod.return_value = pod
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle._settlement_finalizer_observed
    api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
    api.read_namespaced_secret.side_effect = _FakeApiException(status=404)
    handle.wait()
    assert handle.poll() == JobReturnCode.EXCEPTION
    assert handle._operator_released and not handle._shutdown_confirmed
    assert not handle.can_restart()
    service.get_or_create.return_value.add_job.return_value.release.assert_called_once()


def test_cj_unbound_deleting_pod_settles_without_starting_containers():
    handle = _make_handle()
    handle.terminate()
    pod = _make_pod_response()
    pod.spec.node_name = None
    pod.metadata.deletion_timestamp = "2026-11-30T00:00:00Z"
    handle.api_instance.read_namespaced_pod.return_value = pod
    handle.wait()
    assert handle.poll() == JobReturnCode.ABORTED


def test_cj_wait_does_not_accept_shutdown_read_after_its_deadline(tmp_path):
    handle = _initialized_cj(tmp_path)
    handle.terminate()
    transfer = handle.workspace_transfer = Mock()
    api = handle.api_instance
    with _launcher_clock() as clock:

        def late_read(**kwargs):
            assert kwargs["_request_timeout"] == 10.0
            clock.now = 61
            return _exited_cj(handle)

        api.read_namespaced_pod.side_effect = late_read
        with pytest.raises(TimeoutError):
            handle.wait()
    transfer.remove_job.assert_not_called()
    api.read_namespaced_pod.side_effect = None
    api.read_namespaced_pod.return_value = _exited_cj(handle)
    handle.wait()
    assert handle.poll() == JobReturnCode.ABORTED


def test_cp_monitor_reconciles_real_cj_handle_after_bounded_cleanup_timeout(tmp_path):
    from nvflare.private.defs import JobOutcomeMsgKey

    handle = _initialized_cj(tmp_path)
    transfer = handle.workspace_transfer = Mock()
    _credential_for(handle)
    api = handle.api_instance
    api.read_namespaced_pod.return_value = _make_pod_response(phase="Running")
    api.delete_namespaced_pod.side_effect = ConnectionError()
    handle.terminate()
    pending = []

    def recover_api(executor):
        pending.append(True)
        assert executor.run_processes["job-1"][RunProcessKey.JOB_HANDLE] is handle
        transfer.remove_job.assert_not_called()
        api.delete_namespaced_secret.assert_not_called()
        assert handle.credential_secret_name == "job-credentials"
        api.read_namespaced_pod.return_value = _exited_cj(handle)
        api.delete_namespaced_pod.side_effect = None

    with _launcher_clock():
        launches, outcome = _monitor_cj(handle, tmp_path, on_pending=recover_api)
    assert pending == [True]
    assert launches == 0
    assert outcome[JobOutcomeMsgKey.CODE] == JobReturnCode.ABORTED
    transfer.remove_job.assert_called_once()


@pytest.mark.parametrize("matching_launch", [True, False])
def test_cj_lost_create_reply_captures_only_its_launch_uid(matching_launch):
    handle = _make_handle()
    handle.pod_uid = None
    handle.terminal_return_code = JobReturnCode.EXCEPTION
    pod = _make_pod_response(phase="Running")
    pod.metadata.annotations = dict(handle.get_manifest()["metadata"]["annotations"])
    if not matching_launch:
        pod.metadata.annotations = {}
    handle.api_instance.read_namespaced_pod.return_value = pod
    handle.terminate()
    handle.api_instance.delete_namespaced_pod.assert_not_called()
    assert handle.poll() == JobReturnCode.UNKNOWN
    if matching_launch:
        assert handle.pod_uid == "cj-uid"
        handle.api_instance.delete_namespaced_pod.assert_called_once()
        handle.api_instance.read_namespaced_pod.return_value = _exited_cj(handle)
        handle.wait()
        assert handle.poll() == JobReturnCode.EXCEPTION
    else:
        assert handle.pod_uid is None
        handle.api_instance.delete_namespaced_pod.assert_not_called()


def test_server_abort_keeps_real_cj_registration_until_late_settlement(tmp_path, monkeypatch):
    from nvflare.private.fed.server.server_engine import ServerEngine

    isolate_time(monkeypatch, "nvflare.private.fed.server.server_engine")
    handle = _initialized_cj(tmp_path)
    _credential_for(handle)
    api = handle.api_instance
    api.delete_namespaced_pod.side_effect = ConnectionError()
    api.read_namespaced_pod.return_value = _make_pod_response(phase="Running")
    engine = ServerEngine.__new__(ServerEngine)
    engine.lock = __import__("threading").Lock()
    engine.logger = Mock()
    engine.engine_info = Mock()
    engine.exception_run_processes = {}
    engine.job_completion_times = {}
    info = {RunProcessKey.JOB_HANDLE: handle, RunProcessKey.PROCESS_FINISHED: True}
    engine.run_processes = {"job-1": info}
    engine._remove_run_processes("job-1", max_wait=0)
    assert engine.run_processes["job-1"] is info
    reconciled = []

    def recover(_seconds):
        reconciled.append(True)
        assert engine.run_processes["job-1"] is info
        api.delete_namespaced_secret.assert_not_called()
        api.read_namespaced_pod.return_value = _exited_cj(handle)
        api.delete_namespaced_pod.side_effect = None

    with _launcher_clock(), patch("nvflare.private.fed.server.server_engine.time.sleep", side_effect=recover):
        engine.wait_for_complete(str(tmp_path), "job-1", handle)
    assert reconciled == [True]
    assert "job-1" not in engine.run_processes
    assert handle.poll() == JobReturnCode.ABORTED
    api.delete_namespaced_secret.assert_called_once()


@pytest.mark.parametrize("create_status", [403, 409, 422, 429])
@pytest.mark.parametrize("cleanup_operation", ["read", "delete"])
@pytest.mark.parametrize("cleanup_error", [_FakeApiException(status=503), ConnectionError("API outage")])
def test_rejected_cj_create_retains_credential_cleanup_until_api_recovers(
    tmp_path, monkeypatch, create_status, cleanup_operation, cleanup_error
):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = _FakeApiException(status=create_status)
    cleanup_api = getattr(api, f"{cleanup_operation}_namespaced_secret")
    cleanup_api.side_effect = cleanup_error
    published = []
    context.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, published.append, private=True, sticky=False)

    handle, service, transfer = _launch_cp_job(launcher, meta, context)
    owner = service.get_or_create.return_value.add_job.return_value
    workspace_transfer = transfer.get_or_create.return_value
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert published == [handle]
    assert handle.pod_uid is None
    assert handle.credential_secret_name == "cj-credentials"
    assert handle.credential_secret_uid == "cred-uid"
    owner.close.assert_called()
    owner.release.assert_not_called()
    workspace_transfer.remove_job.assert_not_called()
    with _launcher_clock() as clock, pytest.raises(TimeoutError):
        handle.wait()
    assert clock.now == 60
    api.read_namespaced_pod.assert_not_called()
    api.delete_namespaced_pod.assert_not_called()
    api.patch_namespaced_pod.assert_not_called()
    if cleanup_operation == "read":
        api.delete_namespaced_secret.assert_not_called()
    else:
        assert all(
            call.kwargs["body"] == {"preconditions": {"uid": "cred-uid"}}
            for call in api.delete_namespaced_secret.call_args_list
        )

    cleanup_api.side_effect = None
    handle.wait()
    assert handle.poll() == JobReturnCode.EXCEPTION
    assert handle.credential_secret_name is None
    owner.release.assert_called_once()
    workspace_transfer.remove_job.assert_called_once_with(_TASK_JOB_ID)
    deletes = api.delete_namespaced_secret.call_count
    handle.wait()
    assert handle.poll() == JobReturnCode.EXCEPTION
    assert api.delete_namespaced_secret.call_count == deletes
    api.read_namespaced_pod.assert_not_called()
    api.delete_namespaced_secret.assert_called_with(
        name="cj-credentials", namespace="site", body={"preconditions": {"uid": "cred-uid"}}, _request_timeout=10.0
    )


def test_rejected_cj_create_does_not_delete_replacement_credentials(tmp_path, monkeypatch):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = _FakeApiException(status=403)
    api.delete_namespaced_secret.side_effect = ConnectionError()
    handle, service, transfer = _launch_cp_job(launcher, meta, context)
    assert handle.poll() == JobReturnCode.UNKNOWN
    api.delete_namespaced_secret.assert_called_with(
        name="cj-credentials", namespace="site", body={"preconditions": {"uid": "cred-uid"}}, _request_timeout=10.0
    )
    api.delete_namespaced_secret.reset_mock()
    api.read_namespaced_secret.return_value.metadata.uid = "replacement-secret"
    handle.wait()
    assert handle.credential_secret_uid == "cred-uid"
    assert handle.poll() == JobReturnCode.EXCEPTION
    api.delete_namespaced_secret.assert_not_called()
    service.get_or_create.return_value.add_job.return_value.release.assert_called_once()
    transfer.get_or_create.return_value.remove_job.assert_called_once_with(_TASK_JOB_ID)


def test_cp_monitor_retains_rejected_cj_until_credential_cleanup_recovers(tmp_path, monkeypatch):
    from nvflare.private.defs import JobOutcomeMsgKey

    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = _FakeApiException(status=403)
    api.delete_namespaced_secret.side_effect = ConnectionError()
    handle, service, transfer = _launch_cp_job(launcher, meta, context)
    owner = service.get_or_create.return_value.add_job.return_value
    workspace_transfer = transfer.get_or_create.return_value
    pending = []

    def recover_api(executor):
        pending.append(True)
        assert executor.run_processes["job-1"][RunProcessKey.JOB_HANDLE] is handle
        assert handle.credential_secret_uid == "cred-uid"
        owner.release.assert_not_called()
        workspace_transfer.remove_job.assert_not_called()
        api.delete_namespaced_secret.side_effect = None

    with _launcher_clock():
        launches, outcome = _monitor_cj(handle, tmp_path, on_pending=recover_api)
    assert pending == [True]
    assert launches == 0
    assert outcome[JobOutcomeMsgKey.CODE] == JobReturnCode.EXCEPTION
    owner.release.assert_called_once()
    workspace_transfer.remove_job.assert_called_once_with(_TASK_JOB_ID)
    api.read_namespaced_pod.assert_not_called()


@pytest.mark.parametrize("missing_at", ["read", "delete"])
def test_rejected_cj_create_accepts_confirmed_missing_credentials(tmp_path, monkeypatch, missing_at):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = _FakeApiException(status=403)

    def missing(**_kwargs):
        api.read_namespaced_secret.side_effect = _FakeApiException(status=404)
        raise _FakeApiException(status=404)

    getattr(api, f"{missing_at}_namespaced_secret").side_effect = missing
    handle, service, transfer = _launch_cp_job(launcher, meta, context)
    handle.wait()
    assert handle.poll() == JobReturnCode.EXCEPTION
    assert handle.credential_secret_name is None
    service.get_or_create.return_value.add_job.return_value.release.assert_called_once()
    transfer.get_or_create.return_value.remove_job.assert_called_once_with(_TASK_JOB_ID)
    api.read_namespaced_pod.assert_not_called()
    if missing_at == "read":
        api.delete_namespaced_secret.assert_not_called()
    else:
        api.delete_namespaced_secret.assert_called_once_with(
            name="cj-credentials", namespace="site", body={"preconditions": {"uid": "cred-uid"}}, _request_timeout=10.0
        )


@pytest.mark.parametrize("settlement", ["missing", "replacement-secret"])
def test_credential_secret_delete_waits_for_owned_uid_disappearance(tmp_path, settlement, caplog):
    handle = _initialized_cj(tmp_path)
    owner = handle.task_owner = Mock()
    transfer = handle.workspace_transfer = Mock()
    secret = _credential_for(handle)
    secret.metadata.finalizers = ["site.example/retain"]
    secret.data = {"sensitive-key-canary": "credential-data-value-canary"}
    secret.string_data = {"plaintext-key-canary": "credential-plaintext-value-canary"}
    api = handle.api_instance
    api.read_namespaced_pod.return_value = _exited_cj(handle, exit_code=0)
    # DELETE is accepted, but a Secret finalizer keeps the exact UID readable.
    api.delete_namespaced_secret.side_effect = lambda **_kwargs: None
    assert handle.poll() == JobReturnCode.UNKNOWN
    with _launcher_clock(), pytest.raises(TimeoutError):
        handle.wait()
    assert handle.credential_secret_name == "job-credentials"
    assert handle.credential_secret_uid == "secret-uid"
    owner.release.assert_not_called()
    transfer.remove_job.assert_not_called()
    api.delete_namespaced_secret.assert_called_once()
    assert "still present after DELETE" in caplog.text
    assert "finalizers" in caplog.text
    # An unavailable verification GET must also retain the identity.
    api.read_namespaced_secret.side_effect = _FakeApiException(status=503)
    assert handle.poll() == JobReturnCode.UNKNOWN
    owner.release.assert_not_called()
    api.read_namespaced_secret.side_effect = None
    assert handle.poll() == JobReturnCode.UNKNOWN
    if settlement == "missing":
        api.read_namespaced_secret.side_effect = _FakeApiException(status=404)
    else:
        secret.metadata.uid = "replacement-secret"
    handle.wait()
    assert handle.poll() == JobReturnCode.SUCCESS
    assert caplog.text.count("still present after DELETE") == 1
    for sensitive in (
        "job-credentials",
        "secret-uid",
        "site.example/retain",
        "sensitive-key-canary",
        "credential-data-value-canary",
        "plaintext-key-canary",
        "credential-plaintext-value-canary",
    ):
        assert sensitive not in caplog.text
    owner.release.assert_called_once()
    transfer.remove_job.assert_called_once_with("job-1")
    api.delete_namespaced_secret.assert_called_once_with(
        name="job-credentials",
        namespace="default",
        body={"preconditions": {"uid": "secret-uid"}},
        _request_timeout=10.0,
    )


@pytest.mark.parametrize("finalizer_released", [True, False])
def test_credential_cleanup_continues_after_pod_replacement(tmp_path, finalizer_released):
    handle = _initialized_cj(tmp_path)
    owner = handle.task_owner = Mock()
    transfer = handle.workspace_transfer = Mock()
    secret = _credential_for(handle)
    pod = _exited_cj(handle, exit_code=0)
    pod.metadata.finalizers = [CJ_SETTLEMENT_FINALIZER]
    api = handle.api_instance
    api.read_namespaced_pod.return_value = pod
    api.patch_namespaced_pod.side_effect = None if finalizer_released else _FakeApiException(status=403)
    api.delete_namespaced_secret.side_effect = ConnectionError()
    assert handle.poll() == JobReturnCode.UNKNOWN
    assert handle._shutdown_confirmed
    owner.release.assert_not_called()
    replacement = _exited_cj(handle, exit_code=0)
    replacement.metadata.uid = "replacement-pod"
    replacement.metadata.finalizers = [CJ_SETTLEMENT_FINALIZER]
    api.read_namespaced_pod.return_value = replacement
    api.patch_namespaced_pod.reset_mock()
    api.delete_namespaced_secret.side_effect = None
    api.read_namespaced_secret.side_effect = [secret, _FakeApiException(status=404)]
    assert handle.poll() == JobReturnCode.SUCCESS
    assert handle.pod_uid == "cj-uid"
    owner.release.assert_called_once()
    transfer.remove_job.assert_called_once_with("job-1")
    api.patch_namespaced_pod.assert_not_called()
    api.delete_namespaced_pod.assert_not_called()
    assert replacement.metadata.finalizers == [CJ_SETTLEMENT_FINALIZER]


@pytest.mark.parametrize(
    "diagnosis,event_fraction",
    [
        ("scheduled-event", 0.4),
        ("scheduled-event", 1.0),
        ("unscheduled-event", 0.4),
        ("unscheduled-event", 1.0),
        ("container", 0.0),
    ],
)
def test_observation_budget_reaches_startup_diagnosis_and_cancellation(diagnosis, event_fraction):
    handle = _make_handle()
    owner = handle.task_owner = Mock()
    api = handle.api_instance
    scheduled = diagnosis != "unscheduled-event"
    pod = _make_pod_response(
        conditions=[_make_condition("PodScheduled", "True")] if scheduled else [],
        node_name="node-1" if scheduled else None,
        container_statuses=[
            _make_waiting_container_status("ImagePullBackOff" if diagnosis == "container" else "ContainerCreating")
        ],
    )
    requests = []
    with _launcher_clock() as clock:

        def read(**_kwargs):
            if api.read_namespaced_pod.call_count == 1:
                clock.now = 58
                raise _FakeApiException(status=503)
            return pod

        def events(**kwargs):
            timeout = kwargs["_request_timeout"]
            requests.append(("events", timeout))
            clock.now += timeout * event_fraction
            return _make_event_list(
                [
                    _make_event(
                        "FailedMount" if scheduled else "FailedScheduling",
                        message="startup rejected",
                        last_timestamp="1970-01-01T00:00:59Z",
                    )
                ]
            )

        def delete(**kwargs):
            timeout = kwargs["_request_timeout"]
            requests.append(("delete", timeout))
            clock.now += timeout
            raise _FakeApiException(status=503)

        api.read_namespaced_pod.side_effect = read
        api.list_namespaced_event.side_effect = events
        api.delete_namespaced_pod.side_effect = delete
        with pytest.raises(TimeoutError):
            handle.wait()
        assert clock.now == pytest.approx(60)
    if diagnosis == "container":
        assert requests == [("delete", 1.0)]
    else:
        assert requests[0] == ("events", 1.0)
        deletes = [timeout for operation, timeout in requests if operation == "delete"]
        assert deletes == ([] if event_fraction == 1.0 else [pytest.approx(0.6)])
    assert handle._termination_requested
    assert handle.terminal_return_code == JobReturnCode.EXCEPTION
    owner.release.assert_not_called()
    api.read_namespaced_pod.side_effect = None
    api.read_namespaced_pod.return_value = _exited_cj(handle)
    handle.wait()
    assert handle.poll() == JobReturnCode.EXCEPTION
    owner.release.assert_called_once()


@pytest.mark.parametrize(
    "create_error", [_FakeApiException(status=500), _FakeApiException(status=503), ConnectionError()]
)
@pytest.mark.parametrize("observation", ["missing", "foreign"])
def test_uncertain_cj_create_settles_absence_then_retries_credentials(
    tmp_path, monkeypatch, create_error, observation, caplog
):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = create_error
    published = []
    context.set_prop(FLContextKey.JOB_HANDLE_CALLBACK, published.append, private=True, sticky=False)
    with _launcher_clock() as clock:
        handle, service, transfer = _launch_cp_job(launcher, meta, context)
        owner = service.get_or_create.return_value.add_job.return_value
        workspace_transfer = transfer.get_or_create.return_value
        if observation == "missing":
            api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
        else:
            api.read_namespaced_pod.return_value = SimpleNamespace(
                metadata=SimpleNamespace(uid="foreign-pod", annotations={"nvflare.nvidia.com/cj-launch": "other"})
            )
        clock.now = 59
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert published == [handle]
        assert handle.pod_uid is None
        owner.release.assert_not_called()
        workspace_transfer.remove_job.assert_not_called()
        api.delete_namespaced_secret.assert_not_called()

        # A fresh absence observation after the window permits credential cleanup,
        # but an outage during that cleanup must still retain the original owner.
        clock.now = 60
        api.delete_namespaced_secret.side_effect = ConnectionError()
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.credential_secret_uid == "cred-uid"
        owner.release.assert_not_called()
        workspace_transfer.remove_job.assert_not_called()
        api.delete_namespaced_secret.assert_called_once_with(
            name="cj-credentials", namespace="site", body={"preconditions": {"uid": "cred-uid"}}, _request_timeout=10.0
        )
        api.delete_namespaced_secret.side_effect = None
        handle.wait()
        assert handle.poll() == JobReturnCode.EXCEPTION
        owner.release.assert_called_once()
        workspace_transfer.remove_job.assert_called_once_with(_TASK_JOB_ID)
        assert os.path.isdir(handle.workspace_reservation[0])
        assert f"launch {handle._launch_id}: no matching Pod" in caplog.text
        api.delete_namespaced_pod.assert_not_called()
        api.patch_namespaced_pod.assert_not_called()
        api.create_namespaced_pod.assert_called_once()


def test_conflicting_cj_create_rejects_without_touching_foreign_pod(tmp_path, monkeypatch):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = _FakeApiException(status=409)
    api.read_namespaced_pod.return_value = SimpleNamespace(metadata=SimpleNamespace(uid="foreign", annotations={}))
    handle, service, transfer = _launch_cp_job(launcher, meta, context)
    assert handle.poll() == JobReturnCode.EXCEPTION
    assert handle.pod_uid is None
    service.get_or_create.return_value.add_job.return_value.release.assert_called_once()
    transfer.get_or_create.return_value.remove_job.assert_called_once_with(_TASK_JOB_ID)
    api.read_namespaced_pod.assert_not_called()
    api.delete_namespaced_pod.assert_not_called()
    api.patch_namespaced_pod.assert_not_called()


@pytest.mark.parametrize("observation", ["missing", "foreign"])
def test_uncertain_create_does_not_use_absence_read_started_before_window(tmp_path, monkeypatch, observation):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = ConnectionError()
    with _launcher_clock() as clock:
        handle, service, _ = _launch_cp_job(launcher, meta, context)
        owner = service.get_or_create.return_value.add_job.return_value

        def read(**_kwargs):
            clock.now = 61
            if observation == "missing":
                raise _FakeApiException(status=404)
            return SimpleNamespace(metadata=SimpleNamespace(uid="foreign", annotations=None))

        api.read_namespaced_pod.side_effect = read
        clock.now = 59
        assert handle.poll() == JobReturnCode.UNKNOWN
        owner.release.assert_not_called()
        api.delete_namespaced_secret.assert_not_called()
        assert handle.poll() == JobReturnCode.EXCEPTION
        owner.release.assert_called_once()


@pytest.mark.parametrize("read_error", [_FakeApiException(status=503), ConnectionError()])
def test_uncertain_create_requires_successful_post_window_absence_read(tmp_path, monkeypatch, read_error):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = ConnectionError()
    with _launcher_clock() as clock:
        handle, service, _ = _launch_cp_job(launcher, meta, context)
        owner = service.get_or_create.return_value.add_job.return_value
        clock.now = 3600
        api.read_namespaced_pod.side_effect = read_error
        assert handle.poll() == JobReturnCode.UNKNOWN
        owner.release.assert_not_called()
        api.delete_namespaced_secret.assert_not_called()
        api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
        assert handle.poll() == JobReturnCode.EXCEPTION
        owner.release.assert_called_once()


@pytest.mark.parametrize("observation", ["missing", "foreign"])
def test_create_absence_observation_cannot_exceed_wait_deadline(tmp_path, monkeypatch, observation):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = ConnectionError()
    with _launcher_clock() as clock:
        handle, service, _ = _launch_cp_job(launcher, meta, context)
        owner = service.get_or_create.return_value.add_job.return_value

        def late_read(**_kwargs):
            clock.now = 121
            if observation == "missing":
                raise _FakeApiException(status=404)
            return SimpleNamespace(metadata=SimpleNamespace(uid="foreign", annotations={}))

        clock.now = 60
        api.read_namespaced_pod.side_effect = late_read
        with pytest.raises(TimeoutError):
            handle.wait()
        owner.release.assert_not_called()
        api.delete_namespaced_secret.assert_not_called()
        api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
        assert handle.poll() == JobReturnCode.EXCEPTION
        owner.release.assert_called_once()


@pytest.mark.parametrize("appears_at", [59, 61])
def test_uncertain_create_finds_late_owned_pod_and_requires_its_shutdown(tmp_path, monkeypatch, appears_at):
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = ConnectionError()
    with _launcher_clock() as clock:
        handle, service, _ = _launch_cp_job(launcher, meta, context)
        owner = service.get_or_create.return_value.add_job.return_value
        api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
        assert handle.poll() == JobReturnCode.UNKNOWN
        clock.now = appears_at
        api.read_namespaced_pod.side_effect = None
        pod = _make_pod_response(phase="Running")
        pod.metadata.annotations = handle.get_manifest()["metadata"]["annotations"]
        api.read_namespaced_pod.return_value = pod
        assert handle.poll() == JobReturnCode.UNKNOWN
        assert handle.pod_uid == pod.metadata.uid
        owner.attach_cj.assert_called_once_with(handle.pod_name, pod.metadata.uid)
        api.delete_namespaced_pod.assert_called_once_with(
            name=handle.pod_name,
            namespace="site",
            body={"preconditions": {"uid": pod.metadata.uid}},
            _request_timeout=10.0,
        )
        clock.now = 3600
        api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
        assert handle.poll() == JobReturnCode.UNKNOWN
        owner.release.assert_not_called()
        api.delete_namespaced_secret.assert_not_called()
        api.read_namespaced_pod.side_effect = None
        api.read_namespaced_pod.return_value = _exited_cj(handle)
        handle.wait()
        assert handle.poll() == JobReturnCode.EXCEPTION
        owner.release.assert_called_once()


def test_cp_monitor_retires_never_admitted_cj_after_create_window(tmp_path, monkeypatch):
    from nvflare.private.defs import JobOutcomeMsgKey

    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = ConnectionError()
    api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
    resource_manager = Mock()
    allocation = {"num_of_gpus": 1}
    with _launcher_clock():
        handle, service, transfer = _launch_cp_job(launcher, meta, context)
        owner = service.get_or_create.return_value.add_job.return_value
        pending = []

        def observe_pending(executor):
            pending.append(True)
            assert executor.run_processes["job-1"][RunProcessKey.JOB_HANDLE] is handle
            owner.release.assert_not_called()
            resource_manager.free_resources.assert_not_called()

        launches, outcome = _monitor_cj(
            handle,
            tmp_path,
            on_pending=observe_pending,
            allocated_resource=allocation,
            resource_manager=resource_manager,
        )
    assert pending == [True]
    assert launches == 0
    assert outcome[JobOutcomeMsgKey.CODE] == JobReturnCode.EXCEPTION
    owner.release.assert_called_once()
    resource_manager.free_resources.assert_called_once()
    assert resource_manager.free_resources.call_args.kwargs["resources"] is allocation
    transfer.get_or_create.return_value.remove_job.assert_called_once_with(_TASK_JOB_ID)


def test_server_monitor_retires_never_admitted_job_after_abort(tmp_path, monkeypatch):
    from nvflare.private.fed.server.server_engine import ServerEngine

    isolate_time(monkeypatch, "nvflare.private.fed.server.server_engine")
    launcher, context, meta, _ = _setup_cp_submission(tmp_path, monkeypatch, "task")
    api = launcher.core_v1
    api.create_namespaced_pod.side_effect = _FakeApiException(status=503)
    api.read_namespaced_pod.side_effect = _FakeApiException(status=404)
    with _launcher_clock():
        handle, service, _ = _launch_cp_job(launcher, meta, context)
        owner = service.get_or_create.return_value.add_job.return_value
        engine = ServerEngine.__new__(ServerEngine)
        engine.lock = __import__("threading").Lock()
        engine.logger = Mock()
        engine.engine_info = Mock()
        engine.exception_run_processes = {}
        engine.job_completion_times = {}
        info = {RunProcessKey.JOB_HANDLE: handle, RunProcessKey.PROCESS_FINISHED: True}
        engine.run_processes = {"job-1": info}
        engine._remove_run_processes("job-1", max_wait=0)
        assert engine.run_processes["job-1"] is info
        engine.wait_for_complete(str(tmp_path), "job-1", handle)
    assert "job-1" not in engine.run_processes
    assert engine.exception_run_processes["job-1"][RunProcessKey.PROCESS_RETURN_CODE] == JobReturnCode.EXCEPTION
    owner.release.assert_called_once()
    api.delete_namespaced_pod.assert_not_called()
