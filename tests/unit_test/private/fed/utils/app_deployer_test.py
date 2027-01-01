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

import argparse
import copy
import io
import json
import os
from string import Template
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.fl_constant import FLContextKey, SiteType
from nvflare.apis.fl_context import FLContext
from nvflare.apis.job_def import JobMetaKey
from nvflare.apis.workspace import Workspace
from nvflare.app_common.default_component_policy import DEFAULT_CLASS_ALLOW_LIST
from nvflare.app_common.workflows.fedavg import FedAvg
from nvflare.fuel.common.excepts import ComponentNotAuthorized
from nvflare.fuel.sec.authz import AuthorizationService
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.zip_utils import zip_directory_to_bytes
from nvflare.job_config.api import FedJob
from nvflare.job_config.script_runner import ScriptRunner
from nvflare.lighter.tool_consts import NVFLARE_SIG_FILE
from nvflare.private.fed.app.default_app_validator import DefaultAppValidator
from nvflare.private.fed.server.server_json_config import ServerJsonConfigurator
from nvflare.private.fed.utils.app_authz import AppAuthzService
from nvflare.private.fed.utils.app_deployer import AppDeployer
from nvflare.private.fed.utils.fed_utils import authorize_build_component
from nvflare.private.json_configer import ConfigContext
from nvflare.security.security import EmptyAuthorizer, FLAuthorizer


def _make_workspace(root_dir: str, site_name: str = "site-1") -> Workspace:
    os.makedirs(os.path.join(root_dir, "startup"), exist_ok=True)
    os.makedirs(os.path.join(root_dir, "local"), exist_ok=True)
    return Workspace(root_dir, site_name=site_name)


def _make_app_zip(include_custom=False) -> bytes:
    output = io.BytesIO()
    with ZipFile(output, "w") as zip_file:
        zip_file.writestr("config/config_fed_client.json", "{}")
        if include_custom:
            zip_file.writestr("custom/local_code.py", "VALUE = 1\n")
    return output.getvalue()


def _job_meta(submitter_role: str):
    return {
        JobMetaKey.SUBMITTER_NAME: "server-claimed@nvidia.com",
        JobMetaKey.SUBMITTER_ORG: "nvidia",
        JobMetaKey.SUBMITTER_ROLE: submitter_role,
    }


def _launcher_meta(mode: str, source: str, values: dict, site_name: str = "site-1") -> dict:
    if source == "default":
        return {JobMetaKey.JOB_LAUNCHER_SPEC.value: {"default": {mode: values}}}
    if source == "site":
        return {JobMetaKey.JOB_LAUNCHER_SPEC.value: {site_name: {mode: values}}}
    if source == "legacy":
        return {JobMetaKey.RESOURCE_SPEC.value: {site_name: {mode: values}}}
    raise ValueError(f"unsupported launcher metadata source: {source}")


def _byoc_authorizer(byoc_permission: str):
    return FLAuthorizer(
        "site-org",
        {
            "format_version": "1.0",
            "permissions": {
                "lead": {
                    "submit_job": "any",
                    "byoc": byoc_permission,
                }
            },
        },
    )


def test_deploy_rejects_traversing_job_id_before_touching_outside_path(tmp_path):
    workspace = _make_workspace(str(tmp_path / "workspace"))
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "marker.txt"
    marker.write_text("keep")

    with pytest.raises(Exception, match="invalid job_id"):
        AppDeployer().deploy(
            workspace=workspace,
            job_id="good/../../outside",
            job_meta={},
            app_name="app",
            app_data=b"not-needed",
            fl_ctx=None,
        )

    assert marker.read_text() == "keep"


def test_deploy_strips_server_supplied_byoc_without_local_byoc_app(tmp_path):
    workspace = _make_workspace(str(tmp_path / "workspace"))
    job_meta = {AppValidationKey.BYOC: True}

    with patch("nvflare.private.fed.utils.app_deployer.PrivacyService.is_scope_allowed", return_value=True):
        with patch("nvflare.private.fed.utils.app_deployer.AppAuthzService.validate_app", return_value=("", {})):
            with patch(
                "nvflare.private.fed.utils.app_deployer.AppAuthzService.authorize_app_info",
                return_value=(True, ""),
            ):
                err = AppDeployer().deploy(
                    workspace=workspace,
                    job_id="job-1",
                    job_meta=job_meta,
                    app_name="app",
                    app_data=_make_app_zip(),
                    fl_ctx=None,
                )

    assert err is None
    with open(workspace.get_job_meta_path("job-1")) as f:
        local_meta = json.load(f)
    assert local_meta.get(AppValidationKey.BYOC, False) is False

    resources_file = os.path.join(workspace.get_site_config_dir(), "resources.json")
    with open(resources_file, "w") as f:
        json.dump({"class_allow_list": []}, f)
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, sticky=False, private=True)
    fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, "job-1", sticky=False, private=False)

    build_err = authorize_build_component(
        {"path": "subprocess.Popen", "args": {}},
        ConfigContext(),
        None,
        fl_ctx=fl_ctx,
        event_handlers=[],
    )
    assert "subprocess.Popen" in build_err
    assert "allow_list" in build_err


def test_deploy_detects_custom_dir_as_local_byoc_for_allow_list(tmp_path):
    workspace = _make_workspace(str(tmp_path / "workspace"))
    AuthorizationService.initialize(EmptyAuthorizer())
    AppAuthzService.initialize(DefaultAppValidator(site_type=SiteType.CLIENT))

    try:
        with patch("nvflare.private.fed.utils.app_deployer.PrivacyService.is_scope_allowed", return_value=True):
            err = AppDeployer().deploy(
                workspace=workspace,
                job_id="job-1",
                job_meta={AppValidationKey.BYOC: False},
                app_name="app",
                app_data=_make_app_zip(include_custom=True),
                fl_ctx=None,
            )
    finally:
        AppAuthzService.initialize(None)

    assert err is None
    with open(workspace.get_job_meta_path("job-1")) as f:
        local_meta = json.load(f)
    assert local_meta[AppValidationKey.BYOC] is True

    resources_file = os.path.join(workspace.get_site_config_dir(), "resources.json")
    with open(resources_file, "w") as f:
        json.dump({"class_allow_list": []}, f)
    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, sticky=False, private=True)
    fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, "job-1", sticky=False, private=False)

    assert (
        authorize_build_component(
            {"path": "subprocess.Popen", "args": {}},
            ConfigContext(),
            None,
            fl_ctx=fl_ctx,
            event_handlers=[],
        )
        == ""
    )


@pytest.mark.parametrize("site_allows_component", [False, True])
def test_named_site_server_app_with_only_installed_components_follows_site_allow_list(
    tmp_path, monkeypatch, site_allows_component
):
    workspace = _make_workspace(str(tmp_path / "workspace"), site_name="server")
    monkeypatch.setattr(AppAuthzService, "app_validator", DefaultAppValidator(site_type=SiteType.SERVER))
    monkeypatch.setattr(AuthorizationService, "the_authorizer", _byoc_authorizer("any"))
    monkeypatch.setattr("nvflare.private.fed.utils.app_deployer.PrivacyService.is_scope_allowed", lambda _: True)
    for name in ("_sections", "_config_path", "_cmd_args", "_var_dict", "_var_values"):
        monkeypatch.setattr(ConfigService, name, copy.deepcopy(getattr(ConfigService, name)))
    if site_allows_component:
        resources = {"class_allow_list": [*DEFAULT_CLASS_ALLOW_LIST, "string.Template"]}
        (tmp_path / "workspace" / "local" / "resources.json").write_text(json.dumps(resources))

    script = tmp_path / "train.py"
    script.write_text("# Client training script\n")
    job = FedJob(name="named-site", min_clients=2)
    job.to_server(FedAvg(num_clients=2, num_rounds=1))
    job.to_server(Template("Hello $name"), id="template")
    job.to(ScriptRunner(script=str(script)), "site-1")
    job.to(ScriptRunner(script=str(script)), "site-2")
    export_dir = tmp_path / "export"
    job.export_job(str(export_dir))
    app_name = "app_server"
    assert not (export_dir / job.name / app_name / "custom").exists()
    app_data = zip_directory_to_bytes(str(export_dir / job.name / app_name), "")
    job_id = "job-1"
    assert AppDeployer().deploy(workspace, job_id, _job_meta("lead"), app_name, app_data, None) is None

    fl_ctx = FLContext()
    fl_ctx.set_prop(FLContextKey.WORKSPACE_OBJECT, workspace, sticky=False, private=True)
    fl_ctx.set_prop(FLContextKey.CURRENT_JOB_ID, job_id, sticky=False, private=False)
    config = ServerJsonConfigurator(
        workspace_obj=workspace,
        config_file_name=workspace.get_server_app_config_file_path(job_id),
        args=argparse.Namespace(job_id=job_id, workspace=workspace.root_dir),
        app_root=workspace.get_app_dir(job_id),
    )
    config.set_component_build_authorizer(authorize_build_component, fl_ctx=fl_ctx, event_handlers=[])

    if site_allows_component:
        config.configure()
        assert config.components["template"].substitute(name="FLARE") == "Hello FLARE"
    else:
        with pytest.raises(ComponentNotAuthorized, match="'string.Template'.*is not in allow_list"):
            config.configure()
    assert AppValidationKey.BYOC not in fl_ctx.get_prop(FLContextKey.JOB_META)


@pytest.mark.parametrize(
    "mode,field",
    [
        ("docker", "image"),
        ("docker", "python_path"),
        ("docker", "entrypoint"),
        ("k8s", "image"),
        ("k8s", "python_path"),
        ("slurm", "image"),
        ("slurm", "python_path"),
    ],
)
@pytest.mark.parametrize("source", ["default", "site", "legacy"])
def test_deploy_requires_byoc_for_job_selected_launcher_content(tmp_path, monkeypatch, mode, source, field):
    workspace = _make_workspace(str(tmp_path / "workspace"))
    monkeypatch.setattr(AppAuthzService, "app_validator", DefaultAppValidator(site_type=SiteType.CLIENT))
    monkeypatch.setattr(AuthorizationService, "the_authorizer", _byoc_authorizer("none"))
    job_meta = _job_meta("lead")
    job_meta[AppValidationKey.BYOC] = False
    job_meta[JobMetaKey.STUDY.value] = "site-configured-study"
    job_meta.update(_launcher_meta(mode, source, {field: "attacker.example/value"}))

    with patch("nvflare.private.fed.utils.app_deployer.PrivacyService.is_scope_allowed", return_value=True):
        err = AppDeployer().deploy(workspace, "job-1", job_meta, "app", _make_app_zip(), None)

    assert err == "BYOC not permitted"
    assert not os.path.exists(workspace.get_run_dir("job-1"))


@pytest.mark.parametrize("source", ["default", "site"])
def test_deploy_allows_entrypoint_after_local_byoc_authorization(tmp_path, monkeypatch, source):
    workspace = _make_workspace(str(tmp_path / "workspace"))
    monkeypatch.setattr(AppAuthzService, "app_validator", DefaultAppValidator(site_type=SiteType.CLIENT))
    monkeypatch.setattr(AuthorizationService, "the_authorizer", _byoc_authorizer("any"))
    job_meta = _job_meta("lead")
    job_meta[JobMetaKey.STUDY.value] = "site-configured-study"
    job_meta.update(_launcher_meta("docker", source, {"entrypoint": "/bin/sh"}))

    with patch("nvflare.private.fed.utils.app_deployer.PrivacyService.is_scope_allowed", return_value=True):
        err = AppDeployer().deploy(workspace, "job-1", job_meta, "app", _make_app_zip(), None)

    assert err is None
    with open(workspace.get_job_meta_path("job-1")) as f:
        local_meta = json.load(f)
    assert local_meta[AppValidationKey.BYOC] is True


def test_deploy_requires_byoc_for_entrypoint_even_if_study_image_lacks_the_executable(tmp_path, monkeypatch):
    workspace = _make_workspace(str(tmp_path / "workspace"))
    monkeypatch.setattr(AppAuthzService, "app_validator", DefaultAppValidator(site_type=SiteType.CLIENT))
    monkeypatch.setattr(AuthorizationService, "the_authorizer", _byoc_authorizer("none"))
    job_meta = _job_meta("lead")
    job_meta[JobMetaKey.STUDY.value] = "minimal-site-image"
    job_meta.update(_launcher_meta("docker", "default", {"entrypoint": "/executable/not/present"}))

    with patch("nvflare.private.fed.utils.app_deployer.PrivacyService.is_scope_allowed", return_value=True):
        err = AppDeployer().deploy(workspace, "job-1", job_meta, "app", _make_app_zip(), None)

    assert err == "BYOC not permitted"


@pytest.mark.parametrize("site_name", ["site-1", SiteType.SERVER])
@pytest.mark.parametrize("source", ["default", "site", "legacy"])
@pytest.mark.parametrize("byoc_permission,expected_err", [("none", "BYOC not permitted"), ("any", None)])
def test_deploy_authorizes_additional_node_command_as_byoc(
    tmp_path, monkeypatch, site_name, source, byoc_permission, expected_err
):
    workspace = _make_workspace(str(tmp_path / "workspace"), site_name)
    monkeypatch.setattr(AppAuthzService, "app_validator", None)
    monkeypatch.setattr(AuthorizationService, "the_authorizer", _byoc_authorizer(byoc_permission))
    job_meta = _job_meta("lead")
    job_meta.update(
        _launcher_meta(
            "slurm",
            source,
            {"nodes": 2, "additional_node_command": "python train.py"},
            site_name,
        )
    )

    with patch("nvflare.private.fed.utils.app_deployer.PrivacyService.is_scope_allowed", return_value=True):
        err = AppDeployer().deploy(workspace, "job-1", job_meta, "app", _make_app_zip(), None)

    assert err == expected_err
    if expected_err:
        assert not os.path.exists(workspace.get_run_dir("job-1"))
    else:
        with open(workspace.get_job_meta_path("job-1")) as f:
            local_meta = json.load(f)
        assert local_meta[AppValidationKey.BYOC] is True


@pytest.mark.parametrize(
    "metadata_role,signer_role,expected_err",
    [
        ("lead", "member", "BYOC not permitted"),
        ("member", "lead", None),
    ],
)
def test_deploy_signed_app_authorizes_with_signer_role(tmp_path, metadata_role, signer_role, expected_err):
    workspace = _make_workspace(str(tmp_path / "workspace"))
    signer = ("signer@nvidia.com", "nvidia", signer_role)

    def fake_unzip(_app_data, app_path):
        os.makedirs(app_path, exist_ok=True)
        with open(os.path.join(app_path, NVFLARE_SIG_FILE), "wt") as f:
            f.write("{}")

    def authorize_only_lead(**kwargs):
        authorized = kwargs["submitter_role"] == "lead"
        return authorized, "" if authorized else "BYOC not permitted"

    with (
        patch("nvflare.private.fed.utils.app_deployer.unzip_all_from_bytes", side_effect=fake_unzip),
        patch(
            "nvflare.private.fed.utils.app_deployer.verify_folder_signature_and_get_signers",
            return_value=(True, [signer]),
        ) as mock_verify,
        patch(
            "nvflare.private.fed.utils.app_deployer.AppAuthzService.validate_app",
            return_value=("", {AppValidationKey.BYOC: True}),
        ),
        patch(
            "nvflare.private.fed.utils.app_deployer.AppAuthzService.authorize_app_info",
            side_effect=authorize_only_lead,
        ) as mock_authz,
    ):
        err = AppDeployer().deploy(
            workspace=workspace,
            job_id="job-1",
            job_meta=_job_meta(submitter_role=metadata_role),
            app_name="app",
            app_data=b"not-needed",
            fl_ctx=None,
        )

    mock_verify.assert_called_once_with(
        workspace.get_app_dir("job-1"), workspace.get_file_path_in_startup("rootCA.pem")
    )
    assert err == expected_err
    assert mock_authz.call_args.kwargs["submitter_role"] == signer_role


def test_deploy_signed_app_reports_missing_signer_identity(tmp_path):
    workspace = _make_workspace(str(tmp_path / "workspace"))

    def fake_unzip(_app_data, app_path):
        os.makedirs(app_path, exist_ok=True)
        with open(os.path.join(app_path, NVFLARE_SIG_FILE), "wt") as f:
            f.write("{}")

    with (
        patch("nvflare.private.fed.utils.app_deployer.unzip_all_from_bytes", side_effect=fake_unzip),
        patch(
            "nvflare.private.fed.utils.app_deployer.verify_folder_signature_and_get_signers",
            return_value=(True, []),
        ),
        patch("nvflare.private.fed.utils.app_deployer.AppAuthzService.authorize_app_info") as mock_authz,
    ):
        err = AppDeployer().deploy(
            workspace=workspace,
            job_id="job-1",
            job_meta=_job_meta(submitter_role="lead"),
            app_name="app",
            app_data=b"not-needed",
            fl_ctx=None,
        )

    assert err == "app app: signature verified but no signer identity could be extracted"
    mock_authz.assert_not_called()


def test_deploy_unsigned_app_uses_metadata_submitter(tmp_path):
    workspace = _make_workspace(str(tmp_path / "workspace"))

    with (
        patch("nvflare.private.fed.utils.app_deployer.unzip_all_from_bytes"),
        patch("nvflare.private.fed.utils.app_deployer.verify_folder_signature_and_get_signers") as mock_verify,
        patch("nvflare.private.fed.utils.app_deployer.AppAuthzService.validate_app", return_value=("", {})),
        patch(
            "nvflare.private.fed.utils.app_deployer.AppAuthzService.authorize_app_info", return_value=(True, "")
        ) as mock_authz,
    ):
        err = AppDeployer().deploy(
            workspace=workspace,
            job_id="job-1",
            job_meta=_job_meta(submitter_role="member"),
            app_name="app",
            app_data=b"not-needed",
            fl_ctx=None,
        )

    assert err is None
    mock_verify.assert_not_called()
    assert mock_authz.call_args.kwargs["submitter_role"] == "member"
