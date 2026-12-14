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

import base64
import hashlib
import io
import json
import shlex
import shutil
import tarfile
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from nvflare.apis.fl_context import FLContext
from nvflare.app_opt.confidential_computing.aci_authorizer import ACI_NAMESPACE, ACIAuthorizer
from nvflare.app_opt.confidential_computing.az_cvm_authorizer import AZ_CVM_NAMESPACE, AZCVMAuthorizer
from nvflare.app_opt.confidential_computing.cc_manager import CCManager
from nvflare.lighter.cc.vault_adapter import VaultAdapter
from nvflare.lighter.cc_provision.config import _warn_jwt_expiry, load_participant_config, load_project_config
from nvflare.lighter.cc_provision.deployment import CPUTEE, GPUTEE, CCDeploymentMode, WorkloadSourceType
from nvflare.lighter.cc_provision.impl.azure_cc import AzureCCDeployment
from nvflare.lighter.cc_provision.impl.bare_metal_cvm import BareMetalCVMDeployment
from nvflare.lighter.cc_provision.impl.cc import CC_PACKAGER_PATH, CCBuilder
from nvflare.lighter.cc_provision.impl.cc_packager import CCPackager
from nvflare.lighter.cc_provision.impl.coco import CoCoDeployment
from nvflare.lighter.constants import CtxKey, PropKey, ProvFileName
from nvflare.lighter.ctx import ProvisionContext
from nvflare.lighter.impl.cert import CertBuilder
from nvflare.lighter.impl.signature import SignatureBuilder
from nvflare.lighter.impl.static_file import StaticFileBuilder
from nvflare.lighter.impl.workspace import WorkspaceBuilder
from nvflare.lighter.provision import prepare_project
from nvflare.lighter.provisioner import Provisioner
from nvflare.lighter.utils import verify_content, verify_folder_signature

AZURE_CVM_SETTINGS = {"deployment_target": "confidential_vm", "expected_host_data": "approved-reference"}


def _write(path, value):
    path.write_text(yaml.safe_dump(value, sort_keys=False))
    return path


def _azure_project(tmp_path, participant=None, project_config=None):
    participant = participant or {
        "schema_version": 1,
        "cc_deployment_mode": "azure_cc",
        "cpu_tee": "amd_sev_snp",
        "gpu_tee": "none",
        "attestation": {"service": "azure_maa"},
        "class_allow_list": ["example.components.ReviewedExecutor"],
        "workload": {"source": {"type": "external"}},
        "azure_cc": AZURE_CVM_SETTINGS,
    }
    project_config = project_config or {
        "schema_version": 1,
        "attestation_services": {
            "azure_maa": {
                "type": "azure_maa",
                "endpoint": "https://sharedeus2.eus2.attest.azure.net",
                "token_expiration_seconds": 100,
                "check_frequency_seconds": 60,
            }
        },
    }
    _write(tmp_path / "cc_project.yml", project_config)
    _write(tmp_path / "cc_server.yml", participant)
    project_dict = {
        "api_version": 3,
        "name": "unified",
        "cc_project_config": "cc_project.yml",
        "participants": [
            {
                "type": "server",
                "name": "server.example.com",
                "org": "example",
                "cc_config": "cc_server.yml",
            }
        ],
        "packager": {"path": CC_PACKAGER_PATH},
    }
    project = prepare_project(project_dict, project_file=tmp_path / "project.yml")
    return project


def _resources(ctx, participant):
    local = Path(ctx.get_local_dir(participant))
    local.mkdir(parents=True, exist_ok=True)
    path = local / ProvFileName.RESOURCES_JSON_DEFAULT
    path.write_text(json.dumps({"format_version": 2, "class_allow_list": [], "components": []}))
    return path


def _aci_config(tmp_path, policy=b"package policy\n\n# exact approved bytes\n"):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    (tmp_path / "approved-policy.txt").write_bytes(policy)
    (tmp_path / "deployment-private.pem").write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    )
    return {
        "schema_version": 1,
        "cc_deployment_mode": "azure_cc",
        "cpu_tee": "amd_sev_snp",
        "gpu_tee": "none",
        "attestation": {"service": "azure_maa"},
        "workload": {"source": {"type": "external"}},
        "azure_cc": {
            "deployment_target": "confidential_container",
            "cce_policy_file": "approved-policy.txt",
            "startup_kit_signing_key_file": "deployment-private.pem",
        },
    }, key


def test_aci_preparation_snapshots_exact_policy_and_signing_key(tmp_path):
    policy = b"package policy\r\n# retained whitespace\n  \n"
    config, key = _aci_config(tmp_path, policy)
    project = _azure_project(tmp_path, participant=config)
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    _resources(ctx, project.get_server())
    builder = CCBuilder()
    builder.initialize(project, ctx)
    (tmp_path / "approved-policy.txt").write_bytes(b"changed after approval")
    (tmp_path / "deployment-private.pem").write_bytes(b"changed after approval")
    builder.build(project, ctx)

    plan = builder.plans[project.get_server().name]
    assert plan.internal["cce_policy"] == policy
    assert plan.internal["expected_policy_hash"] == hashlib.sha256(policy).hexdigest()
    local = Path(ctx.get_local_dir(project.get_server()))
    assert (local / "approved_cce_policy.txt").read_bytes() == policy
    # Packaging must use both snapshots instead of reopening mutable inputs.
    private_kit = tmp_path / "signed-kit"
    (private_kit / "local").mkdir(parents=True)
    (private_kit / "local/approved_cce_policy.txt").write_bytes(policy)
    result = AzureCCDeployment().package(plan, private_kit, tmp_path / "delivery", ctx)
    archive = (tmp_path / "delivery/startup-kit.tar").read_bytes()
    signature = (tmp_path / "delivery/startup-kit.sig").read_bytes()
    verify_content(archive, signature, key.public_key())
    assert (tmp_path / "delivery/approved_cce_policy.txt").read_bytes() == policy
    assert all(
        artifact.metadata["policy_sha256"] == hashlib.sha256(policy).hexdigest() for artifact in result.artifacts
    )


def test_aci_hash_propagates_to_server_and_client_verifiers(tmp_path):
    config, _ = _aci_config(tmp_path)
    project = _azure_project(tmp_path, participant=config)
    client_config = {**config, "azure_cc": AZURE_CVM_SETTINGS}
    _write(tmp_path / "cc_client.yml", client_config)
    project.add_client("site-1", "example", {PropKey.CC_CONFIG: "cc_client.yml"})
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    for participant in [project.get_server(), *project.get_clients()]:
        _resources(ctx, participant)
    builder = CCBuilder()
    builder.initialize(project, ctx)
    builder.build(project, ctx)
    expected = hashlib.sha256((tmp_path / "approved-policy.txt").read_bytes()).hexdigest()
    for participant in [project.get_server(), *project.get_clients()]:
        local = Path(ctx.get_local_dir(participant))
        manager = json.loads((local / "cc_manager__p_resources.json").read_text())["components"][0]
        aci_id = manager["args"]["required_site_verifier_ids"]["server"][0]
        client_id = manager["args"]["required_site_verifier_ids"]["site-1"][0]
        assert aci_id.startswith("aci_authorizer_")
        assert client_id.startswith("az_cvm_authorizer_")
        spec = json.loads((local / f"{aci_id}__p_resources.json").read_text())["components"][0]
        assert spec["args"]["expected_policy_hash"] == expected
        assert "signing_key" not in spec["args"]


def test_aci_server_and_coco_client_preserve_distinct_required_verifiers(tmp_path):
    project = _coco_project(tmp_path)
    config, _ = _aci_config(tmp_path)
    _write(tmp_path / "cc_server.yml", config)
    project.get_server().set_prop(PropKey.CC_CONFIG, "cc_server.yml")
    project_config = yaml.safe_load((tmp_path / "cc_project.yml").read_text())
    project_config["attestation_services"]["azure_maa"] = {
        "type": "azure_maa",
        "endpoint": "https://sharedeus2.eus2.attest.azure.net",
        "token_expiration_seconds": 100,
        "check_frequency_seconds": 60,
    }
    _write(tmp_path / "cc_project.yml", project_config)
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    for participant in [project.get_server(), *project.get_clients()]:
        _resources(ctx, participant)
    builder = CCBuilder()
    builder.initialize(project, ctx)
    # The client launch-file rewrite is independent of checker distribution.
    with patch.object(CoCoDeployment, "configure_startup_kit"):
        builder.build(project, ctx)
    for participant in [project.get_server(), *project.get_clients()]:
        local = Path(ctx.get_local_dir(participant))
        manager = json.loads((local / "cc_manager__p_resources.json").read_text())["components"][0]
        required = manager["args"]["required_site_verifier_ids"]
        assert required["server"][0].startswith("aci_authorizer_")
        assert required["server"] != required["site-1"]
        spec = json.loads((local / f'{required["server"][0]}__p_resources.json').read_text())["components"][0]
        assert (
            spec["args"]["expected_policy_hash"]
            == hashlib.sha256((tmp_path / "approved-policy.txt").read_bytes()).hexdigest()
        )


@pytest.mark.parametrize("field", ["cce_policy_file", "startup_kit_signing_key_file"])
def test_aci_requires_policy_and_signing_key_configuration(tmp_path, field):
    config, _ = _aci_config(tmp_path)
    del config["azure_cc"][field]
    project = _azure_project(tmp_path, participant=config)
    with pytest.raises(ValueError, match=field):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))


@pytest.mark.parametrize("policy", [b"", b" \n\t"])
def test_aci_rejects_empty_policy(tmp_path, policy):
    config, _ = _aci_config(tmp_path, policy)
    project = _azure_project(tmp_path, participant=config)
    with pytest.raises(ValueError, match="nonempty decoded policy"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))


def test_aci_rejects_invalid_private_key_without_disclosing_contents(tmp_path):
    config, _ = _aci_config(tmp_path)
    (tmp_path / "deployment-private.pem").write_text("not-a-private-key-secret")
    project = _azure_project(tmp_path, participant=config)
    with pytest.raises(ValueError, match="startup_kit_signing_key_file") as exc:
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))
    assert "not-a-private-key-secret" not in str(exc.value)


@pytest.mark.parametrize("server_aci", [True, False])
def test_aci_rejects_client_or_multiple_aci_deployments(tmp_path, server_aci):
    config, _ = _aci_config(tmp_path)
    server_config = config if server_aci else {**config, "azure_cc": AZURE_CVM_SETTINGS}
    project = _azure_project(tmp_path, participant=server_config)
    _write(tmp_path / "cc_client.yml", config)
    project.add_client("site-1", "example", {PropKey.CC_CONFIG: "cc_client.yml"})
    with pytest.raises(ValueError, match="Only one ACI deployment.*server"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))


def test_aci_end_to_end_provisioning_delivers_signed_external_archive(tmp_path, monkeypatch):
    from nvflare.app_opt.confidential_computing import aci_bootstrap

    config, key = _aci_config(tmp_path)
    policy = (tmp_path / "approved-policy.txt").read_bytes()
    project = _azure_project(tmp_path, participant=config)
    provisioner = Provisioner(
        str(tmp_path / "output"),
        [WorkspaceBuilder(), StaticFileBuilder(), CertBuilder(), CCBuilder(), SignatureBuilder()],
        CCPackager(),
    )
    ctx = provisioner.provision(project)
    assert ctx[CtxKey.PROVISION_SUCCESS] is True
    output = Path(ctx[CtxKey.CURRENT_PROD_DIR])
    delivery = output / "server.example.com"
    contents = (delivery / "startup-kit.tar").read_bytes()
    verify_content(contents, (delivery / "startup-kit.sig").read_bytes(), key.public_key())
    with tarfile.open(fileobj=io.BytesIO(contents), mode="r:") as archive:
        assert archive.extractfile("local/approved_cce_policy.txt").read() == policy
        assert archive.getmember("signature.json").isfile()
        assert archive.getmember("startup/rootCA.pem").isfile()
        assert not any("deployment-private" in name for name in archive.getnames())
    manifest = json.loads((output / "cc_manifests/server.example.com.json").read_text())
    assert [item["type"] for item in manifest["artifacts"]] == [
        "azure_aci_startup_archive",
        "azure_aci_startup_signature",
        "azure_cce_policy",
    ]
    assert "signing_key" not in json.dumps(manifest)
    assert str(tmp_path) not in json.dumps(manifest)
    for item in manifest["artifacts"]:
        assert hashlib.sha256((output / item["path"]).read_bytes()).hexdigest() == item["sha256"]
        assert item["policy_sha256"] == hashlib.sha256(policy).hexdigest()
    public_key = tmp_path / "deployment-public.pem"
    public_key.write_bytes(
        key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    )
    workspaces = tmp_path / "bootstrap-workspaces"
    workspaces.mkdir()
    monkeypatch.setattr(aci_bootstrap, "INPUT_DIR", delivery)
    monkeypatch.setattr(aci_bootstrap, "PUBLIC_KEY_FILE", public_key)
    monkeypatch.setattr(aci_bootstrap, "WORKSPACE_DIR", workspaces)
    workspace = aci_bootstrap.prepare_workspace()
    assert (workspace / "local/approved_cce_policy.txt").read_bytes() == policy
    assert aci_bootstrap._server_command(workspace)[-1] == "org=example"


def _coco_project(tmp_path):
    for name in ("ca.pem", "admin.jwt", "registry-ca.pem", "username", "password"):
        (tmp_path / name).write_text("fixture")
    public = ec.generate_private_key(ec.SECP256R1()).public_key()
    (tmp_path / "as.pem").write_bytes(
        public.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    )
    command = tmp_path / "build"
    command.write_text("#!/bin/sh\n")
    command.chmod(0o700)
    context = tmp_path / "site"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM reviewed-base\n")
    admin = tmp_path / "admin"
    admin.mkdir()
    (admin / "platform.env").write_text("# fixture\n")
    _write(
        tmp_path / "cc_project.yml",
        {
            "schema_version": 1,
            "attestation_services": {
                "trustee": {
                    "type": "trustee",
                    "kbs_endpoint": "https://trustee.example.com:8443",
                    "ca_cert_file": "ca.pem",
                    "admin_token_file": "admin.jwt",
                    "attestation_token_endpoint": "http://127.0.0.1:8006/aa/token",
                    "attestation_signing_public_key_file": "as.pem",
                    "token_expiration_seconds": 300,
                    "check_frequency_seconds": 120,
                    "registration_token_timeout_seconds": 300,
                    "refresh_token_timeout_seconds": 30,
                    "get_token_request_timeout_seconds": 45,
                    "proof_iat_leeway_seconds": 90,
                    "workload_constraints": {
                        "site-1": {
                            "cpu_tee": "amd_sev_snp",
                            "init_data": "a" * 64,
                        }
                    },
                }
            },
            "container_registries": {
                "workloads": {
                    "endpoint": "registry.example.com:5000",
                    "ca_cert_file": "registry-ca.pem",
                    "publisher_username_file": "username",
                    "publisher_password_file": "password",
                }
            },
            "build_tools": {"coco": {"build_command": "build"}},
        },
    )
    _write(
        tmp_path / "cc_site.yml",
        {
            "schema_version": 1,
            "cc_deployment_mode": "coco",
            "cpu_tee": "amd_sev_snp",
            "gpu_tee": "nvidia_cc",
            "attestation": {"service": "trustee"},
            "workload": {"source": {"type": "docker_build", "context": "site", "dockerfile": "Dockerfile"}},
            "coco": {
                "release_name": "site-v1",
                "registry": "workloads",
                "registry_repository": "workloads/site",
                "platform_config_file": "admin/platform.env",
            },
        },
    )
    project_dict = {
        "api_version": 3,
        "name": "coco-unified",
        "cc_project_config": "cc_project.yml",
        "participants": [
            {"type": "server", "name": "server.example.com", "org": "example"},
            {"type": "client", "name": "site-1", "org": "example", "cc_config": "cc_site.yml"},
        ],
        "packager": {"path": CC_PACKAGER_PATH},
    }
    return prepare_project(project_dict, project_file=tmp_path / "project.yml")


def test_unified_azure_config_creates_immutable_plan(tmp_path):
    project = _azure_project(tmp_path)
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    builder = CCBuilder()

    builder.initialize(project, ctx)

    plan = ctx[CtxKey.CC_DEPLOYMENT_PLANS]["server.example.com"]
    assert plan.mode is CCDeploymentMode.AZURE_CC
    assert plan.cpu_tee is CPUTEE.AMD_SEV_SNP
    assert plan.gpu_tee is GPUTEE.NONE
    assert plan.workload_source.source_type is WorkloadSourceType.EXTERNAL
    with pytest.raises(Exception):
        plan.mode = CCDeploymentMode.COCO
    with pytest.raises(TypeError):
        plan.internal["site_name"] = "other-site"


@pytest.mark.parametrize(
    "authorizer_class,default_namespace",
    [(AZCVMAuthorizer, AZ_CVM_NAMESPACE), (ACIAuthorizer, ACI_NAMESPACE)],
)
def test_azure_authorizers_accept_endpoint_scoped_namespace(authorizer_class, default_namespace):
    kwargs = {"expected_policy_hash": "ab" * 32} if authorizer_class is ACIAuthorizer else {}
    assert authorizer_class(**kwargs).get_namespace() == default_namespace
    assert (
        authorizer_class(namespace=f"{default_namespace}-endpoint", **kwargs).get_namespace()
        == f"{default_namespace}-endpoint"
    )
    with pytest.raises(ValueError, match="namespace"):
        authorizer_class(namespace="", **kwargs)


def test_builder_writes_azure_authorizer_manager_and_allow_list(tmp_path):
    project = _azure_project(tmp_path)
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    server = project.get_server()
    resources = _resources(ctx, server)
    builder = CCBuilder()

    builder.initialize(project, ctx)
    builder.build(project, ctx)

    local = Path(ctx.get_local_dir(server))
    manager = json.loads((local / "cc_manager__p_resources.json").read_text())["components"][0]
    authorizer_id = manager["args"]["required_site_verifier_ids"]["server"][0]
    authorizer = json.loads((local / f"{authorizer_id}__p_resources.json").read_text())["components"][0]
    assert authorizer["args"]["maa_endpoint"] == "sharedeus2.eus2.attest.azure.net"
    assert authorizer["args"]["expected_host_data"] == AZURE_CVM_SETTINGS["expected_host_data"]
    assert authorizer_id.startswith("az_cvm_authorizer_")
    assert json.loads(resources.read_text())["class_allow_list"] == ["example.components.ReviewedExecutor"]


@pytest.mark.parametrize(
    "client_endpoint,client_host_data",
    [
        ("sharedwus2.wus2.attest.azure.net", "approved-reference"),
        ("sharedeus2.eus2.attest.azure.net", "different-approved-reference"),
    ],
    ids=["distinct-endpoints", "distinct-host-data"],
)
def test_azure_participants_get_verifiers_scoped_to_endpoint_and_host_data(tmp_path, client_endpoint, client_host_data):
    server_endpoint = "sharedeus2.eus2.attest.azure.net"
    services = {
        "east": {
            "type": "azure_maa",
            "endpoint": f"https://{server_endpoint}",
            "token_expiration_seconds": 100,
            "check_frequency_seconds": 60,
        },
        "west": {
            "type": "azure_maa",
            "endpoint": f"https://{client_endpoint}",
            "token_expiration_seconds": 100,
            "check_frequency_seconds": 60,
        },
    }
    _write(tmp_path / "cc_project.yml", {"schema_version": 1, "attestation_services": services})
    participant = {
        "schema_version": 1,
        "cc_deployment_mode": "azure_cc",
        "cpu_tee": "amd_sev_snp",
        "gpu_tee": "none",
        "workload": {"source": {"type": "external"}},
    }
    server_host_data = AZURE_CVM_SETTINGS["expected_host_data"]
    for name, service, host_data in (("server", "east", server_host_data), ("site", "west", client_host_data)):
        _write(
            tmp_path / f"cc_{name}.yml",
            {
                **participant,
                "attestation": {"service": service},
                "azure_cc": {**AZURE_CVM_SETTINGS, "expected_host_data": host_data},
            },
        )
    project = prepare_project(
        {
            "api_version": 3,
            "name": "azure-multi-maa",
            "cc_project_config": "cc_project.yml",
            "participants": [
                {
                    "type": "server",
                    "name": "server.example.com",
                    "org": "example",
                    "cc_config": "cc_server.yml",
                },
                {"type": "client", "name": "site-1", "org": "example", "cc_config": "cc_site.yml"},
            ],
            "packager": {"path": CC_PACKAGER_PATH},
        },
        project_file=tmp_path / "project.yml",
    )
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    for party in (project.get_server(), *project.get_clients()):
        _resources(ctx, party)
    builder = CCBuilder()

    builder.initialize(project, ctx)
    builder.build(project, ctx)

    manager_path = Path(ctx.get_local_dir(project.get_server())) / "cc_manager__p_resources.json"
    manager = json.loads(manager_path.read_text())["components"][0]
    required = manager["args"]["required_site_verifier_ids"]
    east_id = required["server"][0]
    west_id = required["site-1"][0]
    assert east_id != west_id
    assert manager["args"]["cc_verifier_ids"] == [east_id, west_id]
    components = {}
    for authorizer_id, endpoint, host_data in (
        (east_id, server_endpoint, server_host_data),
        (west_id, client_endpoint, client_host_data),
    ):
        path = Path(ctx.get_local_dir(project.get_server())) / f"{authorizer_id}__p_resources.json"
        authorizer = json.loads(path.read_text())["components"][0]
        assert authorizer["args"]["maa_endpoint"] == endpoint
        assert authorizer["args"]["expected_host_data"] == host_data
        assert authorizer["args"]["namespace"].startswith("x-az-cvm-")
        components[authorizer_id] = AZCVMAuthorizer(**authorizer["args"])

    runtime_manager = CCManager(**manager["args"])
    fl_ctx = Mock(spec=FLContext)
    fl_ctx.get_engine.return_value.get_component.side_effect = components.get
    runtime_manager._setup_cc_authorizers(fl_ctx)
    assert set(runtime_manager.cc_verifiers) == {component.get_namespace() for component in components.values()}


@pytest.mark.parametrize(
    "host_data_settings",
    [
        {},
        {"expected_host_data": None},
        {"expected_host_data": ""},
        {"expected_host_data": "   "},
        {"expected_host_data": 123},
    ],
    ids=["missing", "null", "empty", "whitespace", "number"],
)
def test_azure_cvm_provisioning_requires_approved_host_data(tmp_path, host_data_settings):
    project = _azure_project(tmp_path)
    config_path = tmp_path / "cc_server.yml"
    config = yaml.safe_load(config_path.read_text())
    config["azure_cc"] = {"deployment_target": "confidential_vm", **host_data_settings}
    _write(config_path, config)

    with pytest.raises(ValueError, match="expected_host_data"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))


@pytest.mark.parametrize(
    "azure_settings, error",
    [
        pytest.param(
            {"deployment_target": "confidential_container", "expected_host_data": "reference"},
            "expected_host_data is only valid for confidential_vm",
            id="vm-reference-on-container",
        ),
        pytest.param(
            {**AZURE_CVM_SETTINGS, "cce_policy_file": "approved-policy"},
            "policy and startup-kit signing files are only valid for confidential_container",
            id="container-policy-on-vm",
        ),
    ],
)
def test_azure_provisioning_rejects_settings_for_the_other_deployment_target(tmp_path, azure_settings, error):
    project = _azure_project(tmp_path)
    config_path = tmp_path / "cc_server.yml"
    config = yaml.safe_load(config_path.read_text())
    config["azure_cc"] = azure_settings
    _write(config_path, config)

    with pytest.raises(ValueError, match=error):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("cc_deployment_mode", "azure_cvm", "cc_deployment_mode"),
        ("cpu_tee", "intel_tdx", "currently supports only"),
        ("gpu_tee", "nvidia_cc", "currently supports only"),
    ],
)
def test_unified_schema_rejects_unknown_or_unsupported_azure_values(tmp_path, field, value, message):
    config = {
        "schema_version": 1,
        "cc_deployment_mode": "azure_cc",
        "cpu_tee": "amd_sev_snp",
        "gpu_tee": "none",
        "attestation": {"service": "azure_maa"},
        "workload": {"source": {"type": "external"}},
        "azure_cc": AZURE_CVM_SETTINGS,
    }
    config[field] = value
    project = _azure_project(tmp_path, participant=config)
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    with pytest.raises(ValueError, match=message):
        CCBuilder().initialize(project, ctx)


def test_legacy_participant_fields_are_rejected(tmp_path):
    config = {
        "schema_version": 1,
        "cc_deployment_mode": "azure_cc",
        "cpu_tee": "amd_sev_snp",
        "gpu_tee": "none",
        "compute_env": "azure_cvm",
        "attestation": {"service": "azure_maa"},
        "workload": {"source": {"type": "external"}},
        "azure_cc": {"deployment_target": "confidential_vm"},
    }
    project = _azure_project(tmp_path, participant=config)
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    with pytest.raises(ValueError, match="compute_env"):
        CCBuilder().initialize(project, ctx)


def test_cc_project_is_required_and_common_packager_is_mandatory(tmp_path):
    project = _azure_project(tmp_path)
    project.set_prop(PropKey.CC_PROJECT_CONFIG, None)
    with pytest.raises(ValueError, match="cc_project_config"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "one"), project))

    project = _azure_project(tmp_path)
    project.set_prop("packager", {})
    with pytest.raises(ValueError, match="common packager"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "two"), project))


def test_shared_trustee_policy_is_validated_and_applied_to_coco(tmp_path):
    project = _coco_project(tmp_path)
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    builder = CCBuilder()

    builder.initialize(project, ctx)

    plan = builder.plans["site-1"]
    args = builder.deployments[plan.mode].authorizer(plan, issuer=False)["args"]
    assert args["proof_iat_leeway_seconds"] == 90
    assert args["workload_constraints"] == {
        "site-1": {"cpu_tee": "amd_sev_snp", "init_data": "a" * 64, "gpu_required": True}
    }
    with pytest.raises(TypeError):
        builder.plans["site-1"].internal["workload_constraints"]["site-1"]["gpu_required"] = False

    config = yaml.safe_load((tmp_path / "cc_project.yml").read_text())
    config["attestation_services"]["trustee"]["workload_constraints"]["site-1"]["init_data"] = "not-a-digest"
    _write(tmp_path / "cc_project.yml", config)
    with pytest.raises(ValueError, match="Invalid workload init_data pin"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "invalid"), project))

    config["attestation_services"]["trustee"]["workload_constraints"]["site-1"] = {
        "cpu_tee": "amd_sev_snp",
        "gpu_required": False,
    }
    _write(tmp_path / "cc_project.yml", config)
    with pytest.raises(ValueError, match="derived from each participant's gpu_tee"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "duplicated-gpu-policy"), project))


def test_workload_constraints_keep_the_common_cpu_tee_name(tmp_path):
    project = _coco_project(tmp_path)
    path = tmp_path / "cc_project.yml"
    config = yaml.safe_load(path.read_text())
    config["attestation_services"]["trustee"]["workload_constraints"]["site-1"]["cpu_tee"] = "amd_sev_snp"
    _write(path, config)

    builder = CCBuilder()
    builder.initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))

    assert builder.plans["site-1"].internal["workload_constraints"]["site-1"]["cpu_tee"] == "amd_sev_snp"


def test_gpu_tee_defaults_missing_client_capacity_to_one(tmp_path):
    project = _coco_project(tmp_path)

    CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))

    assert project.get_clients()[0].get_prop(PropKey.CAPACITY) == {PropKey.NUM_GPUS: 1}


def test_gpu_tee_preserves_explicit_positive_client_capacity(tmp_path):
    project = _coco_project(tmp_path)
    capacity = {PropKey.NUM_GPUS: 2, PropKey.GPU_MEM: 8}
    project.get_clients()[0].set_prop(PropKey.CAPACITY, capacity)

    CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))

    assert project.get_clients()[0].get_prop(PropKey.CAPACITY) == capacity


@pytest.mark.parametrize("num_gpus", [0, -1, True, "1"])
def test_gpu_tee_rejects_invalid_client_capacity(tmp_path, num_gpus):
    project = _coco_project(tmp_path)
    project.get_clients()[0].set_prop(PropKey.CAPACITY, {PropKey.NUM_GPUS: num_gpus})

    with pytest.raises(ValueError, match="capacity.num_of_gpus"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))


def test_cpu_only_tee_rejects_gpu_client_capacity(tmp_path):
    project = _coco_project(tmp_path)
    participant_config = yaml.safe_load((tmp_path / "cc_site.yml").read_text())
    participant_config["gpu_tee"] = "none"
    _write(tmp_path / "cc_site.yml", participant_config)
    project.get_clients()[0].set_prop(PropKey.CAPACITY, {PropKey.NUM_GPUS: 1})

    with pytest.raises(ValueError, match="zero or omitted when gpu_tee is none"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))


def test_cc_builder_reserves_logical_server_identity(tmp_path):
    project = _azure_project(tmp_path)
    project.add_client("server", "example", {})

    with pytest.raises(ValueError, match="reserve the client name 'server'"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))


def test_empty_class_allow_list_adds_no_classes(tmp_path):
    config = {
        "schema_version": 1,
        "cc_deployment_mode": "azure_cc",
        "cpu_tee": "amd_sev_snp",
        "gpu_tee": "none",
        "attestation": {"service": "azure_maa"},
        "class_allow_list": [],
        "workload": {"source": {"type": "external"}},
        "azure_cc": AZURE_CVM_SETTINGS,
    }
    project = _azure_project(tmp_path, participant=config)
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    resources = _resources(ctx, project.get_server())
    builder = CCBuilder()
    builder.initialize(project, ctx)
    builder.build(project, ctx)
    assert json.loads(resources.read_text())["class_allow_list"] == []


def test_all_supplied_project_mode_blocks_are_validated(tmp_path):
    project_config = {
        "schema_version": 1,
        "attestation_services": {
            "azure_maa": {
                "type": "azure_maa",
                "endpoint": "https://sharedeus2.eus2.attest.azure.net",
                "token_expiration_seconds": 100,
                "check_frequency_seconds": 60,
            }
        },
        "build_tools": {"coco": {"build_command": "missing"}},
    }
    project = _azure_project(tmp_path, project_config=project_config)
    with pytest.raises(ValueError, match="build_tools.coco.build_command"):
        CCBuilder().initialize(project, ProvisionContext(str(tmp_path / "workspace"), project))


def test_bare_metal_and_coco_share_one_trustee_service(tmp_path):
    # This isolates dispatch validation; VaultAdapter itself has dedicated
    # image/archive integration tests.
    with patch("nvflare.lighter.cc_provision.impl.bare_metal_cvm.BareMetalCVMDeployment.bind"):
        builder_dir = tmp_path / "builder"
        builder_dir.mkdir()
        (builder_dir / "cvmctl").write_text("#!/bin/sh\n")
        (builder_dir / "cvmctl").chmod(0o700)
        for name in ("ca.pem", "admin.jwt", "approval.pub", "registry-ca.pem", "username", "password"):
            (tmp_path / name).write_text("fixture")
        public = ec.generate_private_key(ec.SECP256R1()).public_key()
        (tmp_path / "as.pem").write_bytes(
            public.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        )
        (tmp_path / "archive.tar").write_text("fixture")
        context = tmp_path / "site"
        context.mkdir()
        (context / "Dockerfile").write_text("FROM scratch\n")
        (tmp_path / "platform.env").write_text("# fixture\n")
        command = tmp_path / "build"
        command.write_text("#!/bin/sh\n")
        command.chmod(0o700)
        project_config = {
            "schema_version": 1,
            "attestation_services": {
                "trustee": {
                    "type": "trustee",
                    "kbs_endpoint": "https://trustee.example.com:8443",
                    "ca_cert_file": "ca.pem",
                    "admin_token_file": "admin.jwt",
                    "attestation_token_endpoint": "http://127.0.0.1:8006/aa/token",
                    "attestation_signing_public_key_file": "as.pem",
                    "token_expiration_seconds": 300,
                    "check_frequency_seconds": 120,
                    "registration_token_timeout_seconds": 300,
                    "refresh_token_timeout_seconds": 30,
                    "get_token_request_timeout_seconds": 45,
                }
            },
            "container_registries": {
                "workloads": {
                    "endpoint": "registry.example.com:5000",
                    "ca_cert_file": "registry-ca.pem",
                    "publisher_username_file": "username",
                    "publisher_password_file": "password",
                }
            },
            "approval": {"public_key_files": ["approval.pub"]},
            "build_tools": {
                "bare_metal_cvm": {"cvm_builder_dir": "builder"},
                "coco": {"build_command": "build"},
            },
        }
        _write(tmp_path / "cc_project.yml", project_config)
        common = {
            "schema_version": 1,
            "cpu_tee": "amd_sev_snp",
            "gpu_tee": "none",
            "attestation": {"service": "trustee"},
        }
        _write(
            tmp_path / "cc_server.yml",
            {
                **common,
                "cc_deployment_mode": "bare_metal_cvm",
                "workload": {"source": {"type": "docker_archive", "path": "archive.tar"}},
                "bare_metal_cvm": {
                    "cvm_image": "oci://registry.example.com/cvm@sha256:" + "a" * 64,
                    "storage": {},
                    "network": {},
                },
            },
        )
        _write(
            tmp_path / "cc_client.yml",
            {
                **common,
                "cc_deployment_mode": "coco",
                "workload": {"source": {"type": "docker_build", "context": "site", "dockerfile": "Dockerfile"}},
                "coco": {
                    "release_name": "site-v1",
                    "registry": "workloads",
                    "registry_repository": "workloads/site",
                    "platform_config_file": "platform.env",
                },
            },
        )
        project_dict = {
            "api_version": 3,
            "name": "mixed",
            "cc_project_config": "cc_project.yml",
            "participants": [
                {"type": "server", "name": "server.example.com", "org": "example", "cc_config": "cc_server.yml"},
                {"type": "client", "name": "site-1", "org": "example", "cc_config": "cc_client.yml"},
            ],
            "packager": {"path": CC_PACKAGER_PATH},
        }
        project = prepare_project(project_dict, project_file=tmp_path / "project.yml")
        ctx = ProvisionContext(str(tmp_path / "workspace"), project)
        builder = CCBuilder()
        builder.initialize(project, ctx)
        assert {plan.mode for plan in builder.plans.values()} == {
            CCDeploymentMode.BARE_METAL_CVM,
            CCDeploymentMode.COCO,
        }
        assert {plan.attestation_service.name for plan in builder.plans.values()} == {"trustee"}


def test_config_loaders_expose_declaring_paths(tmp_path):
    project = _azure_project(tmp_path)
    project_config = load_project_config(tmp_path / "cc_project.yml")
    normalized = load_participant_config(tmp_path / "cc_server.yml", project_config)
    assert project.get_server().get_prop(PropKey.CC_CONFIG) == "cc_server.yml"
    assert project_config["_config_path"] == tmp_path / "cc_project.yml"
    assert normalized["config_path"] == tmp_path / "cc_server.yml"


@pytest.mark.parametrize("alias,canonical", [("tdx", CPUTEE.INTEL_TDX), ("snp", CPUTEE.AMD_SEV_SNP)])
def test_participant_cpu_tee_upgrade_alias_is_normalized(tmp_path, alias, canonical):
    _coco_project(tmp_path)
    participant_path = tmp_path / "cc_site.yml"
    participant = yaml.safe_load(participant_path.read_text())
    participant["cpu_tee"] = alias
    participant["gpu_tee"] = "none"
    _write(participant_path, participant)

    project_config = load_project_config(tmp_path / "cc_project.yml")
    normalized = load_participant_config(participant_path, project_config)

    assert normalized["cpu_tee"] is canonical


def test_coco_does_not_require_admin_token_with_unused_cvm_tools_or_service(tmp_path):
    _coco_project(tmp_path)
    config_path = tmp_path / "cc_project.yml"
    config = yaml.safe_load(config_path.read_text())
    del config["attestation_services"]["trustee"]["admin_token_file"]
    config["attestation_services"]["unused"] = dict(config["attestation_services"]["trustee"])
    builder = tmp_path / "cvm-builder"
    builder.mkdir()
    (builder / "cvmctl").write_text("#!/bin/sh\n")
    (builder / "cvmctl").chmod(0o700)
    config["build_tools"]["bare_metal_cvm"] = {"cvm_builder_dir": str(builder)}
    _write(config_path, config)
    (tmp_path / "admin.jwt").unlink()

    project_config = load_project_config(config_path)
    normalized = load_participant_config(tmp_path / "cc_site.yml", project_config)

    assert normalized["mode"] is CCDeploymentMode.COCO
    assert "admin_token_file" not in normalized["attestation_service"].values


def test_bare_metal_requires_admin_token_for_selected_service(tmp_path):
    _coco_project(tmp_path)
    config_path = tmp_path / "cc_project.yml"
    config = yaml.safe_load(config_path.read_text())
    config["attestation_services"]["selected"] = dict(config["attestation_services"]["trustee"])
    del config["attestation_services"]["selected"]["admin_token_file"]
    _write(config_path, config)
    participant_path = tmp_path / "cc_site.yml"
    participant = yaml.safe_load(participant_path.read_text())
    participant["cc_deployment_mode"] = "bare_metal_cvm"
    participant["attestation"]["service"] = "selected"
    _write(participant_path, participant)

    project_config = load_project_config(config_path)
    with pytest.raises(ValueError, match=r"bare_metal_cvm requires attestation_services.selected.admin_token_file"):
        load_participant_config(participant_path, project_config)


def test_optional_admin_token_still_requires_existing_file(tmp_path):
    _coco_project(tmp_path)
    (tmp_path / "admin.jwt").unlink()
    with pytest.raises(ValueError, match=r"attestation_services.trustee.admin_token_file.*existing file"):
        load_project_config(tmp_path / "cc_project.yml")


def test_project_config_warns_before_parseable_admin_token_expiry(tmp_path):
    payload = base64.urlsafe_b64encode(json.dumps({"exp": 1060}).encode()).rstrip(b"=").decode()
    token = tmp_path / "admin.jwt"
    token.write_text(f"header.{payload}.signature")
    with pytest.warns(RuntimeWarning, match="expires within"):
        _warn_jwt_expiry(token, 120, now=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_jwt_expiry(token, 120, now=1000)
        _warn_jwt_expiry(token, 30, now=1000)


def test_project_config_rejects_expired_admin_token(tmp_path):
    payload = base64.urlsafe_b64encode(json.dumps({"exp": 999}).encode()).rstrip(b"=").decode()
    token = tmp_path / "admin.jwt"
    token.write_text(f"header.{payload}.signature")
    with pytest.raises(ValueError, match="has expired"):
        _warn_jwt_expiry(token, 120, now=1000)


@pytest.mark.parametrize("value", [-1, 1.5, "604800", True])
def test_project_config_rejects_invalid_expiry_warning_window(tmp_path, value):
    _coco_project(tmp_path)
    path = tmp_path / "cc_project.yml"
    config = yaml.safe_load(path.read_text())
    config["attestation_services"]["trustee"]["expiry_warning_seconds"] = value
    _write(path, config)
    with pytest.raises(ValueError, match="expiry_warning_seconds"):
        load_project_config(path)


def test_project_config_retains_home_expanded_security_paths(tmp_path, monkeypatch):
    _coco_project(tmp_path)
    home = tmp_path / "home"
    credentials = home / "credentials"
    credentials.mkdir(parents=True)
    for name in ("ca.pem", "admin.jwt", "as.pem", "registry-ca.pem", "username", "password"):
        shutil.copyfile(tmp_path / name, credentials / name)
    (credentials / "approval.pub").write_text("approval")
    config_path = tmp_path / "cc_project.yml"
    config = yaml.safe_load(config_path.read_text())
    service = config["attestation_services"]["trustee"]
    for field, name in (
        ("ca_cert_file", "ca.pem"),
        ("admin_token_file", "admin.jwt"),
        ("attestation_signing_public_key_file", "as.pem"),
    ):
        service[field] = f"~/credentials/{name}"
    registry = config["container_registries"]["workloads"]
    for field, name in (
        ("ca_cert_file", "registry-ca.pem"),
        ("publisher_username_file", "username"),
        ("publisher_password_file", "password"),
    ):
        registry[field] = f"~/credentials/{name}"
    config["approval"] = {"public_key_files": ["~/credentials/approval.pub"]}
    _write(config_path, config)
    monkeypatch.setenv("HOME", str(home))

    project_config = load_project_config(config_path)
    service = project_config["attestation_services"]["trustee"]
    assert service["ca_cert_file"] == str(credentials / "ca.pem")
    assert service["admin_token_file"] == str(credentials / "admin.jwt")
    assert service["expiry_warning_seconds"] == 7 * 86400
    assert service["attestation_signing_public_key_file"] == str(credentials / "as.pem")
    assert project_config["approval"]["public_key_files"] == [str(credentials / "approval.pub")]
    assert project_config["container_registries"]["workloads"]["ca_cert_file"] == str(credentials / "registry-ca.pem")

    normalized = load_participant_config(tmp_path / "cc_site.yml", project_config)
    plan = SimpleNamespace(
        attestation_service=normalized["attestation_service"],
        internal={"project_name": "home-paths", "site_name": "site-1", "workload_constraints": {}},
    )
    coco_args = CoCoDeployment.authorizer(plan, issuer=False)["args"]
    bare_metal_args = BareMetalCVMDeployment.authorizer(plan, issuer=True)["args"]
    assert CoCoDeployment.authorizer(plan, issuer=False) == BareMetalCVMDeployment.authorizer(plan, issuer=False)
    assert "BEGIN PUBLIC KEY" in coco_args["trustee_public_key"]
    assert bare_metal_args["kbs_ca"] == "fixture"


def test_bare_metal_adapter_uses_content_addressed_project_config(tmp_path):
    project = prepare_project(
        {
            "api_version": 3,
            "name": "bare",
            "participants": [{"type": "server", "name": "server.example.com", "org": "example"}],
        },
        project_file=tmp_path / "project.yml",
    )
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    for name in ("ca.pem", "admin.jwt", "approval.pub"):
        (tmp_path / name).write_text("fixture")
    project_config = {
        "_config_path": tmp_path / "cc_project.yml",
        "approval": {"public_key_files": [str(tmp_path / "approval.pub")]},
        "build_tools": {"bare_metal_cvm": {"cvm_builder_dir": "builder"}},
    }
    mode = {
        "cvm_image": "oci://registry.example/cvm@sha256:" + "a" * 64,
        "storage": {
            "vault_size_gib": 8,
            "applog_size_gib": 1,
            "user_config_size_gib": 1,
            "user_data_size_gib": 1,
        },
        "network": {
            "allowed_in_ports": [],
            "allowed_out_ports": [],
            "allowed_in_cidrs": [],
            "allowed_out_cidrs": [],
        },
    }
    deployment = BareMetalCVMDeployment()
    paths = []
    with patch("nvflare.lighter.cc_provision.impl.bare_metal_cvm.VaultAdapter") as adapter:
        for endpoint in ("https://trustee-one.example:8443", "https://trustee-two.example:8443"):
            plan = SimpleNamespace(
                participant_name="server.example.com",
                config_path=tmp_path / "cc_server.yml",
                attestation_service=SimpleNamespace(
                    config_path=tmp_path / "cc_project.yml",
                    values={
                        "kbs_endpoint": endpoint,
                        "ca_cert_file": str(tmp_path / "ca.pem"),
                        "admin_token_file": str(tmp_path / "admin.jwt"),
                        "expiry_warning_seconds": 604800,
                        "token_expiration_seconds": 100,
                    },
                ),
                mode_config=mode,
                workload_source=SimpleNamespace(values={"path": tmp_path / "application.tar"}),
                cpu_tee=CPUTEE.AMD_SEV_SNP,
                gpu_tee=GPUTEE.NONE,
            )
            deployment.bind(plan, project_config, project, ctx)
            paths.append(Path(adapter.call_args.args[0]["project_config"]))

    assert paths[0] != paths[1]
    assert "trustee-one.example" in paths[0].read_text()
    assert "trustee-two.example" in paths[1].read_text()
    assert all(path.stat().st_mode & 0o077 == 0 for path in paths)
    # The adapter is patched above; validate the generated file with the real project-config check.
    real_adapter = SimpleNamespace(_path=lambda value: Path(value))
    for path in paths:
        assert yaml.safe_load(path.read_text())["trustee"]["expiry_warning_seconds"] == 604800
        assert VaultAdapter._project_config(real_adapter, str(path)) == path.resolve()
    settings = adapter.call_args.args[0]
    assert settings["attestation_credentials"] is True
    assert settings["max_token_age_seconds"] == 100
    assert settings["host_bin"] is False
    assert settings["tee_device"] is False


@pytest.mark.parametrize(
    "gpu_tee,maximum_token_age,minimum_token_age",
    [(GPUTEE.NONE, 76, 90), (GPUTEE.NVIDIA_CC, 256, 270)],
)
def test_bare_metal_rejects_maximum_age_without_delivery_headroom(
    tmp_path, gpu_tee, maximum_token_age, minimum_token_age
):
    project = prepare_project(
        {
            "api_version": 3,
            "name": "bare",
            "participants": [{"type": "server", "name": "server.example.com", "org": "example"}],
        },
        project_file=tmp_path / "project.yml",
    )
    ctx = ProvisionContext(str(tmp_path / "workspace"), project)
    for name in ("ca.pem", "admin.jwt", "approval.pub"):
        (tmp_path / name).write_text("fixture")
    plan = SimpleNamespace(
        participant_name="server.example.com",
        config_path=tmp_path / "cc_site.yml",
        attestation_service=SimpleNamespace(
            values={
                "kbs_endpoint": "https://trustee.example:8443",
                "ca_cert_file": "ca.pem",
                "admin_token_file": "admin.jwt",
                "expiry_warning_seconds": 604800,
                "token_expiration_seconds": maximum_token_age,
            }
        ),
        mode_config={
            "cvm_image": "oci://registry.example/cvm@sha256:" + "a" * 64,
            "storage": {
                "vault_size_gib": 8,
                "applog_size_gib": 1,
                "user_config_size_gib": 1,
                "user_data_size_gib": 1,
            },
            "network": {
                "allowed_in_ports": [],
                "allowed_out_ports": [],
                "allowed_in_cidrs": [],
                "allowed_out_cidrs": [],
            },
        },
        workload_source=SimpleNamespace(values={"path": tmp_path / "application.tar"}),
        cpu_tee=CPUTEE.INTEL_TDX,
        gpu_tee=gpu_tee,
    )
    project_config = {
        "_config_path": tmp_path / "cc_project.yml",
        "approval": {"public_key_files": ["approval.pub"]},
        "build_tools": {"bare_metal_cvm": {"cvm_builder_dir": "builder"}},
    }
    with pytest.raises(ValueError, match=f"must be at least {minimum_token_age} seconds"):
        BareMetalCVMDeployment().bind(plan, project_config, project, ctx)


def test_bare_metal_deployment_returns_common_artifact_result(tmp_path):
    deployment = BareMetalCVMDeployment()
    external = tmp_path / "external-output"
    external.mkdir()
    archive = external / "delivery.oci.tar"
    archive.write_bytes(b"reviewed CVM delivery")
    archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    adapter = SimpleNamespace(
        build=lambda ctx, source_dirs: [
            {
                "artifacts": [
                    {
                        "path": str(archive),
                        "archive_sha256": archive_sha256,
                        "platform": "intel_tdx",
                        "manifest_digest": "sha256:" + "b" * 64,
                        "cvm_build_id": "reviewed-build",
                        "resource": "keys/reviewed-build/vault-key",
                    }
                ]
            }
        ]
    )
    deployment.adapters["server.example.com"] = adapter
    plan = SimpleNamespace(
        participant_name="server.example.com",
        mode=CCDeploymentMode.BARE_METAL_CVM,
        cpu_tee=CPUTEE.INTEL_TDX,
        gpu_tee=GPUTEE.NONE,
        attestation_service=SimpleNamespace(name="trustee"),
    )

    result = deployment.package(plan, tmp_path / "private-kit", tmp_path / "public", {})

    assert result.mode is CCDeploymentMode.BARE_METAL_CVM
    assert result.artifacts[0].path == "delivery.oci.tar"
    assert (tmp_path / "public/delivery.oci.tar").read_bytes() == archive.read_bytes()
    assert result.artifacts[0].sha256 == archive_sha256
    assert result.artifacts[0].metadata["manifest_digest"] == "sha256:" + "b" * 64


def test_azure_end_to_end_provisioning_emits_common_manifest(tmp_path):
    project = _azure_project(tmp_path)
    provisioner = Provisioner(
        str(tmp_path / "output"),
        [WorkspaceBuilder(), StaticFileBuilder(), CertBuilder(), CCBuilder(), SignatureBuilder()],
        CCPackager(),
    )

    ctx = provisioner.provision(project)

    assert ctx[CtxKey.PROVISION_SUCCESS] is True
    output = Path(ctx[CtxKey.CURRENT_PROD_DIR])
    kit = output / "server.example.com"
    assert verify_folder_signature(
        str(kit), str(kit / "startup/rootCA.pem"), single_signer=True, signature_file=ProvFileName.SIGNATURE_JSON
    )
    manifest = json.loads((output / "cc_manifests/server.example.com.json").read_text())
    assert manifest["schema"] == "nvflare-cc-delivery/v1"
    assert manifest["cc_deployment_mode"] == "azure_cc"
    assert manifest["artifacts"][0]["type"] == "azure_startup_kit"
    assert not (output / ProvFileName.START_ALL_SH).exists()
    assert (Path(ctx.get_state_dir()) / "cc-private" / output.name / "server.example.com/startup-kit").is_dir()


def test_common_packager_hides_unsigned_kit_before_validation_failure(tmp_path):
    project = _azure_project(tmp_path)
    provisioner = Provisioner(
        str(tmp_path / "output"),
        [WorkspaceBuilder(), StaticFileBuilder(), CertBuilder(), CCBuilder()],
        CCPackager(),
    )

    with pytest.raises(ValueError, match="Invalid signed startup kit"):
        provisioner.provision(project)

    output = tmp_path / "output/unified/prod_00"
    private_kit = tmp_path / "output/unified/state/cc-private/prod_00/server.example.com/startup-kit"
    assert output.is_dir()
    assert not (output / "server.example.com").exists()
    assert (private_kit / "startup/server.key").is_file()


def test_common_packager_atomically_hides_all_kits_when_one_is_missing(tmp_path):
    output = tmp_path / "prod_00"
    remaining_kit = output / "site-2/startup"
    remaining_kit.mkdir(parents=True)
    (remaining_kit / "client.key").write_text("private")
    state = tmp_path / "state"
    state.mkdir()
    values = {CtxKey.CC_DEPLOYMENT_PLANS: {"site-1": object(), "site-2": object()}}
    ctx = Mock()
    ctx.get.side_effect = values.get
    ctx.get_result_location.return_value = str(output)
    ctx.get_state_dir.return_value = str(state)

    with pytest.raises(FileNotFoundError):
        CCPackager().package(Mock(), ctx)

    private = state / "cc-private/prod_00"
    assert output.is_dir()
    assert not list(output.rglob("*.key"))
    assert (private / "finalized-release/site-2/startup/client.key").read_text() == "private"
    ctx.error.assert_called_once_with(f"CC private staging failed; recovery inputs retained at {private}")


def test_common_packager_retains_private_stage_when_prod_number_is_reused(tmp_path):
    project = _azure_project(tmp_path)
    root = tmp_path / "output/unified"
    private = root / "state/cc-private/prod_00"
    retained = []
    for attempt in range(3):
        if attempt:
            shutil.rmtree(root / "prod_00")
        provisioner = Provisioner(
            str(tmp_path / "output"),
            [WorkspaceBuilder(), StaticFileBuilder(), CertBuilder(), CCBuilder(), SignatureBuilder()],
            CCPackager(),
        )
        ctx = provisioner.provision(project)
        assert ctx[CtxKey.PROVISION_SUCCESS] is True
        archives = sorted(private.parent.glob("prod_00.superseded-*"))
        assert len(archives) == attempt
        for archive in archives:
            previous = archive / "prod_00"
            index = int((previous / "retained-marker.txt").read_text())
            assert {p.relative_to(previous): p.read_bytes() for p in previous.rglob("*") if p.is_file()} == retained[
                index
            ]
        (private / "retained-marker.txt").write_text(str(attempt))
        retained.append({p.relative_to(private): p.read_bytes() for p in private.rglob("*") if p.is_file()})


@pytest.mark.parametrize(
    "allow_log_streaming,project_default,expected_streaming",
    [(True, False, True), (False, True, False), (None, False, False), (None, None, True)],
)
def test_coco_end_to_end_provisioning_uses_declared_source_registry_and_common_manifest(
    tmp_path, allow_log_streaming, project_default, expected_streaming
):
    from tests.unit_test.lighter.cc_provision.impl.test_coco import coco_pod

    project = _coco_project(tmp_path)
    if project_default is not None:
        project.set_prop(PropKey.ALLOW_LOG_STREAMING, project_default)
    project.get_clients()[0].set_prop(PropKey.ALLOW_LOG_STREAMING, allow_log_streaming)

    def runner(command, **kwargs):
        request = json.loads(Path(command[1]).read_text())
        workload = dict(
            shlex.split(line)[0].split("=", 1) for line in Path(request["workload_env"]).read_text().splitlines()
        )
        assert workload["REGISTRY_ENDPOINT"] == "registry.example.com:5000"
        assert workload["KBS_URL"] == "https://trustee.example.com:8443"
        assert Path(workload["KBS_CA_FILE"]).read_text() == "fixture"
        policy_script = (
            Path(__file__).resolve().parents[5] / "examples/devops/coco/admin/30-generate-pod-and-policies.sh"
        )
        assert 'TRUSTEE_CERT="$(<"${KBS_CA_FILE}")"' in policy_script.read_text()
        assert Path(workload["BUILD_CONTEXT"]).joinpath(".nvflare-kit/signature.json").is_file()
        image = "registry.example.com:5000/workloads/site@sha256:" + "a" * 64
        pod = Path(request["result_file"]).with_name("pod.yaml")
        pod.write_text(yaml.safe_dump(coco_pod("kata-qemu-nvidia-gpu-snp", "nvidia", image)))
        Path(request["result_file"]).write_text(
            json.dumps(
                {
                    "schema": "nvflare-coco-build-result/v1",
                    "release_name": "site-v1",
                    "pod_yaml": str(pod),
                }
            )
        )

    provisioner = Provisioner(
        str(tmp_path / "output"),
        [WorkspaceBuilder(), StaticFileBuilder(), CertBuilder(), CCBuilder(), SignatureBuilder()],
        CCPackager(),
    )
    with patch("nvflare.lighter.cc_provision.impl.cc_packager.subprocess.run", side_effect=runner):
        ctx = provisioner.provision(project)

    assert ctx[CtxKey.PROVISION_SUCCESS] is True, ctx.get_errors()
    output = Path(ctx[CtxKey.CURRENT_PROD_DIR])
    assert [path.name for path in (output / "site-1").iterdir()] == ["site-v1-pod.yaml"]
    manifest = json.loads((output / "cc_manifests/site-1.json").read_text())
    assert manifest["cc_deployment_mode"] == "coco"
    assert manifest["artifacts"][0]["image"].endswith("@sha256:" + "a" * 64)
    private_kit = Path(ctx.get_state_dir()) / "cc-private" / output.name / "site-1/startup-kit"
    assert private_kit.is_dir()
    resources = json.loads((private_kit / "local" / ProvFileName.RESOURCES_JSON_DEFAULT).read_text())
    resource_manager = next(component for component in resources["components"] if component["id"] == "resource_manager")
    assert resource_manager["args"]["num_of_gpus"] == 1
    assert resources["allow_log_streaming"] is expected_streaming
    streamers = [component for component in resources["components"] if component["path"].endswith(".SiteLogStreamer")]
    assert {component["args"].get("log_file_name", "log.txt") for component in streamers} == {
        "log.txt",
        "error_log.txt",
    }
    assert (private_kit / "startup/sub_start.sh").read_text().startswith("#!/usr/bin/env bash\nexec >/dev/null 2>&1\n")
    assert verify_folder_signature(
        str(private_kit),
        str(private_kit / "startup/rootCA.pem"),
        single_signer=True,
        signature_file=ProvFileName.SIGNATURE_JSON,
    )
