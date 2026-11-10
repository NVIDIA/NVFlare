# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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
import re
from pathlib import Path

import numpy as np
import pytest

from nvflare.apis.dxo import DXO, DataKind, from_shareable
from nvflare.apis.filter import ContentBlockedException
from nvflare.apis.fl_constant import FilterKey, FLContextKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.utils.task_utils import apply_filters
from nvflare.apis.workspace import Workspace
from nvflare.app_common.default_component_policy import DEFAULT_CLASS_ALLOW_LIST
from nvflare.lighter.constants import CtxKey
from nvflare.lighter.ctx import ProvisionContext
from nvflare.lighter.entity import Participant, Project
from nvflare.lighter.impl.static_file import StaticFileBuilder, _modify_fed_admin_config
from nvflare.private.fed.app.fl_conf import create_privacy_manager
from nvflare.private.privacy_manager import Scope


class _FakeCtx:
    def __init__(self, project, root_dir):
        self._project = project
        self._root_dir = root_dir
        self.calls = []

    def get_project(self):
        return self._project

    def get(self, key):
        return {
            CtxKey.ADMIN_PORT: 8002,
            CtxKey.FED_LEARN_PORT: 8003,
        }.get(key)

    def get_kit_dir(self, entity):
        return self._root_dir / entity.name / "startup"

    def get_local_dir(self, entity):
        return self._root_dir / entity.name / "local"

    def get_ws_dir(self, entity):
        return self._root_dir / entity.name

    def build_from_template(
        self, dest_dir, temp_section, file_name, replacement=None, mode="t", exe=False, content_modify_cb=None, **kwargs
    ):
        self.calls.append((str(dest_dir), file_name))


def _repo_root():
    return Path(__file__).resolve().parents[3]


def _load_master_template():
    import yaml

    template_path = _repo_root() / "nvflare" / "lighter" / "templates" / "master_template.yml"
    assert template_path.exists()
    with open(template_path, "r") as f:
        return yaml.safe_load(f)


def _extract_class_allow_list(resource_template):
    """Extract the class_allow_list JSON array verbatim.

    Parses the embedded JSON array so trailing-dot package prefixes (which
    the previous regex-based extractor silently dropped) are included.
    """
    resource_template = resource_template.replace(
        "{~~class_allow_list~~}", json.dumps(DEFAULT_CLASS_ALLOW_LIST, indent=2)
    )
    list_pos = resource_template.index('"class_allow_list"')
    start = resource_template.index("[", list_pos)
    depth = 0
    end = None
    for i in range(start, len(resource_template)):
        if resource_template[i] == "[":
            depth += 1
        elif resource_template[i] == "]":
            depth -= 1
            if depth == 0:
                end = i
                break
    return json.loads(resource_template[start : end + 1])


class TestStaticFileBuilder:
    @pytest.mark.parametrize(
        "scheme",
        [("grpc"), ("http"), ("tcp")],
    )
    def test_scheme(self, scheme):
        builder = StaticFileBuilder(scheme=scheme)
        assert builder.scheme == scheme

    def test_admin_cert_provider_config_omits_static_client_cert_material(self):
        config = _modify_fed_admin_config(
            json.dumps(
                {
                    "admin": {
                        "username": "admin@example.com",
                        "client_key": "client.key",
                        "client_cert": "client.crt",
                        "ca_cert": "rootCA.pem",
                    }
                }
            ),
            admin_cert_provider={
                "provider": "step_ca",
                "renewal_window": 60,
                "provider_config": {
                    "ca_url": "https://step-ca.example.com",
                    "provisioner": "nvflare-admin-oidc",
                },
            },
        )

        admin = json.loads(config)["admin"]
        assert "client_key" not in admin
        assert "client_cert" not in admin
        assert admin["username"] == ""
        assert admin["uid_source"] == "cert"
        assert admin["ca_cert"] == "rootCA.pem"
        assert admin["admin_cert_provider"] == {
            "provider": "step_ca",
            "renewal_window": 60,
            "provider_config": {
                "ca_url": "https://step-ca.example.com",
                "provisioner": "nvflare-admin-oidc",
            },
        }

    def test_build_server_emits_study_registry_when_studies_exist(self, tmp_path):
        server = Participant(type="server", name="server1", org="org")
        project = Project(
            name="proj",
            description="desc",
            participants=[server],
            props={
                "api_version": 4,
                "studies": {
                    "study_a": {
                        "site_orgs": {"org": ["client1"]},
                        "admins": ["admin1@org.com"],
                    }
                },
            },
        )
        ctx = _FakeCtx(project=project, root_dir=tmp_path)

        builder = StaticFileBuilder()
        builder._build_server(project.get_server(), ctx)

        registry_path = tmp_path / server.name / "local" / "study_registry.json"
        assert registry_path.exists()
        assert json.loads(registry_path.read_text()) == {
            "format_version": "1.0",
            "studies": project.get_prop("studies"),
        }

    def test_build_server_does_not_emit_study_registry_without_studies(self, tmp_path):
        server = Participant(type="server", name="server1", org="org")
        project = Project(
            name="proj",
            description="desc",
            participants=[server],
            props={
                "api_version": 4,
            },
        )
        ctx = _FakeCtx(project=project, root_dir=tmp_path)

        builder = StaticFileBuilder()
        builder._build_server(project.get_server(), ctx)

        registry_path = tmp_path / server.name / "local" / "study_registry.json"
        assert not registry_path.exists()

    def test_build_renders_shared_default_component_policy(self, tmp_path):
        server = Participant(type="server", name="server", org="org")
        client = Participant(type="client", name="site-1", org="org")
        project = Project(
            name="proj",
            description="desc",
            participants=[server, client],
            props={"api_version": 4},
        )
        ctx = ProvisionContext(str(tmp_path), project)
        ctx.load_templates("master_template.yml")
        for participant in (server, client):
            Path(ctx.get_kit_dir(participant)).mkdir(parents=True)
            Path(ctx.get_local_dir(participant)).mkdir(parents=True)

        StaticFileBuilder().build(project, ctx)

        for participant in (server, client):
            resources_file = Path(ctx.get_local_dir(participant)) / "resources.json.default"
            resources = json.loads(resources_file.read_text())
            assert resources["class_allow_list"] == list(DEFAULT_CLASS_ALLOW_LIST)
            assert {
                "nvflare.app_common.fdn.catalog.server.controller.CatalogController",
                "nvflare.app_common.fdn.catalog.site.executor.CatalogExecutor",
                "nvflare.app_common.fdn.catalog.simulation.SimulationCatalogExecutor",
            } <= set(resources["class_allow_list"])

    @pytest.mark.parametrize("require_signed_jobs", [None, True, False])
    def test_build_configures_require_signed_jobs_for_server_and_client(self, tmp_path, require_signed_jobs):
        server = Participant(type="server", name="server", org="org")
        client = Participant(type="client", name="site-1", org="org")
        project = Project(
            name="proj",
            description="desc",
            participants=[server, client],
            props={"api_version": 4},
        )
        ctx = ProvisionContext(str(tmp_path), project)
        ctx.load_templates("master_template.yml")
        for participant in (server, client):
            Path(ctx.get_kit_dir(participant)).mkdir(parents=True)
            Path(ctx.get_local_dir(participant)).mkdir(parents=True)

        StaticFileBuilder(require_signed_jobs=require_signed_jobs).build(project, ctx)

        for participant, config_name in ((server, "fed_server.json"), (client, "fed_client.json")):
            config_path = Path(ctx.get_kit_dir(participant)) / config_name
            config = json.loads(config_path.read_text())
            if require_signed_jobs is None:
                assert "require_signed_jobs" not in config
            else:
                assert config["require_signed_jobs"] is require_signed_jobs

    def test_require_signed_jobs_builder_arg_must_be_boolean(self):
        with pytest.raises(ValueError, match="require_signed_jobs must be a boolean"):
            StaticFileBuilder(require_signed_jobs="false")

    @pytest.mark.parametrize(
        ("template_section", "config_name"),
        [("fed_server", "fed_server.json"), ("fed_client", "fed_client.json")],
    )
    def test_explicit_policy_rejects_legacy_custom_template(self, tmp_path, template_section, config_name):
        server = Participant(type="server", name="server", org="org")
        client = Participant(type="client", name="site-1", org="org")
        project = Project(
            name="proj",
            description="desc",
            participants=[server, client],
            props={"api_version": 4},
        )
        ctx = ProvisionContext(str(tmp_path), project)
        ctx.load_templates("master_template.yml")
        ctx[CtxKey.TEMPLATE][template_section] = ctx[CtxKey.TEMPLATE][template_section].replace(
            "{~~require_signed_jobs_config~~}", ""
        )
        for participant in (server, client):
            Path(ctx.get_kit_dir(participant)).mkdir(parents=True)
            Path(ctx.get_local_dir(participant)).mkdir(parents=True)

        with pytest.raises(ValueError, match=rf"{config_name} did not render require_signed_jobs=False"):
            StaticFileBuilder(require_signed_jobs=False).build(project, ctx)

    def test_auth_identity_config_omits_default_identity_fields(self):
        builder = StaticFileBuilder()

        assert builder._build_auth_identity_config(auth_identity="site-1", default_identity="site-1") == ""

    def test_auth_identity_config_emits_custom_identity_fields_as_valid_json(self):
        builder = StaticFileBuilder()

        fragment = builder._build_auth_identity_config(
            auth_identity="custom-site-cn",
            default_identity="site-1",
            auth_identity_map={"site-2": "custom-site-2-cn"},
            indent=6,
        )
        config_text = "\n".join(
            [
                "{",
                '  "client": {',
                '      "connection_security": "mtls"' + fragment,
                "  }",
                "}",
            ]
        )
        config = json.loads(config_text)

        assert config["client"]["auth_identity"] == "custom-site-cn"
        assert config["client"]["auth_identity_map"] == {"site-2": "custom-site-2-cn"}

    def test_sample_privacy_excludes_batchnorm_counters_before_filtering(self, tmp_path):
        (tmp_path / "startup").mkdir()
        (tmp_path / "local").mkdir()
        (tmp_path / "local" / "privacy.json").write_text(_load_master_template()["sample_privacy"])
        manager = create_privacy_manager(Workspace(str(tmp_path)), names_only=False)
        ctx = FLContext()
        ctx.set_prop(FLContextKey.SCOPE_OBJECT, manager.get_scope("public"), private=True, sticky=False)

        def filter_result(data):
            update = DXO(DataKind.WEIGHTS, data).to_shareable()
            return from_shareable(
                apply_filters(Scope.TASK_RESULT_FILTERS_NAME, update, ctx, {}, "train", FilterKey.OUT)
            )

        result = filter_result(
            {
                "num_batches_tracked": np.array(7),
                "layer.bn.num_batches_tracked": np.array(8),
                "weight": np.array([0.001, -0.01, 0.2]),
            }
        )
        assert set(result.data) == {"weight"}
        np.testing.assert_allclose(result.data["weight"], [0.0, -0.01, 0.02])
        with pytest.raises(ContentBlockedException, match=r"flag.*local/privacy\.json"):
            filter_result({"weight": np.array([1.0]), "flag": np.array(True)})

    def test_master_template_moves_user_config_runtime_workspace(self):
        """CC startup kits live in plaintext /user_config, so runtime artifacts must not default there."""
        template = _load_master_template()

        sub_start = template["sub_start_sh"]
        stop_fl = template["stop_fl_sh"]
        copy_cmd = 'cp -a "$SOURCE_WORKSPACE" "$KIT_WORKSPACE"'
        verify_cmd = 'verify_startup_kits -f "$KIT_WORKSPACE" -c "$KIT_WORKSPACE/startup/rootCA.pem"'

        assert 'SOURCE_WORKSPACE" == "/user_config"' in sub_start
        assert 'SOURCE_WORKSPACE" == /user_config/*' in sub_start
        assert 'SOURCE_WORKSPACE" == "/user_config"' in stop_fl
        assert 'SOURCE_WORKSPACE" == /user_config/*' in stop_fl
        assert 'WORKSPACE="/vault/workspace"' in sub_start
        assert 'WORKSPACE="/vault/workspace/$(basename "$SOURCE_WORKSPACE")"' in sub_start
        assert 'WORKSPACE="/vault/workspace"' in stop_fl
        assert 'WORKSPACE="/vault/workspace/$(basename "$SOURCE_WORKSPACE")"' in stop_fl
        assert 'KIT_WORKSPACE="$WORKSPACE/kit"' in sub_start
        assert copy_cmd in sub_start
        assert 'rm -rf "$KIT_WORKSPACE"' in sub_start
        assert 'rm -rf "$WORKSPACE"' not in sub_start
        assert 'ln -s "$KIT_WORKSPACE/startup" "$WORKSPACE/startup"' in sub_start
        assert 'ln -s "$KIT_WORKSPACE/local" "$WORKSPACE/local"' in sub_start
        assert '-m "$WORKSPACE"' in sub_start
        assert verify_cmd in sub_start
        assert sub_start.index(copy_cmd) < sub_start.index(verify_cmd)
        assert sub_start.index(verify_cmd) < sub_start.index('mkdir -p "$WORKSPACE/transfer"')
        assert 'touch "$WORKSPACE/shutdown.fl"' in stop_fl

    def test_master_template_sub_start_tracks_python_pid(self):
        """The watchdog must record and reap the FL Python process, not a Bash wrapper."""
        sub_start = _load_master_template()["sub_start_sh"]

        python_launcher = sub_start.split("start_python() {\n", 1)[1].split("\n}", 1)[0]
        assert "local -a args=(-u -m nvflare.private.fed.app." in python_launcher
        assert 'exec python3 "${args[@]}"' in python_launcher
        assert re.search(r"(?m)^( +)start_python 2>&3 3>&- &\n\1pid=\$!$", sub_start)
        assert re.search(r"(?m)^( +)start_python 2>&1 &\n\1pid=\$!$", sub_start)
        assert re.search(r"(?m)^( +)start_supervised_python 2>&1 &\n\1pid=\$!$", sub_start)
        supervised_launcher = sub_start.split("start_supervised_python() {\n", 1)[1].split("\n}", 1)[0]
        assert supervised_launcher.endswith("\n  start_python")
        assert 'printf \'%s\\n\' "$pid" > "$WORKSPACE/pid.fl"' in sub_start
        assert "(start_python 2>&1 & echo $! >&3 )" not in sub_start
        assert 'wait "$pid" 2> /dev/null' in sub_start

    def test_master_template_class_allow_list_is_exact(self):
        """The provisioned allow list must match the curated component list exactly."""
        template = _load_master_template()

        expected_paths = list(DEFAULT_CLASS_ALLOW_LIST)
        for resource_key in ("local_client_resources", "local_server_resources"):
            resource_template = template[resource_key]
            assert "{~~class_allow_list~~}" in resource_template
            assert _extract_class_allow_list(resource_template) == expected_paths
            assert '"class_list_enforcement_mode": "enforce"' in resource_template

    def test_master_template_class_allow_list_has_no_package_prefixes(self):
        """Package prefixes (entries ending in '.') broaden authorization to every class under that package.

        Future maintainers who add a broad prefix must enumerate the specific classes instead, or
        explicitly review-and-approve the prefix here. This guard prevents the previously-removed
        ``nvflare.edge.`` style entry from silently coming back via an expected_paths update.
        """
        template = _load_master_template()

        # If a future PR genuinely needs a broad package prefix, add it here with an explanation.
        explicitly_reviewed_package_prefixes: set = set()

        for resource_key in ("local_client_resources", "local_server_resources"):
            extracted = _extract_class_allow_list(template[resource_key])
            package_prefixes = {p for p in extracted if p.endswith(".")}
            unreviewed = package_prefixes - explicitly_reviewed_package_prefixes
            assert not unreviewed, (
                f"unreviewed package prefixes in {resource_key}: {sorted(unreviewed)}. "
                "Package prefixes authorize every class (current and future) under the package, "
                "which broadens the security posture of the allow_list. Either enumerate the "
                "specific classes needed, or add the prefix to "
                "explicitly_reviewed_package_prefixes with an in-test explanation."
            )

    def test_master_template_class_allow_list_excludes_edge_components(self):
        """Provisioned non-BYOC resources must not authorize edge components."""
        template = _load_master_template()

        for resource_key in ("local_client_resources", "local_server_resources"):
            extracted = _extract_class_allow_list(template[resource_key])
            edge_paths = [p for p in extracted if p.startswith("nvflare.edge.")]
            assert not edge_paths, f"edge classes should not be in {resource_key}: {edge_paths}"

    def test_master_template_default_authz_grants_submission_byoc_to_lead_and_project_admin(self):
        """Default authorization grants broad project_admin permissions and lead BYOC submission permission."""
        import yaml

        template = _load_master_template()

        default_authz = yaml.safe_load(template["default_authz"])
        permissions = default_authz["permissions"]

        assert permissions["project_admin"] == "any"
        assert permissions["lead"]["byoc"] == "any"

    def test_master_template_cc_authz_denies_byoc_to_all_roles(self):
        import yaml

        from nvflare.apis.fl_constant import AdminCommandNames
        from nvflare.fuel.sec.authz import AuthzContext, Person
        from nvflare.security.security import FLAuthorizer

        template = _load_master_template()
        policy = yaml.safe_load(template["cc_authz"])
        permissions = policy["permissions"]

        assert permissions["project_admin"]["byoc"] == "none"
        assert permissions["org_admin"]["byoc"] == "none"
        assert permissions["lead"]["byoc"] == "none"

        authorizer = FLAuthorizer(for_org="site_org", policy_config=policy)
        for role in ("project_admin", "org_admin", "lead", "member"):
            authorized, _ = authorizer.authorize(
                AuthzContext(
                    user=Person("user", "user_org", role),
                    submitter=Person("user", "user_org", role),
                    right="byoc",
                )
            )
            assert not authorized

        project_admin = Person("project_admin", "project_org", "project_admin")
        for name, right in vars(AdminCommandNames).items():
            if name.startswith("_") or not isinstance(right, str):
                continue
            authorized, error = authorizer.authorize(
                AuthzContext(
                    user=project_admin,
                    submitter=project_admin,
                    right=right,
                )
            )
            assert authorized, f"project_admin lost the '{right}' right: {error}"

    def test_master_template_allows_non_edge_regression_components(self):
        """Pin the specific paths that regressed in 2.8.0rc4 (PR #4701 fallout).

        Non-BYOC jobs that loaded these built-in classes worked on 2.8.0rc3
        and broke on rc4 because they were missing from the provisioned
        class_allow_list. Edge components are intentionally outside this
        non-BYOC regression set.
        """
        from nvflare.app_common.widgets.component_path_authorizer import ComponentPathAuthorizer

        template = _load_master_template()

        regression_paths = [
            # PR #4701 regression: NPTrainer was omitted from the curated list.
            "nvflare.app_common.np.np_trainer.NPTrainer",
            # PR #4701 regression: ccwf re-export short paths were not matched
            # because the list only stored the full module path. Configs in
            # the wild reference the package-level alias.
            "nvflare.app_common.ccwf.CyclicServerController",
            "nvflare.app_common.ccwf.SwarmClientController",
            "nvflare.app_common.ccwf.CrossSiteEvalServerController",
        ]
        for resource_key in ("local_client_resources", "local_server_resources"):
            allow_list = _extract_class_allow_list(template[resource_key])
            for path in regression_paths:
                assert any(
                    ComponentPathAuthorizer._path_matches_prefix(path, prefix) for prefix in allow_list
                ), f"{path!r} would be rejected by ComponentPathAuthorizer against {resource_key}"

    def test_master_template_class_allow_list_excludes_code_exec_sinks(self):
        """Classes that deserialize or execute file content must never be allow-listed.

        The non-BYOC allow-list only restricts which component classes can be instantiated; it
        does not restrict the files a job ships to a site (a job's ``config/`` folder is deployed
        to the server and every client without BYOC). So any allow-listed class that loads a
        config-controlled file through an unsafe loader (pickle / ``torch.load`` / keras
        ``load_model`` / ``importlib``) is a remote-code-execution sink. The sinks below are
        intentionally OMITTED -- the corresponding ``*_locator`` components are listed instead.
        Do not add these classes (or a package prefix covering them) to ``class_allow_list``.
        """
        from nvflare.app_common.widgets.component_path_authorizer import ComponentPathAuthorizer

        template = _load_master_template()

        forbidden_paths = [
            # ClientAPIExecutor launches a job-controlled command or imports and runs a
            # job-controlled Python script.
            "nvflare.app_common.executors.client_api_executor.ClientAPIExecutor",
            # tf.keras.models.load_model executes code embedded in .keras/.h5/SavedModel files
            # (Lambda layers / custom objects); there is no safe-load flag.
            "nvflare.app_opt.tf.model_persistor.TFModelPersistor",
            # torch.load is pickle-based and runs arbitrary code when load_weights_only=False.
            "nvflare.app_opt.pt.file_model_persistor.PTFileModelPersistor",
            # joblib.load uses pickle and can execute code from a job-controlled model file.
            "nvflare.app_opt.sklearn.joblib_model_param_persistor.JoblibModelParamPersistor",
            # ConfigParser importlib-imports a class path read from a config file (plus
            # sys.path.append) -> arbitrary code import.
            "nvflare.edge.simulation.config.ConfigParser",
        ]

        for resource_key in ("local_client_resources", "local_server_resources"):
            allow_list = _extract_class_allow_list(template[resource_key])
            for forbidden in forbidden_paths:
                # Use the authorizer's own prefix matcher so the guard mirrors production
                # authorization semantics exactly (the private method is used intentionally).
                authorized_by = [
                    entry for entry in allow_list if ComponentPathAuthorizer._path_matches_prefix(forbidden, entry)
                ]
                assert not authorized_by, (
                    f"{forbidden!r} is a file-deserialization / code-execution sink and must not be "
                    f"authorized by {resource_key} (matched by {authorized_by}). Do not add this class, or a "
                    "package prefix covering it, to class_allow_list; list the corresponding *_locator "
                    "component instead."
                )

    @pytest.mark.parametrize(
        "host_name, host_names, valid",
        [
            ("node7.cluster.example.com", ["*.cluster.example.com"], True),
            ("node7.cluster.example.com", "*.cluster.example.com", True),
            ("alias.example.com", ["*.cluster.example.com", "alias.example.com"], True),
            ("server.example.com", ["*.cluster.example.com"], True),  # the default host
            ("node7.other.example.com", ["*.cluster.example.com"], False),
            ("a.b.cluster.example.com", ["*.cluster.example.com"], False),
            ("node7.cluster.example.com", None, False),
        ],
    )
    def test_connect_host_is_validated_against_wildcard_host_names(self, host_name, host_names, valid):
        err = StaticFileBuilder._validate_host_name_against_listener(
            host_name=host_name,
            listener_name="server",
            listener_default_host="server.example.com",
            listener_available_host_names=host_names,
        )
        assert (err == "") is valid
