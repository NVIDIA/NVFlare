# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import os
from typing import Any, Dict, Optional, Type

from nvflare.app_opt.confidential_computing.cc_manager import CC_ISSUER_ID, TOKEN_EXPIRATION
from nvflare.lighter import utils
from nvflare.lighter.constants import PropKey, ProvFileName, TemplateSectionKey
from nvflare.lighter.ctx import ProvisionContext
from nvflare.lighter.entity import Participant, Project
from nvflare.lighter.spec import Builder

from ..cc_constants import CC_AUTHORIZERS_KEY, CCConfigKey, CCConfigValue, CCIssuerConfig, CCManagerArgs
from .azure import AzureSimpleBuilder
from .onprem_cvm import OnPremCVMBuilder

AZURE_CVM_AUTHORIZER_PATH = "nvflare.app_opt.confidential_computing.az_cvm_authorizer.AZCVMAuthorizer"

# Built-in verifier namespaces can be checked without loading site-only
# libraries or configuration files into the provisioning environment.
_BUILTIN_VERIFIER_NAMESPACES = {
    "nvflare.app_opt.confidential_computing.aci_authorizer.ACIAuthorizer": "x-az-aci",
    "nvflare.app_opt.confidential_computing.gpu_authorizer.GPUAuthorizer": "x-nv-gpu",
    "nvflare.app_opt.confidential_computing.mock_authorizer.MockAuthorizer": "x-mock",
    "nvflare.app_opt.confidential_computing.snp_authorizer.SNPAuthorizer": "x-snp",
    "nvflare.app_opt.confidential_computing.tdx_authorizer.TDXAuthorizer": "x-tdx",
}

CC_MGR_PATH = "nvflare.app_opt.confidential_computing.cc_manager.CCManager"


# (deploy_env, CPU_CC_MECHANISM, GPU_CC_MECHANISM)
VALID_COMPUTE_ENVS = [
    CCConfigValue.ONPREM_CVM,
    CCConfigValue.AZURE_CONFIDENTIAL_CONTAINER,
    CCConfigValue.AZURE_CVM,
    CCConfigValue.MOCK,
]


BUILDER_CLASSES = {
    CCConfigValue.ONPREM_CVM: OnPremCVMBuilder,
    CCConfigValue.AZURE_CVM: AzureSimpleBuilder,
    CCConfigValue.AZURE_CONFIDENTIAL_CONTAINER: AzureSimpleBuilder,
    CCConfigValue.MOCK: OnPremCVMBuilder,
}


class CCBuilder(Builder):
    """Builder that coordinates different CC implementations (AzureCVM, OnPremCVM, etc.).

    Each CC implementation builder handles all participants that use its implementation.
    This builder also sets up the CCManager component for each participant.
    """

    def __init__(
        self,
        cc_mgr_id="cc_manager",
    ):
        self.project_name: Optional[str] = None
        self.project: Optional[Project] = None
        self.cc_config: Optional[Dict[str, Any]] = None
        # CC Manager specific
        self._cc_mgr_id = cc_mgr_id
        self._cc_enabled_sites = []
        # Map of compute environment to its builder class
        self._cc_builders: Dict[str, Type[Builder]] = {}

    def _load_and_validate_cc_config(self, config_path):
        """Load CC configuration from YAML file."""
        if not isinstance(config_path, str):
            raise TypeError(f"cc_config must be a YAML file path but got {type(config_path)}")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"CC config file not found: {config_path}")
        cc_config = utils.load_yaml(config_path)
        compute_env = cc_config.get(CCConfigKey.COMPUTE_ENV)

        if compute_env not in VALID_COMPUTE_ENVS:
            raise ValueError(f"Invalid compute environment: {compute_env}")
        return cc_config

    def _enable_participant_for_cc(self, participant, cc_config, ctx):
        self._cc_enabled_sites.append(participant)
        participant.set_prop(PropKey.CC_ENABLED, True)
        participant.set_prop(PropKey.CC_CONFIG_DICT, cc_config)
        participant.set_prop(PropKey.AUTHZ_SECTION_KEY, TemplateSectionKey.CC_AUTHZ)
        cc_issuers = cc_config.get(CCConfigKey.CC_ISSUERS, [])
        participant.set_prop(PropKey.CC_ISSUERS, cc_issuers)
        # Add cc_issuers to ctx for cc manager
        authorizers = ctx.get(CC_AUTHORIZERS_KEY, [])
        for issuer in cc_issuers:
            authorizers.append(
                {
                    "id": issuer.get(CCIssuerConfig.ID),
                    "path": issuer.get(CCIssuerConfig.PATH),
                    "args": issuer.get(CCIssuerConfig.ARGS, {}),
                    CCIssuerConfig.NAMESPACE: issuer.get(CCIssuerConfig.NAMESPACE),
                }
            )
        ctx[CC_AUTHORIZERS_KEY] = authorizers

    def _create_builder_for_env(self, cc_config):
        compute_env = cc_config.get(CCConfigKey.COMPUTE_ENV)
        if compute_env not in self._cc_builders:
            if compute_env not in BUILDER_CLASSES:
                raise ValueError(f"Unsupported compute environment: {compute_env}")
            builder_class = BUILDER_CLASSES[compute_env]
            builder = builder_class()
            self._cc_builders[compute_env] = builder

    def initialize(self, project: Project, ctx: ProvisionContext):
        """Initialize all CC builders needed for the project."""
        self.project_name = project.name
        self.project = project
        for participant in project.get_all_participants():
            config_path = participant.get_prop(PropKey.CC_CONFIG)
            if config_path:
                try:
                    cc_config = self._load_and_validate_cc_config(config_path)
                    self._enable_participant_for_cc(participant, cc_config, ctx)
                    self._create_builder_for_env(cc_config)
                except Exception as e:
                    print(f"CC is not enabled for {participant.name}: {e}")

        configured = {}
        for authorizer in ctx.get(CC_AUTHORIZERS_KEY, []):
            issuer_id = authorizer["id"]
            existing = configured.setdefault(issuer_id, authorizer)
            if existing != authorizer and AZURE_CVM_AUTHORIZER_PATH in (existing["path"], authorizer["path"]):
                raise ValueError(f"Conflicting Azure CVM verifier configuration for issuer {issuer_id}")

        azure_namespaces = {}
        for issuer_id, authorizer in configured.items():
            if authorizer["path"] != AZURE_CVM_AUTHORIZER_PATH:
                continue

            from nvflare.app_opt.confidential_computing.az_cvm_authorizer import (
                AZ_CVM_NAMESPACE,
                validate_expected_host_data,
            )

            args = authorizer["args"]
            validate_expected_host_data(args.get("expected_host_data"))
            namespace = args.get("namespace", AZ_CVM_NAMESPACE)
            if not isinstance(namespace, str) or not namespace:
                raise ValueError("Azure CVM verifier namespace must be a non-empty string")
            if namespace in azure_namespaces:
                existing_id = azure_namespaces[namespace]
                raise ValueError(
                    f"Duplicate Azure CVM verifier namespace {namespace!r} for issuers {existing_id!r} and {issuer_id!r}"
                )
            azure_namespaces[namespace] = issuer_id

        if azure_namespaces:
            for issuer_id, authorizer in configured.items():
                path = authorizer["path"]
                if path == AZURE_CVM_AUTHORIZER_PATH:
                    continue
                namespace = _BUILTIN_VERIFIER_NAMESPACES.get(path)
                if namespace is None:
                    # Custom site components can declare their namespace without
                    # loading site-local files or running constructors here.
                    namespace = authorizer.get(CCIssuerConfig.NAMESPACE)
                if namespace is None:
                    continue  # runtime still validates undeclared namespaces
                if not isinstance(namespace, str) or not namespace:
                    raise ValueError(f"Verifier {issuer_id!r} namespace must be a non-empty string")
                if namespace in azure_namespaces:
                    azure_id = azure_namespaces[namespace]
                    raise ValueError(
                        f"Duplicate Azure CVM verifier namespace {namespace!r} for issuers {azure_id!r} and {issuer_id!r}"
                    )

        # Initialize each builder type once
        for builder in self._cc_builders.values():
            builder.initialize(project, ctx)

    def _build_cc_manager_component(self, participant: Participant, ctx: ProvisionContext):
        """Build CCManager component for a participant."""
        cc_mgr_args = {CCManagerArgs.CC_ISSUERS_CONF: [], CCManagerArgs.CC_VERIFIER_IDS: []}
        cc_enabled = participant.get_prop(PropKey.CC_ENABLED, False)
        if not cc_enabled:
            return

        cc_config = participant.get_prop(PropKey.CC_CONFIG_DICT, {})
        if cc_config == {}:
            return

        cc_issuers = participant.get_prop(PropKey.CC_ISSUERS, [])
        for issuer in cc_issuers:
            cc_mgr_args[CCManagerArgs.CC_ISSUERS_CONF].append(
                {
                    CC_ISSUER_ID: issuer.get(CCIssuerConfig.ID),
                    TOKEN_EXPIRATION: issuer.get(CCIssuerConfig.TOKEN_EXPIRATION),
                }
            )

        all_cc_authorizers = ctx.get(CC_AUTHORIZERS_KEY, [])
        cc_verifier_ids = set([])
        for authorizer in all_cc_authorizers:
            attestation_config = cc_config.get(CCConfigKey.CC_ATTESTATION_CONFIG)
            if attestation_config:
                cc_mgr_args[CCManagerArgs.VERIFY_FREQUENCY] = attestation_config.get("check_frequency", 600)

            cc_verifier_ids.add(authorizer.get(CCIssuerConfig.ID))

        # TODO our fl_ctx.get_identity_name always return "server"
        # check nvflare/private/fed/app/deployer/server_deployer.py
        # and nvflare/app_opt/confidential_computing/cc_manager.py
        cc_mgr_args[CCManagerArgs.CC_ENABLED_SITES] = [
            e.name if e.type != "server" else "server" for e in self._cc_enabled_sites
        ]
        cc_mgr_args[CCManagerArgs.CC_VERIFIER_IDS] = list(cc_verifier_ids)
        required_site_verifier_ids = {}
        for peer in self._cc_enabled_sites:
            azure_issuer_ids = [
                issuer[CCIssuerConfig.ID]
                for issuer in peer.get_prop(PropKey.CC_ISSUERS, [])
                if issuer.get(CCIssuerConfig.PATH) == AZURE_CVM_AUTHORIZER_PATH
            ]
            if azure_issuer_ids:
                site_name = "server" if peer.type == "server" else peer.name
                required_site_verifier_ids[site_name] = azure_issuer_ids
        if required_site_verifier_ids:
            cc_mgr_args["required_site_verifier_ids"] = required_site_verifier_ids

        component = {
            "id": self._cc_mgr_id,
            "path": CC_MGR_PATH,
            "args": cc_mgr_args,
        }

        dest_dir = ctx.get_local_dir(participant)
        resources_file = os.path.join(dest_dir, f"{self._cc_mgr_id}__p_resources.json")
        utils.add_component_to_resources(resources_file, component)

    def _extend_class_allow_list(self, participant: Participant, ctx: ProvisionContext):
        cc_config = participant.get_prop(PropKey.CC_CONFIG_DICT, {})
        class_allow_list = cc_config.get(CCConfigKey.CLASS_ALLOW_LIST)
        if not class_allow_list:
            return

        if not isinstance(class_allow_list, list):
            raise ValueError(
                f"{CCConfigKey.CLASS_ALLOW_LIST} in cc_config for {participant.name} must be list "
                f"but got {type(class_allow_list)}"
            )

        for class_path in class_allow_list:
            if not isinstance(class_path, str) or not class_path:
                raise ValueError(
                    f"{CCConfigKey.CLASS_ALLOW_LIST} in cc_config for {participant.name} "
                    "must contain non-empty strings"
                )

        resources_file = os.path.join(ctx.get_local_dir(participant), ProvFileName.RESOURCES_JSON_DEFAULT)
        if not os.path.exists(resources_file):
            raise RuntimeError(
                "CCBuilder requires StaticFileBuilder to run before it so "
                f"{resources_file} exists before class_allow_list is extended."
            )

        with open(resources_file, "r") as f:
            resources = json.load(f)

        configured_allow_list = resources.get(CCConfigKey.CLASS_ALLOW_LIST, [])
        if not isinstance(configured_allow_list, list):
            raise RuntimeError(f"{resources_file} contains non-list {CCConfigKey.CLASS_ALLOW_LIST}")

        for class_path in class_allow_list:
            if class_path not in configured_allow_list:
                configured_allow_list.append(class_path)

        resources[CCConfigKey.CLASS_ALLOW_LIST] = configured_allow_list
        utils.write(resources_file, json.dumps(resources, indent=2), "t")

    def build(self, project: Project, ctx: ProvisionContext):
        """Build CC configuration for all participants."""
        # Build CC implementation for each participant
        for builder in self._cc_builders.values():
            builder.build(project, ctx)

        for participant in self._cc_enabled_sites:
            self._extend_class_allow_list(participant, ctx)

        # Build CCManager for each participant
        server = project.get_server()
        if server:
            self._build_cc_manager_component(server, ctx)

        for client in project.get_clients():
            self._build_cc_manager_component(client, ctx)

    def finalize(self, project: Project, ctx: ProvisionContext):
        """Finalize all CC builders."""
        for builder in self._cc_builders.values():
            builder.finalize(project, ctx)
