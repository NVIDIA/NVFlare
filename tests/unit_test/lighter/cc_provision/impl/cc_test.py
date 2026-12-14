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

import pytest

from nvflare.lighter.cc_provision.cc_constants import CC_AUTHORIZERS_KEY
from nvflare.lighter.cc_provision.impl.cc import AZURE_CVM_AUTHORIZER_PATH, CCBuilder
from nvflare.lighter.ctx import ProvisionContext
from nvflare.lighter.entity import Project


def _initialize_builder(tmp_path, issuer_args, other_verifiers=()):
    project = Project("test_project", "Azure CVM provisioning test")
    project.set_server("server", "org", {})
    ctx = ProvisionContext(str(tmp_path), project)
    ctx[CC_AUTHORIZERS_KEY] = [
        {"id": issuer_id, "path": AZURE_CVM_AUTHORIZER_PATH, "args": args} for issuer_id, args in issuer_args
    ] + list(other_verifiers)
    CCBuilder().initialize(project, ctx)


@pytest.mark.parametrize("args", [{}, {"expected_host_data": "with spaces"}])
def test_azure_provisioning_requires_valid_host_data(tmp_path, args):
    with pytest.raises(ValueError, match="expected_host_data"):
        _initialize_builder(tmp_path, [("azure", args)])


def test_azure_provisioning_rejects_shared_effective_namespace(tmp_path):
    args = {"expected_host_data": "approved-reference"}
    with pytest.raises(ValueError, match="Duplicate Azure CVM verifier namespace"):
        _initialize_builder(tmp_path, [("first", args), ("second", args)])


def test_azure_provisioning_allows_shared_issuer_and_distinct_namespaces(tmp_path):
    args = {"expected_host_data": "approved-reference"}
    _initialize_builder(tmp_path, [("first", args), ("first", args), ("second", {**args, "namespace": "secondary"})])


def test_azure_cvm_namespace_cannot_match_aci_namespace(tmp_path):
    aci = {
        "id": "aci",
        "path": "nvflare.app_opt.confidential_computing.aci_authorizer.ACIAuthorizer",
        "args": {},
    }
    args = {"expected_host_data": "approved-reference", "namespace": "x-az-aci"}
    with pytest.raises(ValueError, match="Duplicate Azure CVM verifier namespace"):
        _initialize_builder(tmp_path, [("cvm", args)], [aci])


@pytest.mark.parametrize("namespace", [None, "custom-verifier", "x-az-cvm"])
def test_azure_provisioning_uses_custom_namespace_metadata_without_loading_verifier(tmp_path, namespace):
    verifier = {"id": "custom", "path": "site_only.verifier.CustomVerifier", "args": {"policy_path": "/site/policy"}}
    if namespace is not None:
        verifier["namespace"] = namespace
    args = {"expected_host_data": "approved-reference"}
    if namespace == "x-az-cvm":
        with pytest.raises(ValueError, match="Duplicate Azure CVM verifier namespace"):
            _initialize_builder(tmp_path, [("cvm", args)], [verifier])
    else:
        _initialize_builder(tmp_path, [("cvm", args)], [verifier])
