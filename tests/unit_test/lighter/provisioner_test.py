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

from pathlib import Path

import pytest

from nvflare.lighter import provisioner as provisioner_module
from nvflare.lighter.entity import Project
from nvflare.lighter.impl.workspace import WorkspaceBuilder
from nvflare.lighter.provisioner import Provisioner


def _project(name):
    project = Project(name, "Test project")
    project.set_server("localhost", "test", {})
    return project


@pytest.mark.parametrize("location", ["root", "parent", "absolute", "symlink"])
def test_provisioner_rejects_non_child_workspace_before_initializing_context(tmp_path, monkeypatch, location):
    root = tmp_path / "workspace"
    root.mkdir()
    sibling = tmp_path / "workspace-other"
    sibling.mkdir()
    if location == "symlink":
        name = "project"
        (root / name).symlink_to(sibling, target_is_directory=True)
    else:
        name = {"root": ".", "parent": "..", "absolute": str(sibling)}[location]

    def reject_context(*_args):
        pytest.fail("A workspace outside the root reached the filesystem context")

    monkeypatch.setattr(provisioner_module, "ProvisionContext", reject_context)
    with pytest.raises(ValueError, match="Project workspace must be a subdirectory of the provisioning root"):
        Provisioner(str(root), [WorkspaceBuilder()]).provision(_project(name))


def test_provisioner_creates_workspace_under_resolved_configured_root(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    alias = tmp_path / "root-alias"
    alias.symlink_to(root, target_is_directory=True)

    ctx = Provisioner(str(alias), [WorkspaceBuilder()]).provision(_project("group/demo"))

    workspace = root.resolve() / "group" / "demo"
    assert Path(ctx.get_workspace()) == workspace
    assert Path(ctx.get_result_location()) == workspace / "prod_00"
    assert (workspace / "prod_00" / "localhost" / "startup").is_dir()
