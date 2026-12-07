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
import tempfile
from types import SimpleNamespace

import pytest

from nvflare.apis import workspace as workspace_module
from nvflare.apis.fl_constant import WorkspaceConstants
from nvflare.apis.workspace import Workspace
from nvflare.private.json_configer import JsonConfigurator


class TestWorkspace:
    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("for_job", [False, True])
    @pytest.mark.parametrize("presence", range(16))
    def test_extra_resource_merge_is_independent_of_glob_order(self, tmp_path, monkeypatch, reverse, for_job, presence):
        ws = self._make_workspace(str(tmp_path))
        (tmp_path / "startup" / "fed_server.json").write_text("{}")
        (tmp_path / "local" / "resources.json.default").write_text("{}")
        matches = {}
        expected = []
        role_pattern = (
            WorkspaceConstants.JOB_RESOURCE_FILE_NAME_PATTERN
            if for_job
            else WorkspaceConstants.PARENT_RESOURCE_FILE_NAME_PATTERN
        )
        other_pattern = (
            WorkspaceConstants.PARENT_RESOURCE_FILE_NAME_PATTERN
            if for_job
            else WorkspaceConstants.JOB_RESOURCE_FILE_NAME_PATTERN
        )
        for directory_index, directory in enumerate(["startup", "local"]):
            for pattern_index, pattern in enumerate([WorkspaceConstants.RESOURCE_FILE_NAME_PATTERN, role_pattern]):
                rank = directory_index * 2 + pattern_index
                files = []
                if presence & (1 << rank):
                    for name in ["alpha", "zeta"]:
                        path = tmp_path / directory / pattern.replace("*", name)
                        marker = directory + "-" + str(pattern_index) + "-" + name
                        path.write_text(json.dumps({"marker": marker}))
                        files.append(str(path))
                        expected.append(marker)
                matches[str(tmp_path / directory / pattern)] = list(reversed(files)) if reverse else files
            other = tmp_path / directory / other_pattern.replace("*", "wrong-role")
            other.write_text('{"marker": "wrong-role"}')
            matches[str(tmp_path / directory / other_pattern)] = [str(other)]
        monkeypatch.setattr(workspace_module, "glob", SimpleNamespace(glob=lambda pattern: matches.get(pattern, [])))
        files = ws.get_config_files_for_startup(is_server=True, for_job=for_job)
        config = JsonConfigurator(config_file_name=files, base_pkgs=["nvflare"], module_names=["apis"])
        assert config.config_data.get("marker") == (expected[0] if expected else None)

    @staticmethod
    def _make_workspace(root_dir: str):
        os.makedirs(os.path.join(root_dir, "startup"), exist_ok=True)
        os.makedirs(os.path.join(root_dir, "local"), exist_ok=True)
        return Workspace(root_dir)

    @pytest.mark.parametrize(
        "root_vars, expected",
        [
            (("r", "l", "a"), ("r", "l", "a")),
            (("r", "l", None), ("r", "l", "l")),
            (("r", None, None), ("r", "r", "r")),
            (("r", None, "a"), ("r", "a", "a")),
            ((None, "l", "a"), (None, "l", "a")),
            ((None, "l", None), (None, "l", "l")),
            ((None, None, None), (None, None, None)),
        ],
    )
    def test_init(self, root_vars, expected):
        # we have to create real dirs since Workspace checks existence of the specified roots
        r, l, a = root_vars
        var_dict = {
            WorkspaceConstants.ENV_VAR_RESULT_ROOT: r,
            WorkspaceConstants.ENV_VAR_LOG_ROOT: l,
            WorkspaceConstants.ENV_VAR_AUDIT_ROOT: a,
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            for n, v in var_dict.items():
                if v:
                    os.environ[n] = os.path.join(tmp_dir, v)
                else:
                    os.environ.pop(n, None)

            root_dir = os.path.join(tmp_dir, "config")
            os.makedirs(root_dir, exist_ok=True)
            os.makedirs(os.path.join(root_dir, "startup"), exist_ok=True)
            os.makedirs(os.path.join(root_dir, "local"), exist_ok=True)

            ws = Workspace(root_dir)
            result = (
                os.path.relpath(ws.result_root, tmp_dir) if ws.result_root else None,
                os.path.relpath(ws.log_root, tmp_dir) if ws.log_root else None,
                os.path.relpath(ws.audit_root, tmp_dir) if ws.audit_root else None,
            )

            # clean up env vars after testing
            for n in var_dict.keys():
                os.environ.pop(n, None)

            assert result == expected

    def test_study_registry_path_defaults_to_root_when_absent(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ws = self._make_workspace(tmp_dir)
            expected = os.path.join(tmp_dir, WorkspaceConstants.STUDY_REGISTRY_CONFIG)
            assert ws.get_study_registry_file_path() == expected

    def test_study_registry_path_falls_back_to_site_config_seed(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ws = self._make_workspace(tmp_dir)
            seed = os.path.join(tmp_dir, "local", WorkspaceConstants.STUDY_REGISTRY_CONFIG)
            with open(seed, "wt") as f:
                f.write("{}")
            assert ws.get_study_registry_file_path() == seed

    def test_study_registry_path_prefers_root_copy_over_seed(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            ws = self._make_workspace(tmp_dir)
            seed = os.path.join(tmp_dir, "local", WorkspaceConstants.STUDY_REGISTRY_CONFIG)
            root_copy = os.path.join(tmp_dir, WorkspaceConstants.STUDY_REGISTRY_CONFIG)
            for path in (seed, root_copy):
                with open(path, "wt") as f:
                    f.write("{}")
            assert ws.get_study_registry_file_path() == root_copy

    @pytest.mark.parametrize(
        "job_id",
        [
            "../outside",
            "good/../../outside",
            "/tmp/outside",
            "bad\\id",
            "",
            None,
        ],
    )
    def test_get_run_dir_rejects_unsafe_job_id(self, job_id):
        with tempfile.TemporaryDirectory() as tmp_dir:
            root_dir = os.path.join(tmp_dir, "config")
            ws = self._make_workspace(root_dir)

            with pytest.raises(ValueError):
                ws.get_run_dir(job_id)

            assert not os.path.exists(os.path.join(tmp_dir, "outside"))
