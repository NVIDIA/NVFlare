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

import importlib.util
from pathlib import Path

import pytest
from setuptools import Distribution

ROOT_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture
def versioneer_build(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("nvflare_versioneer_for_test", ROOT_DIR / "versioneer.py")
    versioneer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(versioneer)
    versions = {"version": "2.10.0", "error": None}
    # Version discovery can launch Git; keep these tests focused on build behavior.
    monkeypatch.setattr(versioneer, "get_versions", lambda: versions)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "setup.py").write_text("")
    (tmp_path / "setup.cfg").write_text(
        "[versioneer]\nVCS = git\nstyle = pep440\n"
        "versionfile_source = nvflare/_version.py\nversionfile_build = nvflare/_version.py\n"
    )
    package = tmp_path / "nvflare"
    package.mkdir()
    (package / "__init__.py").write_text("")
    source_version = package / "_version.py"
    source_version.write_text("# Source version discovery must be preserved.\n")
    distribution = Distribution({"packages": ["nvflare"]})
    distribution.script_name = "setup.py"
    command = versioneer.get_cmdclass()["build_py"](distribution)
    command.ensure_finalized()
    command.build_lib = str(tmp_path / "build")
    return command, source_version


@pytest.mark.parametrize("editable", [True, False])
def test_build_py_preserves_source_and_only_generates_version_for_regular_build(versioneer_build, editable):
    command, source_version = versioneer_build
    original = source_version.read_bytes()
    command.editable_mode = editable

    command.run()

    assert source_version.read_bytes() == original
    built_version = Path(command.build_lib) / "nvflare" / "_version.py"
    if editable:
        assert not built_version.exists()
    else:
        namespace = {}
        exec(built_version.read_text(), namespace)
        assert namespace["get_versions"]()["version"] == "2.10.0"
