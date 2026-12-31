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

"""Exercise NVFlare's packaging hooks with real setuptools wheel builds."""

import json
import os
import runpy
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from tests.process_test_utils import run_owned_process

ROOT_DIR = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("editable", [True, False])
def test_wheel_build_preserves_source_without_versioneer_compatibility_warning(tmp_path, editable):
    source = tmp_path / "source"
    source.mkdir()
    for filename in ("setup.py", "setup.cfg", "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE", "versioneer.py"):
        shutil.copy2(ROOT_DIR / filename, source / filename)
    package = source / "nvflare"
    package.mkdir()
    (package / "__init__.py").write_text("")
    # A source distribution embeds its resolved version, so no Git process is needed.
    short_version = runpy.run_path(str(ROOT_DIR / "versioneer.py"))["SHORT_VERSION_PY"]
    (package / "_version.py").write_text(short_version % json.dumps({"version": "2.10.0", "error": None}))
    original = (package / "_version.py").read_bytes()
    destination = tmp_path / "wheels"
    destination.mkdir()
    environment = os.environ.copy()
    environment["NVFL_BASE_VERSION"] = "2.10.0"
    hook = "build_editable" if editable else "build_wheel"

    result = run_owned_process(
        [sys.executable, "-c", f"from setuptools.build_meta import {hook}; {hook}({str(destination)!r})"],
        cwd=source,
        env=environment,
        timeout=120,
    )

    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "FileNotFoundError" not in output, output
    assert "Customization incompatible with editable install" not in output, output
    assert (package / "_version.py").read_bytes() == original
    wheels = list(destination.glob("*.whl"))
    assert len(wheels) == 1, output
    with ZipFile(wheels[0]) as wheel:
        if editable:
            assert any(name.endswith(".pth") for name in wheel.namelist())
            assert "nvflare/_version.py" not in wheel.namelist()
        else:
            version_module = wheel.read("nvflare/_version.py").decode()
            namespace = {}
            exec(version_module, namespace)
            assert namespace["get_versions"]()["error"] is None
            assert namespace["get_versions"]()["version"] == "2.10.0"
            assert "version_json" in version_module
