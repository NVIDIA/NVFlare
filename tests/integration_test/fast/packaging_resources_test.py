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

"""Build a real wheel and retain representative nested resources without metadata warnings."""

import json
import os
import runpy
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

from tests.process_test_utils import run_owned_process

ROOT = Path(__file__).resolve().parents[3]
RESOURCES = (
    "nvflare/dashboard/application/static/nvflare-dashboard/index.html",
    "nvflare/lighter/cc/image_builder/config/gpu_policy.json",
    "nvflare/lighter/cc/image_builder/initramfs/hooks/cvm_verity",
    "nvflare/tool/deploy/templates/helm/server/deployment.yaml",
)


def test_wheel_retains_resource_bytes_without_package_or_license_warnings(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("setup.py", "setup.cfg", "pyproject.toml", "MANIFEST.in", "README.md", "LICENSE", "versioneer.py"):
        shutil.copy2(ROOT / name, source / name)
    for name in (*RESOURCES, "nvflare/__init__.py", "nvflight/__init__.py"):
        relative = Path(name)
        (source / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, source / relative)
        for parent in relative.parents:
            if (ROOT / parent / "__init__.py").is_file():
                (source / parent).mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / parent / "__init__.py", source / parent / "__init__.py")
    template = runpy.run_path(str(ROOT / "versioneer.py"))["SHORT_VERSION_PY"]
    (source / "nvflare/_version.py").write_text(template % json.dumps({"version": "2.10.0", "error": None}))
    destination = tmp_path / "wheels"
    destination.mkdir()
    result = run_owned_process(
        [sys.executable, "-c", f"from setuptools.build_meta import build_wheel; build_wheel({str(destination)!r})"],
        cwd=source,
        env=os.environ.copy(),
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "is absent from the `packages` configuration" not in output, output
    assert "License classifiers are deprecated" not in output, output
    wheels = list(destination.glob("*.whl"))
    assert len(wheels) == 1, output
    with ZipFile(wheels[0]) as wheel:
        for name in RESOURCES:
            assert wheel.read(name) == (ROOT / name).read_bytes()
        assert "nvflight/__init__.py" in wheel.namelist()
        metadata = wheel.read(next(name for name in wheel.namelist() if name.endswith(".dist-info/METADATA"))).decode()
        assert "License-Expression: Apache-2.0" in metadata
