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
import tarfile
from pathlib import Path
from zipfile import ZipFile

import pytest

from tests.process_test_utils import run_owned_process

ROOT = Path(__file__).resolve().parents[3]
RESOURCES = (
    "nvflare/dashboard/application/static/nvflare-dashboard/index.html",
    "nvflare/lighter/cc/image_builder/config/gpu_policy.json",
    "nvflare/lighter/cc/image_builder/cvm/build/kbs_client_policy_selector.patch",
    "nvflare/lighter/cc/image_builder/initramfs/hooks/cvm_verity",
    "nvflare/tool/deploy/templates/helm/server/deployment.yaml",
)


@pytest.mark.parametrize("archive_type", ["wheel", "sdist"])
def test_distributions_retain_resources_and_exclude_operator_files(tmp_path, archive_type):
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
    private_roots = [
        "nvflare/lighter/cc/image_builder/" + name
        for name in ("credentials", "inputs", "scratch", "target", "base_images", "binaries")
    ]
    private_roots.extend(
        [
            "nvflare/lighter/cc/image_builder/config/credentials",
            "nvflare/lighter/cc/image_builder/initramfs/scratch",
            "nvflare/lighter/cc/image_builder/cvm/scratch",
            "nvflare/lighter/cc/image_builder/cvm/build/inputs",
        ]
    )
    for name in private_roots:
        directory = source / name
        directory.mkdir(parents=True)
        for suffix in ("yaml", "patch", "py"):
            (directory / f"dummy.{suffix}").write_text("# not-a-real-secret\n")
    (source / private_roots[0] / "__init__.py").write_text("")
    destination = tmp_path / "dist"
    destination.mkdir()
    hook = "build_wheel" if archive_type == "wheel" else "build_sdist"
    result = run_owned_process(
        [sys.executable, "-c", f"from setuptools.build_meta import {hook}; {hook}({str(destination)!r})"],
        cwd=source,
        env=os.environ.copy(),
        timeout=120,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "is absent from the `packages` configuration" not in output, output
    assert "License classifiers are deprecated" not in output, output
    archives = list(destination.glob("*.whl" if archive_type == "wheel" else "*.tar.gz"))
    assert len(archives) == 1, output
    if archive_type == "wheel":
        with ZipFile(archives[0]) as archive:
            contents = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
        metadata = contents[next(name for name in contents if name.endswith(".dist-info/METADATA"))]
    else:
        with tarfile.open(archives[0]) as archive:
            contents = {
                member.name.partition("/")[2]: archive.extractfile(member).read()
                for member in archive.getmembers()
                if member.isfile()
            }
        metadata = contents["PKG-INFO"]
    for name in RESOURCES:
        assert contents[name] == (ROOT / name).read_bytes()
    for root in private_roots:
        assert not any(name.startswith(root + "/") for name in contents), sorted(contents)
    assert all(b"not-a-real-secret" not in content for content in contents.values())
    assert "nvflight/__init__.py" in contents
    assert b"License-Expression: Apache-2.0" in metadata
