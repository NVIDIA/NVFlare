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

import datetime
import importlib.util
import os
from tempfile import TemporaryDirectory

from setuptools import find_namespace_packages, find_packages, setup
from setuptools.command.bdist_wheel import bdist_wheel

ROOT_DIR = os.path.abspath(os.path.dirname(__file__)) if "__file__" in globals() else os.getcwd()


def load_local_versioneer():
    versioneer_path = os.path.join(ROOT_DIR, "versioneer.py")
    spec = importlib.util.spec_from_file_location("nvflare_local_versioneer", versioneer_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load versioneer from {versioneer_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


versioneer = load_local_versioneer()

# read the contents of your README file

versions = versioneer.get_versions()
if versions["error"]:
    base_version = os.environ.get("NVFL_BASE_VERSION")
    if not base_version:
        raise RuntimeError(
            "Versioneer could not determine the NVFlare package version. "
            "Build from a source tree with Git or embedded Versioneer metadata, "
            "or set NVFL_BASE_VERSION explicitly."
        )
    date_suffix = datetime.date.today().strftime("%y%m%d")
    version = f"{base_version}.dev{date_suffix}"
else:
    version = versions["version"]


def package_files(
    root,
    starting,
):
    paths = []
    for path, directories, filenames in os.walk(os.path.join(root, starting)):
        rel_dir = os.path.relpath(path, root)
        for filename in filenames:
            paths.append(os.path.join(rel_dir, filename))
    return paths


extra_files = package_files(root="nvflare/dashboard/application", starting="static")
deploy_templates = package_files(root="nvflare/tool/deploy", starting="templates")


class IsolatedWheel(bdist_wheel):
    """Stage wheels in a fresh directory so files from older builds cannot enter the archive."""

    def run(self):
        with TemporaryDirectory() as staging:
            # setuptools copies all of build/lib, even files removed from the current manifest.
            if not self.skip_build:
                self.reinitialize_command("build", reinit_subcommands=True).build_base = staging
            if not self.keep_temp:
                self.bdist_dir = os.path.join(staging, "wheel")
            super().run()


cmdclass = versioneer.get_cmdclass()
cmdclass["bdist_wheel"] = IsolatedWheel

# These resource trees are importable namespace packages, even without __init__.py.
resource_roots = (
    "nvflare.dashboard.application.static",
    "nvflare.lighter.cc.image_builder.config",
    "nvflare.lighter.cc.image_builder.images",
    "nvflare.lighter.cc.image_builder.initramfs",
    "nvflare.lighter.cc.image_builder.services",
    "nvflare.lighter.cc.image_builder.templates",
    "nvflare.lighter.cc.image_builder.trustee",
    "nvflare.tool.deploy.templates",
)
operator_roots = tuple(
    prefix + "." + name
    for prefix in ("nvflare.lighter.cc.image_builder", "nvflare.lighter.cc.image_builder.*")
    for name in ("credentials", "inputs", "scratch", "target", "base_images", "binaries")
)
excluded_packages = ["tests", "tests.*", "dev_tools", "dev_tools.*", "*.__pycache__", "*.__pycache__.*"] + [
    pattern for root in operator_roots for pattern in (root, root + ".*")
]
resource_packages = find_namespace_packages(
    where=".",
    include=[pattern for root in resource_roots for pattern in (root, root + ".*")],
    exclude=excluded_packages,
)


setup(
    name="nvflare",
    version=version,
    cmdclass=cmdclass,
    packages=sorted(set(find_packages(where=".", exclude=excluded_packages)) | set(resource_packages)),
    package_data={
        "": ["*.yml", "*.yaml", "*.tpl", "*.html", "*.js", "poc.zip", "*.config"],
        "nvflare.dashboard.application": extra_files,
        "nvflare.tool.deploy": deploy_templates,
        "nvflare.app_opt.fdn.catalog": ["odcs-json-schema-v3.2.0.json"],
        "nvflare.tool.examples": ["catalog.json"],
        "nvflare.tool.recipe": ["recipe_catalog.json"],
    },
    include_package_data=True,
)
