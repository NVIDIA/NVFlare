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
import fnmatch
import importlib.util
import runpy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import setuptools

ROOT_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture
def setup_metadata(monkeypatch):
    """Exercise setup's metadata decisions without launching a build or Git process."""
    versioneer = SimpleNamespace(
        get_versions=lambda: {"version": "0+unknown", "error": "unable to compute version"},
        get_cmdclass=lambda: {},
    )
    monkeypatch.setattr(importlib.util, "spec_from_file_location", Mock())
    monkeypatch.setattr(importlib.util, "module_from_spec", lambda _: versioneer)
    setup = Mock()
    monkeypatch.setattr(setuptools, "setup", setup)
    monkeypatch.setattr(setuptools, "find_packages", lambda **kwargs: ["nvflare"])
    monkeypatch.delenv("NVFL_BASE_VERSION", raising=False)
    monkeypatch.delenv("NVFL_RELEASE", raising=False)
    return versioneer, setup


def test_versioneer_failure_without_base_version_fails_clearly(setup_metadata):
    with pytest.raises(RuntimeError, match="Versioneer could not determine the NVFlare package version") as error:
        runpy.run_path(str(ROOT_DIR / "setup.py"))

    assert "set NVFL_BASE_VERSION explicitly" in str(error.value)


def test_versioneer_failure_uses_configured_base_version_override(setup_metadata, monkeypatch):
    monkeypatch.setenv("NVFL_BASE_VERSION", "3.0.0")
    before = datetime.date.today()
    runpy.run_path(str(ROOT_DIR / "setup.py"))
    after = datetime.date.today()

    expected_versions = {f"3.0.0.dev{date:%y%m%d}" for date in (before, after)}
    metadata = setup_metadata[1].call_args.kwargs
    assert metadata["version"] in expected_versions
    assert metadata["name"] == "nvflare"


@pytest.mark.parametrize("version", ("2.10.0", "2.10.0rc1", "2.10.0.dev0+125.gd05110ab4"))
def test_release_and_development_builds_share_package_identity(setup_metadata, version):
    versioneer, setup = setup_metadata
    versioneer.get_versions = lambda: {"version": version, "error": None}

    runpy.run_path(str(ROOT_DIR / "setup.py"))

    metadata = setup.call_args.kwargs
    assert metadata["name"] == "nvflare"
    assert metadata["version"] == version


@pytest.mark.parametrize("release", ("0", "1"))
def test_legacy_release_flag_does_not_change_package_identity(setup_metadata, monkeypatch, release):
    versioneer, setup = setup_metadata
    versioneer.get_versions = lambda: {"version": "2.10.0.dev0", "error": None}
    monkeypatch.setenv("NVFL_RELEASE", release)

    runpy.run_path(str(ROOT_DIR / "setup.py"))

    assert setup.call_args.kwargs["name"] == "nvflare"


@pytest.mark.parametrize("platform", ("linux", "win32"))
@pytest.mark.parametrize("source", ("versioneer.py", "nvflare/_version.py", "generated"))
@pytest.mark.parametrize("tag_prefix", ("", "v"))
@pytest.mark.parametrize("tag", ("2.10.0dev0", "2.9.1rc9", "2.9.0"))
def test_versioneer_ignores_nearer_archive_tags(platform, source, tag_prefix, tag):
    module = runpy.run_path(str(ROOT_DIR / ("versioneer.py" if source == "generated" else source)))
    if source == "generated":
        generated = module["LONG_VERSION_PY"]["git"] % {
            "DOLLAR": "$",
            "STYLE": "pep440",
            "TAG_PREFIX": tag_prefix,
            "PARENTDIR_PREFIX": "",
            "VERSIONFILE_SOURCE": "nvflare/_version.py",
        }
        module = {}
        exec(generated, module)

    module["git_pieces_from_vcs"].__globals__["sys"] = SimpleNamespace(platform=platform)

    def runner(commands, args, **kwargs):
        if args[0] == "describe":
            # Versioneer escapes the wildcard for Git on Windows.
            pattern = args[args.index("--match") + 1].replace(r"\*", "*")
            for candidate in (tag_prefix + "archive/pr5714/catalog-six-review", tag_prefix + tag):
                if fnmatch.fnmatchcase(candidate, pattern):
                    return f"{candidate}-156-gf914ea98f", 0
            pytest.fail("Versioneer excluded the release tag")
        if "--abbrev-ref" in args:
            return "main", 0
        if args[0] == "show":
            return "2026-12-05 00:00:00 +0000", 0
        return "f914ea98f", 0

    pieces = module["git_pieces_from_vcs"](tag_prefix, str(ROOT_DIR), False, runner=runner)
    assert pieces["error"] is None
    assert pieces["closest-tag"] == tag
    assert pieces["distance"] == 156


def test_packaging_retains_python_packages_and_declares_resource_namespaces(setup_metadata, monkeypatch):
    monkeypatch.setattr(setuptools, "find_packages", lambda **kwargs: ["nvflare", "nvflight"])
    monkeypatch.chdir(ROOT_DIR)
    monkeypatch.setenv("NVFL_BASE_VERSION", "2.10.0")
    runpy.run_path(str(ROOT_DIR / "setup.py"))
    packages = setup_metadata[1].call_args.kwargs["packages"]
    assert {"nvflare", "nvflight", "nvflare.dashboard.application.static", "nvflare.tool.deploy.templates"} <= set(
        packages
    )
    assert "nvflare.lighter.cc.image_builder.config" in packages
    assert not any("__pycache__" in name for name in packages)
    assert len(packages) == len(set(packages))


def test_package_license_uses_spdx_metadata():
    import warnings

    with warnings.catch_warnings(record=True) as emitted:
        distribution = setuptools.Distribution()
        distribution.parse_config_files([str(ROOT_DIR / "setup.cfg")])
    assert distribution.metadata.license_expression == "Apache-2.0"
    assert not any("License ::" in classifier for classifier in distribution.metadata.classifiers)
    assert not any("License classifiers are deprecated" in str(item.message) for item in emitted)


def test_packaging_excludes_ignored_operator_trees(setup_metadata, monkeypatch, tmp_path):
    from setuptools.discovery import PackageFinder

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NVFL_BASE_VERSION", "2.10.0")
    monkeypatch.setattr(setuptools, "find_packages", PackageFinder.find)
    builder = tmp_path / "nvflare/lighter/cc/image_builder"
    for parent in (builder, *builder.parents):
        if parent == tmp_path:
            break
        parent.mkdir(parents=True, exist_ok=True)
        (parent / "__init__.py").write_text("")
    private = ("credentials", "inputs", "scratch", "target", "base_images", "binaries")
    for name in (*private, "config", "images", "initramfs", "services", "templates", "trustee"):
        directory = builder / name
        directory.mkdir()
        (directory / "dummy.yaml").write_text("value: not-a-real-secret\n")
    # Exclusion also applies if an operator's local helper directory is a Python package.
    (builder / "credentials/__init__.py").write_text("")
    # Unanchored directory rules in .gitignore also cover nested operator directories.
    (builder / "config/credentials").mkdir()
    (builder / "config/credentials/dummy.yaml").write_text("value: not-a-real-secret\n")

    runpy.run_path(str(ROOT_DIR / "setup.py"))

    packages = setup_metadata[1].call_args.kwargs["packages"]
    for name in private:
        root = "nvflare.lighter.cc.image_builder." + name
        assert not any(package == root or package.startswith(root + ".") for package in packages)
    assert "nvflare.lighter.cc.image_builder.config" in packages
    assert "nvflare.lighter.cc.image_builder.config.credentials" not in packages
