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

"""Shared inputs for the offline development package checks."""

from pathlib import Path

import pytest

from dev_tools.agent import package_plugin
from dev_tools.agent.plugin_validation import evaluation_suites

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def member_files():
    # Model the builder's immutable in-memory snapshot of the member evaluation inputs.
    return {
        path.relative_to(ROOT).as_posix(): (path.read_bytes(), 0o644)
        for path in (ROOT / "skills").glob("*/evals/**/*")
        if path.is_file() and "__pycache__" not in path.parts
    }


@pytest.fixture
def staged(tmp_path, monkeypatch):
    asset_dir = ROOT / "dev_tools/agent/plugin_validation/evals"
    assets = {
        p.relative_to(asset_dir).as_posix(): p.read_bytes()
        for p in asset_dir.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    commit = "test-snapshot"

    def read_assets(root, source_commit):
        assert source_commit == commit
        return assets

    monkeypatch.setattr(evaluation_suites, "_evaluation_assets", read_assets)
    candidate = tmp_path / "candidate"
    (candidate / package_plugin.PLUGIN_NAME).mkdir(parents=True)

    def stage(files):
        metadata = {"source_commit": commit, "plugin": package_plugin.PLUGIN_NAME}
        return evaluation_suites.prepare_evaluation_suites(ROOT, files, metadata, candidate)

    return stage, candidate, assets
