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

"""Check XGBoost import notices and CLI discovery in fresh interpreters."""

import importlib.util
import json
import subprocess
import sys

import pytest


@pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="requires xgboost")
@pytest.mark.parametrize(
    "first_module",
    [
        "nvflare.app_opt.xgboost.recipes",
        "nvflare.app_opt.xgboost.histogram_based.controller",
        "nvflare.app_opt.xgboost.histogram_based_v2.fed_controller",
        "nvflare.app_opt.xgboost.tree_based.executor",
    ],
)
def test_xgboost_import_warns_once(first_module):
    code = """
import importlib
import sys
import warnings

with warnings.catch_warnings(record=True) as records:
    warnings.simplefilter("always", DeprecationWarning)
    importlib.import_module(sys.argv[1])
    from nvflare.app_opt.xgboost.recipes import XGBBaggingRecipe, XGBHorizontalRecipe, XGBVerticalRecipe
    from nvflare.app_opt.xgboost.histogram_based import controller
    from nvflare.app_opt.xgboost.histogram_based_v2.fed_controller import XGBFedController
    from nvflare.app_opt.xgboost.tree_based.executor import FedXGBTreeExecutor
    importlib.reload(sys.modules["nvflare.app_opt.xgboost"])

notices = [r for r in records if "xgboost" in str(r.message).lower()]
assert len(notices) == 1, [str(r.message) for r in records]
assert notices[0].category is DeprecationWarning
assert str(notices[0].message) == (
    "NVFlare's XGBoost integration is deprecated as of NVFlare 2.10. "
    "Existing APIs remain available in 2.10."
)
assert all(isinstance(cls, type) for cls in (
    XGBBaggingRecipe, XGBHorizontalRecipe, XGBVerticalRecipe,
    controller.XGBFedController, XGBFedController, FedXGBTreeExecutor,
))
"""
    result = subprocess.run([sys.executable, "-c", code, first_module], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "command",
    [
        ["list", "--framework", "xgboost"],
        ["show", "xgb-bagging"],
    ],
)
def test_xgboost_recipe_discovery_stays_quiet(command):
    result = subprocess.run(
        [sys.executable, "-m", "nvflare.cli", "recipe", *command, "--format", "json"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stderr == ""
    assert "XGBBaggingRecipe" in result.stdout
    json.loads(result.stdout)
