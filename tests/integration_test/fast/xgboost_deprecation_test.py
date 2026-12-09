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
    "module,symbol",
    [
        ("nvflare.app_opt.xgboost.recipes", "XGBHorizontalRecipe"),
        ("nvflare.app_opt.xgboost.recipes", "XGBVerticalRecipe"),
        ("nvflare.app_opt.xgboost.histogram_based.controller", "XGBFedController"),
        ("nvflare.app_opt.xgboost.histogram_based_v2.fed_controller", "XGBFedController"),
        ("nvflare.app_opt.xgboost.histogram_based_v2.fed_executor", "FedXGBHistogramExecutor"),
        ("nvflare.app_opt.xgboost.histogram_based_v2.fed_eval_executor", "FedXGBEvalExecutor"),
    ],
)
def test_custom_federated_xgboost_warns_once(module, symbol):
    code = """
import importlib
import sys
import warnings

with warnings.catch_warnings(record=True) as records:
    warnings.simplefilter("always", DeprecationWarning)
    cls = getattr(importlib.import_module(sys.argv[1]), sys.argv[2])
    assert isinstance(cls, type)
    assert len([r for r in records if "deprecated" in str(r.message).lower() and "xgboost" in str(r.message).lower()]) == 1
    from nvflare.app_opt.xgboost.recipes import XGBHorizontalRecipe, XGBVerticalRecipe
    from nvflare.app_opt.xgboost.histogram_based import controller
    from nvflare.app_opt.xgboost.histogram_based_v2 import controller, executor
    from nvflare.app_opt.xgboost.histogram_based_v2.runners import xgb_runner
    importlib.reload(controller)
    importlib.reload(executor)
    importlib.reload(xgb_runner)

notices = [r for r in records if "deprecated" in str(r.message).lower() and "xgboost" in str(r.message).lower()]
assert len(notices) == 1, [str(r.message) for r in records]
assert notices[0].category is DeprecationWarning
assert str(notices[0].message) == (
    "NVFlare's custom federated XGBoost integration is deprecated as of NVFlare 2.10. "
    "Existing APIs remain available in 2.10. "
    "Tree-based bagging/cyclic with standard XGBoost remains supported."
)
"""
    result = subprocess.run([sys.executable, "-c", code, module, symbol], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(importlib.util.find_spec("xgboost") is None, reason="requires xgboost")
@pytest.mark.parametrize("mode", ["bagging", "cyclic"])
def test_standard_xgboost_trains_without_custom_federated_features(mode):
    code = """
import importlib.abc
import json
import sys
import warnings

class BlockCustomFederated(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        prefix = "nvflare.app_opt.xgboost.histogram_based"
        shared = (prefix + "_v2", prefix + "_v2.csv_data_loader")
        if fullname.startswith(prefix) and fullname not in shared:
            raise AssertionError("custom federated dependency: " + fullname)

sys.meta_path.insert(0, BlockCustomFederated())

with warnings.catch_warnings(record=True) as records:
    warnings.simplefilter("always", DeprecationWarning)
    import numpy as np
    import xgboost as xgb
    from nvflare.app_opt.xgboost import XGBBaggingRecipe
    from nvflare.app_opt.xgboost.recipes import XGBBaggingRecipe as RecipeAlias
    from nvflare.app_opt.xgboost.histogram_based_v2.csv_data_loader import CSVDataLoader
    from nvflare.app_opt.xgboost.tree_based.executor import FedXGBTreeExecutor
    from nvflare.app_opt.xgboost.tree_based.utils import update_model
    from nvflare.apis.dxo import DXO, DataKind, from_shareable
    from nvflare.apis.fl_context import FLContext
    from nvflare.apis.signal import Signal

    def reject_communicator(*args, **kwargs):
        raise AssertionError("custom federated communicator used")
    xgb.collective.CommunicatorContext = reject_communicator
    mode = sys.argv[1]
    assert XGBBaggingRecipe is RecipeAlias
    recipe = XGBBaggingRecipe(name="standard_tree", min_clients=2, training_mode=mode)
    data = np.arange(64, dtype=np.float32).reshape(16, 4)
    matrix = xgb.DMatrix(data, label=np.arange(16) % 2, nthread=1)
    executor = FedXGBTreeExecutor(
        training_mode=mode, lr_scale=1.0, data_loader_id="data", nthread=1, max_depth=2,
    )
    executor.client_id = "site-1"
    executor.train_data = executor.val_data = matrix
    executor.lr = executor._get_effective_learning_rate()
    ctx = FLContext()
    request = DXO(DataKind.WEIGHTS, {}).to_shareable()
    first = from_shareable(executor.train(request, ctx, Signal())).data["model_data"]
    updates = [first] if mode == "bagging" else first
    request = DXO(DataKind.WEIGHTS, {"model_data": updates}).to_shareable()
    second = from_shareable(executor.train(request, ctx, Signal())).data["model_data"]
    model = update_model(json.loads(first), json.loads(second)) if mode == "bagging" else json.loads(second)
    booster = xgb.Booster(params={"nthread": 1})
    booster.load_model(bytearray(json.dumps(model), "utf-8"))
    assert booster.num_boosted_rounds() == 2
    predictions = booster.predict(matrix)
    assert predictions.shape == (16,) and np.isfinite(predictions).all()

notices = [str(r.message) for r in records if "deprecated" in str(r.message).lower() and "xgboost" in str(r.message).lower()]
assert not notices, notices
"""
    result = subprocess.run([sys.executable, "-c", code, mode], capture_output=True, text=True, timeout=120)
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
