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
import math
import sys
import types
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

AMPLIFY_DIR = Path(__file__).resolve().parents[5] / "examples" / "advanced" / "amplify"


@pytest.fixture()
def amplify_utils(monkeypatch):
    """Load the AMPLIFY utility module with a stub for its optional datasets import."""
    if importlib.util.find_spec("datasets") is None and "datasets" not in sys.modules:
        datasets_mod = types.ModuleType("datasets")
        datasets_mod.Features = object
        datasets_mod.Value = object
        datasets_mod.load_dataset = None
        monkeypatch.setitem(sys.modules, "datasets", datasets_mod)

    module_name = "amplify_utils_under_test"
    spec = importlib.util.spec_from_file_location(module_name, AMPLIFY_DIR / "src" / "utils.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


class _EvaluationDataset(torch.utils.data.Dataset):
    def __init__(self, labels):
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": torch.tensor([idx], dtype=torch.long),
            "attention_mask": torch.tensor([1], dtype=torch.float32),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
        }


class _IndexedPredictionModel(torch.nn.Module):
    def __init__(self, predictions):
        super().__init__()
        self.register_buffer("predictions", torch.tensor(predictions, dtype=torch.float32))

    def forward(self, input_ids, attention_mask, regressor_idx=None):
        return self.predictions[input_ids.reshape(-1)].reshape(input_ids.shape)


def _evaluate(amplify_utils, labels, predictions):
    dataloader = torch.utils.data.DataLoader(_EvaluationDataset(labels), batch_size=len(labels) or 1, shuffle=False)
    model = _IndexedPredictionModel(predictions)
    return amplify_utils.evaluate_model(model, dataloader, torch.nn.MSELoss(), torch.device("cpu"), task_name="test")


def test_evaluate_model_reports_spread_and_valid_pearson(amplify_utils):
    labels = [-2.0, -1.0, 0.0, 1.0, 2.0]
    predictions = [-1.9, -1.2, 0.3, 0.8, 2.1]

    result = _evaluate(amplify_utils, labels, predictions)

    expected_pred_std = float(np.std(np.asarray(predictions, dtype=np.float32)))
    expected_label_std = float(np.std(np.asarray(labels, dtype=np.float32)))
    expected_mse = float(np.mean((np.asarray(predictions) - np.asarray(labels)) ** 2))
    assert result["mean_loss"] == pytest.approx(expected_mse, rel=1e-5)
    assert result["rmse"] == pytest.approx(math.sqrt(expected_mse), rel=1e-5)
    assert result["pearson"] == pytest.approx(np.corrcoef(predictions, labels)[0, 1], rel=1e-5)
    assert result["pred_std"] == pytest.approx(expected_pred_std, rel=1e-5)
    assert result["label_std"] == pytest.approx(expected_label_std, rel=1e-5)
    assert result["spread_ratio"] == pytest.approx(expected_pred_std / expected_label_std, rel=1e-5)
    assert result["pearson_valid"] is True


@pytest.mark.parametrize("offset,epsilon", [(0.0, 1e-6), (5.0, 1e-4)])
def test_evaluate_model_flags_effectively_constant_predictions(amplify_utils, offset, epsilon):
    labels = [-2.0, -1.0, 0.0, 1.0, 2.0]
    predictions = [offset + epsilon * label for label in labels]

    result = _evaluate(amplify_utils, labels, predictions)

    assert abs(result["pearson"]) > 0.999
    assert result["spread_ratio"] == pytest.approx(epsilon, rel=1e-3)
    assert result["pearson_valid"] is False


@pytest.mark.parametrize("constant", [2.0, 0.7])
def test_evaluate_model_handles_zero_prediction_spread(amplify_utils, constant):
    labels = [0.1 * idx for idx in range(10)]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _evaluate(amplify_utils, labels, [constant] * len(labels))

    assert math.isnan(result["pearson"])
    assert result["pred_std"] == 0.0
    assert result["spread_ratio"] == 0.0
    assert result["pearson_valid"] is False


@pytest.mark.parametrize("constant", [1.0, 0.7])
def test_evaluate_model_handles_zero_label_spread(amplify_utils, constant):
    labels = [constant] * 10

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _evaluate(amplify_utils, labels, [float(idx) for idx in range(len(labels))])

    assert math.isnan(result["pearson"])
    assert result["label_std"] == 0.0
    assert math.isnan(result["spread_ratio"])
    assert result["pearson_valid"] is False


def test_evaluate_model_handles_nonfinite_predictions(amplify_utils):
    labels = [-2.0, -1.0, 0.0, 1.0, 2.0]
    predictions = [-1.9, float("nan"), 0.3, 0.8, 2.1]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = _evaluate(amplify_utils, labels, predictions)

    assert math.isnan(result["mean_loss"])
    assert math.isnan(result["pred_std"])
    assert math.isnan(result["spread_ratio"])
    assert math.isnan(result["pearson"])
    assert result["pearson_valid"] is False


def test_evaluate_model_respects_min_spread_ratio(amplify_utils):
    labels = [-2.0, -1.0, 0.0, 1.0, 2.0]
    threshold = amplify_utils.MIN_SPREAD_RATIO

    below = _evaluate(amplify_utils, labels, [threshold * 0.99 * label for label in labels])
    above = _evaluate(amplify_utils, labels, [threshold * 1.01 * label for label in labels])

    assert below["spread_ratio"] < threshold
    assert below["pearson_valid"] is False
    assert above["spread_ratio"] > threshold
    assert above["pearson_valid"] is True


def test_evaluate_model_rejects_empty_dataloader(amplify_utils):
    dataloader = torch.utils.data.DataLoader([], batch_size=2)
    model = _IndexedPredictionModel([])

    with pytest.raises(ValueError, match="Empty test dataloader for task 'binding'"):
        amplify_utils.evaluate_model(model, dataloader, torch.nn.MSELoss(), torch.device("cpu"), task_name="binding")
