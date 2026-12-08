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

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import torch

MEDGEMMA_DIR = Path(__file__).resolve().parent.parent
if str(MEDGEMMA_DIR) not in sys.path:
    sys.path.insert(0, str(MEDGEMMA_DIR))


def _ensure_optional_stubs() -> None:
    """Stub heavy optional runtime deps so helper unit tests run in lightweight CI."""
    if importlib.util.find_spec("transformers") is None and "transformers" not in sys.modules:
        tf_mod = types.ModuleType("transformers")
        tf_mod.AutoModelForImageTextToText = object
        tf_mod.AutoProcessor = object
        tf_mod.BitsAndBytesConfig = object
        sys.modules["transformers"] = tf_mod
        if "inference_utils" not in sys.modules:
            inf_mod = types.ModuleType("inference_utils")
            inf_mod.load_model_and_processor = None
            inf_mod.predict_labels = None
            sys.modules["inference_utils"] = inf_mod
    if importlib.util.find_spec("PIL") is None and "PIL" not in sys.modules:
        pil_mod = types.ModuleType("PIL")
        pil_image_mod = types.ModuleType("PIL.Image")
        pil_mod.Image = pil_image_mod
        sys.modules["PIL"] = pil_mod
        sys.modules["PIL.Image"] = pil_image_mod


_ensure_optional_stubs()

from lora_utils import normalize_modules_to_save  # noqa: E402
from model import (  # noqa: E402
    infer_modules_to_save_from_state_dict,
    infer_uniform_lora_rank_from_state_dict,
    load_adapter_state_dict_from_checkpoint,
    strip_model_prefix,
)
from run_evaluation import compute_classification_metrics, format_classification_report  # noqa: E402
from run_evaluation import main as run_evaluation_main  # noqa: E402


def test_normalize_modules_to_save_handles_commas_whitespace_and_dedup():
    assert normalize_modules_to_save(None) is None
    assert normalize_modules_to_save([]) is None
    assert normalize_modules_to_save(["", " ,  "]) is None
    assert normalize_modules_to_save("lm_head embed_tokens") == ["lm_head", "embed_tokens"]
    assert normalize_modules_to_save(["lm_head embed_tokens"]) == ["lm_head", "embed_tokens"]
    assert normalize_modules_to_save("lm_head, embed_tokens") == ["lm_head", "embed_tokens"]
    assert normalize_modules_to_save(["lm_head", "embed_tokens", "lm_head"]) == ["lm_head", "embed_tokens"]
    assert normalize_modules_to_save("lm_head,\tembed_tokens\n lm_head") == ["lm_head", "embed_tokens"]


def test_compute_classification_metrics_unparsed_and_all_classes():
    labels = ["A", "B", "C"]
    # Class 0: 1 TP, 1 unparsed FN; Class 1: 1 TP, 1 FP (from class 2); Class 2: 0 TP, 1 FN
    y_true = [0, 0, 1, 2]
    y_pred = [0, -1, 1, 1]
    metrics = compute_classification_metrics(y_true, y_pred, labels=labels)

    assert metrics["total"] == 4
    assert metrics["correct"] == 2
    assert metrics["unparsed"] == 1
    assert metrics["accuracy"] == pytest.approx(0.5)

    per = {item["label"]: item for item in metrics["per_class"]}
    assert per["A"]["precision"] == pytest.approx(1.0)
    assert per["A"]["recall"] == pytest.approx(0.5)
    assert per["A"]["f1"] == pytest.approx(2.0 / 3.0)
    assert per["B"]["precision"] == pytest.approx(0.5)
    assert per["B"]["recall"] == pytest.approx(1.0)
    assert per["B"]["f1"] == pytest.approx(2.0 / 3.0)
    assert per["C"]["precision"] == pytest.approx(0.0)
    assert per["C"]["recall"] == pytest.approx(0.0)
    assert per["C"]["f1"] == pytest.approx(0.0)
    assert metrics["macro_f1"] == pytest.approx((2.0 / 3.0 + 2.0 / 3.0 + 0.0) / 3.0)


def test_compute_classification_metrics_missing_classes_and_empty_inputs():
    # Small subset with only 3 of 9 classes present: 3/3 correct -> macro_f1 == 1.0 (not 3/9)
    metrics_small = compute_classification_metrics([0, 1, 2], [0, 1, 2])
    assert metrics_small["accuracy"] == pytest.approx(1.0)
    assert metrics_small["macro_precision"] == pytest.approx(1.0)
    assert metrics_small["macro_recall"] == pytest.approx(1.0)
    assert metrics_small["macro_f1"] == pytest.approx(1.0)

    # Absent class that receives a false positive counts in macro denominator
    metrics_fp_absent = compute_classification_metrics([0, 1], [0, 2])
    assert metrics_fp_absent["macro_f1"] == pytest.approx(1.0 / 3.0)

    # Empty inputs
    metrics_empty = compute_classification_metrics([], [])
    assert metrics_empty["total"] == 0
    assert metrics_empty["accuracy"] == 0.0
    assert metrics_empty["macro_f1"] == 0.0
    assert metrics_empty["unparsed"] == 0

    with pytest.raises(ValueError, match="Mismatched"):
        compute_classification_metrics([0, 1], [0])

    table = format_classification_report("Test", metrics_small)
    assert "Macro average" in table


def test_infer_modules_to_save_and_rank_for_lora_only_and_legacy_dense_checkpoints(tmp_path):
    lora_only_sd = {
        "model.base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros((16, 32)),
        "model.base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros((64, 16)),
    }
    lora_dir = tmp_path / "lora_only_ckpt"
    lora_dir.mkdir()
    torch.save({"state_dict": lora_only_sd}, lora_dir / "pytorch_model.bin")
    loaded_lora = load_adapter_state_dict_from_checkpoint(str(lora_dir))
    assert infer_modules_to_save_from_state_dict(loaded_lora) is None
    assert infer_uniform_lora_rank_from_state_dict(strip_model_prefix(loaded_lora)) == 16

    legacy_dense_sd = dict(lora_only_sd)
    legacy_dense_sd["model.base_model.model.language_model.embed_tokens.modules_to_save.default.weight"] = torch.zeros(
        (10, 32)
    )
    legacy_dense_sd["model.base_model.model.language_model.lm_head.weight"] = torch.zeros((10, 32))
    dense_dir = tmp_path / "legacy_dense_ckpt"
    dense_dir.mkdir()
    torch.save(legacy_dense_sd, dense_dir / "pytorch_model.bin")
    loaded_dense = load_adapter_state_dict_from_checkpoint(str(dense_dir))
    assert infer_modules_to_save_from_state_dict(loaded_dense) == ["embed_tokens", "lm_head"]
    assert infer_uniform_lora_rank_from_state_dict(strip_model_prefix(loaded_dense)) == 16


def test_run_evaluation_output_json_records_run_metadata(tmp_path):
    dataset_dir = tmp_path / "CRC-VAL-HE-7K"
    dataset_dir.mkdir()
    out_json = tmp_path / "metrics.json"
    fake_records = [{"image": "img0.tif", "label": 0, "label_name": "A: adipose"}]
    fake_metrics = compute_classification_metrics([0], [0])

    argv = [
        "run_evaluation.py",
        "--dataset_dir",
        str(dataset_dir),
        "--base_model_path",
        "google/medgemma-4b-it",
        "--tuned_model_path",
        "/tmp/fake/FL_global_model.pt",
        "--base_model",
        "google/medgemma-4b-it",
        "--max_samples",
        "500",
        "--seed",
        "123",
        "--finetune_only",
        "--output_json",
        str(out_json),
    ]
    with (
        mock.patch.object(sys, "argv", argv),
        mock.patch("run_evaluation._load_eval_records", return_value=fake_records),
        mock.patch("run_evaluation._evaluate_model", return_value=fake_metrics),
    ):
        rc = run_evaluation_main()

    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["base_model_path"] == "google/medgemma-4b-it"
    assert payload["tuned_model_path"] == "/tmp/fake/FL_global_model.pt"
    assert payload["adapter_base_model"] == "google/medgemma-4b-it"
    assert payload["seed"] == 123
    assert payload["max_samples"] == 500
    assert payload["num_samples"] == 1
    assert payload["base_model"] is None
    assert payload["tuned_model"]["accuracy"] == pytest.approx(1.0)
