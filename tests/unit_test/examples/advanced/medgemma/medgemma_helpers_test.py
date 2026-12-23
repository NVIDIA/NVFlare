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

import contextlib
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
import torch

MEDGEMMA_DIR = Path(__file__).resolve().parents[5] / "examples" / "advanced" / "medgemma"

_MEDGEMMA_LOCAL_MODULES = (
    "client",
    "custom_aggregators",
    "data_utils",
    "inference_utils",
    "job",
    "lora_utils",
    "model",
    "run_evaluation",
    "utils",
)


@contextlib.contextmanager
def _medgemma_modules_context():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(MEDGEMMA_DIR))
        for name in _MEDGEMMA_LOCAL_MODULES:
            monkeypatch.delitem(sys.modules, name, raising=False)

        if importlib.util.find_spec("transformers") is None and "transformers" not in sys.modules:
            tf_mod = types.ModuleType("transformers")
            tf_mod.AutoModelForImageTextToText = object
            tf_mod.AutoProcessor = object
            tf_mod.BitsAndBytesConfig = object
            monkeypatch.setitem(sys.modules, "transformers", tf_mod)

            inf_mod = types.ModuleType("inference_utils")
            inf_mod.load_model_and_processor = None
            inf_mod.predict_labels = None
            monkeypatch.setitem(sys.modules, "inference_utils", inf_mod)

        if importlib.util.find_spec("PIL") is None and "PIL" not in sys.modules:
            pil_mod = types.ModuleType("PIL")
            pil_image_mod = types.ModuleType("PIL.Image")
            pil_mod.Image = pil_image_mod
            monkeypatch.setitem(sys.modules, "PIL", pil_mod)
            monkeypatch.setitem(sys.modules, "PIL.Image", pil_image_mod)

        lora_utils = importlib.import_module("lora_utils")
        model = importlib.import_module("model")
        run_evaluation = importlib.import_module("run_evaluation")

        try:
            yield types.SimpleNamespace(
                lora_utils=lora_utils,
                model=model,
                run_evaluation=run_evaluation,
            )
        finally:
            for name in _MEDGEMMA_LOCAL_MODULES:
                sys.modules.pop(name, None)


@pytest.fixture()
def medgemma_modules():
    """Import MedGemma helpers with fixture-scoped sys.path and optional dependency stubs."""
    with _medgemma_modules_context() as modules:
        yield modules


def test_normalize_modules_to_save_accepts_empty_and_tied_pair(medgemma_modules):
    normalize = medgemma_modules.lora_utils.normalize_modules_to_save

    assert normalize(None) is None
    assert normalize([]) is None
    assert normalize(["", " ,  "]) is None
    assert normalize("lm_head embed_tokens") == ["lm_head", "embed_tokens"]
    assert normalize(["lm_head embed_tokens"]) == ["lm_head", "embed_tokens"]
    assert normalize("lm_head, embed_tokens") == ["lm_head", "embed_tokens"]
    assert normalize(["lm_head", "embed_tokens", "lm_head"]) == ["lm_head", "embed_tokens"]
    assert normalize("lm_head,\tembed_tokens\n lm_head") == ["lm_head", "embed_tokens"]
    assert normalize("embed_tokens lm_head") == ["lm_head", "embed_tokens"]
    assert normalize("embed_tokens, lm_head") == ["lm_head", "embed_tokens"]
    assert normalize(["embed_tokens", "lm_head"]) == ["lm_head", "embed_tokens"]


@pytest.mark.parametrize(
    "selection",
    [
        "lm_head",
        ["lm_head"],
        "embed_tokens",
        ["embed_tokens"],
        "q_proj",
        "layers.0.input_layernorm",
        "multi_modal_projector",
        ["lm_head", "embed_tokens", "q_proj"],
    ],
)
def test_normalize_modules_to_save_rejects_unsupported_and_partial_selections(medgemma_modules, selection):
    normalize = medgemma_modules.lora_utils.normalize_modules_to_save

    with pytest.raises(ValueError, match="Unsupported --modules_to_save"):
        normalize(selection)


@pytest.mark.parametrize("bad_args", [["q_proj"], ["lm_head"], ["embed_tokens"], ["layers.0.input_layernorm"]])
def test_job_main_validates_modules_to_save_before_launching(medgemma_modules, monkeypatch, bad_args):
    if importlib.util.find_spec("nvflare") is None and "nvflare" not in sys.modules:
        nvflare_mod = types.ModuleType("nvflare")
        app_opt_mod = types.ModuleType("nvflare.app_opt")
        pt_mod = types.ModuleType("nvflare.app_opt.pt")
        recipes_mod = types.ModuleType("nvflare.app_opt.pt.recipes")
        fedavg_mod = types.ModuleType("nvflare.app_opt.pt.recipes.fedavg")
        fedavg_mod.FedAvgRecipe = object
        recipe_mod = types.ModuleType("nvflare.recipe")
        recipe_mod.SimEnv = object
        recipe_mod.add_experiment_tracking = lambda *a, **k: None
        recipe_mod.set_per_site_config = lambda *a, **k: None
        for mod_name, mod in (
            ("nvflare", nvflare_mod),
            ("nvflare.app_opt", app_opt_mod),
            ("nvflare.app_opt.pt", pt_mod),
            ("nvflare.app_opt.pt.recipes", recipes_mod),
            ("nvflare.app_opt.pt.recipes.fedavg", fedavg_mod),
            ("nvflare.recipe", recipe_mod),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod)

        custom_agg_mod = types.ModuleType("custom_aggregators")
        custom_agg_mod.HLoRAMaxRankAggregator = object
        custom_agg_mod.NaiveMaxRankAggregator = object
        monkeypatch.setitem(sys.modules, "custom_aggregators", custom_agg_mod)

    job = importlib.import_module("job")

    def _fail_launch(*_args, **_kwargs):
        raise AssertionError("Job launch should not be reached for invalid --modules_to_save.")

    monkeypatch.setattr(job, "FedAvgRecipe", _fail_launch)
    monkeypatch.setattr(job, "SimEnv", _fail_launch)
    monkeypatch.setattr(sys, "argv", ["job.py", "--modules_to_save", *bad_args])

    with pytest.raises(ValueError, match="Unsupported --modules_to_save"):
        job.main()


def test_compute_classification_metrics_unparsed_and_all_classes(medgemma_modules):
    compute_classification_metrics = medgemma_modules.run_evaluation.compute_classification_metrics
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


def test_compute_classification_metrics_missing_classes_and_empty_inputs(medgemma_modules):
    compute_classification_metrics = medgemma_modules.run_evaluation.compute_classification_metrics
    format_classification_report = medgemma_modules.run_evaluation.format_classification_report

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


def test_infer_modules_to_save_and_rank_for_lora_only_and_legacy_dense_checkpoints(medgemma_modules, tmp_path):
    model = medgemma_modules.model

    lora_only_sd = {
        "model.base_model.model.layers.0.self_attn.q_proj.lora_A.weight": torch.zeros((16, 32)),
        "model.base_model.model.layers.0.self_attn.q_proj.lora_B.weight": torch.zeros((64, 16)),
    }
    lora_dir = tmp_path / "lora_only_ckpt"
    lora_dir.mkdir()
    torch.save({"state_dict": lora_only_sd}, lora_dir / "pytorch_model.bin")
    loaded_lora = model.load_adapter_state_dict_from_checkpoint(str(lora_dir))
    assert model.infer_modules_to_save_from_state_dict(loaded_lora) is None
    assert model.infer_uniform_lora_rank_from_state_dict(model.strip_model_prefix(loaded_lora)) == 16

    legacy_dense_sd = dict(lora_only_sd)
    legacy_dense_sd["model.base_model.model.language_model.embed_tokens.modules_to_save.default.weight"] = torch.zeros(
        (10, 32)
    )
    legacy_dense_sd["model.base_model.model.language_model.lm_head.weight"] = torch.zeros((10, 32))
    dense_dir = tmp_path / "legacy_dense_ckpt"
    dense_dir.mkdir()
    torch.save(legacy_dense_sd, dense_dir / "pytorch_model.bin")
    loaded_dense = model.load_adapter_state_dict_from_checkpoint(str(dense_dir))
    assert model.infer_modules_to_save_from_state_dict(loaded_dense) == ["lm_head", "embed_tokens"]
    assert model.infer_uniform_lora_rank_from_state_dict(model.strip_model_prefix(loaded_dense)) == 16

    tied_single_key_sd = dict(lora_only_sd)
    tied_single_key_sd["model.base_model.model.language_model.embed_tokens.modules_to_save.default.weight"] = (
        torch.zeros((10, 32))
    )
    assert model.infer_modules_to_save_from_state_dict(tied_single_key_sd) == ["lm_head", "embed_tokens"]

    unsupported_layernorm_sd = dict(lora_only_sd)
    unsupported_layernorm_sd["model.base_model.model.layers.0.input_layernorm.modules_to_save.default.weight"] = (
        torch.zeros((32,))
    )
    with pytest.raises(ValueError, match="Unsupported non-LoRA tensor keys"):
        model.infer_modules_to_save_from_state_dict(unsupported_layernorm_sd)

    unsupported_projector_sd = dict(lora_only_sd)
    unsupported_projector_sd["model.base_model.model.multi_modal_projector.mm_input_projection_weight"] = torch.zeros(
        (32, 32)
    )
    with pytest.raises(ValueError, match="Unsupported non-LoRA tensor keys"):
        model.infer_modules_to_save_from_state_dict(unsupported_projector_sd)


def test_run_evaluation_output_json_records_run_metadata(medgemma_modules, monkeypatch, tmp_path):
    run_evaluation = medgemma_modules.run_evaluation
    dataset_dir = tmp_path / "CRC-VAL-HE-7K"
    dataset_dir.mkdir()
    out_json = tmp_path / "metrics.json"
    fake_records = [{"image": "img0.tif", "label": 0, "label_name": "A: adipose"}]
    fake_metrics = run_evaluation.compute_classification_metrics([0], [0])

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
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(run_evaluation, "_load_eval_records", lambda *a, **k: fake_records)
    monkeypatch.setattr(run_evaluation, "_evaluate_model", lambda *a, **k: fake_metrics)

    rc = run_evaluation.main()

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


def test_fixture_does_not_leak_sys_path_or_sys_modules(monkeypatch):
    tracked_modules = (*_MEDGEMMA_LOCAL_MODULES, "transformers", "PIL", "PIL.Image")

    def _snapshot():
        return list(sys.path), {name: sys.modules[name] for name in tracked_modules if name in sys.modules}

    # Exact restoration of whatever sys.path / sys.modules state existed before the fixture ran.
    sys_path_before, sys_modules_before = _snapshot()
    with _medgemma_modules_context() as modules:
        assert sys.path[0] == str(MEDGEMMA_DIR)
        assert Path(modules.model.__file__).resolve().parent == MEDGEMMA_DIR.resolve()
    assert sys.path == sys_path_before
    assert {name: sys.modules[name] for name in tracked_modules if name in sys.modules} == sys_modules_before

    # Exact restoration when unrelated 'model' / 'job' modules already exist in sys.modules (e.g. pytest-xdist).
    preexisting_model = types.ModuleType("model")
    preexisting_job = types.ModuleType("job")
    monkeypatch.setitem(sys.modules, "model", preexisting_model)
    monkeypatch.setitem(sys.modules, "job", preexisting_job)

    sys_path_before_xdist, sys_modules_before_xdist = _snapshot()
    with _medgemma_modules_context() as modules:
        assert sys.path[0] == str(MEDGEMMA_DIR)
        assert modules.model is not preexisting_model
        assert Path(modules.model.__file__).resolve().parent == MEDGEMMA_DIR.resolve()
        assert "job" not in sys.modules
        sys.modules["job"] = types.ModuleType("job")
    assert sys.path == sys_path_before_xdist
    assert {name: sys.modules[name] for name in tracked_modules if name in sys.modules} == sys_modules_before_xdist
    assert sys.modules["model"] is preexisting_model
    assert sys.modules["job"] is preexisting_job
