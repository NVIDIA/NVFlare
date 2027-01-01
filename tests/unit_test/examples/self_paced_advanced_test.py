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

"""Verify lesson links, local scripts and recipe exports without launching jobs or kernels."""

import json
import re
import runpy
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[3]
PART = ROOT / "examples/tutorials/self-paced-training/part-4_advanced_federated_learning"


def test_advanced_lesson_links_resolve():
    examples = "https://github.com/NVIDIA/NVFlare/tree/main/examples/"
    docs = "https://nvflare.readthedocs.io/en/main/"
    pages = [PART / "README.md", PART / "training.md", PART / "part-4_introduction.ipynb"]
    for chapter in PART.glob("chapter-[78]_*"):
        pages.extend(p for p in chapter.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
        pages.extend(chapter.rglob("README.md"))
    for page in pages:
        text = page.read_text(encoding="utf-8")
        if page.suffix == ".ipynb":
            cells = json.loads(text)["cells"]
            commands = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
            assert not re.search(r"""["']\.\.(?:/|["'])""", commands), f"{page}: command uses a parent directory"
            text = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        links = re.findall(r"\]\(([^)\s]+)\)", text)
        links.extend(re.findall(r'<img\s+src="([^"]+)"', text))
        for link in links:
            path = link.partition("#")[0]
            if path.startswith(examples):
                target = ROOT / "examples" / path.removeprefix(examples)
            elif path.startswith(docs) and path.endswith(".html") and "/apidocs/" not in path:
                target = ROOT / "docs" / (path.removeprefix(docs).removesuffix(".html") + ".rst")
            elif path and "://" not in path:
                target = page.parent / path
                if page.suffix == ".ipynb" and target.suffix == ".py":
                    assert target.resolve().is_relative_to(page.parent.resolve()), f"{page}: non-local script {link}"
            else:
                continue
            assert target.exists(), f"{page}: {link}"


@pytest.mark.parametrize(
    "lesson, workflow, job_name",
    [
        ("07.2.2_cyclic", "cyclic", "cifar10_cyclic"),
        ("07.2.2_cyclic", "client-cyclic", "cifar10_client_cyclic"),
        ("07.2.3_swarm_learning", None, "cifar10_swarm"),
    ],
)
def test_copied_lesson_exports_its_own_client_and_model(lesson, workflow, job_name, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    source = PART / "chapter-7_algorithms_and_workflows" / "07.2_algorithms" / lesson
    folder = shutil.copytree(source, tmp_path / lesson)
    code = folder / "code"
    assert (code / "download_data.py").is_file()
    monkeypatch.chdir(code)
    monkeypatch.syspath_prepend(str(code))
    monkeypatch.delitem(sys.modules, "model", raising=False)
    try:
        create_recipe = runpy.run_path("job.py")["create_recipe"]
        options = {"workflow": workflow} if workflow else {}
        recipe = create_recipe(num_rounds=1, train_args="--batch_size 256", **options)
        recipe.export(str(tmp_path / "export"))
    finally:
        sys.modules.pop("model", None)

    packaged = tmp_path / "export" / job_name / "app" / "custom"
    for filename in ("client.py", "model.py"):
        assert (packaged / filename).read_bytes() == (code / filename).read_bytes()


@pytest.fixture
def cyclic_main(monkeypatch):
    pytest.importorskip("torch")
    job = next(PART.glob("chapter-7_*/07.2_*/07.2.2_cyclic/code/job.py"))
    monkeypatch.setitem(sys.modules, "model", Mock())
    monkeypatch.setitem(sys.modules, "download_data", Mock())
    main = runpy.run_path(str(job))["main"]
    for name in ("create_recipe", "SimEnv"):
        monkeypatch.setitem(main.__globals__, name, Mock())
    monkeypatch.setattr(sys, "argv", ["job.py", "--num_rounds", "2"])
    return main


@pytest.mark.parametrize("workflow", ["cyclic", "client-cyclic"])
def test_cyclic_checks_local_data_before_simulation(cyclic_main, workflow, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["job.py", "--workflow", workflow])
    prepare = sys.modules["download_data"].prepare_data
    prepare.side_effect = RuntimeError("Dataset not found or corrupted")
    with pytest.raises(SystemExit) as error:
        cyclic_main()
    assert error.value.code == 2
    assert "python download_data.py" in capsys.readouterr().err
    assert prepare.call_args.kwargs["download"] is False
    cyclic_main.__globals__["create_recipe"].assert_not_called()


@pytest.mark.parametrize("workflow, log_config", [("cyclic", "progress"), ("client-cyclic", None)])
def test_cyclic_selects_logging_by_workflow(cyclic_main, workflow, log_config, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["job.py", "--workflow", workflow])
    monkeypatch.setitem(cyclic_main.__globals__, "completed_all_rounds", lambda *_: True)
    cyclic_main()
    assert cyclic_main.__globals__["SimEnv"].call_args.kwargs.get("log_config") == log_config


@pytest.mark.parametrize("option", ["--num_rounds", "--batch_size", "--local_epochs"])
def test_cyclic_rejects_empty_training(cyclic_main, option, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["job.py", option, "0"])
    with pytest.raises(SystemExit) as error:
        cyclic_main()
    assert error.value.code == 2
    cyclic_main.__globals__["create_recipe"].assert_not_called()


def test_cyclic_export_does_not_require_local_data(cyclic_main, monkeypatch):
    monkeypatch.setitem(cyclic_main.__globals__, "is_export_requested", lambda: True)
    execute = cyclic_main.__globals__["create_recipe"].return_value.execute
    execute.side_effect = SystemExit(0)
    with pytest.raises(SystemExit) as error:
        cyclic_main()
    assert error.value.code == 0
    sys.modules["download_data"].prepare_data.assert_not_called()
    execute.assert_called_once()


@pytest.mark.parametrize("rounds", [[], [0], [0, 0], [0, 1]])
def test_cyclic_requires_all_rounds_before_reporting_success(cyclic_main, tmp_path, rounds):
    server = tmp_path / "server/simulate_job"
    (server / "app_server").mkdir(parents=True)
    (server / "app_server/FL_global_model.pt").touch()
    if rounds:
        (server / "metrics").mkdir()
        (server / "metrics/round_metrics.jsonl").write_text("".join(json.dumps({"round": r}) + "\n" for r in rounds))
    env = cyclic_main.__globals__["SimEnv"].return_value
    env.get_job_result.return_value = str(tmp_path)
    run = cyclic_main.__globals__["create_recipe"].return_value.execute.return_value
    if rounds == [0, 1]:
        cyclic_main()
        run.get_result.assert_called_once()
    else:
        with pytest.raises(SystemExit, match="Cyclic training"):
            cyclic_main()
        run.get_result.assert_not_called()


def test_fedprox_penalty_tracks_the_received_weights(monkeypatch):
    tf = pytest.importorskip("tensorflow")
    lesson = next(PART.glob("chapter-7_*/07.2_*/07.2.1_*"))
    monkeypatch.syspath_prepend(str(lesson))
    for module in ("src", "src.cifar10_data_split", "src.tf_net"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    try:
        compile_model = runpy.run_path(str(lesson / "client.py"))["compile_model"]
    finally:
        for module in ("src", "src.cifar10_data_split", "src.tf_net"):
            sys.modules.pop(module, None)
    model = tf.keras.Sequential(
        [tf.keras.Input((1,)), tf.keras.layers.Dense(2, use_bias=False, kernel_initializer="zeros")]
    )
    references = compile_model(model, fedprox_mu=2.0)
    x, y = tf.ones((2, 1)), tf.ones((2,), dtype=tf.int32)

    def loss():
        model.reset_metrics()
        return model.test_on_batch(x, y, return_dict=True)["loss"]

    baseline = loss()
    # Equal logits leave the cross-entropy unchanged. Only the proximal penalty changes.
    model.trainable_variables[0].assign([[1.0, 1.0]])
    assert loss() == pytest.approx(baseline + 2.0)
    references[0].assign(model.trainable_variables[0])
    assert loss() == pytest.approx(baseline)


@pytest.mark.parametrize("section", ["08.2", "08.3", "08.4"])
def test_llm_client_reports_optimizer_steps_since_checkpoint(section, monkeypatch):
    import random

    import numpy as np

    import nvflare.client as flare

    client = next(PART.glob(f"chapter-8_*/{section}_*/client.py"))
    for module in ("datasets", "peft", "torch", "transformers", "trl"):
        monkeypatch.setitem(sys.modules, module, Mock())
    monkeypatch.setattr(random, "seed", Mock())
    monkeypatch.setattr(np.random, "seed", Mock())
    transformers = sys.modules["transformers"]
    transformers.TrainerCallback = object
    transformers.trainer_utils.get_last_checkpoint.return_value = "checkpoint-6"
    trainer = Mock()
    trainer.state.global_step = 0
    trainer.train_dataset.num_rows = 80
    trainer.model.state_dict.return_value = {}
    trainer.evaluate.return_value = {"eval_loss": 1.0}

    def train(resume_from_checkpoint):
        assert resume_from_checkpoint == "checkpoint-6"
        trainer.state.global_step = 6
        callback = trainer_class.call_args.kwargs["callbacks"][0]
        callback.on_train_begin(trainer.args, trainer.state, None)
        trainer.state.global_step = 8

    trainer.train.side_effect = train
    trainer_class = sys.modules["trl"].SFTTrainer
    trainer_class.return_value = trainer
    sys.modules["datasets"].load_dataset.return_value = range(80)
    monkeypatch.setattr(flare, "init", Mock())
    monkeypatch.setattr(flare, "is_running", Mock(side_effect=[True, False]))
    monkeypatch.setattr(flare, "receive", Mock(return_value=SimpleNamespace(current_round=3, params={})))
    monkeypatch.setattr(flare, "send", Mock())
    monkeypatch.setattr(sys, "argv", ["client.py"])
    runpy.run_path(str(client))["main"]()
    assert flare.send.call_args.args[0].meta["NUM_STEPS_CURRENT_ROUND"] == 2
