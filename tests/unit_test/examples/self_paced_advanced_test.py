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

"""Check the independent advanced course projects without launching jobs or kernels."""

import json
import re
import runpy
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
PART = ROOT / "examples/tutorials/self-paced-training/part-4_advanced_federated_learning"


def test_advanced_lesson_links_resolve():
    examples = "https://github.com/NVIDIA/NVFlare/tree/main/examples/"
    docs = "https://nvflare.readthedocs.io/en/main/"
    pages = [PART / "README.md", PART / "part-4_introduction.ipynb"]
    for chapter in PART.glob("chapter-[78]_*"):
        pages.extend(p for p in chapter.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts)
        pages.extend(chapter.rglob("README.md"))
    for page in pages:
        text = page.read_text(encoding="utf-8")
        if page.suffix == ".ipynb":
            text = "\n".join("".join(c["source"]) for c in json.loads(text)["cells"] if c["cell_type"] == "markdown")
        for link in re.findall(r"\]\(([^)\s]+)\)", text):
            path = link.partition("#")[0]
            if path.startswith(examples):
                target = ROOT / "examples" / path.removeprefix(examples)
            elif path.startswith(docs) and path.endswith(".html"):
                target = ROOT / "docs" / (path.removeprefix(docs).removesuffix(".html") + ".rst")
            elif path and "://" not in path:
                target = page.parent / path
            else:
                continue
            assert target.exists(), f"{page}: {link}"


def _code(section):
    return next(PART.glob(f"chapter-*/**/{section}_*/code"))


def test_skew_changes_label_mix_without_changing_evaluation_or_training_budget():
    torch = pytest.importorskip("torch")
    dataset = runpy.run_path(str(_code("07.2.1") / "prepare_data.py"))["SyntheticImageDataset"]
    for site, even in (("site-1", 180), ("site-2", 20)):
        skewed = dataset(site, "train", 200, skew=True)
        balanced = dataset(site, "train", 200)
        assert len(skewed) == len(balanced) == 200
        assert (skewed.labels % 2 == 0).sum().item() == even
        assert balanced.labels.bincount().tolist() == [20] * 10
        evaluation = dataset(site, "eval", 100)
        assert evaluation.labels.bincount().tolist() == [10] * 10
        assert torch.equal(evaluation.images, dataset(site, "eval", 100, skew=True).images)


@pytest.mark.parametrize(
    "section,algorithm,controller",
    [
        ("07.2.1", "fedavg", "FedAvg"),
        ("07.2.1", "fedprox", "FedAvg"),
        ("07.2.1", "fedopt", "ScatterAndGather"),
        ("07.2.1", "scaffold", "Scaffold"),
        ("07.2.2", None, "CyclicController"),
        ("07.2.3", None, "SwarmServerController"),
    ],
)
def test_image_recipe_packages_client_and_configures_evaluation(tmp_path, monkeypatch, section, algorithm, controller):
    pytest.importorskip("torch")
    code = shutil.copytree(_code(section), tmp_path / "code")
    monkeypatch.chdir(code)
    monkeypatch.syspath_prepend(str(code))
    monkeypatch.delitem(sys.modules, "model", raising=False)
    try:
        factory = runpy.run_path("job.py")["create_recipe"]
        recipe = factory(algorithm) if algorithm else factory()
        recipe.export(str(tmp_path / "export"))
    finally:
        sys.modules.pop("model", None)

    app = next((tmp_path / "export").glob("*/app"))
    for filename in ("client.py", "model.py", "prepare_data.py"):
        assert (app / "custom" / filename).read_bytes() == (code / filename).read_bytes()
    workflows = json.loads((app / "config/config_fed_server.json").read_text())["workflows"]
    assert workflows[0]["path"].endswith("." + controller)
    assert workflows[0]["args"]["num_rounds"] == 3
    if algorithm == "fedprox":
        assert workflows[0]["args"]["fedprox_mu"] == 0.1
    if section == "07.2.3":
        assert workflows[1]["path"].endswith(".CrossSiteEvalServerController")
        components = json.loads((app / "config/config_fed_client.json").read_text())["components"]
        assert {"aggregator", "model_selector", "persistor"} <= {c["id"] for c in components}
    else:
        assert workflows[1]["path"].endswith(".CrossSiteModelEval")
        assert workflows[1]["args"]["submit_model_task_name"] == ""


@pytest.mark.parametrize("section", ["08.2", "08.3", "08.4", "08.5"])
def test_decoder_only_supervises_the_response(section):
    torch = pytest.importorskip("torch")
    data = runpy.run_path(str(_code(section) / "prepare_data.py"))
    responses = set()
    for site in ("site-1", "site-2"):
        ids, labels = data["batch"](site)
        test_ids, test_labels = data["batch"](site, evaluation=True)
        assert torch.equal(ids, test_ids[:, 1:])
        for tokens, targets in ((ids, labels), (test_ids, test_labels)):
            assert (targets[:, :-1] == -100).all()
            assert torch.equal(targets[:, -1], tokens[:, -1])
        responses.update(data["VOCAB"][index] for index in labels[:, -1].tolist())
    assert responses == {"rouge", "bleu", "vert", "noir"}
