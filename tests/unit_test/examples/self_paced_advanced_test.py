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

"""Verify local lesson links and figures without launching jobs or kernels."""

import json
import re
from pathlib import Path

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
            else:
                continue
            assert target.exists(), f"{page}: {link}"
