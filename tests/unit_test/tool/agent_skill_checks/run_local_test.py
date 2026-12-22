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

import json
import runpy
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]
EVAL_ROOT = REPO_ROOT / "ci" / "skill-evals"
SKILLS = sorted(path.parents[1] for path in (REPO_ROOT / "skills").glob("*/evals/config.yml"))


@pytest.mark.parametrize("source", SKILLS, ids=lambda source: source.name)
def test_prepare_local_skill_stages_committed_config(source, tmp_path, monkeypatch):
    prepare_local_skill = runpy.run_path(str(EVAL_ROOT / "run_local.py"))["prepare_local_skill"]
    sha = "a" * 40
    monkeypatch.setenv("NVFLARE_EVAL_SOURCE_SHA", sha)

    staged = prepare_local_skill(source, tmp_path)

    config = yaml.safe_load((staged / "evals/config.yml").read_text(encoding="utf-8"))
    assert config["harbor"]["custom_dockerfile_mode"] == "preserve"
    assert "pre_agent_setup" not in config["harbor"]
    assert "runtime_env" not in config["harbor"]
    if source.name.startswith("nvflare-convert-") or source.name == "nvflare-fed-stats":
        assert config["skill_workspace"] == {"mode": "group", "include": ["nvflare-shared"]}
        assert (staged.parent / "nvflare-shared/SKILL.md").is_file()
    else:
        assert "skill_workspace" not in config

    environment = staged / "evals/environment"
    assert (environment / "nvflare-eval/setup.sh").read_bytes() == (
        EVAL_ROOT / "nvflare-eval-runtime/scripts/setup.sh"
    ).read_bytes()
    lines = (environment / "Dockerfile").read_text(encoding="utf-8").splitlines()
    (command,) = [json.loads(line.removeprefix("RUN ")) for line in lines if line.startswith("RUN [")]
    setup_args = command[command.index("/tmp/nvflare-eval-setup.sh") + 1 :]
    if source.name == "nvflare-autofl-report":
        assert setup_args == ["python", "PyYAML"]
        assert not any(arg.startswith("NVFLARE_EVAL_SDK_URL=") for arg in command)
    else:
        assert f"NVFLARE_EVAL_SDK_URL=https://github.com/NVIDIA/NVFlare/archive/{sha}.tar.gz" in command
        extras = ["pandas==2.3.3", "Pillow==13.0.0"] if source.name == "nvflare-fed-stats" else []
        assert setup_args == ["sdk", *extras]
