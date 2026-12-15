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

"""Run the repository's hosted eval suite with public SkillEvaluator and local Docker."""

import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
SETUP_SCRIPT = Path(__file__).with_name("nvflare-eval-runtime") / "scripts/setup.sh"
# Most skills need only the SDK. Keep local image inputs independent of the hosted shell hooks.
LOCAL_SETUP_OVERRIDES = {
    "nvflare-autofl-report": ("python", "PyYAML"),
    "nvflare-fed-stats": ("sdk", "pandas==2.3.3", "Pillow==13.0.0"),
}
# Matches the hosted harbor-eval-codex pool and the Auto-FL eval approval paths.
EVAL_HOME = "/tmp/agent-home"


def prepare_local_skill(source: Path, staging_dir: Path) -> Path:
    config = yaml.safe_load((source / "evals/config.yml").read_text(encoding="utf-8"))
    setup_args = LOCAL_SETUP_OVERRIDES.get(source.name, ("sdk",))

    # The hosted hook runs in the skill arm. The public evaluator needs the
    # dependencies in the same image layer for both arms.
    harbor = config["harbor"]
    harbor.pop("pre_agent_setup", None)
    harbor.pop("runtime_env", None)
    harbor["custom_dockerfile_mode"] = "preserve"
    ignores = shutil.ignore_patterns("results", "__pycache__")
    staged_skill = staging_dir / source.name
    shutil.copytree(source, staged_skill, ignore=ignores)

    includes = config.get("skill_workspace", {}).get("include", [])
    for index, include in enumerate(includes):
        companion = (source / include).resolve()
        shutil.copytree(companion, staging_dir / companion.name, ignore=ignores)
        # Public SkillEvaluator resolves relative includes from the skill's parent.
        includes[index] = companion.name

    environment = staged_skill / "evals/environment"
    runtime = environment / "nvflare-eval"
    runtime.mkdir(parents=True)
    shutil.copyfile(SETUP_SCRIPT, runtime / "setup.sh")
    docker_env = [f"HOME={EVAL_HOME}", "NVFLARE_EVAL_HOST_PYTHON=/usr/local/bin/python3"]
    if setup_args[0] == "sdk":
        source_sha = (
            os.environ.get("NVFLARE_EVAL_SOURCE_SHA")
            or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
        )
        if not re.fullmatch(r"[0-9a-f]{40}", source_sha):
            raise ValueError("NVFLARE SDK source must be a full Git commit SHA")
        docker_env.append(f"NVFLARE_EVAL_SDK_URL=https://github.com/NVIDIA/NVFlare/archive/{source_sha}.tar.gz")
    docker_command = ["env", *docker_env, "bash", "/tmp/nvflare-eval-setup.sh", *setup_args]
    (environment / "Dockerfile").write_text(
        "FROM python:3.12-slim\n"
        "RUN apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends "
        "bash curl git jq procps ripgrep && rm -rf /var/lib/apt/lists/*\n"
        "COPY nvflare-eval/setup.sh /tmp/nvflare-eval-setup.sh\n"
        f"RUN {json.dumps(docker_command)}\n"
        f"RUN {EVAL_HOME}/.nvflare-venv/bin/python -m ensurepip\n"
        f"ENV PATH={EVAL_HOME}/.nvflare-venv/bin:${{PATH}}\n",
        encoding="utf-8",
    )
    (staged_skill / "evals/config.yml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return staged_skill


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("skill", help="skill directory name under skills/")
    parser.add_argument("--results-dir", type=Path, help="keep evaluation results in this directory")
    args, evaluator_options = parser.parse_known_args()
    source = REPO_ROOT / "skills" / args.skill
    if source.resolve().parent != REPO_ROOT / "skills" or not (source / "evals/config.yml").is_file():
        parser.error("select a skill with an evals/config.yml under skills/")
    evaluator = shutil.which("skillevaluator")
    if evaluator is None:
        parser.error("install public SkillEvaluator in the active environment")
    results = args.results_dir or REPO_ROOT / "build" / "skill-evals" / source.name
    with TemporaryDirectory(prefix="nvflare-local-skill-eval-") as directory:
        skill = prepare_local_skill(source, Path(directory))
        command = [evaluator, "tier3", "evaluate", str(skill), "--results-dir", str(results.resolve())]
        command.extend(evaluator_options)
        return subprocess.run([*command, "--env-mode", "docker"], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
