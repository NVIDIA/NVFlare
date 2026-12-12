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

"""Stage SkillEvaluator inputs and install NVFLARE from the evaluated Git revision."""

import argparse
import io
import re
import shlex
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

SKILLS = ("convert-huggingface", "convert-lightning", "convert-pytorch", "fed-stats")
VERSION_CHECK = "python -m nvflare.cli --version"


def stage_skills(checkout: Path, destination: Path) -> None:
    sha = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=checkout, text=True).strip()
    try:
        tag = subprocess.check_output(
            ["git", "describe", "--tags", "--abbrev=0", "--match", "[0-9]*.[0-9]*.[0-9]*", sha],
            cwd=checkout,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError as error:
        raise ValueError("The evaluated checkout needs its reachable NVFLARE version tags.") from error
    base_version = re.match(r"[0-9]+\.[0-9]+\.[0-9]+", tag)
    if base_version is None:
        raise ValueError(f"Invalid NVFLARE version tag {tag!r}")

    archive_url = f"https://github.com/NVIDIA/NVFlare/archive/{sha}.tar.gz"
    install = ["env", f"NVFL_BASE_VERSION={base_version[0]}", "python", "-m", "pip", "install", "--no-input"]
    install += [f"nvflare @ {archive_url}", "numpy==2.4.6"]
    archive = subprocess.check_output(["git", "archive", sha, "skills/"], cwd=checkout)
    with TemporaryDirectory(dir=destination.parent) as work_dir:
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            source.extractall(work_dir, filter="data")
        staged = Path(work_dir) / "skills"
        for skill in SKILLS:
            path = staged / f"nvflare-{skill}" / "evals" / "config.yml"
            config = yaml.safe_load(path.read_text()) if path.exists() else {"schema_version": 1}
            harbor = config.setdefault("harbor", {})
            setup = harbor.get("pre_agent_setup", [])
            setup = [command for command in setup if "nvflare @" not in command and command != VERSION_CHECK]
            extras = ["pandas==2.3.3", "Pillow==13.0.0"] if skill == "fed-stats" else []
            harbor["pre_agent_setup"] = [shlex.join(install + extras), *setup, VERSION_CHECK]
            path.write_text(yaml.safe_dump(config, sort_keys=False))
        staged.rename(destination)
    print(f"Staged skills for NVFLARE {base_version[0]} at {sha} in {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory for the staged skills")
    parser.add_argument("--checkout", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    if args.destination.exists() or args.destination.is_symlink():
        parser.error(f"destination already exists: {args.destination}")
    try:
        stage_skills(args.checkout, args.destination)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
