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

"""Small GitHub.com adapter shared by the project admin and the participant."""

import json
import os
import re
import subprocess

WORKFLOW = "nvflare-enroll.yml"


def gh(*args, data=None):
    env = dict(os.environ, GH_HOST="github.com", GH_PROMPT_DISABLED="1")
    try:
        result = subprocess.run(["gh", *args], input=data, capture_output=True, timeout=45, env=env)
    except FileNotFoundError as exc:
        raise RuntimeError("Install the GitHub CLI and run 'gh auth login'") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("GitHub CLI request timed out") from exc
    if result.returncode:
        raise RuntimeError(f"gh {args[0]} {args[1]} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def api(path, method="GET", payload=None):
    args = ["api", path, "--method", method]
    data = None
    if payload is not None:
        args.extend(["--input", "-"])
        data = json.dumps(payload).encode()
    result = gh(*args, data=data)
    return json.loads(result) if result else None


def parse_repository(location):
    repository = location.removeprefix("github://")
    if not location.startswith("github://") or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9-]*/[A-Za-z0-9_-][A-Za-z0-9_.-]*", repository
    ):
        raise ValueError("Expected a repository in github://OWNER/REPO form")
    return repository, f"repos/{repository}"


def read_file(repo, filename):
    return gh("api", f"{repo}/contents/{filename}", "-H", "Accept: application/vnd.github.raw+json")
