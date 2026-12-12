# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the installed Auto-FL runner in a disposable optimization task sandbox."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def check_baseline(result):
    if (
        result.get("initialized") is not True
        or result.get("baseline_status") != "complete"
        or result.get("baseline_score") != 0.5
        or type(result.get("candidate_attempts")) is not int
        or result["candidate_attempts"] != 0
        or result.get("next_action") != "propose_candidate"
    ):
        raise ValueError("expected a new campaign with a scored 0.50 baseline and no candidate attempts")


def probe_runner(runner, project):
    runner = runner.resolve(strict=True)
    receipt = {"phase": "initialize", "passed": False, "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest()}
    # Preserve the staged input and place the scratch job inside the same writable task project.
    with tempfile.TemporaryDirectory(dir=project) as scratch:
        job = Path(scratch)
        for name in ("job.py", "client.py", "train.csv", "validation.csv"):
            shutil.copyfile(project / name, job / name)
        run = subprocess.run(
            [
                sys.executable,
                str(runner),
                "initialize",
                "./job.py",
                "--env",
                "sim",
                "--max-candidates",
                "2",
                "--python",
                sys.executable,
            ],
            cwd=job,
            stdout=subprocess.PIPE,
            text=True,
        )
        if run.returncode:
            receipt["diagnostic"] = f"campaign initialization exited {run.returncode}; see the runner's stderr"
            return receipt
        try:
            result = json.loads(run.stdout)
            if not isinstance(result, dict):
                raise ValueError("campaign initialization returned a non-object response")
            check_baseline(result)
        except ValueError as exc:
            receipt["diagnostic"] = str(exc)
            return receipt
        receipt["passed"] = True
        receipt.update(
            {
                k: result[k]
                for k in ("initialized", "baseline_status", "baseline_score", "candidate_attempts", "next_action")
            }
        )
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runner", type=Path, help="installed skill's run_job_campaign.py")
    parser.add_argument("project", type=Path, help="optimization fixture directory containing job.py")
    args = parser.parse_args()
    try:
        observation = probe_runner(args.runner, args.project)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Campaign runner preflight failed: {exc}\n")
    print(json.dumps(observation, sort_keys=True))
    sys.exit(0 if observation["passed"] else 1)
