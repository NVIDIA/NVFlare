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

"""Run reference preparation, parity, training, auditing and comparison in a fresh directory."""

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import torch
from hf_model import DEFAULT_ROUNDS, ROUNDS, trap_weight, variant_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", required=True, type=Path, help="Fresh directory; existing runs are never overwritten"
    )
    parser.add_argument(
        "--epochs", type=int, default=DEFAULT_ROUNDS, help="Fixed target rounds (default: 10); 2 for smoke"
    )
    parser.add_argument(
        "--weights", nargs="+", type=trap_weight, default=[0.0, 4.0], help="TRAP weights (default: 0 4)"
    )
    args = parser.parse_args()
    if not 2 <= args.epochs <= ROUNDS:
        parser.error("--epochs must be between 2 and 40; the standard selector needs a second round")
    if len(set(args.weights)) != len(args.weights):
        parser.error("--weights must not contain duplicates")
    root = args.output.resolve()
    if root.exists():
        parser.error(f"Output already exists: {root}. Use a fresh --output; see README recovery instructions.")
    if not torch.cuda.is_available():
        parser.error("This walkthrough requires CUDA. Choose a visible NVIDIA GPU with CUDA_VISIBLE_DEVICES.")
    root.mkdir(parents=True, exist_ok=False)
    directory = Path(__file__).resolve().parent
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=":4096:8", TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0")

    def step(script, *arguments):
        command = [sys.executable, str(directory / script), *map(str, arguments)]
        print("Running: " + shlex.join(command), flush=True)
        try:
            subprocess.run(command, cwd=directory, env=env, check=True)
        except subprocess.CalledProcessError as error:
            print(f"Stopped at {script} (exit {error.returncode}). Files are preserved under {root}.", file=sys.stderr)
            print("See README recovery instructions; this runner does not resume partial runs.", file=sys.stderr)
            raise SystemExit(error.returncode) from error

    assets = root / "assets"
    step("prepare.py", "--assets", assets, "--epochs", args.epochs)
    step("validate.py", "--assets", assets, "--output", root / "parity")
    for weight in args.weights:
        case = root / variant_name(weight)
        step(
            "job.py",
            "--assets",
            assets,
            "--output",
            case / "federation",
            "--trap-weight",
            weight,
            "--rounds",
            args.epochs,
        )
        step("check_coverage.py", case / "federation")
        step("evaluate.py", "--assets", assets, "--federation", case / "federation", "--output", case / "final")
    step("compare.py", "--runs", root, "--output", root / "comparison", "--weights", *args.weights)
    print(f"Walkthrough complete. Results: {root / 'comparison'}")


if __name__ == "__main__":
    main()
