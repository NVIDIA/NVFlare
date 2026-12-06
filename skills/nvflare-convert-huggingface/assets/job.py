# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runnable Hugging Face Trainer FedAvg job template for local validation.

This is the local simulation component of the conversion workflow. It
packages the adapted Trainer client and server model templates. Supply local
artifacts resolved by the separate snapshot preflight before launching it.

Running this file by default starts a local simulation and retains its job
configuration, logs, and results on disk. If ``--workspace_root`` is omitted, the job creates a private
``nvflare-hf-trainer-*`` directory under the system temporary directory. A
non-empty ``NVFLARE_SIMULATOR_WORKSPACE_ROOT``
takes precedence for the effective workspace root. The job prints the path to
the retained results under the job ID in that root.

Recipe construction temporarily changes the process working directory to the
job directory so relative files can be packaged. The original working directory
is restored on success or failure.

Copy this file beside ``client.py``, ``server_model.py``, and packaged
project-local modules such as ``model.py``. Adapt the client argument names and
capability-gated recipe options to the source project. Use
``resolve_source_local_path`` only for an inspected source argument that names a
local file or directory, and pass the inspected source-project root explicitly;
do not use it for Hub identifiers, URLs, or site-local paths. Keep the required
Recipe, packaging, and execution structure; do not replace local file names
with parent traversal paths.
"""

import argparse
import math
import os
import sys
import tempfile
from contextlib import contextmanager
from numbers import Integral, Real
from pathlib import Path

from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
from nvflare.recipe import SimEnv, set_per_site_config

DEFAULT_MAX_STEPS = 10
SOURCE_DIR = Path(__file__).resolve().parent


def resolve_source_local_path(value: str | Path, *, source_root: str | Path) -> Path:
    """Resolve a local path against its explicit inspected source-project root."""
    path = Path(value)
    if path.is_absolute():
        return path.resolve()

    root = Path(source_root).expanduser()
    if not root.is_absolute():
        raise ValueError("source_root must be an absolute path")
    return (root / path).resolve()


@contextmanager
def _source_directory():
    """Use the job directory for relative files and restore the caller's working directory on exit."""
    original_cwd = Path.cwd()
    os.chdir(SOURCE_DIR)
    try:
        yield
    finally:
        os.chdir(original_cwd)


def _simulation_workspace(workspace_root):
    """Use the supplied workspace or create a private temporary directory.

    Retain the default directory on disk after the simulation for result inspection.
    """
    if workspace_root is not None:
        return workspace_root
    workspace = Path(tempfile.mkdtemp(prefix="nvflare-hf-trainer-"))
    print(
        f"Created temporary simulation workspace {workspace}. The directory and its files will be retained after the run.",
        file=sys.stderr,
        flush=True,
    )
    return workspace


def _positive_int_arg(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _positive_float_arg(value: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a finite positive number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return parsed


def build_train_args(
    model_name_or_path: str,
    num_clients: int,
    *,
    max_steps: int | None = None,
    num_train_epochs: float | None = None,
    preserve_source_budget: bool = False,
) -> str | list[str]:
    """Build arguments consumed by the generated client's strict parser."""
    model_arg = str(model_name_or_path)
    if not model_arg.strip():
        raise ValueError("model_name_or_path must be non-empty")
    if preserve_source_budget and (max_steps is not None or num_train_epochs is not None):
        raise ValueError("preserve_source_budget cannot be combined with max_steps or num_train_epochs")
    if max_steps is not None and num_train_epochs is not None:
        raise ValueError("specify only one of max_steps or num_train_epochs")
    if max_steps is not None and (isinstance(max_steps, bool) or not isinstance(max_steps, Integral) or max_steps <= 0):
        raise ValueError("max_steps must be a positive integer")
    if num_train_epochs is not None and (
        isinstance(num_train_epochs, bool)
        or not isinstance(num_train_epochs, Real)
        or not math.isfinite(num_train_epochs)
        or num_train_epochs <= 0
    ):
        raise ValueError("num_train_epochs must be a finite positive number")

    args = [
        "--model_name_or_path",
        model_arg,
        "--num_clients",
        str(num_clients),
    ]
    if not preserve_source_budget:
        if max_steps is None and num_train_epochs is None:
            max_steps = DEFAULT_MAX_STEPS
        if max_steps is not None:
            args.extend(("--max_steps", str(max_steps)))
        else:
            args.extend(("--num_train_epochs", str(num_train_epochs), "--max_steps", "-1"))
    if any(char.isspace() for char in model_arg):
        return args
    return " ".join(args)


def build_recipe(
    *,
    name: str,
    model_name_or_path: str,
    num_clients: int,
    num_rounds: int,
    key_metric: str = "",
    max_steps: int | None = None,
    num_train_epochs: float | None = None,
    preserve_source_budget: bool = False,
    per_site_config: dict[str, dict] | None = None,
    recipe_options: dict | None = None,
):
    """Build FedAvg using only options confirmed by ``recipe show``."""
    train_args = build_train_args(
        model_name_or_path,
        num_clients,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        preserve_source_budget=preserve_source_budget,
    )
    options = dict(recipe_options or {})
    if "per_site_config" in options:
        raise ValueError(
            "pass per_site_config to build_recipe instead of using the deprecated recipe constructor option"
        )
    if isinstance(per_site_config, dict) and any(
        isinstance(site_config, dict) and "train_script" in site_config for site_config in per_site_config.values()
    ):
        raise ValueError(
            "per_site_config must use the shared train_script='client.py'; "
            "site-specific train_script overrides are not supported by this job template"
        )

    with _source_directory():
        recipe = FedAvgRecipe(
            name=name,
            model={
                "class_path": "server_model.ServerModel",
                "args": {"model_name_or_path": model_name_or_path},
            },
            min_clients=num_clients,
            num_rounds=num_rounds,
            train_script="client.py",
            train_args=train_args,
            key_metric=key_metric,
            **options,
        )
        if per_site_config is not None:
            set_per_site_config(recipe, per_site_config)
        recipe.add_server_file(str(SOURCE_DIR / "server_model.py"))
        recipe.add_server_file(str(SOURCE_DIR / "model.py"))
        recipe.add_client_file(str(SOURCE_DIR / "client.py"))
        recipe.add_client_file(str(SOURCE_DIR / "model.py"))
    return recipe


def build_sim_env(
    num_clients: int,
    workspace_root: Path,
    *,
    per_site_config: dict[str, dict] | None = None,
) -> SimEnv:
    """Build a simulator environment with exactly one client-topology owner."""
    if per_site_config is None:
        return SimEnv(
            num_clients=num_clients,
            workspace_root=str(workspace_root),
        )

    clients = list(per_site_config)
    if not clients or len(clients) != num_clients:
        raise ValueError(f"Inconsistent number of clients: expected {num_clients} named sites, got {len(clients)}")
    return SimEnv(
        clients=clients,
        workspace_root=str(workspace_root),
    )


def main():
    """Execute the generated job and report where it wrote its artifacts."""
    # Importing the Recipe API before parsing lets it consume --export and
    # --export-dir; this parser owns only the generated job's local options.
    parser = argparse.ArgumentParser(
        description=(
            "Run a local Hugging Face Trainer FedAvg simulation and retain its configuration, logs, and results "
            "under --workspace_root or a private system temporary directory."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("--name", default="hf-trainer-fedavg")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--num_clients", type=_positive_int_arg, default=2)
    parser.add_argument("--num_rounds", type=_positive_int_arg, default=2)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--max_steps", type=_positive_int_arg)
    budget.add_argument("--num_train_epochs", type=_positive_float_arg)
    budget.add_argument("--preserve_source_budget", action="store_true")
    parser.add_argument(
        "--key_metric",
        default="",
        help="exact higher-is-better server metric key; leave empty to disable best-model selection",
    )
    parser.add_argument(
        "--workspace_root",
        type=Path,
        default=None,
        help=(
            "simulation workspace path. If omitted, the job creates a private directory under the system temporary "
            "directory and retains it after the run for result inspection."
        ),
    )
    args = parser.parse_args()

    required_files = ("client.py", "server_model.py", "model.py")
    missing_files = [name for name in required_files if not (SOURCE_DIR / name).is_file()]
    if missing_files:
        parser.error(f"prepare {', '.join(missing_files)} beside job.py before launching the job")

    recipe = build_recipe(
        name=args.name,
        model_name_or_path=args.model_name_or_path,
        num_clients=args.num_clients,
        num_rounds=args.num_rounds,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        preserve_source_budget=args.preserve_source_budget,
        key_metric=args.key_metric,
    )
    workspace_root = _simulation_workspace(args.workspace_root)
    sim_env = build_sim_env(args.num_clients, workspace_root)
    print(
        f"Simulation workspace: {sim_env.workspace_root}. Local runs write and retain job configuration, logs, "
        "and results there. Review these artifacts for site-derived information before sharing them.",
        file=sys.stderr,
        flush=True,
    )
    run = recipe.execute(sim_env)
    print("Job Status is:", run.get_status())
    print("Result can be found in:", run.get_result())


if __name__ == "__main__":
    main()
