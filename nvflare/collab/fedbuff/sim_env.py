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

"""Simulation environment that replays a FedBuff simulation plan."""

import json
import os
import tempfile
from urllib.parse import quote

from nvflare.apis.fl_constant import JobConstants
from nvflare.apis.job_def import SERVER_SITE_NAME
from nvflare.collab.fedbuff.recipe import FedBuffWorkflow
from nvflare.collab.fedbuff.simulation_plan import SIMULATION_PLAN_PROP, load_simulation_plan, validate_simulation_plan
from nvflare.collab.runtime.controller import CollabController
from nvflare.recipe.sim_env import SimEnv


class FedBuffSimEnv(SimEnv):
    """SimEnv that replays a FedBuff simulation plan (experimental).

    The recipe stays the same for every environment: run it with this environment to
    replay ``simulation_plan`` (a dictionary or a JSON file path), or with ``SimEnv`` to run
    live. The plan applies only to FedBuff jobs, only for this environment's runs, and is
    never part of an exported job. Without a plan, this environment behaves like ``SimEnv``.
    """

    def __init__(self, *, simulation_plan: dict | str | os.PathLike | None = None, **sim_env_args):
        super().__init__(**sim_env_args)
        self.simulation_plan = _load_plan(simulation_plan)

    def deploy(self, job):
        if self.simulation_plan is None:
            return super().deploy(job)
        controller, mismatch = _fedbuff_controller(job)
        if mismatch:
            sections = ", ".join(f"'{key}'" for key in self.simulation_plan if key != "format_version")
            raise ValueError(
                f"FedBuffSimEnv simulation plan ({sections}) requires a FedBuffWorkflow; "
                f"job '{job.name}' does not run one: {mismatch}."
            )
        from nvflare.private.fed.server.job_meta_validator import MAX_CLIENTS

        job_config = job.job
        configured_min_clients = job_config.min_clients
        configured_meta_props = job_config.meta_props
        configured_props = controller.props
        # meta_props are written after min_clients, so a min_clients there is the job's effective floor.
        meta_min_clients = (configured_meta_props or {}).get("min_clients")
        if meta_min_clients is not None:
            # The job validator accepts any int-convertible value here, such as "2".
            if isinstance(meta_min_clients, bool):
                raise ValueError(f"invalid min_clients {meta_min_clients!r} in meta_props")
            try:
                meta_min_clients = int(meta_min_clients)
            except (TypeError, ValueError, OverflowError):
                raise ValueError(f"invalid min_clients {meta_min_clients!r} in meta_props") from None
        for value in (configured_min_clients, meta_min_clients):
            if value is not None and value > MAX_CLIENTS:
                # Validate the configured value before the replay cap hides it, as the simulator did.
                raise ValueError(f"min_clients {value} must be less than {MAX_CLIENTS}")
        fd, plan_path = tempfile.mkstemp(prefix="fedbuff_plan_", suffix=".json")  # owner-only file
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(self.simulation_plan, stream)
            # Only this launch's server config carries the plan path, as an app property of the
            # controller that runs the FedBuffWorkflow; the plan itself stays in the private file.
            # Percent-encoded so the server's {name} config substitution cannot rewrite the path.
            controller.props = {**(configured_props or {}), SIMULATION_PLAN_PROP: quote(plan_path)}
            # Replay maps logical clients onto the simulated pool, so the job floor
            # cannot exceed that pool (the rule the simulator used to apply).
            if configured_min_clients is not None:
                job_config.min_clients = min(configured_min_clients, self.num_clients)
            if meta_min_clients is not None:
                job_config.meta_props = {
                    **configured_meta_props,
                    "min_clients": min(meta_min_clients, self.num_clients),
                }
            return super().deploy(job)
        finally:
            job_config.min_clients = configured_min_clients
            job_config.meta_props = configured_meta_props
            controller.props = configured_props
            os.remove(plan_path)


def _load_plan(value) -> dict | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return validate_simulation_plan(value)
    if isinstance(value, (str, os.PathLike)):
        return load_simulation_plan(value)
    raise TypeError("simulation_plan must be a dictionary, a JSON file path, or None")


def _fedbuff_controller(job) -> tuple[CollabController | None, str | None]:
    """Return the CollabController that runs the job's FedBuffWorkflow, or why there is none."""
    # The plan is consumed only by the server object the job's CollabController runs, so check
    # that object, not every registered component. FedJob has no public accessor for an app's
    # components; read its deploy map only here.
    server_app = getattr(job, "_deploy_map", {}).get(SERVER_SITE_NAME)
    if server_app is None:
        return None, "the job has no server app"
    app_config = server_app.get_app_config()
    # Server parameters (including server_exec_params) are written over the generated server
    # config, so overriding these keys would replace what is checked below.
    overridden = [key for key in ("workflows", "components") if key in app_config.additional_params]
    if overridden:
        keys = ", ".join(repr(key) for key in overridden)
        return None, f"server parameters override {keys}, which replaces the checked workflow"
    # Files bundled into the server config folder are copied over the generated config.
    bundled = [
        src for src, dest_dir, folder in app_config.file_sources if _bundles_server_config(src, dest_dir, folder)
    ]
    if bundled:
        return None, f"a file bundled with the server app ({bundled[0]}) replaces the generated server config"
    workflows = [f"{type(wf.controller).__name__} '{wf.id}'" for wf in app_config.workflows]
    controllers = [wf.controller for wf in app_config.workflows if isinstance(wf.controller, CollabController)]
    if not controllers:
        return None, f"the server runs {', '.join(workflows) or 'no workflow'}, not a CollabController"
    if len(controllers) > 1:
        return None, f"the executing server object is ambiguous: the server runs {', '.join(workflows)}"
    server_obj_id = controllers[0].server_obj_id
    server_obj = app_config.components.get(server_obj_id)
    if server_obj is None:
        return None, f"the CollabController server object '{server_obj_id}' is missing"
    if not isinstance(server_obj, FedBuffWorkflow):
        return None, f"the CollabController runs server object '{server_obj_id}' of type {type(server_obj).__name__}"
    return controllers[0], None


def _bundles_server_config(src, dest_dir, app_folder_type) -> bool:
    # The server loads config/config_fed_server.json, which the generator writes at the config
    # root before copying bundled files; only a copy onto that file replaces it. Names are
    # compared case-insensitively because the copy overwrites it on a case-insensitive filesystem.
    if app_folder_type != "config" or os.path.normpath(dest_dir or ".") != ".":
        return False
    names = os.listdir(src) if os.path.isdir(src) else [os.path.basename(src)]
    return any(name.casefold() == JobConstants.SERVER_JOB_CONFIG for name in names)
