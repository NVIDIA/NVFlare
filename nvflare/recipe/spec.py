# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Dict, List, Optional, Union

from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE
from nvflare.apis.filter import Filter
from nvflare.app_common.widgets.convert_to_fed_event import FED_EVENT_PREFIX, ConvertToFedEvent
from nvflare.app_common.widgets.decomposer_reg import DecomposerRegister
from nvflare.fuel.utils.fobs import Decomposer
from nvflare.fuel.utils.job_secret_scanner import warn_on_potential_secrets_in_job_dir
from nvflare.fuel.utils.secret_utils import (
    warn_on_potential_secrets,
    warn_on_unsupported_secret_ref_keys,
    warn_on_unsupported_secret_refs,
    warn_on_unsupported_secret_refs_outside_keys,
)
from nvflare.job_config.api import FedJob
from nvflare.job_config.defs import FilterType
from nvflare.job_config.fed_app_config import ClientAppConfig
from nvflare.recipe import _args, _run_summary

# Preserve the existing public default while keeping argument handling private.
DEFAULT_EXPORT_DIR = _args.DEFAULT_EXPORT_DIR


class ExecEnv(ABC):

    def __init__(self, extra: Optional[dict] = None):
        """Constructor of ExecEnv

        Args:
            extra: a dict of extra properties
        """
        if _args._RECIPE_ARG_ERROR:
            raise ValueError(_args._RECIPE_ARG_ERROR)
        if extra is None:
            extra = {}
        if not isinstance(extra, dict):
            raise ValueError(f"extra must be dict but got {type(extra)}")
        self.extra = extra
        self._log_config_override = _args._RECIPE_LOG_CONFIG

    def get_extra_prop(self, prop_name: str, default=None):
        """Get the specified extra property.

        Args:
            prop_name: name of the property
            default: the default value to return if the named property does not exist.

        Returns: value of the property or the default

        """
        return self.extra.get(prop_name, default)

    @abstractmethod
    def deploy(self, job: FedJob) -> str:
        """Deploy a FedJob and return an execution response.

        Args:
            job: The FedJob to deploy.

        Returns:
            str: The job ID.
        """
        pass

    @abstractmethod
    def get_job_status(self, job_id: str) -> Optional[str]:
        """Get the status of a job.

        Args:
            job_id: The job ID to check status for.

        Returns:
            Optional[str]: The status of the job, or None if not supported.
        """
        pass

    @abstractmethod
    def abort_job(self, job_id: str) -> None:
        """Abort a running job.

        Args:
            job_id: The job ID to abort.
        """
        pass

    @abstractmethod
    def get_job_result(self, job_id: str, timeout: float = 0.0, outputs_only: bool = False) -> Optional[str]:
        """Get the result workspace of a job.

        Args:
            job_id: The job ID to get results for.
            timeout: The timeout for the job to complete. Defaults to 0.0 (no timeout).
            outputs_only: download only the files the job produced on the server, without the submitted job, its
                config and code, or the logs, where the environment downloads the result.
                ``Run`` passes this argument only when it is True, so an environment written before it existed
                keeps working.

        Returns:
            Optional[str]: The result workspace path if job completed, None if still running or stopped early.
        """
        pass

    def stop(self, clean_up: bool = False) -> None:
        """Stop the execution environment and optionally clean up resources.

        This method is called after job execution to ensure proper cleanup.
        Default implementation is a no-op. Override in subclasses that need cleanup.

        Args:
            clean_up: If True, remove workspace and temporary files after stopping.
                      If False, only stop running processes but preserve workspace.
                      Defaults to False.
        """
        pass


class Recipe(ABC):

    _SECRET_PARAMETER_ATTRS = (
        "train_args",
        "eval_args",
        "task_args",
        "command",
        "task_data",
        "task_meta",
        "per_site_config",
        "server_config_overrides",
        "client_config_overrides",
        "optimizer_args",
        "lr_scheduler_args",
        "xgb_params",
        "statistic_configs",
        "extra_env",
        "run_config",
        "device_training_params",
    )

    _UNSUPPORTED_SECRET_REF_ATTRS = frozenset(
        {
            "task_data",
            "task_meta",
            "server_config_overrides",
            "optimizer_args",
            "lr_scheduler_args",
            "xgb_params",
            "statistic_configs",
            "extra_env",
            "run_config",
            "device_training_params",
            "per_site_config",
        }
    )

    _SUPPORTED_PER_SITE_SECRET_REF_KEYS = None

    def __init__(self, job: FedJob, *, keep_model_history: bool = False, model_history_interval: int = 1):
        """This is base class of a recipe. Recipes are implemented by jobs.
        A concrete recipe must provide the job for recipe implementation.

        Security contract -- no secrets in recipe parameters:
            Recipe parameters (``train_args``, ``task_args``, ``eval_args``,
            ``per_site_config``, config overrides, dicts passed to
            ``add_client_config``/``add_server_config``, exec params, etc.) can be written in
            clear text into generated job configuration. These parameters and their nested
            values must never contain actual passwords, API keys, tokens, private keys, or
            other credentials. Instead, read secrets from site environment variables or
            mounted secret files inside your code, or pass a placeholder created with
            :func:`nvflare.recipe.secrets.secret_ref` or
            :func:`nvflare.recipe.secrets.secret_file_ref` at a supported runtime boundary.
            See :mod:`nvflare.recipe.secrets` for the supported parameter locations.

            Before export or run, recipes scan their parameters with heuristics and emit
            :class:`nvflare.recipe.secrets.PotentialSecretWarning` when a value looks like an
            actual secret. The scan is best-effort: absence of a warning does not prove a
            parameter is safe to share.

        Args:
            job: the job that implements the recipe.
            keep_model_history: Retain round-numbered native checkpoints. Defaults to False.
            model_history_interval: Positive history interval in rounds. Defaults to 1.
        """
        from nvflare.app_common.widgets.model_history import validate_model_history

        validate_model_history(keep_model_history, model_history_interval)
        self.keep_model_history = keep_model_history
        self.model_history_interval = model_history_interval
        self._model_history_configured = False
        self._job = job
        self.name = job.name
        self._configured_site_names = None
        self._client_apps_prepared = False
        self._cse_added = False
        self._tracking_receiver_events = []  # event types accepted by each tracking receiver
        warn_on_potential_secrets(getattr(job, "name", None), context="recipe parameter 'name'")

    def _warn_potential_secrets_in_params(self):
        """Warn if common recipe parameters look like they contain actual secret values.

        Runs immediately before export or run on conventional parameter attributes that
        concrete recipes retain. Recipes that transform a parameter before calling this
        constructor validate that original value explicitly.
        """
        for attr in self._SECRET_PARAMETER_ATTRS:
            value = getattr(self, attr, None)
            if value is not None:
                context = f"recipe parameter '{attr}'"
                warn_on_potential_secrets(value, context=context)
                if attr in self._UNSUPPORTED_SECRET_REF_ATTRS:
                    if attr == "per_site_config" and self._SUPPORTED_PER_SITE_SECRET_REF_KEYS is not None:
                        warn_on_unsupported_secret_refs_outside_keys(
                            value,
                            supported_value_keys=self._SUPPORTED_PER_SITE_SECRET_REF_KEYS,
                            supported_value_depth=2,
                            context=context,
                        )
                    else:
                        warn_on_unsupported_secret_refs(value, context=context)

    def process_env(self, env: ExecEnv):
        """Process environment-specific configuration.

        Subclasses can override to add environment-specific processing.
        Script validation is handled by each ExecEnv subclass in deploy().
        """
        pass

    def set_per_site_config(self, config: Dict[str, Dict]) -> None:
        """Set helper-provided per-site configuration for this recipe.

        The generic helper validates only the site-keyed shape. Recipes that
        need to map fields into generated app config, command arguments, data
        loaders, or validators should override ``_apply_per_site_config``.
        Client topology is prepared later, before the first client-targeted
        customization or before export or execution.

        Per-site config values end up in the generated job configuration in clear
        text and must never contain actual secret values; see the Recipe class
        docstring for the recommended alternatives.
        """
        if not isinstance(config, dict):
            raise TypeError(f"per-site config must be a dict, got {type(config).__name__}")
        if not config:
            raise ValueError("per-site config must not be empty")
        for site_name, site_config in config.items():
            if not isinstance(site_name, str):
                raise TypeError(f"per-site config key must be a str, got {type(site_name).__name__}")
            if not isinstance(site_config, dict):
                raise TypeError(
                    f"per-site config for site {site_name!r} must be a dict, got {type(site_config).__name__}"
                )
        if self._configured_site_names is not None:
            raise RuntimeError("per-site config has already been applied to this recipe")
        if self._client_apps_prepared:
            raise RuntimeError(
                "per-site config must be applied immediately after recipe construction and before client "
                "configuration, files, filters, or components are added"
            )

        warn_on_potential_secrets(config, context="per_site_config")
        if self._SUPPORTED_PER_SITE_SECRET_REF_KEYS is not None:
            warn_on_unsupported_secret_refs_outside_keys(
                config,
                supported_value_keys=self._SUPPORTED_PER_SITE_SECRET_REF_KEYS,
                supported_value_depth=2,
                context="per_site_config",
            )
        else:
            warn_on_unsupported_secret_refs(config, context="per_site_config")
        # Copy each site's dictionary so deferred client preparation cannot be
        # changed by later mutation of the caller's config. Values such as data
        # loader objects intentionally retain their identity.
        config_snapshot = {site_name: dict(site_config) for site_name, site_config in config.items()}
        configured_site_names = tuple(config_snapshot)
        self._apply_per_site_config(config_snapshot)
        self._configured_site_names = configured_site_names

    def _apply_per_site_config(self, config: Dict[str, Dict]) -> None:
        """Validate and store recipe-specific per-site configuration.

        Client apps must not be added here. Recipes with configurable client
        topology should create them in ``_prepare_client_apps`` instead.
        """
        pass

    def _prepare_client_apps(self) -> None:
        """Create this recipe's client apps before client customization or use."""
        pass

    def _ensure_client_apps_prepared(self) -> None:
        """Prepare client apps once, after per-site configuration is known."""
        if self._client_apps_prepared:
            return

        self._prepare_client_apps()
        self._client_apps_prepared = True

    def _add_client_metric_streaming(self) -> None:
        """Make client apps send their metrics to the server's tracking receivers.

        Runs after finalize(), when all client apps exist. A converter is added only when a receiver
        accepts client metrics that no existing converter sends it. Otherwise the metrics would be sent
        for nothing or recorded twice.
        """
        event = FED_EVENT_PREFIX + ANALYTIC_EVENT_TYPE
        for target, app in self._job._deploy_map.items():
            if not isinstance(app.app_config, ClientAppConfig):
                continue
            sent = {
                component.fed_event_prefix + ANALYTIC_EVENT_TYPE
                for component in app.app_config.components.values()
                if isinstance(component, ConvertToFedEvent) and ANALYTIC_EVENT_TYPE in component.events_to_convert
            }
            if any(event in accepted and sent.isdisjoint(accepted) for accepted in self._tracking_receiver_events):
                self._job.to(ConvertToFedEvent([ANALYTIC_EVENT_TYPE]), target, id="event_to_fed")

    def _validate_before_use(self) -> None:
        """Validate recipe state immediately before export or execution."""
        pass

    def configured_sites(self) -> List[str]:
        """Return site keys configured through the helper or legacy constructor config.

        This reports configured site names only. It does not infer sites from job
        metadata, validate production enrollment, or indicate which clients are
        connected in the execution environment.
        """
        configured_site_names = getattr(self, "_configured_site_names", None)
        if configured_site_names is not None:
            return list(configured_site_names)

        legacy_per_site_config = getattr(self, "per_site_config", None)
        if isinstance(legacy_per_site_config, dict):
            return list(legacy_per_site_config.keys())

        return []

    @contextmanager
    def _temporary_exec_params(
        self, server_exec_params: Optional[dict] = None, client_exec_params: Optional[dict] = None
    ):
        """Check recipe secret inputs, then delegate temporary job parameters."""
        if server_exec_params:
            warn_on_potential_secrets(server_exec_params, context="server_exec_params")
            warn_on_unsupported_secret_ref_keys(server_exec_params, context="server_exec_params")
        if client_exec_params:
            warn_on_potential_secrets(client_exec_params, context="client_exec_params")
            warn_on_unsupported_secret_ref_keys(client_exec_params, context="client_exec_params")

        with self._job.temporary_exec_params(server_exec_params, client_exec_params):
            yield

    def _add_to_client_apps(self, obj, clients: Optional[List[str]] = None, **kwargs):
        """Add an object to client apps, preserving existing per-site structure.

        Args:
            obj: Object to add to clients.
            clients: Optional list of specific client names. If None, applies to all clients.
            **kwargs: Extra options forwarded to `job.to()`/`job.to_clients()`.

        Raises:
            TypeError: If clients is not a list.
            ValueError: If clients is empty or contains a non-client name; if specific
                clients are targeted while the recipe's client app applies to all clients
                (per-site placement cannot be expressed in the generated job in that
                topology); or if clients names a site with no existing client app while
                per-site client apps exist (that would deploy a bare, executor-less app
                to that site).
        """
        from nvflare.apis.job_def import ALL_SITES, SERVER_SITE_NAME
        from nvflare.job_config.defs import JobTargetType

        # Validate the selector before materializing topology so an invalid call
        # does not close the set_per_site_config() configuration window.
        if clients is not None:
            if not isinstance(clients, list):
                raise TypeError(f"clients must be a list of client names, got {type(clients).__name__}")
            if not clients:
                raise ValueError("clients must not be empty; omit it to apply to all clients")
            for client in clients:
                if not isinstance(client, str) or client in (ALL_SITES, SERVER_SITE_NAME):
                    raise ValueError(f"invalid client name {client!r}: client names must name specific client sites")

        self._ensure_client_apps_prepared()

        # FedJob has no public API to list per-site deploy targets, so we inspect
        # private deploy map to preserve existing per-site client topology.
        deploy_map = getattr(self._job, "_deploy_map", {})
        existing_client_sites = [
            target
            for target in deploy_map.keys()
            if target not in [ALL_SITES, SERVER_SITE_NAME]
            and JobTargetType.get_target_type(target) == JobTargetType.CLIENT
        ]
        if clients is None:
            if existing_client_sites:
                for site in existing_client_sites:
                    self._job.to(obj, site, **kwargs)
            else:
                self._job.to_clients(obj, **kwargs)
        else:
            if ALL_SITES in deploy_map:
                # The generated job has one client app deployed to all clients. Exporting
                # both an all-clients app and per-site apps is not expressible (the
                # all-clients app wins and per-site apps are dropped), so fail loudly
                # instead of silently losing the placement.
                raise ValueError(
                    "cannot target specific clients: this recipe's client app applies to all clients. "
                    "Call set_per_site_config immediately after constructing a recipe that supports it, "
                    "or omit clients to apply to all clients."
                )
            if existing_client_sites:
                # Targeting a site with no app would create a bare, executor-less app for
                # that site in the exported job — the same class of quiet misconfiguration
                # as the ALL_SITES case above, so fail loudly instead.
                unknown = [c for c in clients if c not in existing_client_sites]
                if unknown:
                    raise ValueError(
                        f"unknown client site(s) {unknown}: this recipe has per-site client apps "
                        f"only for {sorted(existing_client_sites)}"
                    )
            for client in clients:
                self._job.to(obj, client, **kwargs)

    def finalize(self):
        """Called to finalize the setup of the recipe.

        Returns:

        """
        if self.keep_model_history and not self._model_history_configured:
            from nvflare.app_common.abstract.learnable_persistor import LearnablePersistor
            from nvflare.app_common.abstract.model_persistor import ModelPersistor
            from nvflare.app_common.widgets.model_history import ModelHistory

            persistors = [
                component
                for app in self._job._deploy_map.values()
                for component in app.app_config.components.values()
                if isinstance(component, LearnablePersistor)
            ]
            if not persistors:
                # Without a persistor the controller writes its own file and never calls the history hook.
                raise ValueError("keep_model_history=True requires a model persistor, but this recipe has none")
            for component in persistors:
                if (
                    not isinstance(component, ModelPersistor)
                    or type(component).save_model_history is ModelPersistor.save_model_history
                ):
                    raise ValueError(f"{type(component).__name__} does not support model history")
            self._job.to_server(ModelHistory(self.model_history_interval), id="model_history_policy")
            self._add_to_client_apps(ModelHistory(self.model_history_interval), id="model_history_policy")
            self._model_history_configured = True

    def add_client_input_filter(
        self, filter: Filter, tasks: str | list[str] | None = None, clients: Optional[List[str]] = None
    ):
        """Add a filter to clients for incoming tasks from the server.

        Args:
            filter: the filter to be added
            tasks: A task name or list of names. None selects the ``*`` wildcard. Exact task names take precedence.
            clients: client names to add, if None, all clients will be added.

        Returns: None

        """
        self._add_to_client_apps(filter, clients=clients, filter_type=FilterType.TASK_DATA, tasks=tasks)

    def add_client_output_filter(
        self, filter: Filter, tasks: str | list[str] | None = None, clients: Optional[List[str]] = None
    ):
        """Add a filter to clients for outgoing result to server.

        Args:
            filter: the filter to be added
            tasks: A task name or list of names. None selects the ``*`` wildcard. Exact task names take precedence.
            clients: client names to add, if None, all clients will be added.

        Returns: None

        """
        self._add_to_client_apps(filter, clients=clients, filter_type=FilterType.TASK_RESULT, tasks=tasks)

    def add_client_config(self, config: Dict, clients: Optional[List[str]] = None):
        """Add top-level configuration parameters to config_fed_client.json.

        The config values are written in clear text into the generated
        ``config_fed_client.json`` and must never contain actual secret values;
        a ``PotentialSecretWarning`` is emitted for values that look like secrets.
        See the Recipe class docstring for the recommended alternatives.

        Args:
            config: Dictionary of configuration parameters to add.
            clients: Optional list of specific client names. If None, applies to all clients.

        Raises:
            TypeError: If config is not a dictionary.
        """
        if not isinstance(config, dict):
            raise TypeError(f"config must be a dict, got {type(config).__name__}")

        warn_on_potential_secrets(config, context="add_client_config config")
        warn_on_unsupported_secret_ref_keys(config, context="add_client_config config")
        self._add_to_client_apps(config, clients=clients)

    def add_client_file(self, file_path: str, clients: Optional[List[str]] = None, *, dest_dir: Optional[str] = None):
        """Add a file or directory to client apps.

        The file will be added to the client's custom directory and bundled with the job.
        Can be a script, configuration file, or any resource needed by clients.

        Args:
            file_path: Path to the file or directory to add to clients.
            clients: Optional list of specific client names. If None, applies to all clients.
            dest_dir: Relative destination within custom. Directory contents are copied into it;
                use the package name to preserve its root (e.g. dest_dir="my_package"). If omitted,
                existing placement and Python import scanning are preserved. Directory copies exclude
                __pycache__, *.pyc, and *.pyo. Explicit destinations copy resources without import scanning.

        Raises:
            TypeError: If file_path is not a string.

        Example:
            # Add a wrapper script to all clients
            recipe.add_client_file("client_wrapper.sh")

            # Add a script to specific clients
            recipe.add_client_file("custom_script.py", clients=["site1", "site2"])
        """
        if not isinstance(file_path, str):
            raise TypeError(f"file_path must be a str, got {type(file_path).__name__}")

        self._add_to_client_apps(self._prepare_file_source(file_path, dest_dir), clients=clients)

    def add_server_output_filter(self, filter: Filter, tasks: str | list[str] | None = None):
        """Add a filter to the server for outgoing tasks to clients.

        Args:
            filter: the filter to be added
            tasks: A task name or list of names. None selects the ``*`` wildcard. Exact task names take precedence.

        Returns: None

        """
        self._job.to_server(filter, filter_type=FilterType.TASK_DATA, tasks=tasks)

    def add_server_input_filter(self, filter: Filter, tasks: str | list[str] | None = None):
        """Add a filter to server for incoming task result from clients. .

        Args:
            filter: the filter to be added
            tasks: A task name or list of names. None selects the ``*`` wildcard. Exact task names take precedence.

        Returns: None

        """
        self._job.to_server(filter, filter_type=FilterType.TASK_RESULT, tasks=tasks)

    def add_server_config(self, config: Dict):
        """Add top-level configuration parameters to config_fed_server.json.

        The config values are written in clear text into the generated
        ``config_fed_server.json`` and must never contain actual secret values;
        a ``PotentialSecretWarning`` is emitted for values that look like secrets.
        See the Recipe class docstring for the recommended alternatives.

        Args:
            config: Dictionary of configuration parameters to add.

        Raises:
            TypeError: If config is not a dictionary.
        """
        if not isinstance(config, dict):
            raise TypeError(f"config must be a dict, got {type(config).__name__}")

        warn_on_potential_secrets(config, context="add_server_config config")
        warn_on_unsupported_secret_ref_keys(config, context="add_server_config config")
        self._job.to_server(config)

    def add_server_file(self, file_path: str, *, dest_dir: Optional[str] = None):
        """Add a file or directory to server app.

        The file will be added to the server's custom directory and bundled with the job.
        Can be a script, configuration file, or any resource needed by the server.

        Args:
            file_path: Path to the file or directory to add to server.
            dest_dir: Relative destination within custom. Directory contents are copied into it;
                use the package name to preserve its root (e.g. dest_dir="my_package"). If omitted,
                existing placement and Python import scanning are preserved. Directory copies exclude
                __pycache__, *.pyc, and *.pyo. Explicit destinations copy resources without import scanning.

        Raises:
            TypeError: If file_path is not a string.

        Example:
            # Add a wrapper script to server
            recipe.add_server_file("server_wrapper.sh")
        """
        if not isinstance(file_path, str):
            raise TypeError(f"file_path must be a str, got {type(file_path).__name__}")

        self._job.to_server(self._prepare_file_source(file_path, dest_dir))

    @staticmethod
    def _prepare_file_source(file_path: str, dest_dir: Optional[str]):
        if dest_dir is None:
            return file_path
        if not isinstance(dest_dir, str):
            raise TypeError(f"dest_dir must be a str, got {type(dest_dir).__name__}")
        if ".." in dest_dir.replace("\\", "/").split("/"):
            raise ValueError("dest_dir must not contain parent directory traversal")
        from nvflare.job_config.file_source import FileSource

        return FileSource(file_path, dest_dir=dest_dir)

    @staticmethod
    def _get_full_class_name(obj):
        """
        Returns the fully qualified name of an object.
        """
        cls = type(obj)
        module = cls.__module__
        qualname = cls.__qualname__
        if module == "builtins":  # For built-in types like int, str, etc.
            return qualname
        return f"{module}.{qualname}"

    def enable_log_streaming(self, *file_names: str) -> None:
        """Enable live log streaming from clients to the server while the job runs.

        Adds one ``JobLogStreamer`` per file name to clients and a single
        ``JobLogReceiver`` to the server. Streaming is still gated per-site by
        ``allow_log_streaming`` in ``resources.json``.

        Args:
            *file_names: log file base names to stream. If omitted, defaults to
                ``"log.json"``.

        Example::

            recipe.enable_log_streaming()                     # streams log.json
            recipe.enable_log_streaming("log.txt")            # streams a single file
            recipe.enable_log_streaming("log.json", "log.txt")  # streams both
        """
        from nvflare.app_common.logging.job_log_receiver import JobLogReceiver
        from nvflare.app_common.logging.job_log_streamer import JobLogStreamer

        if not file_names:
            file_names = ("log.json",)

        for name in file_names:
            self._add_to_client_apps(JobLogStreamer(log_file_name=name))
        self._job.to_server(JobLogReceiver())

    def add_decomposers(self, decomposers: List[Union[str, Decomposer]]):
        """Add decomposers to the job

        Args:
            decomposers: spec of decomposers. Can be class names or Decomposer objects

        Returns: None

        """
        if not decomposers:
            return

        class_names = []
        for d in decomposers:
            if isinstance(d, str):
                # class name
                class_names.append(d)
            elif isinstance(d, Decomposer):
                class_names.append(self._get_full_class_name(d))
            else:
                raise TypeError(f"decomposer must be str or Decomposer, got {type(d).__name__}")

        self._job.to_server(DecomposerRegister(class_names), id="decomposer_reg")
        self._add_to_client_apps(DecomposerRegister(class_names), id="decomposer_reg")

    def _warn_potential_secrets_in_exported_job(self, job_dir: str) -> None:
        """Scan the exported job's generated config files for secret-looking values.

        This is a last-line best-effort check on the artifacts actually produced;
        it does not redact values or make a job folder safe. Only generated JSON
        config files are scanned -- user code bundled under ``custom/`` is not.
        """
        warn_on_potential_secrets_in_job_dir(
            job_dir=job_dir,
            job_name=getattr(self._job, "name", None),
            context="exported job file",
        )

    def export(
        self,
        job_dir: str,
        server_exec_params: Optional[dict] = None,
        client_exec_params: Optional[dict] = None,
        env: Optional[ExecEnv] = None,
    ):
        """Export the recipe to a job definition.

        Recipe parameters can appear in the exported job folder in clear text. Generated
        config files are scanned and a ``PotentialSecretWarning`` is emitted for values that
        look like actual secrets. This best-effort scan does not redact values or prove that
        an export is safe; callers must follow the Recipe no-secret contract. See the Recipe
        class docstring for how to pass references instead.

        Args:
            job_dir: directory where the job will be exported to.
            server_exec_params: execution params for the server
            client_exec_params: execution params for clients
            env: the environment that the exported job will be running in

        Returns: None

        """
        self._validate_before_use()
        self._ensure_client_apps_prepared()
        self.finalize()
        self._add_client_metric_streaming()
        self._warn_potential_secrets_in_params()
        with self._temporary_exec_params(server_exec_params=server_exec_params, client_exec_params=client_exec_params):
            if env is not None:
                self.process_env(env)
            self._job.export_job(job_dir)
        self._warn_potential_secrets_in_exported_job(job_dir)

    def run(
        self, env: ExecEnv, server_exec_params: Optional[dict] = None, client_exec_params: Optional[dict] = None
    ) -> "Run":
        """Run the recipe in a specified execution environment.

        Args:
            env: the execution environment
            server_exec_params: execution params for the server
            client_exec_params: execution params for clients

        Returns: Run to get job ID and execution results

        """
        self._validate_before_use()
        self._ensure_client_apps_prepared()
        self.finalize()
        self._add_client_metric_streaming()
        self._warn_potential_secrets_in_params()
        with self._temporary_exec_params(server_exec_params=server_exec_params, client_exec_params=client_exec_params):
            self.process_env(env)
            return _run_summary.run_recipe_job(self._job, env)

    def execute(
        self,
        env: ExecEnv,
        server_exec_params: Optional[dict] = None,
        client_exec_params: Optional[dict] = None,
    ) -> Optional["Run"]:
        """Execute or export the recipe based on command-line flags.

        Transparently checks sys.argv for ``--export`` / ``--export-dir`` without
        interfering with the caller's own argument parser.

        * ``python job.py``                         → run the job
        * ``python job.py --export``                → export to ``./fl_job``
        * ``python job.py --export --export-dir X`` → export to ``X``

        Args:
            env: the execution environment
            server_exec_params: execution params for the server
            client_exec_params: execution params for clients

        Returns:
            Run when executing; raises SystemExit(0) when exporting so callers
            need not guard against a None return value.
        """
        recipe_export, recipe_export_dir = _args._peek_recipe_args()
        if recipe_export:
            self.export(
                job_dir=recipe_export_dir,
                server_exec_params=server_exec_params,
                client_exec_params=client_exec_params,
                env=env,
            )
            print(f"Job exported to: {recipe_export_dir}")
            raise SystemExit(0)

        return self.run(env, server_exec_params=server_exec_params, client_exec_params=client_exec_params)
