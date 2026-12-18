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

import copy
import importlib
import json
import os
import warnings
from importlib.util import find_spec
from typing import Any, Dict, List, Optional

from nvflare.apis.analytix import ANALYTIC_EVENT_TYPE, COLLAB_SCALAR_EVENT
from nvflare.apis.dxo import DataKind
from nvflare.apis.job_def import ALL_SITES, SERVER_SITE_NAME, USER_SETTABLE_JOB_META_KEYS, JobMetaKey
from nvflare.app_common.widgets.convert_to_fed_event import FED_EVENT_PREFIX, ConvertToFedEvent
from nvflare.app_common.widgets.streaming import AnalyticsReceiver
from nvflare.fuel.utils.class_utils import get_component_init_parameters
from nvflare.fuel.utils.secret_utils import warn_on_potential_secrets, warn_on_unsupported_secret_refs
from nvflare.job_config.api import FedJob, validate_target_name
from nvflare.job_config.fed_job_config import FedJobConfig
from nvflare.recipe.spec import Recipe

TRACKING_REGISTRY = {
    "mlflow": {
        "package": "mlflow",
        "receiver_module": "nvflare.app_opt.tracking.mlflow.mlflow_receiver",
        "receiver_class": "MLflowReceiver",
    },
    "tensorboard": {
        "package": "tensorboard",
        "receiver_module": "nvflare.app_opt.tracking.tb.tb_receiver",
        "receiver_class": "TBAnalyticsReceiver",
    },
    "wandb": {
        "package": "wandb",
        "receiver_module": "nvflare.app_opt.tracking.wandb.wandb_receiver",
        "receiver_class": "WandBReceiver",
    },
}

MODEL_LOCATOR_REGISTRY = {
    "pytorch": {
        "locator_module": "nvflare.app_opt.pt.file_model_locator",
        "locator_class": "PTFileModelLocator",
        "persistor_param": "pt_persistor_id",
    },
    "numpy": {
        "locator_module": "nvflare.app_common.np.np_model_locator",
        "locator_class": "NPModelLocator",
        "persistor_param": None,  # NPModelLocator doesn't use persistor_id
    },
    "tensorflow": {
        "locator_module": "nvflare.app_opt.tf.file_model_locator",
        "locator_class": "TFFileModelLocator",
        "persistor_param": "tf_persistor_id",
    },
}


# User-settable keys whose values are dicts keyed by site name with dict values.
_SITE_KEYED_META_KEYS = frozenset({JobMetaKey.RESOURCE_SPEC, JobMetaKey.CJ_RESOURCE_SPEC, JobMetaKey.JOB_LAUNCHER_SPEC})


def validate_aggregator_data_kind(
    *,
    data_kind: Optional[DataKind],
    recipe_name: str,
    data_kind_arg: str = "aggregator_data_kind",
    aggregator: Any = None,
    require_data_kind: bool = False,
    fixed_data_kind: bool = False,
) -> None:
    """Validate recipe-owned server aggregation data-kind settings.

    ``fixed_data_kind`` is for recipes such as FedOpt that do not expose the update-kind
    settings. Its error guidance tells users to replace or reconfigure their custom
    aggregator instead of suggesting recipe arguments they cannot change.

    This intentionally does not infer the client result kind from ``TransferType``.
    ``FLModel.params_type`` is the authoritative description of a client result, and a
    recipe cannot inspect an arbitrary training script at construction time.
    """
    declared_kind = getattr(aggregator, "expected_data_kind", None)
    if declared_kind is None:
        assembler = getattr(aggregator, "assembler", None)
        get_expected_data_kind = getattr(assembler, "get_expected_data_kind", None)
        if callable(get_expected_data_kind):
            declared_kind = get_expected_data_kind()

    if isinstance(declared_kind, dict):
        if len(declared_kind) != 1:
            raise ValueError(
                f"{recipe_name} cannot validate aggregator {type(aggregator).__name__}: "
                f"expected_data_kind declares {len(declared_kind)} entries, but the recipe expects a single "
                "model-update DataKind. Configure the aggregator with one expected_data_kind entry."
            )
        declared_kind = next(iter(declared_kind.values()))

    if declared_kind is not None:
        declared_kind = DataKind(declared_kind)
    if data_kind is not None:
        data_kind = DataKind(data_kind)
    else:
        data_kind = declared_kind

    if data_kind is None:
        if require_data_kind:
            raise ValueError(
                f"{recipe_name} requires {data_kind_arg} to be DataKind.WEIGHTS or DataKind.WEIGHT_DIFF "
                "when using its built-in aggregator."
            )
        return

    if data_kind not in (DataKind.WEIGHTS, DataKind.WEIGHT_DIFF):
        raise ValueError(
            f"{recipe_name} does not support {data_kind_arg}=DataKind.{data_kind.name}; "
            "use DataKind.WEIGHTS or DataKind.WEIGHT_DIFF."
        )

    if declared_kind not in (None, DataKind.WEIGHTS, DataKind.WEIGHT_DIFF):
        raise ValueError(
            f"{recipe_name} cannot use aggregator {type(aggregator).__name__}: it declares "
            f"expected_data_kind=DataKind.{declared_kind.name}, but the recipe supports only "
            "DataKind.WEIGHTS or DataKind.WEIGHT_DIFF. Configure the aggregator for a supported model-update kind."
        )

    if declared_kind is None or declared_kind == data_kind:
        return

    if fixed_data_kind:
        raise ValueError(
            f"{recipe_name} requires a custom aggregator configured with "
            f"expected_data_kind=DataKind.{data_kind.name}, but {type(aggregator).__name__} declares "
            f"expected_data_kind=DataKind.{declared_kind.name}. Configure the custom aggregator for "
            f"DataKind.{data_kind.name}, or omit it to use the built-in aggregator."
        )
    raise ValueError(
        f"{recipe_name} has incompatible server aggregation settings: "
        f"{data_kind_arg}=DataKind.{data_kind.name}, but aggregator "
        f"{type(aggregator).__name__} declares expected_data_kind=DataKind.{declared_kind.name}. "
        f"Use an aggregator configured for DataKind.{data_kind.name}, or set "
        f"{data_kind_arg}=DataKind.{declared_kind.name}."
    )


def merge_config_overrides(defaults: Dict[str, Any], overrides: Optional[Dict[str, Any]], name: str) -> Dict[str, Any]:
    """Return a shallow merge of recipe defaults and user overrides."""
    if overrides is None:
        return dict(defaults)
    if not isinstance(overrides, dict):
        raise TypeError(f"{name} must be a dict, but got {type(overrides).__name__}")
    for key in overrides:
        if not isinstance(key, str):
            raise TypeError(f"{name} keys must be strings, but got {type(key).__name__}")

    result = dict(defaults)
    result.update(overrides)
    return result


def _normalize_recipe_meta_key(key: Any) -> str:
    if not isinstance(key, JobMetaKey):
        raise TypeError(f"recipe meta key must be a JobMetaKey, got {type(key).__name__}")
    if key not in USER_SETTABLE_JOB_META_KEYS:
        raise ValueError(f"recipe meta key {key.value!r} cannot be set through set_recipe_meta")
    return key.value


def _normalize_recipe_meta_value(key: JobMetaKey, key_str: str, value: Any) -> Any:
    """Validate ``value`` against the key's shape contract and return a
    JSON-normalized, caller-independent copy.

    Per-key shapes: SCOPE is a plain string; RESOURCE_SPEC, CJ_RESOURCE_SPEC and JOB_LAUNCHER_SPEC
    are dicts keyed by site name with dict values; the remaining user-settable
    keys (CUSTOM_PROPS) are dicts. Catching shape errors here gives an immediate,
    contextual error instead of a late failure at server-side submission
    (JobMetaValidator) or job launch (e.g. PrivacyService scope lookup).

    For dict values, the round-trip through JSON validates nested
    serializability, rejects non-finite floats, and produces a value with
    exactly the semantics the generated ``meta.json`` will have (e.g. dict keys
    coerced to strings) with no aliasing to the caller's object -- so no
    separate ``deepcopy`` is needed.
    """
    if key is JobMetaKey.SCOPE:
        if not isinstance(value, str):
            raise TypeError(f"recipe meta value for key {key_str!r} must be a str, got {type(value).__name__}")
        return value
    # All other user-settable keys are dict-shaped.
    if key in _SITE_KEYED_META_KEYS:
        try:
            _validate_per_site_config_shape(value)
        except TypeError as e:
            raise TypeError(f"recipe meta value for key {key_str!r}: {e}") from None
    elif not isinstance(value, dict):
        raise TypeError(f"recipe meta value for key {key_str!r} must be a dict, got {type(value).__name__}")
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except TypeError as e:
        raise TypeError(f"recipe meta value for key {key_str!r} must be JSON-serializable: {e}") from e
    except ValueError as e:
        raise ValueError(f"recipe meta value for key {key_str!r} must be JSON-serializable: {e}") from e


def _get_recipe_job_config(recipe: Recipe) -> FedJobConfig:
    job = getattr(recipe, "_job", None)
    job_config = getattr(job, "job", None)
    if not isinstance(job_config, FedJobConfig):
        raise TypeError("recipe must be backed by a FedJob")
    return job_config


def set_recipe_meta(recipe: Recipe, key: JobMetaKey, value: Any) -> None:
    """Set one generated job metadata value through ``meta_props``.

    The key must be one of :data:`nvflare.apis.job_def.USER_SETTABLE_JOB_META_KEYS`.
    Keys with dedicated ``FedJob`` constructor fields, such as ``MIN_CLIENTS`` and
    ``MANDATORY_CLIENTS``, are not accepted here -- set those through the
    recipe/``FedJob`` constructor so the controller, scheduler, and metadata stay
    in sync. ``STUDY`` is not accepted either: the server assigns the study from
    the admin session's active study at job submission, so a recipe-set value
    would be silently overwritten.

    The value shape depends on the key: ``SCOPE`` takes a string;
    ``RESOURCE_SPEC``, ``CJ_RESOURCE_SPEC`` and ``JOB_LAUNCHER_SPEC`` take a dict keyed by site name
    with dict values; ``CUSTOM_PROPS`` takes a dict. Dict values must be
    completely JSON-serializable, cannot contain non-finite floats, and have
    their keys coerced to strings as they will appear in ``meta.json``. The
    value is stored in ``meta_props`` and replaces any existing ``meta_props``
    value for that key. Metadata is emitted in clear text in ``meta.json`` and
    must never contain actual secret values; see :mod:`nvflare.recipe.secrets`.
    """
    key_str = _normalize_recipe_meta_key(key)
    normalized_value = _normalize_recipe_meta_value(key, key_str, value)
    warn_on_potential_secrets(normalized_value, context=f"recipe metadata '{key_str}'")
    warn_on_unsupported_secret_refs(normalized_value, context=f"recipe metadata '{key_str}'")
    job_config = _get_recipe_job_config(recipe)

    # RESOURCE_SPEC also has a dedicated FedJobConfig field (populated via
    # add_resource_spec). meta.json is generated by merging meta_props last, so a
    # meta_props value silently replaces any per-site specs registered there. Warn
    # rather than merge, since the two shapes are not guaranteed to be compatible.
    # Note this check is point-in-time: specs registered after this call are still
    # overridden at export, without a warning.
    if key is JobMetaKey.RESOURCE_SPEC and job_config.resource_specs:
        warnings.warn(
            "set_recipe_meta(RESOURCE_SPEC, ...) overrides the per-site resource specs registered "
            "on the FedJob (via add_resource_spec); those specs will not appear in the generated meta.json.",
            stacklevel=2,
        )

    if job_config.meta_props is None:
        job_config.meta_props = {}
    job_config.meta_props[key_str] = normalized_value


def _validate_per_site_config_shape(config: Any) -> Dict[str, Dict]:
    if not isinstance(config, dict):
        raise TypeError(f"config must be a dict, got {type(config).__name__}")
    if not config:
        raise ValueError("config must not be empty")

    for site_name, site_config in config.items():
        if not isinstance(site_name, str):
            raise TypeError(f"per-site config key must be a str, got {type(site_name).__name__}")
        if not isinstance(site_config, dict):
            raise TypeError(f"per-site config for site {site_name!r} must be a dict, got {type(site_config).__name__}")

    return config


def set_per_site_config(recipe: Recipe, config: Dict[str, Dict]) -> None:
    """Set site-keyed configuration on a recipe.

    Call this once, immediately after recipe construction and before adding
    client customizations. The helper validates the generic shape:
    - top-level keys are site names
    - values are recipe-specific dictionaries
    - the mapping is not empty

    Each recipe is responsible for validating and interpreting the fields inside
    each site's dictionary. Supported recipes materialize client apps later,
    before the first client customization or before export or execution. The
    execution environment still controls which clients are present for a run.
    Per-site values become part of the generated job definition and must never
    contain actual secret values; see :mod:`nvflare.recipe.secrets`.
    """
    recipe.set_per_site_config(config)


def _validate_per_site_targets(config: Dict[str, Dict], min_clients: int) -> None:
    """Validate site targets and the minimum runnable site count."""
    reserved_targets = {SERVER_SITE_NAME, ALL_SITES}
    for site_name in config:
        validate_target_name(site_name)
        if site_name in reserved_targets:
            raise ValueError(
                f"{site_name!r} is a reserved target name and cannot be used in per_site_config; "
                f"reserved names: {sorted(reserved_targets)}"
            )

    if len(config) < min_clients:
        raise ValueError(
            f"per_site_config defines {len(config)} site(s), but min_clients={min_clients} requires at least "
            f"{min_clients}"
        )


def _apply_legacy_constructor_config(recipe: Recipe, config: Dict[str, Dict]) -> None:
    """Forward a deprecated constructor argument through the canonical setter."""
    warnings.warn(
        f"{type(recipe).__name__}(per_site_config=...) is deprecated; construct the recipe without "
        "per_site_config and call set_per_site_config(recipe, config) immediately after construction",
        FutureWarning,
        stacklevel=3,
    )
    set_per_site_config(recipe, config)


def _has_cross_site_eval_workflow(job: FedJob) -> bool:
    """Check if CrossSiteModelEval workflow is already configured on server."""
    from nvflare.app_common.workflows.cross_site_model_eval import CrossSiteModelEval

    deploy_map = getattr(job, "_deploy_map", {})
    server_app = deploy_map.get("server")
    if not server_app or not hasattr(server_app, "app_config"):
        return False

    workflows = getattr(server_app.app_config, "workflows", [])
    for w in workflows:
        # Server stores workflow definitions as wrapper objects (e.g. WorkFlow)
        # with the actual controller on `controller`.
        if isinstance(w, CrossSiteModelEval):
            return True
        controller = getattr(w, "controller", None)
        if controller is not None and isinstance(controller, CrossSiteModelEval):
            return True
    return False


def _forwards_analytics(component, event: str) -> bool:
    return (
        isinstance(component, ConvertToFedEvent)
        and component.fed_event_prefix == FED_EVENT_PREFIX
        and event in component.events_to_convert
    )


def _add_tracking_receiver(job: FedJob, target: str, receiver: AnalyticsReceiver) -> None:
    # Compare the same constructor settings as job export, including defaults.
    app = job._deploy_map.get(target)
    if app and isinstance(receiver, AnalyticsReceiver):
        fields = get_component_init_parameters(receiver).keys() - {"self", "events", "args", "kwargs"}
        for existing in app.app_config.components.values():
            if type(existing) is not type(receiver) or set(existing.events) != set(receiver.events):
                continue
            if all(getattr(existing, key) == getattr(receiver, key) for key in fields):
                return
    if target == SERVER_SITE_NAME:
        job.to_server(receiver, "receiver")
    else:
        job.to(receiver, target, id="client_receiver")


def _forward_client_metrics(job: FedJob, targets: List[str], event: str) -> None:
    # Some native jobs auto-install their converter when creating a client app.
    # Reusing that object lets FedJob deduplicate it even on the first placement.
    converter = getattr(job, "convert_to_fed_event", None)
    if not _forwards_analytics(converter, event):
        converter = ConvertToFedEvent([event], metrics_only=True)
    for site in targets:
        app = job._deploy_map.get(site)
        if app and any(_forwards_analytics(c, event) for c in app.app_config.components.values()):
            continue
        job.to(converter, site, id="event_to_fed")


def add_experiment_tracking(
    recipe: Recipe,
    tracking_type: str,
    tracking_config: Optional[dict] = None,
    client_side: bool = False,
    server_side: bool = True,
    clients: Optional[List[str]] = None,
    *,
    forward_client_metrics: bool = False,
):
    """Add experiment tracking to a recipe.

    Adds tracking receivers to the server and/or clients to collect and log metrics during training.

    Args:
        recipe: Recipe instance to augment with experiment tracking.
        tracking_type: Type of tracking to enable ("mlflow", "tensorboard", or "wandb").
        tracking_config: Optional configuration dict for the tracking receiver. For MLflow,
            omitting this uses the site's study backend or job-local SQLite and derives
            ``experiment_name`` and ``run_name`` from the recipe name. The configuration becomes part of the
            generated job definition and must never contain actual credentials; configure
            authentication through the executing site's environment or a mounted secret
            instead.
        client_side: If True, install client receivers. Their backends can be local or remote.
        server_side: If True, install a server receiver. This alone does not enable forwarding.
        clients: Sites on which to add local receivers and/or forwarding. Defaults to all.
            Requires client_side=True or forward_client_metrics=True.
            To give sites different receiver configs (e.g. per-site experiment names), call this
            function once per site with that site's tracking_config and clients=[site].
            Targeting specific clients requires the recipe's client apps to be per-site
            (call set_per_site_config immediately after constructing a supported recipe), and
            each name must match an existing per-site client app; with the default
            all-clients topology or unknown site names, targeted placement raises ValueError.
        forward_client_metrics: Add forwarding for collab.log_scalar on Collab recipes,
            or numeric metrics and metric groups on other recipes. Existing routes
            may forward more events and remain active even for omitted clients.
            When forwarding and client tracking are both enabled, an explicit events
            list configures the server and client receivers listen for local events.

    Examples:
        # Server-side MLflow tracking with local storage and recipe-derived names
        add_experiment_tracking(recipe, "mlflow")

        # Client-side tracking only (each client tracks independently)
        add_experiment_tracking(recipe, "mlflow", client_side=True, server_side=False)

        # Compare client losses and the coordinator's metrics on the server
        add_experiment_tracking(recipe, "tensorboard", forward_client_metrics=True)

        # Per-site client tracking configs (one call per site)
        add_experiment_tracking(
            recipe, "mlflow", {"kw_args": {"experiment_name": "site-1-experiment"}},
            client_side=True, server_side=False, clients=["site-1"],
        )
        add_experiment_tracking(
            recipe, "mlflow", {"kw_args": {"experiment_name": "site-2-experiment"}},
            client_side=True, server_side=False, clients=["site-2"],
        )
    """
    tracking_config = tracking_config or {}
    warn_on_potential_secrets(tracking_config, context="tracking_config")
    warn_on_unsupported_secret_refs(tracking_config, context="tracking_config")
    if tracking_type not in TRACKING_REGISTRY:
        raise ValueError(f"Invalid tracking type: {tracking_type}")

    tracking_config = copy.deepcopy(tracking_config) if tracking_config else {}
    if tracking_type == "mlflow":
        kw_args = tracking_config.get("kw_args")
        if kw_args is None:
            kw_args = {}
            tracking_config["kw_args"] = kw_args
        elif not isinstance(kw_args, dict):
            raise TypeError(f"MLflow kw_args must be a dict, got {type(kw_args).__name__}")
        recipe_name = getattr(recipe, "name", None) or getattr(recipe._job, "name", None) or "nvflare"
        kw_args.setdefault("experiment_name", f"{recipe_name}-experiment")

    if not isinstance(forward_client_metrics, bool):
        raise TypeError("forward_client_metrics must be a bool")
    if forward_client_metrics and not server_side:
        raise ValueError("forward_client_metrics requires server_side=True")

    if not server_side and not client_side:
        raise ValueError("At least one of server_side or client_side must be True")

    if clients is not None:
        if not (client_side or forward_client_metrics):
            raise ValueError("clients requires client_side=True or forward_client_metrics=True")
        if not isinstance(clients, list) or not all(isinstance(c, str) for c in clients):
            raise TypeError(f"clients must be a list of str, got {clients!r}")
        if not clients:
            raise ValueError("clients must not be empty; omit it to add tracking to all clients")

    tracker = TRACKING_REGISTRY[tracking_type]
    package = tracker["package"]
    spec = find_spec(package)
    # A local wandb/ output directory can look like an installed namespace package.
    if spec is None or spec.origin is None:
        raise ValueError(f"{package} is not installed. Install it using `pip install {package}`.")
    module = importlib.import_module(tracker["receiver_module"])
    receiver_class = getattr(module, tracker["receiver_class"])

    # Collab scalars have their own event so enabling them cannot pick up
    # unrelated coordinator analytics or forward other client writers' records.
    metric_event = recipe._metric_event
    collab = metric_event == COLLAB_SCALAR_EVENT
    fed_event = FED_EVENT_PREFIX + metric_event
    if client_side:
        client_config = copy.deepcopy(tracking_config) if server_side else tracking_config
        use_local_events = forward_client_metrics or "events" not in client_config
        if tracking_type == "mlflow":
            client_config["kw_args"].setdefault("run_name", f"{recipe_name}-Client")
        # Outgoing federated events have no peer origin on the sending client.
        if use_local_events:
            client_config["events"] = [ANALYTIC_EVENT_TYPE]
        client_receiver = receiver_class(**client_config)
        if collab and (use_local_events or client_config["events"] is None):
            client_receiver.events = [*client_receiver.events, COLLAB_SCALAR_EVENT]

    if server_side:
        server_config = tracking_config
        if tracking_type == "mlflow":
            server_config["kw_args"].setdefault("run_name", f"{recipe_name}-Server")
        if collab:
            events = server_config.get("events")
            if tracking_type in ("mlflow", "wandb"):
                server_config.setdefault("track_server", events is None or COLLAB_SCALAR_EVENT in events)
            if events is None:
                # Keep legacy client subscriptions. Only TensorBoard previously
                # recorded local analytics on the server.
                events = [FED_EVENT_PREFIX + ANALYTIC_EVENT_TYPE, fed_event]
                if tracking_type == "tensorboard":
                    events.append(ANALYTIC_EVENT_TYPE)
                if server_config.get("track_server", True):
                    events.append(COLLAB_SCALAR_EVENT)
                server_config["events"] = events
        events = server_config.get("events")
        if forward_client_metrics and events is not None and fed_event not in events:
            raise ValueError(f"forward_client_metrics requires the server receiver to subscribe to {fed_event}")
        receiver = receiver_class(**server_config)

    # Validate the selection before adding any receiver or forwarding route.
    targets = recipe._client_app_targets(clients) if client_side or forward_client_metrics else []
    if server_side:
        _add_tracking_receiver(recipe._job, SERVER_SITE_NAME, receiver)
    if client_side:
        for site in targets:
            _add_tracking_receiver(recipe._job, site, client_receiver)
    if forward_client_metrics:
        _forward_client_metrics(recipe._job, targets, metric_event)


def _reject_disk_aggregation_evaluation(recipe: Recipe, helper_name: str) -> None:
    if getattr(recipe, "enable_disk_aggregation", False):
        raise ValueError(
            f"{helper_name} is not supported when enable_disk_aggregation=True: "
            "disk-backed aggregation does not support model locators or model inventory."
        )


def add_final_global_evaluation(
    recipe: Recipe,
    participating_clients: Optional[List[str]] = None,
    validation_timeout: int = 6000,
) -> None:
    """Evaluate a PyTorch recipe's final global model on selected clients.

    Unlike full cross-site evaluation, this helper does not ask clients to
    submit their local models. It locates the recipe's persisted global model
    and sends only that model for validation after training.

    Args:
        recipe: PyTorch recipe to augment with final global model evaluation.
        participating_clients: Optional client names to run validation. If not
            provided, all clients connected when the controller starts are used.
        validation_timeout: Timeout in seconds for validation tasks. Defaults to
            6000, matching ``CrossSiteModelEval``'s existing default.

    Raises:
        TypeError: If ``participating_clients`` is not a list of strings.
        ValueError: If ``participating_clients`` is empty, the recipe is not
            PyTorch, the recipe enables disk-backed aggregation, or the recipe has
            no model persistor.
        RuntimeError: If a cross-site evaluation workflow is already configured.
    """
    from nvflare.app_common.widgets.validation_json_generator import ValidationJsonGenerator
    from nvflare.app_common.workflows.cross_site_model_eval import CrossSiteModelEval
    from nvflare.app_opt.pt.file_model_locator import PTFileModelLocator
    from nvflare.job_config.script_runner import FrameworkType

    if getattr(recipe, "_cse_added", False) or _has_cross_site_eval_workflow(recipe._job):
        raise RuntimeError("a cross-site evaluation workflow is already configured for this recipe")

    _reject_disk_aggregation_evaluation(recipe, "add_final_global_evaluation")

    if getattr(recipe, "framework", None) != FrameworkType.PYTORCH:
        raise ValueError("final global evaluation currently supports PyTorch recipes only")

    if participating_clients is not None:
        if not isinstance(participating_clients, list) or not all(
            isinstance(client, str) for client in participating_clients
        ):
            raise TypeError(f"participating_clients must be a list of str, got {participating_clients!r}")
        if not participating_clients:
            raise ValueError("participating_clients must not be empty; use None to evaluate on all clients")

    comp_ids = getattr(recipe._job, "comp_ids", None)
    if not isinstance(comp_ids, dict):
        raise ValueError("final global evaluation requires a recipe that tracks component IDs")

    model_locator_id = comp_ids.get("locator_id", "")
    if not model_locator_id:
        persistor_id = comp_ids.get("persistor_id", "")
        if not persistor_id:
            raise ValueError("final global evaluation requires a PyTorch model persistor")
        model_locator_id = recipe._job.to_server(
            PTFileModelLocator(pt_persistor_id=persistor_id), id="final_model_locator"
        )
        if not isinstance(model_locator_id, str) or not model_locator_id:
            raise RuntimeError("failed to register the final global model locator")
        comp_ids["locator_id"] = model_locator_id

    recipe._job.to_server(ValidationJsonGenerator())
    recipe._job.to_server(
        CrossSiteModelEval(
            model_locator_id=model_locator_id,
            submit_model_task_name="",
            validation_timeout=validation_timeout,
            participating_clients=participating_clients,
        )
    )
    recipe._cse_added = True


def add_cross_site_evaluation(
    recipe: Recipe,
    submit_model_timeout: int = 600,
    validation_timeout: int = 6000,
    participating_clients: Optional[List[str]] = None,
):
    """Add cross-site evaluation to an existing recipe.

    This utility automatically configures cross-site evaluation by:
    - Auto-detecting the framework from the recipe
    - Reusing the recipe's registered model locator, or adding the appropriate locator
    - Adding the CrossSiteModelEval controller
    - Adding ValidationJsonGenerator for results
    - Auto-adding the appropriate validator to clients (for NumPy recipes)

    **For standalone CSE without training**, use `NumpyCrossSiteEvalRecipe` instead.

    **Note**: This utility is designed for adding CSE to training recipes. Standalone CSE
    recipes such as `NumpyCrossSiteEvalRecipe` already configure their CSE workflow;
    calling this utility on them raises `RuntimeError` through the idempotency check.

    **WARNING**: Do not call this function multiple times on the same recipe instance.
    This function is idempotent and will raise a RuntimeError if called more than once
    on the same recipe to prevent duplicate component registration.

    **IMPORTANT for PyTorch**: Client scripts must handle local-model submission
    through `flare.is_submit_model()` and validation through `flare.is_evaluate()`.
    Keep the most recent trained local model separately because validation can load
    a different model. Local-model submission requires job lifetime. Example pattern:

        ```python
        # In your client script:
        last_trained_params = None
        while flare.is_running():
            input_model = flare.receive()
            if flare.is_submit_model():
                if last_trained_params is None:
                    raise RuntimeError("No trained local model is available")
                flare.send(flare.FLModel(params=last_trained_params, params_type=flare.ParamsType.FULL))
                continue
            model.load_state_dict(input_model.params)

            # Evaluate model (always required)
            metrics = evaluate(model, test_loader)

            # Handle CSE validation task
            if flare.is_evaluate():
                output_model = flare.FLModel(metrics=metrics)
                flare.send(output_model)
                continue  # Skip training for validation-only tasks

            # Normal training and sending of the training result goes here.
            # Snapshot the trained local model before receiving another task:
            last_trained_params = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        ```

    Example (NumPy - fully automatic):
        ```python
        from nvflare.app_common.np.recipes import NumpyFedAvgRecipe
        from nvflare.recipe.utils import add_cross_site_evaluation

        recipe = NumpyFedAvgRecipe(
            name="my-job", model=[1.0, 2.0, 3.0], min_clients=2, num_rounds=3, train_script="client.py"
        )

        # That's it! Framework auto-detected, validator auto-added
        add_cross_site_evaluation(recipe)
        ```

    Example (PyTorch - requires client script support):
        ```python
        from nvflare.app_opt.pt.recipes import FedAvgRecipe
        from nvflare.recipe.utils import add_cross_site_evaluation

        recipe = FedAvgRecipe(
            name="my-job", min_clients=2, num_rounds=3,
            model=MyModel(), train_script="client.py"
        )

        # Note: client.py must handle both flare.is_submit_model() and flare.is_evaluate().
        add_cross_site_evaluation(recipe)
        ```

    Example (TensorFlow - Client API pattern, recommended):
        ```python
        from nvflare.app_opt.tf.recipes import FedAvgRecipe
        from nvflare.recipe.utils import add_cross_site_evaluation

        recipe = FedAvgRecipe(
            name="my-job", min_clients=2, num_rounds=3,
            model=MyTFModel(), train_script="client.py"
        )

        # Note: client.py must handle flare.is_evaluate() for validation
        add_cross_site_evaluation(recipe)
        ```

    TensorFlow component-based validators are executors, not plain components.
    Use the lower-level Job API when explicit ``TFValidator`` placement is required;
    Recipe-based jobs should use the Client API pattern above.

    Args:
        recipe: Recipe instance to augment with cross-site evaluation.
        submit_model_timeout: Timeout (seconds) for submitting models to clients. Defaults to 600.
        validation_timeout: Timeout (seconds) for validation tasks on clients. Defaults to 6000.
        participating_clients: Optional list of client names to include in cross-site evaluation. If not provided,
            all clients connected at controller start are used.

    Raises:
        ValueError: If the recipe doesn't have a framework attribute, uses an unsupported framework,
            or enables disk-backed aggregation.
        RuntimeError: If cross-site evaluation has already been added to this recipe.

    Note:
        - Currently supports PyTorch, NumPy, and TensorFlow frameworks.
        - **NumPy recipes using `NumpyFedAvgRecipe`**: Validators (NPValidator) are automatically
          added to clients to handle validation tasks. The idempotency check prevents duplicate
          CSE augmentation and validator registration.
        - **Unified `FedAvgRecipe` with `framework=FrameworkType.NUMPY`**: Uses the same Client API
          validation pattern as PyTorch and TensorFlow. Your client script should handle
          `flare.is_evaluate()` and return metrics for validation tasks.
        - **PyTorch recipes**: No separate validator component is needed. The client training script
          handles validation tasks through the Client API's `flare.is_evaluate()` check. See the
          hello-pt example for implementation pattern.
        - **TensorFlow recipes**: Similar to PyTorch, uses the Client API pattern. The client script
          should handle validation tasks via `flare.is_evaluate()` check.
    """
    from nvflare.app_common.widgets.validation_json_generator import ValidationJsonGenerator
    from nvflare.app_common.workflows.cross_site_model_eval import CrossSiteModelEval
    from nvflare.job_config.script_runner import FrameworkType

    # Idempotency check: prevent multiple calls on the same recipe.
    # Keep the explicit flag fast-path, but also verify server workflow state so
    # protection remains effective even if dynamic attributes are lost.
    if getattr(recipe, "_cse_added", False) or _has_cross_site_eval_workflow(recipe._job):
        name = recipe.name if hasattr(recipe, "name") else "cross-site-evaluation job"
        raise RuntimeError(
            f"Cross-site evaluation has already been added to recipe '{name}'. "
            "Calling add_cross_site_evaluation() multiple times would create duplicate "
            "model locators, validators, and controllers, which can cause unexpected behavior. "
            "Please call this function only once per recipe instance."
        )

    _reject_disk_aggregation_evaluation(recipe, "add_cross_site_evaluation")

    # Auto-detect framework from recipe
    if not hasattr(recipe, "framework"):
        raise ValueError(
            f"Recipe {type(recipe).__name__} does not have a 'framework' attribute. "
            "Ensure you're using a Recipe class that declares its framework (e.g., NumpyFedAvgRecipe, FedAvgRecipe)."
        )

    framework = recipe.framework

    # Map framework to model locator type
    framework_to_locator = {
        FrameworkType.PYTORCH: "pytorch",
        FrameworkType.RAW: "numpy",  # NumPy uses RAW framework type
        FrameworkType.NUMPY: "numpy",
        FrameworkType.TENSORFLOW: "tensorflow",
    }

    if framework not in framework_to_locator:
        # Build user-friendly error message with supported frameworks
        supported_list = []
        for fw_type in framework_to_locator.keys():
            # Format: "pytorch (FrameworkType.PYTORCH)" and "numpy (FrameworkType.RAW)"
            supported_list.append(f'"{fw_type.value}" (FrameworkType.{fw_type.name})')
        supported_str = ", ".join(supported_list)

        raise ValueError(
            f"Unsupported framework for cross-site evaluation: {framework}. " f"Currently supported: {supported_str}."
        )

    model_locator_type = framework_to_locator[framework]

    comp_ids = getattr(recipe._job, "comp_ids", None)
    model_locator_id = comp_ids.get("locator_id") if isinstance(comp_ids, dict) else None
    if not model_locator_id:
        # Get model locator configuration from registry
        locator_config = MODEL_LOCATOR_REGISTRY[model_locator_type]

        # Import and create model locator
        module = importlib.import_module(locator_config["locator_module"])
        locator_class = getattr(module, locator_config["locator_class"])

        # Create model locator with appropriate parameters
        locator_kwargs = {}
        if locator_config["persistor_param"] is not None:
            # For frameworks requiring persistor_id (PyTorch, TensorFlow), get it from comp_ids
            if hasattr(recipe._job, "comp_ids"):
                persistor_id = recipe._job.comp_ids.get("persistor_id", "")
                if not persistor_id:
                    raise ValueError(
                        f"Cross-site evaluation requires a persistor for {framework_to_locator[framework]} recipes, "
                        "but no persistor_id was found in the generated job. "
                        f"Ensure your recipe includes a model to create a persistor."
                    )
                locator_kwargs[locator_config["persistor_param"]] = persistor_id
            else:
                raise ValueError(
                    f"Recipe {type(recipe).__name__} does not have comp_ids. "
                    f"Cross-site evaluation requires recipes that track component IDs."
                )

        model_locator = locator_class(**locator_kwargs)
        model_locator_id = recipe._job.to_server(model_locator)
        if isinstance(comp_ids, dict):
            comp_ids["locator_id"] = model_locator_id

    # Add validation JSON generator
    recipe._job.to_server(ValidationJsonGenerator())

    # Create and add cross-site evaluation controller
    eval_controller = CrossSiteModelEval(
        model_locator_id=model_locator_id,
        submit_model_timeout=submit_model_timeout,
        validation_timeout=validation_timeout,
        participating_clients=participating_clients,
    )
    recipe._job.to_server(eval_controller)

    # Let recipe handle framework-specific validator setup if needed
    # NumPy recipes implement add_cse_validator_if_needed() to add NPValidator automatically
    # PyTorch/TensorFlow recipes use Client API pattern (flare.is_evaluate()) and handle
    # validation in the training script itself, so no validator component is needed
    if hasattr(recipe, "add_cse_validator_if_needed"):
        recipe.add_cse_validator_if_needed()

    # Mark that CSE has been added to prevent duplicate calls
    recipe._cse_added = True


def collect_non_local_scripts(job: FedJob) -> List[str]:
    """Collect scripts that don't exist locally.

    This utility function is used by ExecEnv subclasses to validate script resources
    before deployment. Scripts are considered "non-local" if they are absolute paths
    that don't exist on the local machine.

    Args:
        job: The FedJob to check for non-local scripts.

    Returns:
        List of absolute script paths that don't exist on the local machine.
    """
    non_local_scripts = []
    for app in job._deploy_map.values():
        for script in app.app_config.ext_scripts:
            if os.path.isabs(script) and not os.path.exists(script):
                non_local_scripts.append(script)
    return non_local_scripts


def ensure_config_type_dict(config: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Ensure a component config dict has config_type 'dict' and is normalized for the config layer.

    Used by FedOpt-style recipes for optimizer_args and lr_scheduler_args: those dicts have 'path' or
    'class_path' plus 'args', and would otherwise be treated as component configs and instantiated
    during config scan (e.g. torch.optim.SGD without params). This function:
    - Accepts either 'path' or 'class_path' (for consistency with recipe model_config); if only
      'class_path' is set, copies it to 'path' so the component builder and runtime code work unchanged.
    - Sets config_type to 'dict' when missing so the component builder does not instantiate at load time;
      the optimizer/scheduler is instantiated at runtime when params/optimizer are available.

    Args:
        config: A component-style config dict (e.g. {'class_path': 'torch.optim.SGD', 'args': {'lr': 1.0}}
                or {'path': '...', 'args': {...}}) or None.

    Returns:
        A copy of config with config_type 'dict' if missing and path set from class_path if needed; None if config is None.
    """
    if config is None:
        return None
    out = copy.copy(config)
    if out.get("path") is None and out.get("class_path") is not None:
        out["path"] = out["class_path"]
    if out.get("config_type") is None:
        out["config_type"] = "dict"
    return out


def validate_ckpt(ckpt: Optional[str]) -> None:
    """Validate a checkpoint path if provided.

    For absolute paths, no local existence check is performed because the path is
    resolved by the persistor at runtime. For relative paths, this verifies that the
    file exists locally so the calling recipe can bundle it into the job.

    Args:
        ckpt: Checkpoint file path to validate (e.g. initial_ckpt or eval_ckpt).

    Raises:
        ValueError: If relative path does not exist locally.
    """
    if ckpt is not None:
        if not os.path.isabs(ckpt):
            if not os.path.isfile(ckpt):
                raise ValueError(
                    f"Checkpoint relative path does not exist locally: {ckpt}. "
                    "Relative paths are treated as local files that will be bundled into the job. "
                    "Use an absolute path only when the checkpoint is available to the persistor at runtime."
                )


def prepare_initial_ckpt(initial_ckpt: Optional[str], job) -> Optional[str]:
    """Prepare initial_ckpt for job deployment.

    This helper is for recipes whose model persistor runs on the server. Recipes with
    client-side persistors, such as SwarmLearningRecipe, must prepare the checkpoint
    for their client apps instead.

    - Relative path: treated as a local file. The file is bundled into the server
      app's custom directory and the basename is returned for runtime resolution.
    - Absolute path: treated as a server-side (remote) path and returned as-is.
      The file is expected to exist on the server at runtime.

    Args:
        initial_ckpt: Checkpoint file path (absolute or relative).
        job: BaseFedJob instance to add the file to.

    Returns:
        The checkpoint path to pass to the persistor:
        - None if initial_ckpt is None
        - Basename for relative paths (file is bundled into app/custom/)
        - Absolute path as-is for server-side checkpoints
    """
    if initial_ckpt is None:
        return None
    if os.path.isabs(initial_ckpt):
        # Absolute path: server-side checkpoint, use as-is
        return initial_ckpt
    # Relative path: bundle local file into server app's custom/ directory
    job.add_file_to_server(initial_ckpt)
    return os.path.basename(initial_ckpt)


def extract_persistor_id(result: Any) -> str:
    if isinstance(result, dict):
        persistor_id = result.get("persistor_id", "")
        return persistor_id if isinstance(persistor_id, str) else ""
    if isinstance(result, str):
        return result
    return ""


def resolve_initial_ckpt(initial_ckpt: Optional[str], prepared_initial_ckpt: Optional[str], job) -> Optional[str]:
    if prepared_initial_ckpt is not None:
        return prepared_initial_ckpt
    return prepare_initial_ckpt(initial_ckpt, job)


def setup_custom_persistor(*, job, model_persistor=None) -> str:
    if model_persistor is None:
        return ""
    return extract_persistor_id(job.to_server(model_persistor, id="persistor"))


def _resolve_recipe_model_class_path(recipe_model: Dict[str, Any]) -> str:
    if "class_path" in recipe_model:
        key = "class_path"
    elif "path" in recipe_model:
        key = "path"
    else:
        raise ValueError(
            "Dict model config must have 'class_path' or 'path' key with fully qualified class path. "
            f"Got: {recipe_model}"
        )

    class_path = recipe_model[key]
    if not isinstance(class_path, str):
        raise ValueError(f"Dict model config '{key}' must be a string, got: {type(class_path)}")
    return class_path


def validate_dict_model_config(model: Any) -> None:
    """Validate recipe dict model config structure.

    Recipes accept model config with ``class_path`` or the ``path`` alias.
    The job/config layer uses ``path``.

    Args:
        model: Model input to validate.

    Raises:
        ValueError: If dict config is missing 'class_path'/'path' or value is not a string.
    """
    if isinstance(model, dict):
        _resolve_recipe_model_class_path(model)


def recipe_model_to_job_model(recipe_model: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and convert recipe model dict to job/config format (path).

    Calls :func:`validate_dict_model_config` internally so callers do not need to
    validate separately. Recipes accept {"class_path": "module.Class", "args": {...}}
    or {"path": "module.Class", "args": {...}}.
    The Job API and config parsing expect {"path": "module.Class", "args": {...}}.

    Args:
        recipe_model: Dict with 'class_path' or 'path' and optional 'args'.

    Returns:
        Dict with 'path' and 'args' for use by PTModel, persistors, etc.
    """
    return {"path": _resolve_recipe_model_class_path(recipe_model), "args": recipe_model.get("args", {})}
