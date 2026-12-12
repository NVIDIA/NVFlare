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

"""Execute one staged assignment without a federation Cell or live job engine."""

import logging
import os
import resource
import sys
import time
from collections.abc import Mapping
from functools import partial

from nvflare.apis.app_validation import AppValidationKey
from nvflare.apis.executor import Executor
from nvflare.apis.fl_constant import FLContextKey, ReservedKey
from nvflare.apis.fl_context import FLContext
from nvflare.apis.fl_exception import UnsafeComponentError
from nvflare.apis.job_launcher_spec import pop_credential_env
from nvflare.apis.shareable import Shareable
from nvflare.apis.workspace import Workspace
from nvflare.app_common.abstract.statistics_spec import Statistics
from nvflare.app_common.widgets.component_path_authorizer import ComponentPathAuthorizer
from nvflare.client.config import ExchangeFormat
from nvflare.client.decomposers import register_framework_decomposers
from nvflare.fuel.common.excepts import ComponentNotAuthorized
from nvflare.fuel.sec.audit import AuditService
from nvflare.fuel.utils.class_utils import ModuleScanner, get_class_path_from_config, instantiate_class
from nvflare.fuel.utils.json_scanner import Node
from nvflare.fuel.utils.log_utils import configure_logging
from nvflare.job_config.task_execution import (
    CLIENT_API_EXECUTOR_PATH,
    DECOMPOSER_REGISTER_PATH,
    STATISTICS_EXECUTOR_PATH,
    task_constructor_args,
)
from nvflare.private.fed.resource_stats.collector import ExecutionResourceCollector
from nvflare.private.fed.resource_stats.measurements import canonical_json_bytes, ordered_issues, scoped_measurement
from nvflare.private.fed.resource_stats.task_rollup import MAX_WORKER_RECORD_BYTES
from nvflare.private.fed.utils.fed_utils import fobs_initialize, get_job_meta_from_workspace
from nvflare.security.logging import secure_format_exception
from nvflare.utils.job_launcher_utils import refresh_custom_dir_import_path

from .artifacts import ArtifactReference, FileTaskArtifactStore, TaskCompletion
from .cell_session import CellWorkerTransport
from .config_vars import CJ_EXECUTOR_ARGS, resolve_worker_config_env
from .protocol import WorkerBootstrap, _load_json, _thaw_json, read_bootstrap
from .runtime import TaskRuntime

_PROTECTED_CONTEXT_KEYS = {
    ReservedKey.ENGINE,
    ReservedKey.MANAGER,
    ReservedKey.IDENTITY_NAME,
    ReservedKey.PEER_CTX,
    FLContextKey.APP_ROOT,
    FLContextKey.CLIENT_NAME,
    FLContextKey.CURRENT_JOB_ID,
    FLContextKey.CURRENT_RUN,
    FLContextKey.JOB_META,
    FLContextKey.PROCESS_TYPE,
    FLContextKey.RUN_ABORT_SIGNAL,
    FLContextKey.TASK_DATA,
    FLContextKey.TASK_ID,
    FLContextKey.TASK_ATTEMPT_ID,
    FLContextKey.TASK_ATTEMPT_REQUIRED,
    FLContextKey.TASK_NAME,
    FLContextKey.TASK_RESULT,
    FLContextKey.WORKSPACE_OBJECT,
    FLContextKey.WORKSPACE_ROOT,
}


def _read_job_meta(workspace: Workspace, job_id: str) -> dict:
    try:
        meta = get_job_meta_from_workspace(workspace, job_id)
    except FileNotFoundError:
        return {}
    if not isinstance(meta, dict):
        raise RuntimeError(f"job metadata must be a dict but got {type(meta)}")
    return meta


def _new_context(bootstrap: WorkerBootstrap, workspace: Workspace, protected_context_keys=(), *, components=None):
    identity = bootstrap.identity
    app_root = workspace.get_app_dir(identity.job_id)
    runtime = TaskRuntime(workspace, identity.site_name, identity.job_id, components=components)
    fl_ctx = runtime.new_context()
    built_ins = {
        FLContextKey.APP_ROOT: app_root,
        FLContextKey.CURRENT_JOB_ID: identity.job_id,
        FLContextKey.JOB_META: _read_job_meta(workspace, identity.job_id),
        FLContextKey.TASK_ID: identity.task_id,
        FLContextKey.TASK_ATTEMPT_ID: identity.attempt_id,
        FLContextKey.TASK_ATTEMPT_REQUIRED: True,
        FLContextKey.TASK_NAME: identity.task_name,
        FLContextKey.WORKSPACE_OBJECT: workspace,
        FLContextKey.WORKSPACE_ROOT: workspace.get_root_dir(),
    }
    for name, value in built_ins.items():
        fl_ctx.set_prop(
            name,
            value,
            private=True,
            sticky=name not in (FLContextKey.TASK_ID, FLContextKey.TASK_NAME, FLContextKey.TASK_ATTEMPT_ID),
        )
    protected = _PROTECTED_CONTEXT_KEYS | set(protected_context_keys)
    for name, prop in bootstrap.context_properties.items():
        if name in protected:
            raise ValueError(f"worker bootstrap cannot override framework context property {name!r}")
        fl_ctx.set_prop(name, _thaw_json(prop.value), private=prop.private, sticky=prop.sticky)
    return runtime, fl_ctx


def _class_path(config):
    scanner = ModuleScanner(["nvflare"], ["apis", "app_common", "widgets"], True)
    return get_class_path_from_config(config, resolve_name=scanner.get_module_name)


def _authorize_bootstrap(bootstrap, workspace, fl_ctx):
    """Check site policy before logging factories, codecs or executor imports."""
    authorizer = ComponentPathAuthorizer()
    config = bootstrap.to_dict()
    executor = config["executor"]
    executor_path = _class_path(executor)
    if (
        executor_path == CLIENT_API_EXECUTOR_PATH
        and task_constructor_args(executor).get("execution_mode") == "external_process"
        and not fl_ctx.get_prop(FLContextKey.JOB_META, {}).get(AppValidationKey.BYOC)
    ):
        raise ComponentNotAuthorized("external_process task trainers require BYOC authorization")
    generator_id = (
        task_constructor_args(executor).get("generator_id") if executor_path == STATISTICS_EXECUTOR_PATH else None
    )
    if executor_path == STATISTICS_EXECUTOR_PATH and (
        not isinstance(generator_id, str) or generator_id not in {spec["id"] for spec in config["components"]}
    ):
        raise ValueError("StatisticsExecutor requires a configured statistics generator_id")
    specs = [("executor", executor)]
    specs.extend((f"components.#{index}", spec) for index, spec in enumerate(config["components"], 1))
    for path, spec in specs:
        # Normalize aliases without importing the selected class.
        class_path = _class_path(spec)
        node = Node(spec)
        node.paths = path.split(".")
        try:
            authorizer.authorize_component_config(
                {**spec, "path": class_path}, node, fl_ctx=fl_ctx, workspace=workspace
            )
        except UnsafeComponentError as error:
            raise ComponentNotAuthorized(f"component not authorized: {error}") from error
        task_constructor_args(spec)
        if path != "executor" and class_path != DECOMPOSER_REGISTER_PATH and spec.get("id") != generator_id:
            raise ValueError(
                "task workers accept only decomposer registration and the statistics generator in components"
            )


def _build_executor(config):
    config = _thaw_json(config)
    executor = (
        None
        if config.get("disabled") is True
        else instantiate_class(
            _class_path(config), resolve_worker_config_env(task_constructor_args(config), exclude=CJ_EXECUTOR_ARGS)
        )
    )
    if not isinstance(executor, Executor):
        raise TypeError(f"worker executor config built {type(executor)} instead of Executor")
    return executor


def _restore_peer_context(data: Shareable, fl_ctx: FLContext):
    peer_props = data.get_peer_props()
    if isinstance(peer_props, dict):
        peer_ctx = FLContext()
        peer_ctx.set_public_props(peer_props)
        fl_ctx.set_peer_context(peer_ctx)


def _execute(
    bootstrap: WorkerBootstrap,
    data: Shareable,
    workspace: Workspace,
    *,
    context_binding=None,
    protected_context_keys=(),
):
    components = {}
    for original in bootstrap.components:
        spec = _thaw_json(original)
        if _class_path(spec) != DECOMPOSER_REGISTER_PATH:
            component = (
                None
                if spec.get("disabled") is True
                else instantiate_class(_class_path(spec), resolve_worker_config_env(task_constructor_args(spec)))
            )
            if not isinstance(component, Statistics):
                raise TypeError(f"statistics generator {spec['id']!r} must implement Statistics")
            components[spec["id"]] = component
    runtime, fl_ctx = _new_context(bootstrap, workspace, protected_context_keys, components=components or None)
    adapt_executor = None
    if context_binding is not None:
        adapt_executor = context_binding(fl_ctx)
    executor = _build_executor(bootstrap.executor)
    if adapt_executor is not None:
        executor = adapt_executor(executor)
    _restore_peer_context(data, fl_ctx)

    try:
        initialize = getattr(executor, "initialize", None)
        if initialize is not None:
            with runtime.operation():
                initialize(fl_ctx)
        runtime.raise_if_failed()
        fl_ctx.set_prop(FLContextKey.TASK_DATA, data, private=True, sticky=False)
        with runtime.operation():
            result = executor.execute(bootstrap.identity.task_name, data, fl_ctx, runtime.abort_signal)
        runtime.raise_if_failed()
        if not isinstance(result, (Shareable, ArtifactReference)):
            raise TypeError(f"Executor returned {type(result)} instead of Shareable")
        fl_ctx.set_prop(FLContextKey.TASK_RESULT, result, private=True, sticky=False)
    except BaseException as error:
        runtime.fail(error)
    finally:
        try:
            finalize = getattr(executor, "finalize", None)
            if finalize is not None:
                with runtime.operation():
                    finalize(fl_ctx)
        except BaseException as error:
            runtime.fail(error)
    runtime.raise_if_failed()
    result = fl_ctx.get_prop(FLContextKey.TASK_RESULT)
    if not isinstance(result, (Shareable, ArtifactReference)):
        raise TypeError("executor finalization must leave a Shareable or staged result reference")
    runtime.raise_if_failed()
    return result, runtime


def _stop_resources(collection):
    try:
        snapshot = collection.stop() if collection is not None else None
        if isinstance(snapshot, Mapping):
            return snapshot
    except Exception:
        pass
    return {
        "resource_capacity": {"status": "unavailable"},
        "cpu_consumed": {"status": "unavailable"},
        "issues": [
            {"metric": name, "code": "observation_incomplete"} for name in ("resource_capacity", "cpu_consumed")
        ],
    }


def _resource_diagnostics(snapshot, transport):
    """Attach bounded JSON to existing artifacts without adding statistics I/O."""
    try:
        traffic = (
            transport.traffic_snapshot(incomplete=True)
            if transport is not None
            else {"sent_bytes": 0, "received_bytes": 0}
        )
    except Exception:
        traffic = {"status": "unavailable", "issues": ["observation_incomplete"]}
    try:
        issues = list(snapshot.get("issues", []))
        traffic = scoped_measurement("message_traffic", traffic, issues)
        record = {
            **snapshot,
            "message_traffic": traffic,
            "issues": ordered_issues(issues),
        }
        encoded = canonical_json_bytes({"diagnostics": {"resource_stats": record}})
        if len(encoded) <= MAX_WORKER_RECORD_BYTES:
            # Apply the existing artifact JSON/depth rules before attaching
            # optional data, so it cannot invalidate a successful completion.
            return _load_json(encoded)["diagnostics"]
    except Exception:
        pass
    return {}


def register_task_codecs(workspace, job_id, codecs, exchange_format, server_format):
    fobs_initialize(workspace=workspace, job_id=job_id)
    if exchange_format is not None:
        register_framework_decomposers(exchange_format, server_format)
    for spec in codecs:
        instantiate_class(DECOMPOSER_REGISTER_PATH, task_constructor_args(spec))


def run_worker(bootstrap_path: str, *, context_binding=None, protected_context_keys=()) -> TaskCompletion:
    """Run one bootstrap and commit its result after successful finalization."""

    # Strip CJ bootstrap credentials from the environment before importing job
    # custom code. This is not filesystem isolation: Process workers share the
    # site's UID and workspace, which can contain credential files.
    pop_credential_env()
    sys.argv[:] = ["nvflare-task-worker"]
    started_at = time.time()
    started_monotonic = time.monotonic()
    bootstrap = read_bootstrap(bootstrap_path)
    identity = bootstrap.identity
    store = FileTaskArtifactStore(
        bootstrap.artifact_root,
        max_payload_bytes=bootstrap.max_payload_bytes,
        lazy_input_tensors=bootstrap.enable_task_input_disk_offload,
    )
    workspace = Workspace(bootstrap.workspace_root, site_name=identity.site_name)
    old_sys_path = sys.path.copy()
    # Failure to acquire the claim must not modify an existing attempt's records.
    store.claim_worker(identity)
    owns_auditor = False
    transport = None
    collection = None
    resource_snapshot = None
    try:
        # Record policy decisions even before application logging or imports.
        if AuditService.get_auditor() is None:
            AuditService.initialize(workspace.get_audit_file_path(identity.job_id))
            owns_auditor = True
        # Policy preflight precedes logging factories, custom decomposers and payload decoding.
        _runtime, fl_ctx = _new_context(bootstrap, workspace, protected_context_keys)
        _authorize_bootstrap(bootstrap, workspace, fl_ctx)
        if bootstrap.resource_reporting:
            try:
                collection = ExecutionResourceCollector()
            except Exception:
                # Resource statistics are optional; execution remains authoritative.
                pass
        if workspace.get_log_config_file_path():
            configure_logging(workspace, identity.job_id, file_prefix=f"task_{identity.attempt_id}")
        else:
            logging.basicConfig(level=logging.INFO)
        refresh_custom_dir_import_path(workspace.get_app_custom_dir(identity.job_id))
        exchange_format = server_format = None
        if _class_path(bootstrap.executor) == CLIENT_API_EXECUTOR_PATH:
            args = task_constructor_args(_thaw_json(bootstrap.executor))
            exchange_format = args.get("params_exchange_format", ExchangeFormat.RAW)
            server_format = args.get("server_expected_format", ExchangeFormat.NUMPY)
        codecs = [
            _thaw_json(spec)
            for spec in bootstrap.components
            if _class_path(spec) == DECOMPOSER_REGISTER_PATH and spec.get("disabled") is not True
        ]
        register_task_codecs(workspace, identity.job_id, codecs, exchange_format, server_format)
        # Records travel FOBS-encoded, so the session opens only once every codec is registered.
        if bootstrap.cell_session is not None:
            transport = CellWorkerTransport(bootstrap.cell_session)
            transport.open()
        if context_binding is not None:
            log = None if transport is None else transport.log
            context_binding = partial(context_binding, identity=identity, store=store, log=log, codecs=codecs)
        data = store.read_input(identity)
        result, runtime = _execute(
            bootstrap, data, workspace, context_binding=context_binding, protected_context_keys=protected_context_keys
        )
        reference = result if isinstance(result, ArtifactReference) else store.stage_result(identity, result)
        # Serialization can invoke application decomposers. Fail early here;
        # the publication guard makes the final decision after verification.
        runtime.raise_if_failed()
        checkpoint = store.stage_checkpoint(identity)
        if bootstrap.resource_reporting:
            resource_snapshot = _stop_resources(collection)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        diagnostics = {
            "elapsed_seconds": time.monotonic() - started_monotonic,
            "user_cpu_seconds": usage.ru_utime,
            "system_cpu_seconds": usage.ru_stime,
            "max_rss_native_units": usage.ru_maxrss,
            "max_rss_unit": "bytes" if sys.platform == "darwin" else "kibibytes",
        }
        if bootstrap.resource_reporting:
            diagnostics.update(_resource_diagnostics(resource_snapshot, transport))
        completed_at = time.time()
        if checkpoint is not None:
            diagnostics["checkpoint"] = checkpoint.to_dict()
        return store.commit_staged_result(
            identity,
            reference,
            worker_pid=os.getpid(),
            worker_ppid=os.getppid(),
            started_at=started_at,
            completed_at=completed_at,
            diagnostics=diagnostics,
            publication_guard=runtime.completion_guard,
        )
    except BaseException as e:
        if bootstrap.resource_reporting and resource_snapshot is None:
            resource_snapshot = _stop_resources(collection)
        try:
            store.record_failure(
                identity,
                worker_pid=os.getpid(),
                worker_ppid=os.getppid(),
                started_at=started_at,
                failed_at=time.time(),
                error_type=type(e).__name__,
                message=secure_format_exception(e),
                diagnostics=(_resource_diagnostics(resource_snapshot, transport) if resource_snapshot else None),
            )
        except Exception:
            pass
        raise
    finally:
        sys.path[:] = old_sys_path
        if owns_auditor:
            AuditService.close()
        if transport is not None:
            # The outcome is already on disk; a session that will not close cleanly must not replace it.
            try:
                transport.close()
            except Exception as e:
                logging.getLogger(__name__).warning("could not close the cell session: %s", secure_format_exception(e))


def main():
    from nvflare.private.fed.app.client.task_worker_process import main as process_main

    process_main()


if __name__ == "__main__":
    main()
