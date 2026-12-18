# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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
import re

from nvflare.apis.executor import Executor
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_constant import ConnPropKey, SystemConfigs, SystemVarName
from nvflare.apis.workspace import Workspace
from nvflare.client.config import ExchangeFormat
from nvflare.client.decomposers import register_framework_decomposers
from nvflare.fuel.data_event.utils import get_scope_property
from nvflare.fuel.utils.argument_utils import parse_vars
from nvflare.fuel.utils.config_service import ConfigService
from nvflare.fuel.utils.json_scanner import JsonScanner, Node
from nvflare.fuel.utils.wfconf import resolve_var_refs
from nvflare.job_config.task_execution import CLIENT_API_EXECUTOR_PATH, prepare_task_execution, task_constructor_args
from nvflare.private.fed.task_worker.config_vars import CJ_EXECUTOR_ARGS, worker_config_env_names
from nvflare.private.fed_json_config import FedJsonConfigurator
from nvflare.private.json_configer import ConfigContext, ConfigError

from .client_runner import ClientRunnerConfig, TaskRouter


class _ExecutorDef(object):
    def __init__(self):
        self.tasks = []
        self.executor = None


FL_PACKAGES = ["nvflare"]
FL_MODULES = ["apis", "app_common", "widgets"]


class ClientJsonConfigurator(FedJsonConfigurator):
    def __init__(
        self, workspace_obj: Workspace, config_file_name: str, args, app_root: str, kv_list=None, exclude_libs=True
    ):
        """To init the ClientJsonConfigurator.

        Args:
            config_file_name: config file name
            exclude_libs: True/False to exclude the libs folder
        """
        self.args = args
        self.app_root = app_root
        self.workspace_obj = workspace_obj
        self.task_execution = None
        self.task_policy = None
        self._worker_config_paths = ()
        self._worker_config = None

        base_pkgs = FL_PACKAGES
        module_names = FL_MODULES

        if kv_list:
            assert isinstance(kv_list, list), "cmd_vars must be list, but got {}".format(type(kv_list))
            self.cmd_vars = parse_vars(kv_list)
        else:
            self.cmd_vars = {}

        # determine the values of variables that can be used in job config.
        sp_scheme = args.sp_scheme
        sp_target = args.sp_target
        sp_url = f"{sp_scheme}://{sp_target}"

        # determine relay URL
        # if relay is not used, use the root URL as relay URL
        relay_conn_props = get_scope_property(args.client_name, ConnPropKey.RELAY_CONN_PROPS)
        relay_url = None
        if relay_conn_props:
            relay_url = relay_conn_props.get(ConnPropKey.URL)
        if not relay_url:
            relay_url = sp_url

        if hasattr(args, "parent_url") and args.parent_url:
            parent_url = args.parent_url
        else:
            parent_url = sp_url

        sys_vars = {
            SystemVarName.JOB_ID: args.job_id,
            SystemVarName.SITE_NAME: args.client_name,
            SystemVarName.WORKSPACE: args.workspace,
            SystemVarName.ROOT_URL: sp_url,
            SystemVarName.CP_URL: parent_url,
            SystemVarName.RELAY_URL: relay_url,
            SystemVarName.SECURE_MODE: self.cmd_vars.get("secure_train", True),
            SystemVarName.JOB_CUSTOM_DIR: workspace_obj.get_app_custom_dir(args.job_id),
            SystemVarName.JOB_CONFIG_DIR: workspace_obj.get_app_config_dir(args.job_id),
        }

        FedJsonConfigurator.__init__(
            self,
            config_file_name=config_file_name,
            base_pkgs=base_pkgs,
            module_names=module_names,
            exclude_libs=exclude_libs,
            is_server=False,
            sys_vars=sys_vars,
        )

        self.config_files = [config_file_name]

        self.runner_config = None
        self.executors = []
        self.current_exe = None
        self._default_task_fetch_interval = 0.5

    def _resolve_config_vars(self, all_vars):
        names = worker_config_env_names() if self.config_data.get("execution_lifetime") == "task" else ()
        if names:
            # Resolve a worker view from the original config so references inside
            # named definitions and templates survive, even if CJ defines the same env name.
            worker_vars = copy.deepcopy(all_vars)
            for name in names:
                worker_vars.setdefault(f"${name}", "{$" + name + "}")
            self._worker_config = copy.deepcopy(self.config_data)
            resolve_var_refs(JsonScanner(self._worker_config, self.config_files), worker_vars)
        super()._resolve_config_vars(all_vars)

    def _use_worker_config_args(self):
        # Keep structural fields and shared codecs resolved on CJ. Only replace
        # constructor arguments of the components that actually run on workers.
        def worker_spec(resident, deferred, exclude=()):
            # References can share dictionaries with resident components.
            spec = copy.deepcopy(resident)
            args = task_constructor_args(spec)
            args.update({key: value for key, value in task_constructor_args(deferred).items() if key not in exclude})
            return spec

        self.config_data["executors"] = [
            {**resident, "executor": worker_spec(resident["executor"], deferred["executor"], CJ_EXECUTOR_ARGS)}
            for resident, deferred in zip(self.config_data["executors"], self._worker_config["executors"])
        ]
        components = self.config_data.get("components")
        if components is not None:
            self.config_data["components"] = [
                (
                    worker_spec(resident, deferred)
                    if resident["id"] in self.task_execution.compute_component_ids
                    else resident
                )
                for resident, deferred in zip(components, self._worker_config["components"])
            ]
        self._worker_config = None

    def start_config(self, config_ctx: ConfigContext):
        # References have been resolved; constructors must see the effective job settings.
        ConfigService.initialize(
            section_files={},
            config_path=[self.app_root],
            parsed_args=self.args,
            var_dict=self.cmd_vars,
        )
        ConfigService.add_section(SystemConfigs.APPLICATION_CONF, self.config_data)
        self.task_execution = prepare_task_execution(self.config_data)
        if self.task_execution is None:
            return
        if self._worker_config is not None:
            self._use_worker_config_args()
            self.task_execution = prepare_task_execution(self.config_data)
        worker_paths = [
            (f"components.#{index}", component)
            for index, component in enumerate(self.config_data.get("components", []), 1)
            if component["id"] in self.task_execution.compute_component_ids
        ]
        for index, definition in enumerate(self.config_data["executors"], 1):
            worker_paths.append((f"executors.#{index}.executor", definition["executor"]))
        # Authorize compute specifications before importing application code.
        # The trusted adapter is never a component selected by the job.
        for path, component in worker_paths:
            node = Node(component)
            node.paths = path.split(".")
            self._authorize_component_config_tree(component, config_ctx, node, force_current=True)
        self._worker_config_paths = tuple(path for path, _ in worker_paths)
        # CJ decodes federation tasks and worker results before/after worker execution.
        for plan in self.task_execution.executors:
            if self.get_class_path(plan.executor) == CLIENT_API_EXECUTOR_PATH:
                args = task_constructor_args(plan.executor)
                register_framework_decomposers(
                    args.get("params_exchange_format", ExchangeFormat.RAW),
                    args.get("server_expected_format", ExchangeFormat.NUMPY),
                )
        if self.task_execution.compute_component_ids:
            # The resident statistics privacy filters decode these payloads too.
            from nvflare.app_common.statistics.statisitcs_objects_decomposer import fobs_registration

            fobs_registration()
        from .task_execution_policy import TaskExecutionPolicy

        self.task_policy = TaskExecutionPolicy.from_workspace(self.workspace_obj)

    def process_config_element(self, config_ctx: ConfigContext, node: Node):
        path = node.path()
        if self.task_execution is not None:
            match = re.fullmatch(r"executors\.#([0-9]+)\.executor", path)
            if match:
                from .task_worker_executor import TaskWorkerExecutor

                plan = self.task_execution.executors[int(match.group(1)) - 1]
                adapter = TaskWorkerExecutor(
                    plan.executor,
                    plan.components,
                    self.task_policy,
                    worker_timeout=plan.worker_timeout,
                    result_wait_timeout=plan.result_wait_timeout,
                    enable_task_result_disk_offload=self.task_execution.enable_task_result_disk_offload,
                    enable_task_input_disk_offload=self.task_execution.enable_task_input_disk_offload,
                )
                self.current_exe.executor = adapter
                self.handlers.append(adapter)
                return
            if any(path == root or path.startswith(root + ".") for root in self._worker_config_paths):
                return
        FedJsonConfigurator.process_config_element(self, config_ctx, node)

        element = node.element
        path = node.path()

        # default task fetch interval
        if re.search(r"default_task_fetch_interval", path):
            if not isinstance(element, int) and not isinstance(element, float):
                raise ConfigError('"default_task_fetch_interval" must be a number, but got {}'.format(type(element)))

            if element <= 0:
                raise ConfigError('"default_task_fetch_interval" must > 0, but got {}'.format(element))

            self._default_task_fetch_interval = element
            return

        # executors
        if re.search(r"^executors\.#[0-9]+$", path):
            self.current_exe = _ExecutorDef()
            node.props["data"] = self.current_exe
            node.exit_cb = self._process_executor_def
            return

        if re.search(r"^executors\.#[0-9]+\.tasks$", path):
            self.current_exe.tasks = element
            return

        if re.search(r"^executors\.#[0-9]+\.executor$", path):
            self.current_exe.executor = self.authorize_and_build_component(element, config_ctx, node)
            return

    def _build_component(self, config_dict):
        t = super()._build_component(config_dict)
        if isinstance(t, FLComponent):
            self.handlers.append(t)
        return t

    def _process_executor_def(self, node: Node):
        e = node.props["data"]
        if not isinstance(e, _ExecutorDef):
            raise TypeError("e must be _ExecutorDef but got {}".format(type(e)))
        self.validate_tasks(e.tasks)

        if not isinstance(e.executor, Executor):
            raise ConfigError('"executor" must be an Executor object but got {}'.format(type(e.executor)))

        self.executors.append(e)

    def finalize_config(self, config_ctx: ConfigContext):
        FedJsonConfigurator.finalize_config(self, config_ctx)

        if len(self.executors) <= 0:
            raise ConfigError("executors are not specified")

        self._validate_client_api_executors()

        task_router = TaskRouter()
        for e in self.executors:
            task_router.add_executor(e.tasks, e.executor)

        self.runner_config = ClientRunnerConfig(
            task_router=task_router,
            task_data_filters=self.data_filter_table,
            task_result_filters=self.result_filter_table,
            components=self.components,
            handlers=self.handlers,
            default_task_fetch_interval=self._default_task_fetch_interval,
        )

    def _validate_client_api_executors(self):
        """Reject multiple ClientAPIExecutors that would share Client API runtime state.

        Job authoring treats executor types generically. Runtime validation is authoritative
        because client apps may also be supplied directly as JSON. Other Executor
        implementations remain unrestricted.
        """
        # Deferred import keeps the normal client configurator import path light for jobs
        # that do not use the Client API executor.
        from nvflare.app_common.executors.client_api_executor import ClientAPIExecutor

        client_api_executors = [e.executor for e in self.executors if isinstance(e.executor, ClientAPIExecutor)]
        if len(client_api_executors) > 1:
            modes = [e.execution_mode for e in client_api_executors]
            raise ConfigError(
                "only one ClientAPIExecutor is supported per client job, regardless of execution mode; "
                f"configured modes: {modes}. Configure one executor for all Client API task names and "
                "dispatch by task name in the trainer entry point"
            )
