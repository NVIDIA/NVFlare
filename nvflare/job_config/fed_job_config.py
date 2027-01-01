# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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
import ast
import builtins
import inspect
import json
import os
import shutil
import sys
import sysconfig
import uuid
from enum import Enum
from site import getsitepackages, getusersitepackages
from tempfile import TemporaryDirectory, mkdtemp
from typing import Dict, List

from nvflare.fuel.utils.class_utils import get_component_init_parameters
from nvflare.fuel.utils.job_secret_scanner import warn_on_potential_secrets_in_job_dir
from nvflare.fuel.utils.log_utils import get_obj_logger
from nvflare.fuel.utils.validation_utils import check_job_name, check_object_type
from nvflare.job_config.base_app_config import BaseAppConfig
from nvflare.job_config.fed_app_config import FedAppConfig
from nvflare.job_config.task_execution import (
    get_client_execution_lifetime,
    prepare_task_execution,
    validate_task_resources,
)
from nvflare.job_config.task_workflows import validate_task_workflows
from nvflare.private.fed.app.fl_conf import FL_PACKAGES
from nvflare.private.fed.app.utils import kill_child_processes
from nvflare.utils.job_launcher_utils import normalize_cj_resource_spec
from nvflare.utils.process_utils import popen_in_new_session

CONFIG = "config"
CUSTOM = "custom"
FED_SERVER_JSON = "config_fed_server.json"
FED_CLIENT_JSON = "config_fed_client.json"
META_JSON = "meta.json"
BACKUP_ROOT = ".nvflare_job_backups"


class FedJobConfig:
    """FedJobConfig represents the job in the NVFlare."""

    def __init__(self, job_name, min_clients, mandatory_clients=None, meta_props=None) -> None:
        """FedJobConfig uses the job_name,  min_clients and optional mandatory_clients to create the object.
        It also provides the method to add in the FedApp, the deployment map of the FedApp and participants,
        and the resource _spec requirements of the participants if needed.

        Args:
            job_name: the name of the NVFlare job
            min_clients: the minimum number of clients for the job
            mandatory_clients: mandatory clients to run the job (optional)
            meta_props: additional meta properties for the job (optional)
        """
        super().__init__()

        self._validate_meta_props(meta_props)

        self.job_name = job_name
        self.min_clients = min_clients
        self.mandatory_clients = mandatory_clients
        self.meta_props = meta_props
        self.app_packages = []

        self.fed_apps: Dict[str, FedAppConfig] = {}
        self.deploy_map: Dict[str, str] = {}
        self.resource_specs: Dict[str, Dict] = {}

        self.custom_modules = []
        self._copied_source_by_dest = {}
        self.logger = get_obj_logger(self)

    @staticmethod
    def _validate_meta_props(meta_props):
        if meta_props:
            check_object_type("meta_props", meta_props, dict)
            if "name" in meta_props:
                raise ValueError("meta_props must not override the reserved 'name' property")

    def set_app_packages(self, app_packages: List[str]):
        """Set app packages.
        When generating job config, code from these packages will not be included into "custom" folder.

        Args:
            app_packages: app packages

        Returns: None

        """
        if not app_packages:
            app_packages = []
        else:
            check_object_type("app_packages", app_packages, list)

        self.app_packages = app_packages

    def add_fed_app(self, app_name: str, fed_app: FedAppConfig):
        if not isinstance(fed_app, FedAppConfig):
            raise RuntimeError(f"server_app must be type of FedAppConfig, but got {fed_app.__class__}")

        self.fed_apps[app_name] = fed_app

    def set_site_app(self, site_name: str, app_name: str):
        """assign an app to a certain site.

        Args:
            site_name: The target site name.
            app_name: The app name.

        Returns:

        """
        if app_name not in self.fed_apps.keys():
            raise RuntimeError(f"fed_app {app_name} does not exist.")

        self.deploy_map[site_name] = app_name

    def add_resource_spec(self, site_name: str, resource_spec: Dict):
        """Add resource requirements for one site or the portable ``@default`` block."""
        if site_name in self.resource_specs.keys():
            raise RuntimeError(f"{site_name} resource specs already exist.")
        if not isinstance(resource_spec, dict):
            raise RuntimeError(f"resource_spec must be a dict. But got: {resource_spec.__class__}")

        self.resource_specs[site_name] = resource_spec

    def _prepare_meta(self):
        """Validate and serialize job metadata before replacing an existing export."""
        self._validate_meta_props(self.meta_props)
        meta_json = {
            "name": self.job_name,
            "resource_spec": self.resource_specs,
            "min_clients": self.min_clients,
            "deploy_map": self._get_deploy_map(),
        }
        if self.mandatory_clients:
            meta_json["mandatory_clients"] = self.mandatory_clients

        if self.meta_props:
            meta_json.update(self.meta_props)

        task_sites = {
            site
            for site, app_name in self.deploy_map.items()
            if site != "server"
            and self.fed_apps[app_name].client_app
            and get_client_execution_lifetime(self.fed_apps[app_name].client_app.additional_params) == "task"
        }
        normalize_cj_resource_spec(meta_json, task_sites)

        if any(
            app.client_app and app.client_app.additional_params.get("execution_lifetime", "job") == "task"
            for app in self.fed_apps.values()
        ):
            for fed_app in self.fed_apps.values():
                server_app = fed_app.server_app
                if server_app is not None:
                    validate_task_workflows(server_app)

        for site, app_name in self.deploy_map.items():
            app = self.fed_apps[app_name].client_app
            if app and get_client_execution_lifetime(app.additional_params) == "task":
                # ALL_SITES also receives any site-specific overrides in meta.
                sites = {site}
                if site == "@ALL":
                    sites.update(meta_json.get("resource_spec", {}))
                    sites.update(meta_json.get("launcher_spec", {}))
                    sites.difference_update({"server", "@default", "default"})
                for receiving_site in sites:
                    # Export cannot know the receiving site's trusted backend
                    # or admission policy. Enforce resource capability there.
                    validate_task_resources(meta_json, receiving_site)

        return json.dumps(meta_json, indent=4)

    def _generate_meta(self, job_dir, json_dump):
        """Atomically write the pre-validated job metadata."""
        meta_file = os.path.join(job_dir, META_JSON)
        temp_file = f"{meta_file}.tmp"
        try:
            with open(temp_file, "w") as outfile:
                outfile.write(json_dump)
            os.replace(temp_file, meta_file)
        except OSError:
            if os.path.exists(temp_file):
                os.remove(temp_file)
            raise

    def generate_job_config(self, job_root):
        """generate the job config

        Returns:

        """
        # Revalidate at the filesystem boundary in case this low-level object was
        # constructed directly or job_name was changed after construction.
        # check_job_name() rejects names starting with ".", so a validated
        # job name can never collide with BACKUP_ROOT or the staging dirs.
        check_job_name("job_name", self.job_name)
        # Anchor to the entry CWD so a CWD change during the long generation
        # phase cannot redirect the publish/replace operations to a different,
        # unvalidated directory tree.
        job_root = os.path.abspath(job_root)
        os.makedirs(job_root, exist_ok=True)
        job_dir = os.path.join(job_root, self.job_name)
        backup_root = os.path.join(job_root, BACKUP_ROOT)
        self._warn_stranded_backups(backup_root)
        json_dump = self._prepare_meta()
        replace_existing = False
        if os.path.exists(job_dir):
            if self._is_valid_job_folder(job_dir, self.job_name):
                replace_existing = True
            else:
                raise RuntimeError(f"Job folder {job_dir} already exists and does not belong to job {self.job_name}.")

        # Build in a sibling directory and publish only after the ownership
        # marker and all app files are complete. An interrupted export therefore
        # cannot leave an unowned job directory that blocks a retry.
        temp_job_dir = mkdtemp(prefix=f".{self.job_name}.", dir=job_root)
        try:
            self._generate_meta(temp_job_dir, json_dump)

            for app_name, fed_app in self.fed_apps.items():
                self.custom_modules = []
                self._copied_source_by_dest = {}
                config_dir = os.path.join(temp_job_dir, app_name, CONFIG)
                custom_dir = os.path.join(temp_job_dir, app_name, CUSTOM)
                os.makedirs(config_dir, exist_ok=True)
                # custom_dir will be created on-demand if custom code is added.

                if fed_app.server_app:
                    self._get_server_app(config_dir, custom_dir, fed_app)

                if fed_app.client_app:
                    self._get_client_app(config_dir, custom_dir, fed_app)

            if replace_existing:
                os.makedirs(backup_root, exist_ok=True)
                backup_job_dir = os.path.join(backup_root, uuid.uuid4().hex)
                os.replace(job_dir, backup_job_dir)
                try:
                    os.replace(temp_job_dir, job_dir)
                except BaseException:
                    os.replace(backup_job_dir, job_dir)
                    raise
                # The replacement is committed at this point, so a backup
                # disposal failure must not be reported as an export failure.
                try:
                    self._remove_backup_export(job_root, backup_job_dir)
                except OSError:
                    self.logger.warning(
                        f"The export was published but the replaced backup could not be removed; "
                        f"it remains at {backup_job_dir} and can be removed manually."
                    )
            else:
                os.replace(temp_job_dir, job_dir)
        except BaseException:
            shutil.rmtree(temp_job_dir, ignore_errors=True)
            raise

    def _warn_stranded_backups(self, backup_root):
        """Report backups left behind by a previously interrupted replacement.

        A backup is only consumed by the invocation that created it, so it is
        surfaced for manual recovery instead of being restored or deleted
        based on its on-disk contents.
        """
        try:
            stranded = os.listdir(backup_root)
        except OSError:
            return
        if stranded:
            self.logger.warning(
                f"{backup_root} contains {len(stranded)} backup(s) preserved from interrupted exports; "
                f"recover or remove them manually."
            )

    @staticmethod
    def _remove_backup_root_if_empty(backup_root):
        try:
            os.rmdir(backup_root)
        except OSError:
            pass

    def _remove_backup_export(self, job_root, backup_job_dir):
        cleanup_dir = mkdtemp(prefix=".nvflare_job_cleanup.", dir=job_root)
        os.rmdir(cleanup_dir)
        os.replace(backup_job_dir, cleanup_dir)
        self._remove_backup_root_if_empty(os.path.dirname(backup_job_dir))
        shutil.rmtree(cleanup_dir, ignore_errors=True)

    def simulator_run(self, workspace, clients=None, n_clients=None, threads=None, gpu=None, log_config=None):
        if any(
            app.client_app and app.client_app.additional_params.get("execution_lifetime", "job") == "task"
            for app in self.fed_apps.values()
        ):
            raise ValueError(
                "local Process task execution is deferred; simulator requires job lifetime. Export task jobs for a Kubernetes/Slurm site"
            )
        with TemporaryDirectory() as job_root:
            self.generate_job_config(job_root)
            warn_on_potential_secrets_in_job_dir(job_root, job_name=self.job_name)

            try:
                args = [
                    sys.executable,
                    "-m",
                    "nvflare.private.fed.app.simulator.simulator",
                    os.path.join(job_root, self.job_name),
                    "-w",
                    workspace,
                ]
                if clients:
                    clients = self._trim_whitespace(clients)
                    args += ["-c", str(clients)]
                if n_clients:
                    args += ["-n", str(n_clients)]
                if threads:
                    args += ["-t", str(threads)]
                if gpu:
                    gpu = self._trim_whitespace(gpu)
                    args += ["-gpu", str(gpu)]
                if log_config:
                    args.append("-l" + str(log_config))

                new_env = os.environ.copy()
                process = popen_in_new_session(args, shell=False, env=new_env)

                return_code = process.wait()
                return return_code

            except KeyboardInterrupt:
                self.logger.info("KeyboardInterrupt, terminate all the child processes.")
                kill_child_processes(os.getpid())
                return -9

    def _get_server_app(self, config_dir, custom_dir, fed_app):
        server_app = {"format_version": 2, "workflows": []}
        for workflow in fed_app.server_app.workflows:
            server_app["workflows"].append(
                {
                    "id": workflow.id,
                    "path": self._get_class_path(workflow.controller, custom_dir),
                    "args": self._get_args(workflow.controller, custom_dir),
                }
            )
        self._get_base_app(custom_dir, fed_app.server_app, server_app)

        # Add additional system parameters to the server app config
        if fed_app.server_app.additional_params:
            server_app.update(fed_app.server_app.additional_params)

        server_config = os.path.join(config_dir, FED_SERVER_JSON)
        with open(server_config, "w") as outfile:
            json_dump = json.dumps(server_app, indent=4)
            outfile.write(json_dump)

        self._copy_ext_scripts(
            custom_dir,
            fed_app.server_app.ext_scripts,
            fed_app.server_app._ext_script_destinations,
        )
        self._copy_ext_dirs(custom_dir, fed_app.server_app)
        self._copy_file_sources(config_dir, custom_dir, fed_app.server_app.file_sources)

    def _copy_file_sources(self, config_dir, custom_dir, file_sources):
        for s in file_sources:
            # s is a tuple of (src_path, dest_dir)
            src_path, dest_dir, app_folder_type = s

            if app_folder_type == "config":
                target_dir = config_dir
            else:
                target_dir = custom_dir

            if dest_dir:
                dest_path = os.path.join(target_dir, dest_dir)
                if not os.path.exists(dest_path):
                    os.makedirs(dest_path, exist_ok=True)
            else:
                dest_path = target_dir

            if os.path.isfile(src_path):
                base_name = os.path.basename(src_path)
                dest_file = os.path.join(dest_path, base_name)
                os.makedirs(dest_path, exist_ok=True)
                shutil.copy(src_path, dest_file)
            else:
                # this is a dir
                ignore = (
                    None if app_folder_type == "config" else shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
                )
                shutil.copytree(src_path, dest_path, dirs_exist_ok=True, ignore=ignore)

    def _copy_ext_scripts(self, custom_dir, ext_scripts, ext_script_destinations=None):
        ext_script_destinations = ext_script_destinations or {}
        copied_registrations = set()
        for script in ext_scripts:
            if os.path.exists(script):
                relative_scripts = ext_script_destinations.get(script)
                if relative_scripts:
                    source_file = self._resolved_path(script)
                    source_path_for_root = source_file
                elif os.path.isabs(script):
                    source_file = self._resolved_path(script)
                    relative_scripts = [self._get_relative_script(source_file)]
                    source_path_for_root = source_file
                else:
                    source_file = script
                    relative_scripts = [script]
                    source_path_for_root = os.path.abspath(script)
                for relative_script in relative_scripts:
                    relative_script = os.path.normpath(relative_script)
                    if (
                        relative_script in ("", os.curdir)
                        or os.path.isabs(relative_script)
                        or relative_script == os.pardir
                        or relative_script.startswith(os.pardir + os.sep)
                    ):
                        raise ValueError(f"Invalid external script path: {script}")

                    registration = (source_file, relative_script)
                    if registration in copied_registrations:
                        continue
                    copied_registrations.add(registration)

                    dest_file = os.path.join(custom_dir, relative_script)
                    module_path = relative_script[:-3] if relative_script.endswith(".py") else relative_script
                    if os.path.basename(module_path) == "__init__" and os.path.dirname(module_path):
                        module_path = os.path.dirname(module_path)
                    module = module_path.replace(os.sep, ".")
                    path_depth = len(module_path.split(os.sep))
                    if os.path.basename(source_file) != "__init__.py":
                        path_depth -= 1
                    source_root = os.path.dirname(source_path_for_root)
                    for _ in range(path_depth):
                        source_root = os.path.dirname(source_root)
                    self._copy_source_file(
                        custom_dir,
                        module,
                        source_file,
                        dest_file,
                        source_root=source_root,
                        is_external_script=True,
                    )

    def _copy_ext_dirs(self, custom_dir, app_config: BaseAppConfig):
        for dir in app_config.ext_dirs:
            shutil.copytree(
                dir, custom_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
            )

    def _get_relative_script(self, script):
        script_path = self._resolved_path(script)
        package_path = None
        for path in sys.path:
            path = self._resolved_path(path or os.curdir)
            if self._is_path_within(script_path, path):
                if package_path is None or len(path) > len(package_path):
                    package_path = path
        if package_path:
            return os.path.relpath(script_path, package_path)
        return os.path.basename(script_path)

    def _get_class_path(self, obj, custom_dir):
        module = obj.__module__
        source_file = inspect.getsourcefile(obj.__class__)
        if module == "__main__":
            module = os.path.splitext(os.path.basename(source_file))[0]
        if not self._is_installed_module(module, source_file):
            self._get_custom_file(custom_dir, module, source_file)

        return module + "." + obj.__class__.__name__

    @classmethod
    def _installed_package_roots(cls):
        roots = [sysconfig.get_path(name) for name in ("stdlib", "platstdlib", "purelib", "platlib")]
        roots.extend(getsitepackages())
        roots.append(getusersitepackages())
        return {cls._resolved_path(root) for root in roots if root}

    def _is_installed_module(self, module, source_file):
        source_root = self._derive_source_root(module=module, source_file=source_file)
        return self._resolved_path(source_root) in self._installed_package_roots()

    @staticmethod
    def _resolved_path(path):
        return os.path.normcase(os.path.realpath(os.path.abspath(path)))

    @classmethod
    def _is_path_within(cls, path, root):
        path = cls._resolved_path(path)
        root = cls._resolved_path(root)
        try:
            return os.path.commonpath([path, root]) == root
        except ValueError:
            return False

    @staticmethod
    def _module_parts(module):
        parts = module.split(".") if module else []
        if not parts or any(not part.isidentifier() for part in parts):
            raise ValueError(f"Invalid module path: {module}")
        return parts

    def _derive_source_root(self, module, source_file):
        module_parts = self._module_parts(module)
        if os.path.basename(source_file) == "__init__.py":
            expected_source = os.path.join(*module_parts, "__init__.py")
        else:
            expected_source = os.path.join(*module_parts) + ".py"

        source_file = os.path.normpath(os.path.abspath(source_file))
        source_parts = os.path.normcase(source_file).split(os.sep)
        expected_parts = os.path.normcase(expected_source).split(os.sep)
        if source_parts[-len(expected_parts) :] != expected_parts:
            raise ValueError(f"Source path '{source_file}' does not match module '{module}'")

        source_root = source_file
        for _ in expected_parts:
            source_root = os.path.dirname(source_root)
        return source_root

    def _validate_source_path(self, source_file, source_root):
        source_file = self._resolved_path(source_file)
        source_root = self._resolved_path(source_root)
        if not self._is_path_within(source_file, source_root):
            raise ValueError(f"Source path '{source_file}' resolves outside the allowed source root '{source_root}'")
        return source_file, source_root

    def _check_destination_collision(self, source_file, dest_file):
        existing_source = self._copied_source_by_dest.get(dest_file)
        if not existing_source:
            return

        sources_are_same = source_file == existing_source
        if not sources_are_same:
            try:
                sources_are_same = os.path.samefile(source_file, existing_source)
            except OSError:
                sources_are_same = False
        if not sources_are_same:
            raise ValueError(
                f"Source paths '{existing_source}' and '{source_file}' map to the same destination '{dest_file}'"
            )

    def _validate_copy_paths(self, custom_dir, source_file, source_root, dest_file):
        os.makedirs(custom_dir, exist_ok=True)
        source_file, source_root = self._validate_source_path(source_file, source_root)
        custom_dir = self._resolved_path(custom_dir)
        dest_file = self._resolved_path(dest_file)
        if not self._is_path_within(dest_file, custom_dir):
            raise ValueError(f"Destination path '{dest_file}' resolves outside the custom directory '{custom_dir}'")
        paths_are_same = source_file == dest_file
        if not paths_are_same and os.path.exists(dest_file):
            try:
                paths_are_same = os.path.samefile(source_file, dest_file)
            except OSError:
                paths_are_same = False
        if paths_are_same:
            raise ValueError(f"Source and destination resolve to the same file: {source_file}")
        self._check_destination_collision(source_file, dest_file)
        return source_file, source_root, dest_file

    def _get_custom_file(self, custom_dir, module, source_file, source_root=None, flat_import_roots=None):
        module_parts = self._module_parts(module)
        if source_root is None:
            source_root = self._derive_source_root(module=module, source_file=source_file)
        source_file, source_root = self._validate_source_path(source_file, source_root)

        package = module_parts[0]
        if package in FL_PACKAGES or package in self.app_packages:
            return

        if os.path.basename(source_file) == "__init__.py":
            dest = os.path.join(*module_parts, "__init__.py")
        else:
            dest = os.path.join(*module_parts) + ".py"
        dest_file = os.path.join(custom_dir, dest)

        if module in self.custom_modules:
            self._validate_copy_paths(custom_dir, source_file, source_root, dest_file)
            return

        self.custom_modules.append(module)
        try:
            self._copy_source_file(
                custom_dir,
                module,
                source_file,
                dest_file,
                source_root=source_root,
                flat_import_roots=flat_import_roots,
            )
        except Exception:
            self.custom_modules.remove(module)
            raise

    def _resolve_import_module(self, module, import_source, level, source_file):
        import_parts = self._module_parts(import_source) if import_source else []
        if level == 0:
            return ".".join(import_parts)

        module_parts = self._module_parts(module)
        if os.path.basename(source_file) == "__init__.py":
            package_parts = module_parts
        else:
            package_parts = module_parts[:-1]
        if level > len(package_parts):
            relative_import = "." * level + (import_source or "*")
            raise ValueError(
                f"Relative import '{relative_import}' from module '{module}' escapes the allowed source root"
            )
        keep_parts = len(package_parts) - level + 1
        resolved_parts = package_parts[:keep_parts] + import_parts
        return ".".join(resolved_parts) if resolved_parts else None

    def _copy_source_file(
        self,
        custom_dir,
        module,
        source_file,
        dest_file,
        source_root,
        is_external_script=False,
        flat_import_roots=None,
    ):
        source_file, source_root, dest_file = self._validate_copy_paths(
            custom_dir=custom_dir,
            source_file=source_file,
            source_root=source_root,
            dest_file=dest_file,
        )
        import_specs = []
        if source_file.endswith(".py"):
            with open(source_file, "rb") as sf:
                import_specs = list(self.locate_imports(sf))

        os.makedirs(os.path.dirname(dest_file), exist_ok=True)
        self._copied_source_by_dest[dest_file] = source_file
        shutil.copyfile(source_file, dest_file)

        source_dir = os.path.dirname(source_file)
        is_flat_external_script = is_external_script and not os.path.isfile(os.path.join(source_dir, "__init__.py"))
        is_flat_module = (is_flat_external_script or "." not in module) and os.path.basename(
            source_file
        ) != "__init__.py"
        if is_flat_module and flat_import_roots is None:
            flat_import_roots = [source_dir, source_root]
            if is_external_script and "." not in module:
                flat_import_roots.append(os.path.dirname(source_dir))
        for import_source, level in import_specs:
            import_module = self._resolve_import_module(module, import_source, level, source_file)
            if not import_module:
                continue
            import_path = os.path.join(*self._module_parts(import_module)) + ".py"
            # Flat modules retain the registered script's ordered roots; package modules stay anchored to their root.
            search_roots = list(flat_import_roots) if level == 0 and is_flat_module else [source_root]
            checked_roots = set()
            for search_root in search_roots:
                search_root = self._resolved_path(search_root)
                if search_root in checked_roots:
                    continue
                checked_roots.add(search_root)
                import_source_file = os.path.join(search_root, import_path)
                if os.path.isfile(import_source_file):
                    self._get_custom_file(
                        custom_dir,
                        import_module,
                        import_source_file,
                        source_root=search_root,
                        flat_import_roots=flat_import_roots if "." not in import_module else None,
                    )
                    break

    def _get_client_app(self, config_dir, custom_dir, fed_app):
        client_app = {"format_version": 2, "executors": []}
        for e in fed_app.client_app.executors:
            client_app["executors"].append(
                {
                    "tasks": e.tasks,
                    "executor": {
                        "path": self._get_class_path(e.executor, custom_dir),
                        "args": self._get_args(e.executor, custom_dir),
                    },
                }
            )
        self._get_base_app(custom_dir, fed_app.client_app, client_app)

        # Add additional system parameters to the client app config
        if fed_app.client_app.additional_params:
            client_app.update(fed_app.client_app.additional_params)
        if client_app.get("execution_lifetime", "job") == "task":
            client_app["format_version"] = 3
        prepare_task_execution(client_app)

        client_config = os.path.join(config_dir, FED_CLIENT_JSON)
        with open(client_config, "w") as outfile:
            json_dump = json.dumps(client_app, indent=4)
            outfile.write(json_dump)

        self._copy_ext_scripts(
            custom_dir,
            fed_app.client_app.ext_scripts,
            fed_app.client_app._ext_script_destinations,
        )
        self._copy_ext_dirs(custom_dir, fed_app.client_app)
        self._copy_file_sources(config_dir, custom_dir, fed_app.client_app.file_sources)

    def _get_base_app(self, custom_dir, app, app_config):
        app_config["components"] = []
        for cid, component in app.components.items():
            app_config["components"].append(
                {
                    "id": cid,
                    "path": self._get_class_path(component, custom_dir),
                    "args": self._get_args(component, custom_dir),
                }
            )

        app_config["task_data_filters"] = self._process_filters(app.task_data_filters, custom_dir)
        app_config["task_result_filters"] = self._process_filters(app.task_result_filters, custom_dir)

    def _process_filters(self, taskset_filters: list, custom_dir):
        """Process taskset_filters into app filter configuration

        Args:
            taskset_filters: the list of tuples that contain taskset/filters association.
            custom_dir: custom dir of the app.

        Returns: app filter configuration that is a list of dicts, each dict represents a taskset/filters
            association.

        """
        app_config_filters = []
        for task_set, filter_list in taskset_filters:
            filters = []
            for f in filter_list:
                filters.append(
                    {
                        "path": self._get_class_path(f, custom_dir),
                        "args": self._get_args(f, custom_dir),
                    }
                )

            app_config_filters.append({"tasks": list(task_set), "filters": filters})
        return app_config_filters

    def _values_differ(self, default_val, attr_val):
        """Check if attribute value differs from default. Returns True if they differ."""
        # Handle None values
        if default_val is None or attr_val is None:
            return default_val is not attr_val

        # General comparison
        try:
            result = default_val != attr_val
            # Ensure we get a boolean (numpy arrays return arrays, not bool)
            if isinstance(result, bool):
                return result
            # Non-bool result, assume different
            return True
        except Exception:
            return True

    def _get_args(self, component, custom_dir):
        args = {}
        if hasattr(component, "__dict__"):
            parameters = get_component_init_parameters(component)
            attrs = component.__dict__
            always_serialize_args = set(getattr(component, "_always_serialize_args", ()))

            for param in parameters:
                attr_key = param if param in attrs.keys() else "_" + param

                if attr_key in ["args", "kwargs"]:
                    continue

                if attr_key in attrs.keys() and (
                    param in always_serialize_args or self._values_differ(parameters[param].default, attrs[attr_key])
                ):
                    if attrs[attr_key] is None or type(attrs[attr_key]).__name__ in dir(builtins):
                        args[param] = attrs[attr_key]
                    elif issubclass(attrs[attr_key].__class__, Enum):
                        args[param] = attrs[attr_key].value
                    else:
                        args[param] = {
                            "path": self._get_class_path(attrs[attr_key], custom_dir),
                            "args": self._get_args(attrs[attr_key], custom_dir),
                        }

        return args

    def _get_filters(self, filters, custom_dir):
        r = []
        for f in filters:
            r.append({"path": self._get_class_path(f, custom_dir), "args": self._get_args(f, custom_dir)})
        return r

    def locate_imports(self, sf):
        """Locate imported modules in a Python source file.

        Args:
            sf: source file

        Returns:
            yield (module name or None, relative import level) tuples

        """
        source = sf.read()
        source_file = getattr(sf, "name", "<unknown>")
        tree = ast.parse(source, filename=source_file)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for imported_name in node.names:
                    yield imported_name.name, 0
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    yield node.module, node.level
                else:
                    for imported_name in node.names:
                        import_source = None if imported_name.name == "*" else imported_name.name
                        yield import_source, node.level

    def _get_deploy_map(self):
        deploy_map = {}
        for site, app_name in self.deploy_map.items():
            deploy_map[app_name] = deploy_map.get(app_name, [])
            deploy_map[app_name].append(site)
        return deploy_map

    def _trim_whitespace(self, string: str):
        strings = string.split(",")
        for i in range(len(strings)):
            strings[i] = strings[i].strip()
        return ",".join(strings)

    @staticmethod
    def _is_valid_job_folder(job_folder: str, job_name: str) -> bool:
        meta_file = os.path.join(job_folder, META_JSON)
        try:
            with open(meta_file) as f:
                metadata = json.load(f)
                return isinstance(metadata, dict) and metadata.get("name") == job_name
        except (OSError, json.JSONDecodeError):
            return False
