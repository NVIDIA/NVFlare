# Copyright (c) 2023, NVIDIA CORPORATION.  All rights reserved.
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

import errno
import json
import os
import re
import stat
import uuid
from collections import OrderedDict
from typing import Any, Dict, Optional, Union

import torch

from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, WorkspaceConstants
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.abstract.model import ModelLearnable
from nvflare.app_common.abstract.model_persistor import ModelPersistor
from nvflare.app_common.app_constant import AppConstants, DefaultCheckpointFileName, EnvironmentKey
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.model_desc import ModelDescriptor
from nvflare.app_common.utils.file_utils import resolve_path_under_root
from nvflare.app_opt.pt.decomposers import TensorDecomposer
from nvflare.app_opt.pt.model_persistence_format_manager import PTModelPersistenceFormatManager
from nvflare.fuel.sec import model_audit
from nvflare.fuel.utils import fobs


def _same_file(first: str, second: str) -> bool:
    # a training output may not exist yet, so fall back to the canonical path when samefile cannot answer
    try:
        if not os.path.samefile(first, second):
            return False
    except OSError:
        return os.path.realpath(first) == os.path.realpath(second)
    # samefile also matches a hard link, but os.replace() swaps only the output entry, so a linked source
    # keeps its weights; compare the resolved source with the entry the save will replace
    source_path = os.path.realpath(first)
    output_dir, output_name = os.path.split(second)
    return (
        os.path.dirname(source_path).casefold() == os.path.realpath(output_dir).casefold()
        and os.path.basename(source_path).casefold() == output_name.casefold()
    )


class PTFileModelPersistor(ModelPersistor):
    def __init__(
        self,
        exclude_vars: Optional[str] = None,
        model: Optional[Union[torch.nn.Module, str, Dict[str, Any]]] = None,
        global_model_file_name: str = DefaultCheckpointFileName.GLOBAL_MODEL,
        best_global_model_file_name: str = DefaultCheckpointFileName.BEST_GLOBAL_MODEL,
        source_ckpt_file_full_name: Optional[str] = None,
        filter_id: Optional[str] = None,
        load_weights_only: bool = True,
        allow_numpy_conversion: bool = True,
        load_device: Optional[str] = None,
    ):
        """Persist pytorch-based model to/from file system.

        This Model Persistor tries to load PT model data in the following three ways:

            1. Load from a specified source checkpoint file
            2. Load from a location from the app folder
            3. Load from a torch model object

        The Persistor tries method 1 first if the source_ckpt_file_full_name is specified;
        If source_ckpt_file_full_name is not specified, it tries method 2;
        If no checkpoint location is specified in the app folder, it tries method 3.

        Method 2 - Load from a location from the app folder

        It is assumed that the app folder must contain the environments.json file. Among other things, this
        JSON file must specify where to find the checkpoint file. It does so with two JSON elements:

            - APP_CKPT_DIR: specifies the folder (within the app) where the checkpoint file resides.
            - APP_CKPT: specifies the base file name of the checkpoint

        Here is an example of the environments.json content::

            {
                "APP_CKPT_DIR": "model",
                "APP_CKPT": "pretrained_model.pt"
            }

        In this example, the checkpoint file is located in the "model" folder within the app and is named
        pretrained_model.pt.

        Method 3 - Load from a torch model object. In this case, the 'model' arg must be a valid torch
        model, or the component ID of a valid torch model included in the "components" section of
        your config_fed_server.json.

        If all 3 methods fail, system_panic() is called.

        If checkpoint folder name is specified, then global model and best global model will be saved to it;
        Otherwise they will be saved directly in the app folder.

        The model is saved in a dict depending on the persistor you used. You might need to access it with
        ``model.load_state_dict(torch.load(path_to_model)["model"])`` as there is additional meta information together with the model weights.

        Args:
            exclude_vars (str, optional): regex expression specifying weight vars to be excluded from training. Defaults to None.
            model: Model input. Can be one of:
                - torch.nn.Module: Direct model instance
                - str: Component ID of a model registered in config
                - dict: {"path": "fully.qualified.Class", "args": {...}} for dynamic instantiation
                Defaults to None.
            global_model_file_name (str, optional): file name for saving global model. Defaults to DefaultCheckpointFileName.GLOBAL_MODEL.
            best_global_model_file_name (str, optional): file name for saving best global model. Defaults to DefaultCheckpointFileName.BEST_GLOBAL_MODEL.
            source_ckpt_file_full_name (str, optional): full file name for source model checkpoint file. Defaults to None.
            filter_id: Optional string that defines a filter component that is applied to prepare the model to be saved,
                e.g. for serialization of custom Python objects.
            load_weights_only: Indicates whether torch's unpickler should be restricted to loading only tensors, primitive types, dictionaries
                and any types added via :func:`torch.serialization.add_safe_globals`. Defaults to True (safe mode). Set to False
                for legacy checkpoints that require full unpickling (pre-PyTorch 2.6 behavior).
            allow_numpy_conversion (bool): If set to True, enables conversion between PyTorch tensors and NumPy arrays.
                PyTorch tensors will be converted to NumPy arrays during 'load_model',
                and NumPy arrays will be converted to PyTorch tensors during 'save_model'. Defaults to True.
            load_device: Optional torch device for loading the initial checkpoint. Defaults to None, which loads on
                cuda:0 when CUDA is available, otherwise cpu.
        Raises:
            ValueError: when source_ckpt_file_full_name does not exist
        """
        super().__init__(
            filter_id=filter_id,
        )
        self.exclude_vars = re.compile(exclude_vars) if exclude_vars else None
        self.model = model
        self._app_root = None
        self.log_dir = None
        self.ckpt_preload_path = None
        self.persistence_manager = None
        self.ckpt_dir_env_key = EnvironmentKey.CHECKPOINT_DIR
        self.ckpt_file_name_env_key = EnvironmentKey.CHECKPOINT_FILE_NAME
        self.global_model_file_name = global_model_file_name
        self.best_global_model_file_name = best_global_model_file_name
        self.source_ckpt_file_full_name = source_ckpt_file_full_name
        self.load_weights_only = load_weights_only
        self._allow_numpy_conversion = allow_numpy_conversion
        self.load_device = load_device

        self.default_train_conf = None

        # Note: We don't validate existence here because the checkpoint path may be
        # a server-side path that doesn't exist on the job submission machine.
        # Existence is validated at runtime in load_model() when the job executes.

    def _initialize(self, fl_ctx: FLContext):
        app_root = fl_ctx.get_prop(FLContextKey.APP_ROOT)
        if not app_root:
            self.system_panic(reason="APP_ROOT is required to initialize checkpoint paths.", fl_ctx=fl_ctx)
            return
        env = None
        run_args = fl_ctx.get_prop(FLContextKey.ARGS)
        if run_args:
            env_config_file_name = os.path.join(app_root, run_args.env)
            if os.path.exists(env_config_file_name):
                try:
                    with open(env_config_file_name) as file:
                        env = json.load(file)
                except Exception:
                    self.system_panic(
                        reason="error opening env config file {}".format(env_config_file_name), fl_ctx=fl_ctx
                    )
                    return

        if env is not None:
            if env.get(self.ckpt_dir_env_key, None):
                fl_ctx.set_prop(AppConstants.LOG_DIR, env[self.ckpt_dir_env_key], private=True, sticky=True)
            if env.get(self.ckpt_file_name_env_key) is not None:
                fl_ctx.set_prop(
                    AppConstants.CKPT_PRELOAD_PATH, env[self.ckpt_file_name_env_key], private=True, sticky=True
                )

        log_dir = fl_ctx.get_prop(AppConstants.LOG_DIR)
        try:
            app_root = os.path.realpath(app_root)
            resolved_log_dir = (
                resolve_path_under_root(app_root, log_dir, "checkpoint directory") if log_dir else app_root
            )

            def checkpoint_path(file_name: str, path_name: str) -> str:
                if not isinstance(file_name, str):
                    raise TypeError(f"{path_name} must be str but got {type(file_name)}")
                if os.path.isabs(file_name):
                    raise ValueError(f"{path_name} {file_name} must be relative to {resolved_log_dir}.")
                candidate = os.path.normpath(os.path.join(resolved_log_dir, file_name))
                if os.path.commonpath([resolved_log_dir, candidate]) != resolved_log_dir:
                    raise ValueError(f"{path_name} {file_name} must stay inside {resolved_log_dir}.")
                # Preserve symlinks and following ".." components for real path resolution.
                relative_log_dir = os.path.relpath(resolved_log_dir, app_root)
                return resolve_path_under_root(app_root, os.path.join(relative_log_dir, file_name), path_name)

            ckpt_save_path = checkpoint_path(self.global_model_file_name, "global model file name")
            best_ckpt_save_path = checkpoint_path(self.best_global_model_file_name, "best global model file name")
        except (TypeError, ValueError) as error:
            self.system_panic(reason=f"Invalid checkpoint path configuration: {error}", fl_ctx=fl_ctx)
            return
        self._app_root = app_root
        self.log_dir = resolved_log_dir
        self._ckpt_save_path = ckpt_save_path
        self._best_ckpt_save_path = best_ckpt_save_path

        ckpt_preload_path = fl_ctx.get_prop(AppConstants.CKPT_PRELOAD_PATH)
        if ckpt_preload_path:
            self.ckpt_preload_path = os.path.join(app_root, ckpt_preload_path)

        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)

        if isinstance(self.model, dict):
            # Dict config: {"path": "module.Class", "args": {...}}
            # Dynamically instantiate the model class
            from nvflare.fuel.utils.class_utils import instantiate_class

            class_path = self.model.get("path")
            class_args = self.model.get("args", {})
            if not class_path:
                self.system_panic(reason="Dict model config must have 'path' key with class path", fl_ctx=fl_ctx)
                return
            try:
                self.model = instantiate_class(class_path, class_args)
            except Exception as e:
                self.system_panic(
                    reason=f"Failed to instantiate model class '{class_path}': {e}",
                    fl_ctx=fl_ctx,
                )
                return
            if not isinstance(self.model, torch.nn.Module):
                self.system_panic(
                    reason=f"expect model class '{class_path}' to be torch.nn.Module but got {type(self.model)}",
                    fl_ctx=fl_ctx,
                )
                return
        elif isinstance(self.model, str):
            # treat it as model component ID
            model_component_id = self.model
            engine = fl_ctx.get_engine()
            self.model = engine.get_component(model_component_id)
            if not self.model:
                self.system_panic(reason="cannot find model component '{}'".format(model_component_id), fl_ctx=fl_ctx)
                return
            if not isinstance(self.model, torch.nn.Module):
                self.system_panic(
                    reason="expect model component '{}' to be torch.nn.Module but got {}".format(
                        model_component_id, type(self.model)
                    ),
                    fl_ctx=fl_ctx,
                )
                return
        elif self.model and not isinstance(self.model, torch.nn.Module):
            self.system_panic(
                reason="expect model to be torch.nn.Module but got {}".format(type(self.model)), fl_ctx=fl_ctx
            )
            return

        fl_ctx.sync_sticky()
        fobs.register(TensorDecomposer)

    def _resolve_source_checkpoint(self, fl_ctx: FLContext) -> Optional[str]:
        # Recipes bundle relative checkpoints in the app's custom directory.
        source = self.source_ckpt_file_full_name
        if not source or os.path.isabs(source):
            return source
        # Inventory callbacks can receive a fresh context. Use the same root as training.
        app_root = self._app_root or fl_ctx.get_prop(FLContextKey.APP_ROOT)
        if not app_root:
            return None
        return os.path.join(app_root, WorkspaceConstants.CUSTOM_FOLDER_NAME, source)

    def load_model(self, fl_ctx: FLContext) -> ModelLearnable:
        """Convert initialised model into Learnable/Model format.

        Args:
            fl_ctx (FLContext): FL Context delivered by workflow

        Returns:
            Model: a Learnable/Model object
        """
        src_file_name = self._resolve_source_checkpoint(fl_ctx)
        read_stage = "source_read"
        if self.source_ckpt_file_full_name:
            if not src_file_name:
                self.system_panic(reason="APP_ROOT is required for a relative source checkpoint.", fl_ctx=fl_ctx)
                return None
            # Checkpoint MUST exist at runtime (fail fast to catch config errors)
            if not os.path.exists(src_file_name):
                self.system_panic(
                    reason=f"Source checkpoint not found: {src_file_name}. Check that the checkpoint exists at runtime.",
                    fl_ctx=fl_ctx,
                )
                return None
        elif self.ckpt_preload_path:
            src_file_name = self.ckpt_preload_path
            read_stage = "preload_read"

        if src_file_name:
            try:
                device = torch.device(self.load_device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
                self.log_info(fl_ctx, f"Loading checkpoint from {src_file_name} on device {device}")
                data = model_audit.load_step(
                    self,
                    read_stage,
                    torch.load,
                    src_file_name,
                    map_location=device,
                    weights_only=self.load_weights_only,
                )
                # "checkpoint may contain 'model', 'optimizer', 'lr_scheduler', etc. or only contain model dict directly."
            except Exception:
                self.log_exception(fl_ctx, "error loading checkpoint from {}".format(src_file_name))
                self.system_panic(reason="cannot load model checkpoint", fl_ctx=fl_ctx)
                return None
        else:
            # if no pretrained model provided, use the generated network weights from APP config
            # note that, if set "determinism" in the config, the init model weights will always be the same
            self.log_info(
                fl_ctx,
                f"Both source_ckpt_file_full_name and {AppConstants.CKPT_PRELOAD_PATH} are not provided. Using the default model weights initialized on the persistor side.",
                fire_event=False,
            )
            try:
                data = model_audit.load_step(
                    self, "initialize", self.model.state_dict if self.model is not None else OrderedDict
                )
            except Exception:
                self.log_exception(fl_ctx, "error getting state_dict from model object")
                self.system_panic(reason="cannot create state_dict from model object", fl_ctx=fl_ctx)
                return None

        if self.model:
            self.default_train_conf = {"train": {"model": type(self.model).__name__}}

        self.persistence_manager = PTModelPersistenceFormatManager(
            data, default_train_conf=self.default_train_conf, allow_numpy_conversion=self._allow_numpy_conversion
        )
        return self.persistence_manager.to_model_learnable(self.exclude_vars)

    def _get_persistence_manager(self, fl_ctx: FLContext):
        if not self.persistence_manager:
            if model_audit.saving(self):
                with model_audit.operation("load", fl_ctx, owner=self) as audit:
                    audit.returned(audit.call("implementation", self.load_model, fl_ctx))
            else:
                self.load_model(fl_ctx)

        return self.persistence_manager

    def handle_event(self, event: str, fl_ctx: FLContext):
        if event == EventType.START_RUN:
            self._initialize(fl_ctx)
        elif event == AppEventType.GLOBAL_BEST_MODEL_AVAILABLE:
            with model_audit.operation("best_save", fl_ctx, owner=self) as audit:
                with audit.stage("implementation"):
                    # Save the current model as the best model, or the global best model if available.
                    ml = fl_ctx.get_prop(AppConstants.GLOBAL_MODEL)
                    if ml:
                        self._get_persistence_manager(fl_ctx).update(ml)
                    self.save_model_file(self._best_ckpt_save_path)
                audit.returned()

    def save_model_file(self, save_path: str):
        """Atomically save a PyTorch checkpoint.

        The temporary file is created in the checkpoint directory so ``os.replace``
        is atomic on filesystems that provide atomic same-filesystem replacement.
        Remote filesystems may provide weaker guarantees. Directory fsync is skipped
        when the platform or filesystem does not support it. New checkpoints honor
        the process umask, and replacements preserve the existing file mode.
        """
        save_dict = self.persistence_manager.to_persistence_dict()
        save_dir = os.path.dirname(os.path.abspath(save_path))
        temp_path = None
        try:
            save_mode = stat.S_IMODE(os.stat(save_path).st_mode)
        except FileNotFoundError:
            save_mode = None

        try:
            candidate_path = os.path.join(save_dir, f".{os.path.basename(save_path)}.{uuid.uuid4().hex}.tmp")
            with open(candidate_path, "xb") as temp_file:
                temp_path = candidate_path
                if save_mode is not None:
                    os.chmod(temp_path, save_mode)
                model_audit.save_step(self, "write", torch.save, save_dict, temp_file)
                temp_file.flush()
                os.fsync(temp_file.fileno())

            model_audit.save_step(self, "replace", os.replace, temp_path, save_path)
            temp_path = None
            with model_audit.static_save_step(self):
                self._fsync_directory(save_dir)
        finally:
            if temp_path:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

    @staticmethod
    def _fsync_directory(directory: str):
        if os.name == "nt":
            return

        directory_fd = None
        try:
            directory_fd = os.open(directory, os.O_RDONLY)
            model_audit.static_save_call("directory_sync", os.fsync, directory_fd)
        except OSError as e:
            if e.errno not in (errno.EACCES, errno.EBADF, errno.EINVAL, errno.ENOTSUP, errno.EPERM):
                raise
        finally:
            if directory_fd is not None:
                os.close(directory_fd)

    def save_model(self, ml: ModelLearnable, fl_ctx: FLContext):
        self._get_persistence_manager(fl_ctx).update(ml)
        self.save_model_file(self._ckpt_save_path)

    def get_model(self, model_file: str, fl_ctx: FLContext) -> ModelLearnable:
        inventory = self.get_model_inventory(fl_ctx)
        if not inventory:
            return None

        desc = inventory.get(model_file)
        if not desc:
            return None

        location = desc.location
        return self._get_model_from_location(location, fl_ctx)

    def _get_model_from_location(self, location, fl_ctx):
        try:
            # Use the "cpu" to load the global model weights, avoid GPU out of memory
            device = "cpu"
            data = model_audit.retrieve_step(
                self, "file_read", torch.load, location, map_location=device, weights_only=self.load_weights_only
            )
            persistence_manager = PTModelPersistenceFormatManager(
                data, default_train_conf=self.default_train_conf, allow_numpy_conversion=self._allow_numpy_conversion
            )
            return persistence_manager.to_model_learnable(self.exclude_vars)
        except Exception:
            self.log_exception(fl_ctx, "error loading checkpoint from {}".format(location))
            return None

    def get_model_inventory(self, fl_ctx: FLContext) -> Dict[str, ModelDescriptor]:
        model_inventory = {}

        # Include source checkpoint if provided (supports external/pre-trained models).
        # A source that resolves to a training output path is overwritten in place by the
        # first save, so it must not be advertised as the initial checkpoint.
        source = self._resolve_source_checkpoint(fl_ctx)
        trained_paths = [
            path
            for path in (getattr(self, "_ckpt_save_path", None), getattr(self, "_best_ckpt_save_path", None))
            if path
        ]
        if source and os.path.exists(source) and not any(_same_file(source, path) for path in trained_paths):
            _, tail = os.path.split(source)
            # Trained outputs own their configured filenames even before they exist, so the
            # initial checkpoint keeps its basename unless that is one of them; the prefix is
            # filename-safe because CrossSiteModelEval turns keys into file names and Windows
            # rejects colons (issue #6096).
            trained_names = {
                os.path.basename(name) for name in (self.global_model_file_name, self.best_global_model_file_name)
            }
            key = tail
            if key in trained_names:
                key = f"initial_ckpt_{tail}"
                while key in trained_names:
                    key = f"initial_ckpt_{key}"
            model_inventory[key] = ModelDescriptor(
                name=self.source_ckpt_file_full_name,
                location=source,
                model_format=_get_inventory_model_format(self, fl_ctx),
                props={"source": "initial_ckpt"},
            )

        # Training paths are available only after initialization.
        if not self.log_dir:
            return model_inventory

        location = os.path.join(self.log_dir, self.global_model_file_name)
        if os.path.exists(location):
            _, tail = os.path.split(self.global_model_file_name)
            model_inventory[tail] = ModelDescriptor(
                name=self.global_model_file_name,
                location=location,
                model_format=_get_inventory_model_format(self, fl_ctx),
                props={},
            )

        location = os.path.join(self.log_dir, self.best_global_model_file_name)
        if os.path.exists(location):
            _, tail = os.path.split(self.best_global_model_file_name)
            model_inventory[tail] = ModelDescriptor(
                name=self.best_global_model_file_name,
                location=location,
                model_format=_get_inventory_model_format(self, fl_ctx),
                props={},
            )

        return model_inventory


def _get_inventory_model_format(persistor: PTFileModelPersistor, fl_ctx: FLContext):
    # A named-model lookup can initialize its manager inside a custom save.
    # Keep this lookup outside the enclosing training operation's file stages.
    with model_audit.suspend_implementation():
        return persistor._get_persistence_manager(fl_ctx).get_persist_model_format()
