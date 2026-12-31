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

from abc import ABC, abstractmethod
from typing import Dict

from nvflare.apis.fl_context import FLContext
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.model_desc import ModelDescriptor
from nvflare.fuel.sec import model_audit

from .learnable_persistor import LearnablePersistor
from .model import ModelLearnable
from .persistor_filter import PersistorFilter


class ModelPersistor(LearnablePersistor, ABC):
    def __init__(self, filter_id: str = None):
        """Abstract class.
        Implementations will need to implement the `load_model()` and `save_model()`
        methods to persist & load the current ModelLearnable.

        Args:
            filter_id: Optional string that defines a filter component that is applied to prepare the model to be saved,
                e.g. for serialization of custom Python objects.
        """
        super().__init__()
        self.filter_id = filter_id

    def load(self, fl_ctx: FLContext) -> ModelLearnable:
        with model_audit.operation("load", fl_ctx, owner=self) as audit:
            learnable = audit.call("implementation", self.load_model, fl_ctx)
            if self.filter_id:
                with audit.stage("post_load_filter"):
                    _filter = fl_ctx.get_engine().get_component(self.filter_id)
                    if not isinstance(_filter, PersistorFilter):
                        raise ValueError(f"Expected filter to be of type `PersistorFilter` but got {type(filter)}")
                    learnable = _filter.process_post_load(learnable=learnable, fl_ctx=fl_ctx)
            return audit.returned(learnable)

    def save(self, learnable: ModelLearnable, fl_ctx: FLContext):
        with model_audit.operation("save", fl_ctx, owner=self) as audit:
            if self.filter_id:
                with audit.stage("pre_save_filter"):
                    _filter = fl_ctx.get_engine().get_component(self.filter_id)
                    if not isinstance(_filter, PersistorFilter):
                        raise ValueError(f"Expected filter to be of type `PersistorFilter` but got {type(filter)}")
                    learnable = _filter.process_pre_save(learnable=learnable, fl_ctx=fl_ctx)

            audit.call("implementation", self.save_model, learnable, fl_ctx)
            try:
                if self._is_history_round(fl_ctx):
                    audit.call("history", self.save_model_history, learnable, fl_ctx)
            finally:
                # The latest model is saved: undo in-place pre-save filtering even if history fails.
                if self.filter_id:
                    with audit.stage("post_save_filter"):
                        _filter.process_post_save(learnable=learnable, fl_ctx=fl_ctx)
            audit.returned()

    @staticmethod
    def _is_history_round(fl_ctx: FLContext) -> bool:
        interval = fl_ctx.get_prop(AppConstants.MODEL_HISTORY_INTERVAL, 0)
        current_round = fl_ctx.get_prop(AppConstants.MODEL_HISTORY_ROUND, fl_ctx.get_prop(AppConstants.CURRENT_ROUND))
        return (
            type(interval) is int
            and interval > 0
            and type(current_round) is int
            and current_round >= 0
            and (current_round + 1) % interval == 0
        )

    def get(self, model_file: str, fl_ctx: FLContext) -> object:
        with model_audit.operation("retrieve", fl_ctx, owner=self) as audit:
            learnable = audit.call("implementation", self.get_model, model_file, fl_ctx)

            if self.filter_id:
                with audit.stage("post_get_filter"):
                    _filter = fl_ctx.get_engine().get_component(self.filter_id)
                    if not isinstance(_filter, PersistorFilter):
                        raise ValueError(f"Expected filter to be of type `PersistorFilter` but got {type(filter)}")
                    learnable = _filter.process_post_get(learnable=learnable, fl_ctx=fl_ctx)
            return audit.returned(learnable)

    @abstractmethod
    def load_model(self, fl_ctx: FLContext) -> ModelLearnable:
        """Initialize and load the model.

        Args:
            fl_ctx: FLContext

        Returns:
            Model object

        """
        pass

    @abstractmethod
    def save_model(self, model: ModelLearnable, fl_ctx: FLContext):
        """Persist the model object.

        Args:
            model: Model object to be saved
            fl_ctx: FLContext

        """
        pass

    def save_model_history(self, model: ModelLearnable, fl_ctx: FLContext):
        """Save a native round checkpoint when recipe history is enabled.

        Called with the same filtered learnable as save_model. Custom persistors
        can override this hook to support their storage provider and model format.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support model history")

    def get_model_inventory(self, fl_ctx: FLContext) -> Dict[str, ModelDescriptor]:
        """Get the model inventory of the ModelPersister.

        Args:
            fl_ctx: FLContext

        Returns:
            A dict of model_name: ModelDescriptor

        """
        pass

    def get_model(self, model_file: str, fl_ctx: FLContext) -> ModelLearnable:
        """Retrieve a specific model by file name.

        This method is called by get() to load a specific model from the inventory.
        Persistors that support multiple models (e.g., for cross-site evaluation)
        should override this method to load the specified model file.

        Simple persistors that only work with a single model (like NPModelPersistor)
        do not need to implement this method.

        Args:
            model_file: Name or path of the model file to retrieve
            fl_ctx: FLContext

        Returns:
            ModelLearnable object containing the model data

        Raises:
            NotImplementedError: If the persistor doesn't support retrieving specific models

        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement get_model(). "
            "This persistor does not support retrieving specific models by name. "
            "For cross-site evaluation with multiple models, use a persistor that implements get_model() "
            "(e.g., PTFileModelPersistor, TFModelPersistor)."
        )
