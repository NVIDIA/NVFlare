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

from collections import OrderedDict

import numpy as np
import torch

from nvflare.apis.dxo import MetaKey
from nvflare.app_common.abstract.model import (
    ModelLearnable,
    ModelLearnableKey,
    make_model_learnable,
    validate_model_learnable,
)
from nvflare.app_common.app_constant import AppConstants, ModelFormat
from nvflare.app_opt.pt.utils import inspect_model_params


def _checkpoint_metric(value):
    # NumPy's tolist() also turns zero-dimensional arrays into native scalars.
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, dict):
        return {_checkpoint_metric(k): _checkpoint_metric(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_checkpoint_metric(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_checkpoint_metric(v) for v in value)
    return value


def _checkpoint_metadata(meta: dict) -> dict:
    # Cyclic retains the last client's metrics. Make the checkpoint compatible with
    # weights_only=True without rewriting live metrics or unrelated model metadata.
    result = meta.copy()
    for key, value in meta.items():
        if key in (MetaKey.INITIAL_METRICS, AppConstants.PROGRESS_METRICS):
            result[key] = _checkpoint_metric(value)
        elif isinstance(value, np.generic):
            result[key] = value.item()
    return result


class PTModelPersistenceFormatManager(object):

    PERSISTENCE_KEY_MODEL = "model"
    PERSISTENCE_KEY_TRAIN_CONF = "train_conf"
    PERSISTENCE_KEY_META_PROPS = "meta_props"

    def __init__(self, data: dict, default_train_conf=None, allow_numpy_conversion=True):
        """Manage the format for model persistence.

        Args:
            data (dict): either the dictionary mapping variables to values or a dict of dict.
            default_train_conf (dict, optional): configuration for train. Defaults to None.
            allow_numpy_conversion (bool): If set to True, enables conversion between PyTorch tensors and NumPy arrays.
                PyTorch tensors will be converted to NumPy arrays during 'load_model',
                and NumPy arrays will be converted to PyTorch tensors during 'save_model'. Defaults to True.

        Raises:
            TypeError: when data is not a dictionary
        """
        if not isinstance(data, dict):
            raise TypeError("data must be a dict but got {}".format(type(data)))

        self.var_dict = None
        self.meta = None
        self.train_conf = None
        self.other_props = {}  # other props from the original data that need to be kept

        if self.PERSISTENCE_KEY_MODEL not in data:
            # this is a simple weight dict
            self.var_dict = data
        else:
            # dict of dicts
            self.var_dict = data[self.PERSISTENCE_KEY_MODEL]
            self.meta = data.get(self.PERSISTENCE_KEY_META_PROPS, None)
            self.train_conf = data.get(self.PERSISTENCE_KEY_TRAIN_CONF, None)

            # we need to keep other props, if any, so they can be kept when persisted
            for k, v in data.items():
                if k not in [
                    self.PERSISTENCE_KEY_MODEL,
                    self.PERSISTENCE_KEY_META_PROPS,
                    self.PERSISTENCE_KEY_TRAIN_CONF,
                ]:
                    self.other_props[k] = v

        if not self.train_conf:
            self.train_conf = default_train_conf

        self._allow_numpy_conversion = allow_numpy_conversion

    def _get_processed_vars(self) -> dict:
        if self.meta:
            return self.meta.get(MetaKey.PROCESSED_KEYS, {})
        else:
            return {}

    def to_model_learnable(self, exclude_vars) -> ModelLearnable:
        processed_vars = self._get_processed_vars()

        weights = {}
        for k, v in self.var_dict.items():
            if exclude_vars and exclude_vars.search(k):
                continue

            is_processed = processed_vars.get(k, False)
            if not is_processed and self._allow_numpy_conversion:
                # convert to numpy
                # BFloat16 is not supported by numpy, convert to float32 first
                if v.dtype == torch.bfloat16:
                    weights[k] = v.cpu().to(torch.float32).numpy()
                else:
                    weights[k] = v.cpu().numpy()
            else:
                weights[k] = v

        return make_model_learnable(weights, self.meta)

    def to_persistence_dict(self) -> dict:
        processed_vars = self._get_processed_vars()
        weights_dict = OrderedDict()
        for k, v in self.var_dict.items():
            is_processed = processed_vars.get(k, False)
            if not is_processed and self._allow_numpy_conversion:
                # convert back to tensor
                weights_dict[k] = torch.as_tensor(v)
            else:
                weights_dict[k] = v

        # always use complex format for saving
        persistence_dict = OrderedDict()
        persistence_dict[self.PERSISTENCE_KEY_MODEL] = weights_dict
        if self.meta:
            persistence_dict[self.PERSISTENCE_KEY_META_PROPS] = _checkpoint_metadata(self.meta)
        if self.train_conf:
            persistence_dict[self.PERSISTENCE_KEY_TRAIN_CONF] = self.train_conf
        if self.other_props:
            for k, v in self.other_props.items():
                persistence_dict[k] = v
        return persistence_dict

    def _update_var_dict(self, learned_weights: dict):
        for k, v in learned_weights.items():
            self.var_dict[k] = v

    def update(self, ml: ModelLearnable):
        """Update the persistence data with the learned values.

        Args:
            ml (ModelLearnable): updated information to be merged into existing ModelLearnable

        Raises:
            ValueError: if the incoming learnable is invalid, if any matching key
                has a shape mismatch, if a non-empty update has zero compatible
                matches with the persisted checkpoint, or if the update would
                introduce keys that do not already exist in the checkpoint after
                the checkpoint schema has been initialized.

        Notes:
            The persisted checkpoint is the server schema for client updates.
            Partial updates are supported: learned weights only need to cover a
            subset of checkpoint keys that the client actually trained. New
            client keys outside the server schema are rejected. If no persisted
            checkpoint exists yet, the first non-empty learnable initializes it.
        """
        err = validate_model_learnable(ml)
        if err:
            raise ValueError(err)
        self.meta = ml.get(ModelLearnableKey.META, None)

        # update with value of the model learnable
        # note that the original weights that are not learned are still kept!
        learned_weights = ml.get(ModelLearnableKey.WEIGHTS, {})
        if learned_weights and not self.var_dict:
            self._update_var_dict(learned_weights)
            return

        report = inspect_model_params(self.var_dict, learned_weights)

        if report.shape_mismatches:
            raise ValueError(report.format_shape_mismatch_error())

        if learned_weights and not report.matched_keys:
            raise ValueError(report.format_zero_match_error())

        if report.unexpected_keys:
            raise ValueError(report.format_unexpected_keys_error())

        self._update_var_dict(learned_weights)

    @staticmethod
    def get_persist_model_format():
        return ModelFormat.PT_CHECKPOINT
