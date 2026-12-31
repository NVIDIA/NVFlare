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


import sys
from typing import Any, Optional

import numpy as np

from nvflare.apis.dxo import DXO, DataKind, from_shareable, get_fl_model_parameter_kind
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.abstract.fl_model import FLModel, FLModelConst, MetaKey, ParamsType
from nvflare.app_common.abstract.model import ModelLearnable, ModelLearnableKey, make_model_learnable
from nvflare.app_common.app_constant import AppConstants
from nvflare.fuel.utils.validation_utils import check_object_type

MODEL_ATTRS = list(FLModelConst.DATA_FIELDS)


params_type_to_data_kind = {
    ParamsType.FULL.value: DataKind.WEIGHTS,
    ParamsType.DIFF.value: DataKind.WEIGHT_DIFF,
}
data_kind_to_params_type = {v: k for k, v in params_type_to_data_kind.items()}


def restore_batch_count(name, global_value, value, difference=None):
    """Return the updated value of a BatchNorm num_batches_tracked counter in the integral dtype of the global model.

    Aggregation averages this counter in floating point. Without this step, the next model message can quantize the
    counter like a weight and change it, and a client that loads the model truncates it.

    The value is rounded to the nearest integer, because the average of equal counters can be slightly smaller than the
    counter and a cast truncates. A value that is not finite, not in the range of the integral dtype or not of the same
    kind (tensor or NumPy) as the global value is returned unchanged. The same is true for every other parameter and for
    a value with one or more dimensions, because the counter of BatchNorm is 0-d.

    Args:
        name: parameter name.
        global_value: value in the global model before the update.
        value: value after the update.
        difference: the aggregated difference, if value is the sum of global_value and a difference. For tensors, the
            integral sum is then calculated again from it, because the FP32 sum can lose a unit of a large counter.
    """
    if not isinstance(name, str) or name.rpartition(".")[2] != "num_batches_tracked":
        return value
    numpy_types = (np.ndarray, np.generic)
    if isinstance(value, numpy_types) and isinstance(global_value, numpy_types):
        dtype = global_value.dtype
        if value.ndim or global_value.ndim:
            return value
        if not np.issubdtype(dtype, np.integer) or not np.issubdtype(value.dtype, np.floating):
            return value
        limits = np.iinfo(dtype)
        rounded = np.round(np.asarray(value, dtype=np.float64))
        if not limits.min <= rounded < float(limits.max) + 1:
            return value
        return np.asarray(rounded, dtype=dtype)
    # A tensor already requires PyTorch to be loaded. Keep it optional here.
    torch = sys.modules.get("torch")
    tensor_type = getattr(torch, "Tensor", None)
    if tensor_type is None or not isinstance(value, tensor_type) or not isinstance(global_value, tensor_type):
        return value
    if value.ndim or global_value.ndim:
        return value
    dtype = global_value.dtype
    if dtype not in (torch.int64, torch.int32, torch.int16, torch.int8, torch.uint8) or not value.is_floating_point():
        return value
    limits = torch.iinfo(dtype)
    rounded = value.round()
    # The upper limit of int64 is not a floating-point number, so compare with the next power of two.
    in_range = rounded.isfinite() & (rounded >= limits.min) & (rounded < float(limits.max) + 1)
    if not in_range.all():
        return value
    if difference is None:
        return rounded.to(dtype)
    # Add only integers, because a sum in the dtype of the difference can lose a unit. An average that ends in .5 rounds to
    # the even number, so let the total decide such a tie, as for the full counter.
    difference = torch.as_tensor(difference)
    rounded = difference.round()
    rest = difference - rounded
    total = global_value + rounded.to(dtype)
    if rest.abs() == 0.5 and total % 2 == 1:
        total = total + (1 if rest > 0 else -1)
    return total


def restore_batch_counts(global_params, params):
    """Return params, or a copy of it in which the counters have the integral dtype that they have in global_params."""
    # A lazy mapping would load its tensors here. The lazy references that a dict can hold are not tensors, so
    # restore_batch_count returns them unchanged.
    if not isinstance(global_params, dict) or not isinstance(params, dict):
        return params
    restored = {name: restore_batch_count(name, global_params.get(name), value) for name, value in params.items()}
    return restored if any(restored[name] is not value for name, value in params.items()) else params


def add_weight_diff(name, weight, diff):
    """Add an update in the existing weight's NumPy or tensor representation."""
    if isinstance(weight, (np.ndarray, np.generic)) and callable(getattr(diff, "detach", None)):
        diff = diff.detach().cpu()
        # NumPy has no bfloat16 dtype.
        diff = (diff.float() if str(diff.dtype) == "torch.bfloat16" else diff).numpy()
    elif isinstance(diff, (np.ndarray, np.generic)):
        # Tensor weights imply torch is loaded; preserve shared NumPy storage when possible.
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(weight, torch.Tensor):
            diff = torch.as_tensor(diff, device=weight.device)
    return restore_batch_count(name, weight, weight + diff, diff)


class FLModelUtils:
    @staticmethod
    def to_shareable(fl_model: FLModel) -> Shareable:
        """From FLModel to NVFlare side shareable.

        This is a temporary solution to converts FLModel to the shareable of existing style,
        so that we can reuse the existing components we have.

        In the future, we should be using the to_dxo, from_dxo directly.
        And all the components should be changed to accept the standard DXO.
        """
        if fl_model.params is None and fl_model.metrics is None:
            raise ValueError("FLModel without params and metrics is NOT supported.")
        elif fl_model.params is not None:
            if fl_model.params_type is None:
                fl_model.params_type = ParamsType.FULL

            data_kind = params_type_to_data_kind.get(fl_model.params_type.value)
            if data_kind is None:
                raise ValueError(f"Invalid ParamsType: ({fl_model.params_type}).")

            if fl_model.metrics is None:
                dxo = DXO(data_kind, data=fl_model.params, meta={})
            else:
                # if both params and metrics are presented, will be treated as evaluation on the global model
                dxo = DXO(data_kind, data=fl_model.params, meta={MetaKey.INITIAL_METRICS: fl_model.metrics})
        else:
            dxo = DXO(DataKind.METRICS, data=fl_model.metrics, meta={})

        meta = fl_model.meta if fl_model.meta is not None else {}
        dxo.meta.update(meta)

        shareable = dxo.to_shareable()
        if fl_model.start_round is not None:
            shareable.set_header(AppConstants.START_ROUND, fl_model.start_round)
        if fl_model.current_round is not None:
            shareable.set_header(AppConstants.CURRENT_ROUND, fl_model.current_round)
        if fl_model.total_rounds is not None:
            shareable.set_header(AppConstants.NUM_ROUNDS, fl_model.total_rounds)

        if MetaKey.VALIDATE_TYPE in meta:
            shareable.set_header(AppConstants.VALIDATE_TYPE, meta[MetaKey.VALIDATE_TYPE])
        return shareable

    @staticmethod
    def from_shareable(shareable: Shareable, fl_ctx: Optional[FLContext] = None) -> FLModel:
        """From NVFlare side shareable to FLModel.

        This is a temporary solution to converts the shareable of existing style to FLModel,
        so that we can reuse the existing components we have.

        In the future, we should be using the to_dxo, from_dxo directly.
        And all the components should be changed to accept the standard DXO.
        """
        metrics = None
        params_type = None
        params = None
        meta = {}
        native_model = None

        submit_model_name = shareable.get_header(AppConstants.SUBMIT_MODEL_NAME)
        if submit_model_name:
            # this only happens in cross-site eval right now
            meta[MetaKey.SUBMIT_MODEL_NAME] = submit_model_name
        else:
            dxo = from_shareable(shareable)
            meta = dict(dxo.meta)
            if dxo.data_kind == DataKind.FL_MODEL:
                native_model = FLModelUtils.from_dxo(dxo)
                params = native_model.params
                params_type = native_model.params_type
                metrics = native_model.metrics
                meta.update(native_model.meta)
            elif dxo.data_kind == DataKind.METRICS:
                metrics = dxo.data
            else:
                params_type = data_kind_to_params_type.get(dxo.data_kind)
                params = dxo.data
                if params_type is None:
                    if params is None:
                        raise ValueError(f"Invalid shareable with dxo that has data kind: {dxo.data_kind}")
                    else:
                        params_type = ParamsType.FULL

                params_type = ParamsType(params_type)

                if MetaKey.INITIAL_METRICS in meta:
                    metrics = meta[MetaKey.INITIAL_METRICS]

        start_round = shareable.get_header(AppConstants.START_ROUND, native_model.start_round if native_model else None)
        current_round = shareable.get_header(
            AppConstants.CURRENT_ROUND, native_model.current_round if native_model else None
        )
        total_rounds = shareable.get_header(
            AppConstants.NUM_ROUNDS, native_model.total_rounds if native_model else None
        )
        validate_type = shareable.get_header(AppConstants.VALIDATE_TYPE, None)
        if validate_type is not None:
            meta[MetaKey.VALIDATE_TYPE] = validate_type

        job_id = shareable.get_header(MetaKey.JOB_ID, None)
        if job_id is not None:
            meta[MetaKey.JOB_ID] = job_id

        site_name = shareable.get_header(MetaKey.SITE_NAME, None)
        if site_name is not None:
            meta[MetaKey.SITE_NAME] = site_name

        result = FLModel(
            params_type=params_type,
            params=params,
            optimizer_params=native_model.optimizer_params if native_model else None,
            metrics=metrics,
            start_round=start_round,
            current_round=current_round,
            total_rounds=total_rounds,
            meta=meta,
        )
        return result

    @staticmethod
    def to_dxo(fl_model: FLModel) -> DXO:
        """Converts FLModel to a DXO."""
        attr_dict = {}
        for attr in MODEL_ATTRS:
            value = getattr(fl_model, attr, None)
            if value is not None:
                attr_dict[attr] = value
        result = DXO(data_kind=DataKind.FL_MODEL, data=attr_dict)
        return result

    @staticmethod
    def from_dxo(dxo: DXO) -> FLModel:
        """Converts DXO to FLModel."""
        if dxo.data_kind != DataKind.FL_MODEL:
            raise ValueError(f"Invalid dxo with data_kind: {dxo.data_kind}")

        if not isinstance(dxo.data, dict):
            raise ValueError(f"Invalid dxo with data of type: {type(dxo.data)}")

        get_fl_model_parameter_kind(dxo.data)
        params = dxo.data.get(FLModelConst.PARAMS, None)
        params_type = dxo.data.get(FLModelConst.PARAMS_TYPE, None)
        metrics = dxo.data.get(FLModelConst.METRICS, None)
        optimizer_params = dxo.data.get(FLModelConst.OPTIMIZER_PARAMS, None)
        start_round = dxo.data.get(FLModelConst.START_ROUND, None)
        current_round = dxo.data.get(FLModelConst.CURRENT_ROUND, None)
        total_rounds = dxo.data.get(FLModelConst.TOTAL_ROUNDS, None)
        meta = dxo.data.get(FLModelConst.META, None)

        return FLModel(
            params=params,
            params_type=params_type,
            metrics=metrics,
            optimizer_params=optimizer_params,
            start_round=start_round,
            current_round=current_round,
            total_rounds=total_rounds,
            meta=meta,
        )

    @staticmethod
    def to_model_learnable(fl_model: FLModel) -> ModelLearnable:
        return make_model_learnable(weights=fl_model.params, meta_props=fl_model.meta)

    @staticmethod
    def from_model_learnable(model_learnable: ModelLearnable) -> FLModel:
        return FLModel(
            params_type=ParamsType.FULL,
            params=model_learnable[ModelLearnableKey.WEIGHTS],
            meta=model_learnable[ModelLearnableKey.META],
        )

    @staticmethod
    def get_meta_prop(model: FLModel, key: str, default=None):
        check_object_type("model", model, FLModel)
        if not model.meta:
            return default
        else:
            return model.meta.get(key, default)

    @staticmethod
    def set_meta_prop(model: FLModel, key: str, value: Any):
        check_object_type("model", model, FLModel)
        model.meta[key] = value

    @staticmethod
    def get_configs(model: FLModel) -> Optional[dict]:
        return FLModelUtils.get_meta_prop(model, MetaKey.CONFIGS)

    @staticmethod
    def update_model(model: FLModel, model_update: FLModel, replace_meta: bool = True) -> FLModel:
        if model.params_type != ParamsType.FULL:
            raise RuntimeError(f"params_type {model.params_type} of `model` not supported! Expected `ParamsType.FULL`.")

        if replace_meta:
            model.meta = model_update.meta
        else:
            model.meta.update(model_update.meta)

        model.metrics = model_update.metrics

        if model_update.params_type == ParamsType.FULL:
            model.params = restore_batch_counts(model.params, model_update.params)
        elif model_update.params_type == ParamsType.DIFF:
            for v_name, v_value in model_update.params.items():
                model.params[v_name] = add_weight_diff(v_name, model.params[v_name], v_value)
        else:
            raise RuntimeError(f"params_type {model_update.params_type} of `model_update` not supported!")
        return model
