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

"""Recipe-composed disk aggregation and persistence for sequential PyTorch FedAvg."""

import copy
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Optional

import torch

from nvflare.apis.dxo import DXO, DataKind
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, WorkspaceConstants
from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.abstract.model import ModelLearnableKey, make_model_learnable
from nvflare.app_common.abstract.model_persistor import ModelPersistor
from nvflare.app_common.aggregators.model_aggregator import ModelAggregator
from nvflare.app_common.aggregators.weighted_aggregation_helper import (
    AggregationStatsKey,
    AggregationValidationError,
    WeightedAggregationHelper,
    filter_aggregatable_metrics,
    record_non_finite_metrics,
    set_non_finite_metric_keys,
    validate_aggregation_weight,
)
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.app_common.utils.fl_model_utils import FLModelUtils
from nvflare.app_common.workflows.base_fedavg import (
    _get_client_name,
    _get_num_steps_weight,
    _is_zero_step_result,
    _make_unchanged_model_result,
    _release_params,
    make_fedavg_metrics_aggregation_info,
)
from nvflare.app_common.workflows.cross_site_model_eval import CrossSiteModelEval
from nvflare.fuel.utils import fobs

from .decomposers import TensorDecomposer
from .lazy_tensor_dict import TensorMetadata, _LazyRef, safetensors_dtype, safetensors_refs, write_safetensors

CURRENT_MODEL = ".FL_global_model.current.safetensors"
SAVED_MODEL = "FL_global_model.safetensors"
_INITIAL_MODEL_FILES = "disk_fedavg_initial_model_files"


def _model_path(fl_ctx, name):
    root = fl_ctx.get_prop(FLContextKey.APP_ROOT)
    if not root:
        raise RuntimeError("disk-backed FedAvg requires APP_ROOT")
    return os.path.join(root, name)


def _weighted_metadata(item):
    if item.dtype.startswith(("F", "BF", "C")):
        return item
    dtype = torch.get_default_dtype()
    return TensorMetadata(item.shape, safetensors_dtype(dtype), math.prod(item.shape) * dtype.itemsize)


class DiskFedAvgAggregator(ModelAggregator):
    """Weighted FULL/DIFF FedAvg with only one key's tensors live at a time.

    FedAvg serializes result callbacks and closes the round before aggregation.
    Contributions must be disk-backed tensor refs. The current global model comes
    from GLOBAL_MODEL in the existing workflow context, not from a persistor API.
    Keys of skipped non-finite metrics from accepted contributions are listed in the
    non_finite_metric_keys meta when no accepted contribution has a finite value for them.
    """

    def __init__(self, aggregation_weights: Optional[dict] = None, exclude_vars: Optional[str] = None):
        super().__init__()
        self.aggregation_weights = aggregation_weights or {}
        self.exclude_vars = exclude_vars
        self._exclude_vars = re.compile(exclude_vars) if exclude_vars else None
        self._metrics = WeightedAggregationHelper(aggregate_metrics=True)
        self._warned_metrics = set()
        self._warned_non_finite = set()
        self.reset_stats()

    def handle_event(self, event_type, fl_ctx):
        super().handle_event(event_type, fl_ctx)
        if event_type == AppEventType.BEFORE_AGGREGATION:
            self.fl_ctx = fl_ctx
        if event_type == EventType.END_RUN:
            self.reset_stats()

    def reset_stats(self):
        for params, _, _ in getattr(self, "_contributions", []):
            for ref in params.values():
                ref.release()
        self._contributions = []
        self._metadata = {}
        self._skipped = set()
        self._non_finite_keys = set()
        self._params_type = None
        self._zero_weight_skipped = False
        self._rejected_nonzero = False
        self._all_metrics = True
        self._metrics.reset_stats()

    def accept(self, shareable, fl_ctx):
        try:
            return super().accept(shareable, fl_ctx)
        except AggregationValidationError as e:
            self._rejected_nonzero = True
            self.warning(f"Rejecting disk-backed FedAvg contribution: {e}")
            return False
        except Exception:
            self._rejected_nonzero = True
            raise

    def accept_model(self, model):
        contributor = _get_client_name(model)
        if _is_zero_step_result(model):
            self.warning(f"Skipping result from client {contributor}: 0 steps.")
            _release_params(model)
            self._zero_weight_skipped = True
            return False
        try:
            site_weight = validate_aggregation_weight(
                self.aggregation_weights.get(contributor, 1.0), "Site aggregation weight", allow_zero=True
            )
            if site_weight == 0:
                self.warning(f"Skipping result from client {contributor}: configured aggregation weight is 0.")
                _release_params(model)
                self._zero_weight_skipped = True
                return False
            weight = validate_aggregation_weight(
                site_weight * _get_num_steps_weight(model), "Effective aggregation weight"
            )
            self._accept_model(model, contributor, weight)
        except Exception:
            self._rejected_nonzero = True
            _release_params(model)
            raise

    def _accept_model(self, model, contributor, weight):
        if model.params_type not in (ParamsType.FULL, ParamsType.DIFF):
            raise ValueError("disk-backed FedAvg requires FULL or DIFF parameters")
        if self._params_type is not None and model.params_type != self._params_type:
            raise ValueError("cannot mix FULL and DIFF contributions in one round")
        if not isinstance(model.params, dict) or not model.params:
            raise TypeError("disk-backed FedAvg requires a non-empty parameter dict")

        metadata = {}
        skipped = set()
        for key, ref in model.params.items():
            if not isinstance(key, str) or not isinstance(ref, _LazyRef):
                raise TypeError("disk-backed FedAvg requires string keys and lazy tensor refs")
            if self._exclude_vars and self._exclude_vars.search(key):
                skipped.add(key)
                continue
            item = ref.get_metadata()
            if key in self._metadata and item != self._metadata[key]:
                raise ValueError(f"tensor '{key}' has different shape or dtype across contributions")
            metadata[key] = item

        all_metrics = self._all_metrics and model.metrics is not None
        skipped_metrics = []
        non_finite_keys = set()

        def record_skipped_metric(key, type_name):
            skipped_metrics.append((key, type_name))

        if all_metrics and model.metrics:
            metrics = filter_aggregatable_metrics(
                model.metrics, warn_skipped=record_skipped_metric, non_finite_keys=non_finite_keys
            )
            if metrics:
                # add stages the entire metric update before committing. Once it succeeds,
                # the serialized callback can record the already-validated tensor refs.
                self._metrics.add(
                    metrics,
                    weight,
                    contributor,
                    self.fl_ctx.get_prop(AppConstants.CURRENT_ROUND),
                    warn_skipped=record_skipped_metric,
                )

        self._contributions.append((model.params, weight, contributor))
        self._metadata.update(metadata)
        self._skipped.update(skipped)
        self._params_type = model.params_type
        self._all_metrics = all_metrics
        for key, type_name in skipped_metrics:
            if key not in self._warned_metrics:
                self.warning(f"Metric '{key}' ({type_name}) skipped for aggregation.")
                self._warned_metrics.add(key)
        record_non_finite_metrics(
            self.warning, contributor, non_finite_keys, self._non_finite_keys, self._warned_non_finite
        )

    def _check_abort(self):
        signal = self.fl_ctx.get_run_abort_signal()
        if signal is not None and signal.triggered:
            raise RuntimeError("disk-backed FedAvg aggregation aborted")

    def _aggregate_key(self, key, base):
        helper = WeightedAggregationHelper(widen_fp16_params=True)
        for params, weight, contributor in self._contributions:
            ref = params.get(key)
            if ref is None:
                continue
            self._check_abort()
            helper.add({key: ref}, weight, contributor, self.fl_ctx.get_prop(AppConstants.CURRENT_ROUND))
        tensor = helper.get_result()[key]
        if key in base:
            tensor = base[key].materialize() + tensor
        return tensor

    def _tensors(self, metadata, base):
        for key in metadata:
            self._check_abort()
            tensor = self._aggregate_key(key, base) if key in self._metadata else base[key].materialize()
            yield key, tensor
            del tensor

    def _stats(self):
        # Count contributions separately: contributor names need not be unique.
        counts = Counter(key for params, _, _ in self._contributions for key in params if key in self._metadata)
        fully_matched = sum(count == len(self._contributions) for count in counts.values())
        return {
            AggregationStatsKey.ROUND: self.fl_ctx.get_prop(AppConstants.CURRENT_ROUND),
            AggregationStatsKey.ACCEPTED_CONTRIBUTIONS: len(self._contributions),
            AggregationStatsKey.CONTRIBUTORS: sorted({client for _, _, client in self._contributions}),
            AggregationStatsKey.KEYS_AGGREGATED: len(counts),
            AggregationStatsKey.KEYS_SEEN: len(counts) + len(self._skipped),
            AggregationStatsKey.FULLY_MATCHED_KEYS: fully_matched,
            AggregationStatsKey.PARTIALLY_MATCHED_KEYS: len(counts) - fully_matched,
            AggregationStatsKey.SKIPPED_KEYS: len(self._skipped),
        }

    def aggregate(self, fl_ctx):
        self.fl_ctx = fl_ctx
        # ScatterAndGather can persist every round and needs a current checkpoint to save.
        return FLModelUtils.to_shareable(self._aggregate_model(copy_unchanged=True))

    def aggregate_model(self):
        return self._aggregate_model(copy_unchanged=False)

    def _aggregate_model(self, *, copy_unchanged):
        current = _model_path(self.fl_ctx, CURRENT_MODEL)
        next_path = current + ".next"
        try:
            if self._rejected_nonzero:
                raise AggregationValidationError(
                    "disk-backed FedAvg is refusing to publish a round with a rejected contribution"
                )
            if not self._contributions:
                if not self._zero_weight_skipped or self.fl_ctx.get_prop(AppConstants.NUM_REJECTED_RESULTS, 0):
                    raise RuntimeError("no accepted contributions to aggregate")
                self.warning("All replies had zero weight, keeping the global model.")
                if not copy_unchanged:
                    stats = self._stats()
                    self.fl_ctx.set_prop(AppConstants.AGGREGATION_STATS, stats, private=True, sticky=False)
                    return _make_unchanged_model_result(stats[AggregationStatsKey.ROUND])
                self._params_type = ParamsType.DIFF
            base = {}
            if self._params_type == ParamsType.DIFF:
                model = self.fl_ctx.get_prop(AppConstants.GLOBAL_MODEL)
                base = model.get(ModelLearnableKey.WEIGHTS, {}) if model else {}
                if not base or not all(isinstance(ref, _LazyRef) for ref in base.values()):
                    raise TypeError("disk-backed DIFF aggregation requires a lazy global model")
                for key, item in self._metadata.items():
                    if key not in base or _weighted_metadata(base[key].get_metadata()) != _weighted_metadata(item):
                        raise ValueError(f"DIFF tensor '{key}' does not match the global model")
            metadata = {
                key: _weighted_metadata(self._metadata[key]) if key in self._metadata else base[key].get_metadata()
                for key in sorted(base if self._params_type == ParamsType.DIFF else self._metadata)
            }
            if not metadata:
                raise ValueError("no tensors remain after exclusions")
            write_safetensors(next_path, metadata, self._tensors(metadata, base))
            self._check_abort()
            os.replace(next_path, current)
            stats = self._stats()
            self.fl_ctx.set_prop(AppConstants.AGGREGATION_STATS, stats, private=True, sticky=False)
            info = make_fedavg_metrics_aggregation_info(
                weight_key="effective_fedavg_metric_weight",
                weight_formula="aggregation_weight * NUM_STEPS_CURRENT_ROUND",
                site_weights=[
                    {"name": client, "weight": weight, "weight_key": "effective_fedavg_metric_weight"}
                    for _, weight, client in self._contributions
                ],
            )
            metrics = (self._metrics.get_result() or None) if self._all_metrics else None
            meta = {AppConstants.METRICS_AGGREGATION_INFO: info}
            if self._all_metrics:
                set_non_finite_metric_keys(meta, self._non_finite_keys, metrics)
            return FLModel(
                params=safetensors_refs(current),
                params_type=ParamsType.FULL,
                metrics=metrics,
                current_round=stats[AggregationStatsKey.ROUND],
                meta=meta,
            )
        finally:
            Path(next_path).unlink(missing_ok=True)
            self.reset_stats()


class DiskFedAvgPersistor(ModelPersistor):
    """Load saved/initial safetensors and move current output to the saved slot.

    This component owns storage only. The recipe selects the aggregator. Saved
    contains the latest model, or the controller's best model with early stopping.
    Model metadata is not persisted. Optional history copies the saved safetensors file.
    """

    def __init__(self, initial_model_path: str):
        super().__init__()
        self.initial_model_path = initial_model_path

    @staticmethod
    def _load_refs(path):
        path = os.path.realpath(path)
        if os.path.isdir(path):
            index = os.path.join(path, "model.safetensors.index.json")
            path = index if os.path.isfile(index) else os.path.join(path, "model.safetensors")
        if path.endswith(".json"):
            with open(path) as source:
                weight_map = json.load(source)["weight_map"]
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("safetensors index requires a non-empty weight_map")
            root = os.path.dirname(path)
            refs = {}
            for shard in set(weight_map.values()):
                shard_path = os.path.realpath(os.path.join(root, shard))
                if os.path.commonpath((root, shard_path)) != root:
                    raise ValueError(f"shard is outside the checkpoint directory: {shard}")
                refs.update(
                    {key: ref for key, ref in safetensors_refs(shard_path).items() if weight_map.get(key) == shard}
                )
            if set(refs) != set(weight_map):
                raise ValueError("safetensors index references missing tensors")
            return refs
        if not path.endswith(".safetensors"):
            raise ValueError("disk-backed FedAvg requires a safetensors checkpoint or index")
        refs = safetensors_refs(path)
        if not refs:
            raise ValueError("initial checkpoint contains no tensors")
        return refs

    def load_model(self, fl_ctx):
        fobs.register(TensorDecomposer)
        saved = _model_path(fl_ctx, SAVED_MODEL)
        if os.path.isfile(saved):
            return make_model_learnable(self._load_refs(saved), {})
        source = self.initial_model_path
        if not os.path.isabs(source):
            source = os.path.join(fl_ctx.get_prop(FLContextKey.APP_ROOT), WorkspaceConstants.CUSTOM_FOLDER_NAME, source)
        weights = self._load_refs(source)
        initial_files = frozenset(ref.file_path for ref in weights.values())
        fl_ctx.set_prop(_INITIAL_MODEL_FILES, initial_files, private=True, sticky=True)
        return make_model_learnable(weights, {})

    def save_model(self, model, fl_ctx):
        current = _model_path(fl_ctx, CURRENT_MODEL)
        saved = _model_path(fl_ctx, SAVED_MODEL)
        weights = model.get(ModelLearnableKey.WEIGHTS)
        if not weights or not all(
            isinstance(ref, _LazyRef) and ref.key == key and ref.file_path == current for key, ref in weights.items()
        ):
            raise ValueError("disk-backed persistence requires the current aggregation output")
        os.replace(current, saved)
        for ref in weights.values():
            ref.file_path = saved

    def save_model_history(self, model, fl_ctx):
        import shutil

        from nvflare.app_common.widgets.model_history import model_history_path

        saved = _model_path(fl_ctx, SAVED_MODEL)
        shutil.copyfile(saved, model_history_path(saved, fl_ctx))


class DiskFedAvgFinalEval(CrossSiteModelEval):
    """Stream the final global model from its safetensors checkpoint to each validation client."""

    def __init__(self, participating_clients=None, validation_timeout: int = 6000):
        super().__init__(
            submit_model_task_name="",
            participating_clients=participating_clients,
            validation_timeout=validation_timeout,
        )
        self._final_weights = None

    def _locate_server_models(self, fl_ctx):
        # The controller publishes the aggregate before saving. save_model redirects those same
        # refs to SAVED_MODEL, unless early stopping keeps an earlier best in that slot.
        model = fl_ctx.get_prop(AppConstants.GLOBAL_MODEL)
        weights = model.get(ModelLearnableKey.WEIGHTS) if model else None
        if not weights or not all(isinstance(ref, _LazyRef) and ref.key == key for key, ref in weights.items()):
            raise ValueError("final evaluation requires a disk-backed global model")
        refs_by_file = {ref.file_path: ref for ref in weights.values()}
        paths = refs_by_file.keys()
        first_path = next(iter(paths))
        if paths == fl_ctx.get_prop(_INITIAL_MODEL_FILES):
            name = "SRV_initial_model"
        elif len(paths) == 1 and first_path in (_model_path(fl_ctx, CURRENT_MODEL), _model_path(fl_ctx, SAVED_MODEL)):
            name = "SRV_" + os.path.basename(first_path)
        else:
            raise ValueError("final evaluation requires the disk aggregation output or the loaded initial checkpoint")

        # Check each checkpoint file's identity before assigning any tasks. Never stage lazy refs
        # via DXO.to_file or give validation cleanup ownership of the training checkpoint.
        for ref in refs_by_file.values():
            with ref.open():
                pass
        self._final_weights = weights
        self._server_models[name] = None
        self._val_results[name] = {}
        return True

    def _load_validation_content(self, name, load_dir, fl_ctx):
        # Give each send its own references. TensorDecomposer streams the tensors on demand.
        return DXO(data_kind=DataKind.WEIGHTS, data=copy.deepcopy(self._final_weights))
