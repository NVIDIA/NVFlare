# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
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
from copy import copy

from .dxo import DXO, DataKind, MetaKey, from_shareable, get_fl_model_parameter_kind
from .filter import ContentBlockedException, Filter, FilterContextKey
from .fl_constant import FLModelConst, ReturnCode
from .fl_context import FLContext
from .shareable import ReservedHeaderKey, Shareable
from .utils.fl_context_utils import add_job_audit_event


class DXOFilter(Filter, ABC):
    """
    This is the base class for DXO-based filters.

    Filters registered for WEIGHTS or WEIGHT_DIFF reject the corresponding
    native FL_MODEL parameters unless they handle them explicitly.
    """

    def __init__(self, supported_data_kinds: None | list[str], data_kinds_to_filter: None | list[str]):
        """

        Args:
            supported_data_kinds: kinds of DXO this filter supports. Empty means all kinds.
            data_kinds_to_filter: kinds of DXO data to filter. Empty means all kinds.
        """
        Filter.__init__(self)

        if supported_data_kinds and not isinstance(supported_data_kinds, list):
            raise ValueError(f"supported_data_kinds must be a list of str but got {type(supported_data_kinds)}")

        if data_kinds_to_filter and not isinstance(data_kinds_to_filter, list):
            raise ValueError(f"data_kinds_to_filter must be a list of str but got {type(data_kinds_to_filter)}")

        if supported_data_kinds and data_kinds_to_filter:
            if not all(dk in supported_data_kinds for dk in data_kinds_to_filter):
                raise ValueError(f"invalid data kinds: {data_kinds_to_filter}. Only support {supported_data_kinds}")

        if not data_kinds_to_filter:
            data_kinds_to_filter = supported_data_kinds

        self.data_kinds = data_kinds_to_filter
        self._supported_data_kinds = supported_data_kinds

    def _filters_model_parameters(self) -> bool:
        return bool(
            self.data_kinds and (DataKind.WEIGHTS in self.data_kinds or DataKind.WEIGHT_DIFF in self.data_kinds)
        )

    def process(self, shareable: Shareable, fl_ctx: FLContext):
        rc = shareable.get_return_code()
        if rc != ReturnCode.OK:
            # don't process if RC not OK
            return shareable

        try:
            dxo = from_shareable(shareable)
        except ValueError as e:
            if self._filters_model_parameters() and shareable.get_header(ReservedHeaderKey.CONTENT_TYPE) == "DXO":
                raise ContentBlockedException("Cannot apply model parameter filter to a malformed DXO") from e
            return shareable

        if dxo.data is None:
            self.log_debug(fl_ctx, "DXO has no data to filter")
            return shareable

        result_dxo = self._filter_dxos([dxo], shareable, fl_ctx)[0]
        return result_dxo.update_shareable(shareable)

    @abstractmethod
    def process_dxo(self, dxo: DXO, shareable: Shareable, fl_ctx: FLContext) -> None | DXO:
        """Subclass must implement this method to filter the provided DXO

        Args:
            dxo: the DXO to be filtered
            shareable: the shareable that the dxo belongs to
            fl_ctx: the FL context

        Returns:
            A DXO object that is the result of the filtering, if filtered;
            None if not filtered.

        """
        pass

    def _apply_filter(self, dxo: DXO, shareable, fl_ctx: FLContext, parameter_kind: DataKind | None = None) -> DXO:
        if not dxo.data:
            self.log_debug(fl_ctx, "DXO has no data to filter")
            return dxo

        filter_name = self.__class__.__name__
        if parameter_kind is None:
            result = self.process_dxo(dxo, shareable, fl_ctx)
        else:
            result = self._process_native_params(dxo, parameter_kind, shareable, fl_ctx)
        if not result:
            # not filtered
            result = dxo
        elif not isinstance(result, DXO):
            raise RuntimeError(f"Result from {filter_name} is {type(result)} - must be DXO")
        else:
            if result != dxo:
                # result is a new DXO - copy filter history from original dxo
                result.add_filter_history(dxo.get_filter_history())
            result.add_filter_history(filter_name)

            chain_type = self.get_prop(FilterContextKey.CHAIN_TYPE, "?")
            source = self.get_prop(FilterContextKey.SOURCE, "?")

            add_job_audit_event(fl_ctx=fl_ctx, msg=f"applied filter: {filter_name}@{source} on {chain_type}")

        return result

    def _filter_leaf(self, dxo: DXO, shareable: Shareable, fl_ctx: FLContext) -> DXO:
        if not self.data_kinds or dxo.data_kind in self.data_kinds:
            return self._apply_filter(dxo, shareable, fl_ctx)
        if dxo.data_kind != DataKind.FL_MODEL or not self._filters_model_parameters():
            return dxo
        if DataKind.FL_MODEL in (self._supported_data_kinds or ()):
            return dxo  # An explicitly native-aware filter can opt out of native payloads.

        kind = self._get_native_parameter_kind(dxo)
        if kind not in self.data_kinds:
            return dxo
        if not isinstance(dxo.data[FLModelConst.PARAMS], dict):
            raise ContentBlockedException("Native FLModel parameters must be a dictionary")
        return self._apply_filter(dxo, shareable, fl_ctx, parameter_kind=kind)

    @staticmethod
    def _get_native_parameter_kind(dxo: DXO) -> DataKind | None:
        try:
            return get_fl_model_parameter_kind(dxo.data)
        except ValueError as e:
            raise ContentBlockedException(str(e)) from e

    def _process_native_params(self, dxo: DXO, kind: DataKind, shareable: Shareable, fl_ctx: FLContext) -> DXO | None:
        raise ContentBlockedException(
            f"{self.__class__.__name__} does not support native FLModel parameters. Use the {kind.value} DXO format."
        )

    def _filter_dxos(self, dxo_collection: list[DXO] | dict[str, DXO], shareable, fl_ctx):
        if isinstance(dxo_collection, list):
            items = enumerate(dxo_collection)
        elif isinstance(dxo_collection, dict):
            items = dxo_collection.items()
        else:
            raise ValueError(f"DXO COLLECTION must be a dict or list but got {type(dxo_collection)}")

        result = dxo_collection
        for key, dxo in items:
            if isinstance(dxo_collection, list) and not isinstance(dxo, DXO):
                continue
            assert isinstance(dxo, DXO)
            if dxo.data_kind == DataKind.COLLECTION:
                children = self._filter_dxos(dxo.data, shareable, fl_ctx)
                if children is dxo.data:
                    continue
                filtered = copy(dxo)
                filtered.data = children
            else:
                filtered = self._filter_leaf(dxo, shareable, fl_ctx)
            if filtered is not dxo:
                if result is dxo_collection:
                    # Broadcast recipients can share the same input collection.
                    result = dxo_collection.copy()
                result[key] = filtered
        return result


class ModelParameterFilter(DXOFilter):
    """Apply the same parameter transformation to legacy and native model DXOs.

    The filter sees a shallow copy of the parameter mapping and a leaf-scoped
    Shareable. It must preserve the parameter kind. Native model fields outside
    the parameters and model metadata stay in their original envelope.
    """

    def _process_native_params(self, dxo: DXO, kind: DataKind, shareable: Shareable, fl_ctx: FLContext) -> DXO | None:
        raw_model_meta = dxo.data.get(FLModelConst.META)
        if raw_model_meta is not None and not isinstance(raw_model_meta, dict):
            raise ContentBlockedException("Native FLModel metadata must be a dictionary")

        model_meta = dict(raw_model_meta or {})
        outer_meta = dict(dxo.meta)
        # The dispatch layer carries forward the original filter history.
        outer_meta.pop(MetaKey.FILTER_HISTORY, None)
        input_meta = {**outer_meta, **model_meta}
        input_meta.pop(MetaKey.FILTER_HISTORY, None)
        params = dxo.data[FLModelConst.PARAMS]
        self._validate_native_protection(params, outer_meta, model_meta)

        if not params:
            return None
        parameter_dxo = DXO(kind, params.copy(), input_meta.copy())
        # Copy the header mapping without cloning opaque values such as a live peer context.
        parameter_shareable = Shareable(shareable)
        parameter_shareable[ReservedHeaderKey.HEADERS] = dict(shareable.get(ReservedHeaderKey.HEADERS) or {})
        cookie_jar = parameter_shareable.get_cookie_jar()
        if isinstance(cookie_jar, dict):
            parameter_shareable.set_cookie_jar(cookie_jar.copy())
        parameter_dxo.update_shareable(parameter_shareable)
        # The task header is authoritative. The native round field otherwise
        # supplies the round to filters that use the Shareable header.
        round_key = MetaKey.CURRENT_ROUND
        round_number = dxo.data.get(FLModelConst.CURRENT_ROUND)
        if parameter_shareable.get_header(round_key) is None and round_number is not None:
            parameter_shareable.set_header(round_key, round_number)

        result = self._process_parameter_dxo(parameter_dxo, parameter_shareable, fl_ctx, source_params=params)
        if result is None:
            return None
        if not isinstance(result, DXO) or result.data_kind != kind or not isinstance(result.data, dict):
            raise ContentBlockedException(f"{self.__class__.__name__} must preserve the native parameter kind")
        if not isinstance(result.meta, dict):
            raise ContentBlockedException(f"{self.__class__.__name__} must return a parameter metadata dictionary")

        # Keep metadata in its original field when it already exists. Model
        # metadata takes precedence in the view, and new entries belong there.
        for key in input_meta.keys() - result.meta.keys():
            outer_meta.pop(key, None)
            model_meta.pop(key, None)
        for key, value in result.meta.items():
            if key == MetaKey.FILTER_HISTORY or (key in input_meta and value is input_meta[key]):
                continue
            target_meta = outer_meta if key in outer_meta and key not in model_meta else model_meta
            target_meta[key] = value

        data = {**dxo.data, FLModelConst.PARAMS: result.data}
        if raw_model_meta is not None or model_meta:
            data[FLModelConst.META] = model_meta
        return DXO(DataKind.FL_MODEL, data, outer_meta)

    def _process_parameter_dxo(
        self, dxo: DXO, shareable: Shareable, fl_ctx: FLContext, *, source_params: dict
    ) -> DXO | None:
        """Process the isolated parameter view, with its shared input mapping available for deduplication."""
        return self.process_dxo(dxo, shareable, fl_ctx)

    def _supports_native_parameter_algorithm(self, algorithm: str) -> bool:
        return False

    def _validate_native_protection(self, params, outer_meta, model_meta):
        metadata = (outer_meta, model_meta)
        algorithms = [
            meta[MetaKey.PROCESSED_ALGORITHM] for meta in metadata if meta.get(MetaKey.PROCESSED_ALGORITHM) is not None
        ]
        quantized = any(
            "quant_state" in meta
            or "source_datatype" in meta
            or (meta.get("quantized_flag") is not None and meta["quantized_flag"] is not False)
            for meta in metadata
        )
        if (
            any(meta.get(MetaKey.PROCESSED_KEYS) is not None for meta in metadata)
            or any(
                not isinstance(algo, str) or not self._supports_native_parameter_algorithm(algo) for algo in algorithms
            )
            or (quantized and not algorithms)
            or (len(algorithms) == 2 and algorithms[0] != algorithms[1])
        ):
            raise ContentBlockedException(f"{self.__class__.__name__} does not support this protected native FLModel")
