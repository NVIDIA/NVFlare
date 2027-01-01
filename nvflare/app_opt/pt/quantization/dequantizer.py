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

import re
from typing import Union

import numpy as np
import torch

try:
    from bitsandbytes.functional import QuantState, dequantize_4bit, dequantize_blockwise
except ImportError:
    QuantState = None
    dequantize_4bit = None
    dequantize_blockwise = None

from nvflare.apis.dxo import DXO, DataKind, MetaKey
from nvflare.apis.dxo_filter import ModelParameterFilter
from nvflare.apis.filter import ContentBlockedException
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_opt.pt.quantization.constant import DATA_TYPE, QUANTIZATION_TYPE

from .ada_quant import AdaQuantizer
from .int4_block import Int4BlockQuantizer


class ModelDequantizer(ModelParameterFilter):
    def __init__(self):
        """Filter to dequantize Shareable object to recover from quantization

        Args:
            None

        """

        # support weight and weight_diff data kinds
        data_kinds = [DataKind.WEIGHTS, DataKind.WEIGHT_DIFF]
        super().__init__(supported_data_kinds=data_kinds, data_kinds_to_filter=data_kinds)
        self.logger.info("Using model dequantizer.")

    def _supports_native_parameter_algorithm(self, algorithm: str) -> bool:
        return algorithm.upper() in QUANTIZATION_TYPE

    def _validate_native_protection(self, params, outer_meta, model_meta):
        super()._validate_native_protection(params, outer_meta, model_meta)
        if not params:
            return
        meta = {**outer_meta, **model_meta}
        state, source_datatype = meta.get("quant_state"), meta.get("source_datatype")
        if (
            not isinstance(meta.get(MetaKey.PROCESSED_ALGORITHM), str)
            or not isinstance(state, dict)
            or not isinstance(source_datatype, dict)
            or not params.keys() <= state.keys()
            or not params.keys() <= source_datatype.keys()
        ):
            raise ContentBlockedException("Native FLModel is missing supported quantization metadata")

    def dequantization(
        self,
        params: dict,
        quant_state: dict,
        quantization_type: str,
        source_datatype: dict,
        fl_ctx: FLContext,
    ):
        n_params = len(params.keys())
        self.log_info(fl_ctx, f"Running dequantization on {n_params} variables")
        n_bytes_before = 0
        n_bytes_after = 0
        n_bytes_meta = 0
        n_quant_params = 0
        for i, param_name in enumerate(params.keys()):
            source_data_type = source_datatype[param_name]
            values = params[param_name]
            state = quant_state.get(param_name)
            actual_type = None
            if isinstance(values, np.ndarray):
                actual_type = values.dtype.name
            elif isinstance(values, torch.Tensor):
                actual_type = str(values.dtype).removeprefix("torch.")

            int4_source_types = ("float16", "float32", "float64", "bfloat16")
            if quantization_type == "int4":
                if not state:
                    # INT4 packs every floating-point input, including empty tensors.
                    if actual_type != source_data_type or source_data_type in int4_source_types:
                        raise ValueError(f"Missing INT4 quantization state for {param_name!r}")
                    continue
                if source_data_type not in int4_source_types:
                    raise ValueError(
                        f"Unexpected INT4 quantization state for {param_name!r} of type {source_data_type}"
                    )
            if (
                not state
                and actual_type == source_data_type
                and source_data_type.upper() not in DATA_TYPE
                and values.ndim == 0
            ):
                # The quantizer sends a 0-d parameter of a type it cannot encode as is.
                continue
            if quantization_type == "adaquant" and not state and actual_type != source_data_type:
                raise ValueError(f"Missing ADAQUANT quantization state for {param_name!r}")
            if source_data_type == "bool":
                if state or actual_type != source_data_type:
                    raise ValueError(f"Invalid boolean pass-through parameter {param_name!r}")
                continue

            if quantization_type != "adaquant":
                # get the bits information
                source_data_bits = int(re.findall(r"\d+", source_data_type)[0])
                quantization_bits = int(re.findall(r"\d+", quantization_type)[0])

                # only dequantize if the quantization type is lower than the source data type
                if quantization_bits >= source_data_bits:
                    if state or actual_type != source_data_type:
                        raise ValueError(f"Invalid quantization pass-through parameter {param_name!r}")
                    self.log_info(
                        fl_ctx,
                        f"Skipping dequantization for {param_name}, quantization bit {quantization_type} >= source data bit {source_data_type}",
                    )
                    continue
            n_bytes_before += values.nbytes
            if quant_state[param_name]:
                for item in quant_state[param_name].values():
                    if isinstance(item, np.ndarray) or isinstance(item, torch.Tensor):
                        n_bytes_meta += item.nbytes

            if isinstance(values, np.ndarray):
                # if numpy, convert to torch
                source_data_format = "numpy"
            elif isinstance(values, torch.Tensor):
                source_data_format = "torch"
            else:
                raise ValueError(f"Invalid source data type: {type(values)}, valid: numpy or torch")

            n_quant_params += 1
            if quantization_type == "float16":
                if actual_type != "float16":
                    raise ValueError(f"Expected float16 encoded values for {param_name!r}, got {actual_type}")
                # Convert back to the original precision below.
            elif quantization_type in ["blockwise8", "float4", "normfloat4"]:
                if dequantize_blockwise is None or dequantize_4bit is None or QuantState is None:
                    raise ImportError(f"bitsandbytes is required for {quantization_type} dequantization")
                # use bitsandbytes to dequantize the values
                # need GPU for general support
                # extract quantization state
                if quantization_type == "blockwise8":
                    if source_data_format == "numpy":
                        # first convert numpy array to tensor if numpy
                        quantized = torch.as_tensor(values).cuda()
                        absmax = torch.as_tensor(quant_state[param_name]["absmax"]).cuda()
                        code = torch.as_tensor(quant_state[param_name]["code"]).cuda()
                    elif source_data_format == "torch":
                        quantized = values.cuda()
                        absmax = quant_state[param_name]["absmax"].cuda()
                        code = quant_state[param_name]["code"].cuda()
                    # de-quanitze
                    dequantized = dequantize_blockwise(quantized, absmax=absmax, code=code)
                else:
                    if source_data_format == "numpy":
                        # first convert numpy array to tensor, need to use GPU
                        quantized = torch.as_tensor(values).cuda()
                        # create QuantState object
                        quantize_state = QuantState(
                            quant_type=quant_state[param_name]["quant_type"],
                            absmax=torch.as_tensor(quant_state[param_name]["absmax"]).cuda(),
                            blocksize=quant_state[param_name]["blocksize"],
                            code=torch.as_tensor(quant_state[param_name]["quant_map"]).cuda(),
                            dtype=getattr(torch, quant_state[param_name]["dtype"]),
                            shape=torch.Size(quant_state[param_name]["shape"]),
                        )
                    elif source_data_format == "torch":
                        quantized = values.cuda()
                        quantize_state = QuantState(
                            quant_type=quant_state[param_name]["quant_type"],
                            absmax=quant_state[param_name]["absmax"].cuda(),
                            blocksize=quant_state[param_name]["blocksize"],
                            code=quant_state[param_name]["quant_map"].cuda(),
                            dtype=getattr(torch, quant_state[param_name]["dtype"]),
                            shape=torch.Size(quant_state[param_name]["shape"]),
                        )
                    # de-quantize
                    if quantization_type == "float4":
                        dequantized = dequantize_4bit(quantized, quantize_state, quant_type="fp4")
                    else:
                        dequantized = dequantize_4bit(quantized, quantize_state, quant_type="nf4")

                if source_data_format == "numpy":
                    params[param_name] = dequantized.cpu().numpy()
                elif source_data_format == "torch":
                    params[param_name] = dequantized.cpu()
            elif quantization_type == "adaquant":
                if source_data_format == "numpy":
                    values_tensor = torch.as_tensor(values)
                elif source_data_format == "torch":
                    values_tensor = values
                param_quant_state = quant_state.get(param_name)
                if param_quant_state is None or not param_quant_state:
                    dequantized = values_tensor
                else:
                    dequantized = AdaQuantizer().dequantized(values_tensor, param_quant_state)
                if source_data_format == "numpy":
                    params[param_name] = dequantized.cpu().numpy()
                elif source_data_format == "torch":
                    params[param_name] = dequantized.cpu()
            elif quantization_type == "int4":
                param_quant_state = quant_state.get(param_name)
                if param_quant_state is None or not param_quant_state:
                    if source_data_format == "numpy":
                        params[param_name] = values
                    elif source_data_format == "torch":
                        params[param_name] = values.cpu()
                else:
                    values_np = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values
                    state_np = {
                        k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v)
                        for k, v in param_quant_state.items()
                    }
                    dequantized_np = Int4BlockQuantizer().dequantize(values_np, state_np)
                    if source_data_format == "numpy":
                        params[param_name] = dequantized_np
                    elif source_data_format == "torch":
                        params[param_name] = torch.from_numpy(dequantized_np)

            # assign back
            if source_data_format == "numpy" and quantization_type != "int4":
                # convert back to original data type
                if source_data_type == "float64":
                    params[param_name] = params[param_name].astype(np.float64)
                elif source_data_type == "float32":
                    params[param_name] = params[param_name].astype(np.float32)
                elif source_data_type == "float16":
                    params[param_name] = params[param_name].astype(np.float16)
            elif source_data_format == "torch":
                # convert back to original data type
                if source_data_type == "float64":
                    params[param_name] = params[param_name].double()
                elif source_data_type == "float32":
                    params[param_name] = params[param_name].float()
                elif source_data_type == "float16":
                    params[param_name] = params[param_name].half()
                elif source_data_type == "bfloat16":
                    params[param_name] = params[param_name].bfloat16()

            n_bytes_after += params[param_name].nbytes

        self.log_info(
            fl_ctx,
            f"Dequantized {n_quant_params}/{n_params} params."
            f" Before dequantization: {n_bytes_before / (1024 ** 2):.2f} MB with meta: {n_bytes_meta / (1024 ** 2):.2f} MB."
            f" After dequantization: {n_bytes_after / (1024 ** 2):.2f} MB.",
        )
        return params

    def process_dxo(self, dxo: DXO, shareable: Shareable, fl_ctx: FLContext) -> Union[None, DXO]:
        """Filter process apply to the Shareable object.

        Args:
            dxo: data to be processed
            shareable: that the dxo belongs to
            fl_ctx: FLContext

        Returns: DXO object with dequantized weights

        """

        self.log_info(fl_ctx, "Running dequantization...")

        # check config
        quantization_type = dxo.get_meta_prop(key=MetaKey.PROCESSED_ALGORITHM, default=None)
        if not isinstance(quantization_type, str) or quantization_type.upper() not in QUANTIZATION_TYPE:
            raise ValueError(f"Invalid quantization type: {quantization_type}, valid: {QUANTIZATION_TYPE}")
        quantization_type = quantization_type.lower()
        source_datatype = dxo.get_meta_prop(key="source_datatype", default=None)
        dequantized_params = self.dequantization(
            params=dxo.data,
            quant_state=dxo.meta["quant_state"],
            quantization_type=quantization_type,
            source_datatype=source_datatype,
            fl_ctx=fl_ctx,
        )
        # Compose new DXO with dequantized data
        dxo.data = dequantized_params
        dxo.remove_meta_props(
            [
                MetaKey.PROCESSED_ALGORITHM,
                "quant_state",
                "source_datatype",
                "quantized_flag",
            ]
        )
        dxo.update_shareable(shareable)
        self.log_info(fl_ctx, "Dequantized back to original precision")

        return dxo
