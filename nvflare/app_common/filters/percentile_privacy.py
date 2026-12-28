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

import math
import sys
from numbers import Real
from typing import List

import numpy as np

from nvflare.apis.dxo import DXO, DataKind, MetaKey
from nvflare.apis.dxo_filter import ModelParameterFilter
from nvflare.apis.filter import ContentBlockedException
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable


def _finite_real(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


class PercentilePrivacy(ModelParameterFilter):
    def __init__(self, percentile=10, gamma=0.01, data_kinds: List[str] = None):
        """Implementation of "largest percentile to share" privacy preserving policy.

        Shokri and Shmatikov, Privacy-preserving deep learning, CCS '15

        Zero-step replies are filtered at unit scale and retain their zero step count.
        Only floating-point weights and weight differences are accepted. Keep integer
        and boolean buffers local or run ExcludeVars earlier in the same filter chain.

        Args:
            percentile: Global percentile of absolute updates per step, in [0, 100].
                Values below the cutoff are zeroed. Ties at the cutoff are retained.
            gamma: Positive finite clipping bound per step, including for scalar weights.
            data_kinds: Kinds of DXO to filter.
        """
        if not data_kinds:
            data_kinds = [DataKind.WEIGHT_DIFF, DataKind.WEIGHTS]

        super().__init__(supported_data_kinds=[DataKind.WEIGHTS, DataKind.WEIGHT_DIFF], data_kinds_to_filter=data_kinds)

        self.percentile = percentile
        self.gamma = gamma
        self._validate_parameters()

    def _validate_parameters(self):
        if not _finite_real(self.gamma) or self.gamma <= 0:
            raise ValueError("gamma must be finite and positive")
        if not _finite_real(self.percentile) or not 0 <= self.percentile <= 100:
            raise ValueError("percentile must be finite and in [0, 100]")

    def process_dxo(self, dxo: DXO, shareable: Shareable, fl_ctx: FLContext) -> DXO:
        """Mask and clip all layers together. Block the update if filtering cannot be completed."""
        # The policy can be changed after construction. Returning None here would release the input.
        self._validate_parameters()
        steps = dxo.get_meta_prop(MetaKey.NUM_STEPS_CURRENT_ROUND, 1)
        if not _finite_real(steps) or steps < 0:
            raise ContentBlockedException("The number of steps must be finite and nonnegative")
        # Zero-step replies can still carry model weights. Preserve the zero aggregation weight in metadata.
        step_scale = 1 if steps == 0 else steps

        # A native tensor already requires PyTorch to be loaded. Keep NumPy-only jobs independent of it.
        torch = sys.modules.get("torch")
        tensor_type = getattr(torch, "Tensor", ())
        # Work on new arrays until every layer is safe to release. Keep scalars indexable as 0-D arrays.
        delta_w = {}
        original_dtypes = {}
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for name, value in dxo.data.items():
                if np.ma.isMaskedArray(value):
                    raise ContentBlockedException("Cannot discard a weight mask")
                if isinstance(value, tensor_type):
                    # The NumPy view may share storage. Division below creates a new array.
                    value = value.detach()
                elif not isinstance(value, (np.ndarray, np.generic, Real)):
                    raise ContentBlockedException("Expected floating-point weights")
                weights = np.asarray(value)
                # Division would promote integer counters and boolean flags to floating point.
                if weights.dtype.kind != "f":
                    raise ContentBlockedException(
                        "PercentilePrivacy requires floating-point weights. "
                        f"Keep {name!r} local or put ExcludeVars before PercentilePrivacy in the same filter chain. "
                        "For a site policy, configure both in local/privacy.json. Site filters run before job filters."
                    )
                # FP16 cannot represent large step counts such as 100,000. Promote before division.
                original_dtypes[name] = weights.dtype
                working_dtype = np.promote_types(weights.dtype, np.float32)
                delta_w[name] = np.asarray(np.divide(weights, step_scale, dtype=working_dtype))

            magnitudes = np.concatenate([np.abs(layer.ravel()) for layer in delta_w.values()])
            if not magnitudes.size or not np.isfinite(magnitudes).all():
                raise ContentBlockedException("Expected nonempty finite updates per step")
            cutoff = np.percentile(magnitudes, self.percentile)
            if not np.isfinite(cutoff):
                raise ContentBlockedException("Nonfinite percentile cutoff")

            gamma = float(self.gamma)
            for name, layer in delta_w.items():
                layer[np.abs(layer) < cutoff] = 0
                np.clip(layer, -gamma, gamma, out=layer)
                layer *= step_scale
                layer = layer.astype(original_dtypes[name], copy=False)
                if not np.isfinite(layer).all():
                    raise ContentBlockedException("Nonfinite result after rescaling")
                delta_w[name] = torch.from_numpy(layer) if isinstance(dxo.data[name], tensor_type) else layer

        dxo.data = delta_w
        return dxo
