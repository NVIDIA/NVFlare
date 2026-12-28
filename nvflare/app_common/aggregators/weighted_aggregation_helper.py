# Copyright (c) 2025-2026, NVIDIA CORPORATION.  All rights reserved.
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

import cmath
import math
import numbers
import re
import sys
import threading
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from numbers import Real
from typing import Any, Callable, Dict, Optional, Set, Tuple

import numpy as np

from nvflare.app_common.app_constant import AppConstants


def _one_element_item(v: Any) -> Any:
    """Return the number held by a one-element tensor or array, or v unchanged.

    Any shape with exactly one element counts: (), (1,), (1, 1) and so on. .item() returns a Python int,
    float, bool or complex, or a NumPy scalar where Python has no equivalent type (np.longdouble), so
    precision is kept. Numbers, values with any other element count, values whose element count or
    .item() fails (nested/jagged, sparse CSR or meta tensors raise NotImplementedError or RuntimeError;
    other objects may raise TypeError, ValueError or AttributeError), and one-element arrays of
    non-numbers (str or object dtype) are returned unchanged.
    """
    if isinstance(v, numbers.Number) or not callable(getattr(v, "item", None)):
        return v
    try:
        numel = v.numel() if callable(getattr(v, "numel", None)) else getattr(v, "size", None)
        if numel != 1:
            return v
        item = v.item()
    except (RuntimeError, TypeError, ValueError, AttributeError):  # RuntimeError covers NotImplementedError
        return v
    return item if isinstance(item, numbers.Number) else v


def _one_element_scalar(v: Any) -> Any:
    """Return a one-element tensor as a 0-d tensor and a one-element array as a NumPy scalar, or v unchanged.

    Any shape with exactly one element becomes shape (), so the weighted aggregation shape check lets shapes
    such as () and (1,) of the same metric mix while still rejecting a multi-element value of the same key.
    A plain Python number, which has no shape, stays unchecked.

    A PyTorch tensor stays a tensor, so WeightedAggregationHelper(aggregate_metrics=True) widens float16 and
    bfloat16 as for other metrics. Integer, bool and other dtypes without CPU arithmetic (such as float8)
    become the wider of float32 and the default dtype, as PyTorch accumulators promote integral inputs.

    A NumPy value goes through .item(), so float16 and float32 widen to float64, integers to int64 (uint64
    when too large) and complex to complex128, while np.longdouble keeps its precision. A bool becomes
    float64 (True=1.0). np.longdouble and complex results are returned as 0-d arrays for FOBS (see
    WeightedAggregationHelper.get_result). A tensor and a NumPy value of the same key are combined in
    NumPy (see _align_one_element_metric). Values that _one_element_item returns unchanged are returned unchanged.
    """
    item = _one_element_item(v)
    if item is v:
        return v
    torch = _torch_module_for(v)
    if torch is not None:
        v = v.reshape(())
        if v.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.complex128,
        ):
            v = v.to(torch.promote_types(torch.float32, torch.get_default_dtype()))
        return v
    # np.bool_ + np.bool_ is a logical or, so unweighted sums of bools would be wrong.
    return np.float64(item) if type(item) is bool else np.asarray(item)[()]


def _align_one_element_metric(current: Any, value: Any) -> Tuple[Any, Any]:
    """Return a metric total and a new value of the same key in types that combine the same in either order.

    Two 0-d tensors: the total is promoted to their result dtype, because an in-place add cannot widen it
    (a float32 total would round a float64 value, or fail on a complex one). A 0-d tensor and a NumPy
    scalar: both become NumPy scalars, which keep the wider of both dtypes, np.longdouble included; PyTorch
    would combine them in the tensor's dtype. Other pairs are returned unchanged.
    """
    current_torch, value_torch = _torch_module_for(current), _torch_module_for(value)
    if current_torch and value_torch:
        if current.dim() == 0 and value.dim() == 0:
            current = current.to(current_torch.result_type(current, value))
        return current, value
    if not (current_torch or value_torch):
        return current, value
    tensor, other = (current, value) if current_torch else (value, current)
    if tensor.dim() != 0 or not isinstance(other, np.generic):
        return current, value
    tensor = tensor.detach().cpu().numpy()[()]
    return (tensor, other) if current_torch else (other, tensor)


def is_non_finite_number(v: Any) -> bool:
    """Return True if v is a real scalar that is NaN, +inf or -inf.

    Scalars are Python and NumPy real numbers, and NumPy arrays or PyTorch tensors with exactly one
    element (zero-dimensional or single-element). Integers and bools are always finite. Arrays and
    tensors with any other number of elements, and other types, return False.
    A tensor whose layout or device cannot report its element count or extract a scalar (for example
    nested/jagged, sparse CSR or meta tensors, which raise NotImplementedError or RuntimeError) is
    not treated as a scalar and returns False, so it is left to the existing arithmetic check, as
    before this change.
    The value is compared in its own type rather than converted to a Python float, so a finite
    extended-precision value (for example np.longdouble beyond the float64 range) stays finite.
    """
    v = _one_element_item(v)
    if not isinstance(v, numbers.Real) or isinstance(v, numbers.Integral):
        return False
    return bool(v != v or v == math.inf or v == -math.inf)


def _is_aggregatable_metric_value(v: Any) -> bool:
    """Return True if the metric value supports weighted aggregation (v * weight and addition).

    Boolean values are considered aggregatable and treated as binary values
    (`True=1.0`, `False=0.0`) when averaged. Finiteness is checked separately by filter_aggregatable_metrics.
    """
    if v is None:
        return False
    if isinstance(v, (dict, list, set, tuple, str)):
        return False
    # Bool metrics are treated as binary values (True=1, False=0) and averaged.
    if isinstance(v, (int, float, bool)):
        return True
    try:
        _ = v * 1.0
        _ = v + v
        return True
    except (TypeError, ValueError, AttributeError):
        return False


def _resolve_single_element_ref(v: Any) -> Any:
    """Return the number held by a disk-backed one-element tensor ref, or v unchanged.

    With tensor disk offload, every streamed PyTorch tensor, scalar metrics included, arrives as a ref
    with get_metadata() and materialize(). Only a ref whose metadata shape has exactly one element is
    loaded, which reads only that ref's file, and its tensor is converted as in memory (see _one_element_scalar).
    Other values, multi-element refs, and refs that cannot be loaded or have no usable metadata shape are
    returned unchanged, so they are skipped as unsupported metric types, as before.
    """
    if not callable(getattr(v, "materialize", None)) or not callable(getattr(v, "get_metadata", None)):
        return v
    # Such refs come from nvflare.app_opt.pt, which has already imported safetensors.
    from safetensors import SafetensorError

    try:
        if math.prod(v.get_metadata().shape) != 1:
            return v
        value = _one_element_scalar(v.materialize())
    except (OSError, ValueError, RuntimeError, SafetensorError, AttributeError, TypeError):
        return v
    return value


def filter_aggregatable_metrics(
    metrics: Optional[Dict[str, Any]],
    warn_skipped: Optional[Callable[[str, str], None]] = None,
    warned_metric_keys: Optional[Set[str]] = None,
    non_finite_keys: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Return finite metric entries that support weighted aggregation.

    Note:
        Boolean metric values are included and aggregate as binary rates.
        Values containing NaN or inf (scalars, arrays and tensors) are always skipped. When non_finite_keys
        is given, their keys are added to it instead of being reported through warn_skipped, so callers
        can warn about them per client (see record_non_finite_metrics) without warning twice.
        One-element tensors and arrays of any shape and numeric dtype, in memory or as disk-backed refs,
        are converted to NumPy scalars first (see _one_element_scalar and _resolve_single_element_ref),
        so shapes such as () and (1,) of the same metric can be combined and weights are applied in at
        least float64 precision. Model weights are never passed here; disk-backed weights stay on disk.
        Multi-element values and other refs are unchanged.

    Args:
        metrics: Dict of metric name -> value.
        warn_skipped: Optional callback invoked as warn_skipped(key, type_name) for skipped metrics
            (non-finite ones only when non_finite_keys is not given).
        warned_metric_keys: Optional set of keys already warned about. If provided, warnings are emitted
            at most once per key and newly warned keys are added to this set.
        non_finite_keys: Optional set that collects the keys of skipped non-finite values.
    """
    if not metrics:
        return {}

    filtered = {}
    for key, value in metrics.items():
        value = _one_element_scalar(_resolve_single_element_ref(value))
        finite = _is_finite(value)
        if _is_aggregatable_metric_value(value) and finite is not False:
            filtered[key] = value
            continue
        if finite is False and non_finite_keys is not None:
            non_finite_keys.add(key)
            continue
        if warn_skipped is None:
            continue
        if warned_metric_keys is None or key not in warned_metric_keys:
            warn_skipped(key, type(value).__name__)
            if warned_metric_keys is not None:
                warned_metric_keys.add(key)
    return filtered


def record_non_finite_metrics(
    warning: Callable[[str], None],
    client_name: str,
    keys: Set[str],
    round_keys: Set[str],
    warned: Set[Tuple[str, str]],
):
    """Record an accepted client's skipped non-finite metric keys for the round.

    Calls warning once per (client_name, key) pair not yet in warned, and adds keys to
    round_keys. Callers record only accepted contributions, whose weight has passed validate_aggregation_weight.
    """
    for key in sorted(keys):
        if (client_name, key) not in warned:
            warned.add((client_name, key))
            warning(f"Skipping non-finite value of metric '{key}' from client '{client_name}'.")
    round_keys.update(keys)


def set_non_finite_metric_keys(meta: Dict[str, Any], non_finite_keys: Set[str], metrics: Optional[Dict[str, Any]]):
    """Set AppConstants.NON_FINITE_METRIC_KEYS in meta to the non-finite keys missing from the aggregated metrics.

    Nothing is set when every such key still has a finite aggregated value.
    """
    keys = sorted(non_finite_keys - set(metrics or {}))
    if keys:
        meta[AppConstants.NON_FINITE_METRIC_KEYS] = keys


class AggregationStatsKey:
    """Keys of the per-round aggregation stats dict produced by WeightedAggregationHelper and aggregators."""

    ROUND = "round"
    ACCEPTED_CONTRIBUTIONS = "accepted_contributions"
    CONTRIBUTORS = "contributors"
    KEYS_AGGREGATED = "keys_aggregated"
    KEYS_SEEN = "keys_seen"
    FULLY_MATCHED_KEYS = "fully_matched_keys"
    PARTIALLY_MATCHED_KEYS = "partially_matched_keys"
    SKIPPED_KEYS = "skipped_keys"


def compute_key_match_stats(contributions: Dict[str, Any]) -> dict:
    """Compute key-match aggregation stats from each contributor's param keys.

    Args:
        contributions: dict of contributor name -> iterable of the param keys that contributor supplied.

    Returns:
        An aggregation stats dict (AggregationStatsKey fields). Since no exclusion is applied here,
        keys seen equals keys aggregated and skipped keys is 0.
    """
    key_counts = {}
    for keys in contributions.values():
        for k in keys:
            key_counts[k] = key_counts.get(k, 0) + 1
    num_contributions = len(contributions)
    fully_matched = 0
    if num_contributions > 0:
        fully_matched = sum(1 for c in key_counts.values() if c == num_contributions)
    return {
        AggregationStatsKey.ACCEPTED_CONTRIBUTIONS: num_contributions,
        AggregationStatsKey.CONTRIBUTORS: sorted(contributions),
        AggregationStatsKey.KEYS_AGGREGATED: len(key_counts),
        AggregationStatsKey.KEYS_SEEN: len(key_counts),
        AggregationStatsKey.FULLY_MATCHED_KEYS: fully_matched,
        AggregationStatsKey.PARTIALLY_MATCHED_KEYS: len(key_counts) - fully_matched,
        AggregationStatsKey.SKIPPED_KEYS: 0,
    }


class AggregationValidationError(ValueError):
    """Invalid contribution detected while preparing an update."""


class AggregationShapeError(AggregationValidationError):
    """A contribution's exposed shape is incompatible, detected before accumulation changes state."""


def validate_aggregation_weight(value, name, *, allow_zero=False) -> float:
    """Normalize a scalar weight or step count, including legacy numeric strings."""
    message = f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} number"
    if isinstance(value, bool) or not isinstance(value, (Real, Decimal, str)):
        raise AggregationValidationError(message)
    try:
        result = float(value)
        is_allowed_zero = result == 0 and allow_zero and not _underflowed(value)
    except (TypeError, ValueError, OverflowError, InvalidOperation):
        raise AggregationValidationError(message) from None
    if not math.isfinite(result) or (result <= 0 and not is_allowed_zero):
        raise AggregationValidationError(message)
    return result


def _underflowed(value) -> bool:
    # A nonzero scalar that rounds to zero is not an intentional skip.
    return (Decimal(value) if isinstance(value, str) else value) != 0


def _torch_module_for(value):
    # A tensor already requires PyTorch to be loaded. Keep it optional here.
    torch = sys.modules.get("torch")
    tensor_type = getattr(torch, "Tensor", None)
    if tensor_type is not None and isinstance(value, tensor_type):
        return torch
    return None


def _is_finite(value) -> Optional[bool]:
    """Check supported plaintext values. Opaque values have no accessible coordinates."""
    if isinstance(value, (np.ndarray, np.generic)):
        if value.dtype.kind in "fc":
            finite = np.isfinite(value)
            if np.ma.isMaskedArray(finite):
                finite = finite.filled(True)
            return bool(finite.all())
        if value.dtype.kind in "biu":
            return True
        if value.dtype.kind == "O":
            finite = True
            for item in value.flat:
                if isinstance(item, (float, complex, np.number)):
                    if not np.isfinite(item):
                        return False
                elif not isinstance(item, (int, np.bool_)):
                    finite = None
            return finite
        return None
    if isinstance(value, (float, complex)):
        return cmath.isfinite(value)
    if isinstance(value, int):
        try:
            return math.isfinite(value)
        except OverflowError:
            return False
    torch = _torch_module_for(value)
    if torch is None:
        return None
    if not (value.is_floating_point() or value.is_complex()):
        return True
    if value.is_sparse:
        value = value.coalesce().values()
    elif value.layout != torch.strided:
        value = value.values()
    return bool(torch.isfinite(value).all())


def _is_fp16(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.dtype == np.float16
    torch = _torch_module_for(value)
    return torch is not None and value.dtype == torch.float16


def _widen_low_precision_value(value):
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype == np.float16:
        return value.astype(np.float32)
    torch = _torch_module_for(value)
    if torch is not None and value.dtype in (torch.float16, torch.bfloat16):
        return value.float()
    return value


class WeightedAggregationHelper(object):
    def __init__(
        self,
        exclude_vars: Optional[str] = None,
        weigh_by_local_iter: bool = True,
        *,
        aggregate_metrics=False,
        widen_fp16_params=False,
    ):
        """Perform weighted aggregation.

        Args:
            exclude_vars (str, optional): regex string to match excluded vars during aggregation. Defaults to None.
            weigh_by_local_iter (bool, optional): Whether to weight the contributions by the number of iterations
                performed in local training in the current round. Defaults to `True`.
                Setting it to `False` can be useful in applications such as homomorphic encryption to reduce
                the number of computations on encrypted ciphertext.
                The aggregated sum will still be divided by the provided weights and `aggregation_weights` for the
                resulting weighted sum to be valid.
            aggregate_metrics: Widen low-precision metrics and skip metric values that fail numerical validation.
            widen_fp16_params: Use at least FP32 for FP16 parameter sums and cast the normalized result back to FP16.
        """
        super().__init__()
        self.lock = threading.Lock()
        self.exclude_vars = re.compile(exclude_vars) if exclude_vars else None
        self.weigh_by_local_iter = weigh_by_local_iter
        self.aggregate_metrics = aggregate_metrics
        self.widen_fp16_params = widen_fp16_params
        self.reset_stats()
        self.total = dict()
        self.counts = dict()
        self.history = list()
        self.key_contribution_counts = dict()
        self.skipped_keys = set()
        self.last_aggregation_stats = None

    def reset_stats(self):
        self.total = dict()
        self.counts = dict()
        self._parameter_result_dtypes = {}
        self.history = list()
        self.key_contribution_counts = dict()
        self.skipped_keys = set()

    @staticmethod
    def _is_pytorch_tensor(tensor):
        """Check if tensor is a PyTorch tensor with in-place operation support."""
        return hasattr(tensor, "add_") and hasattr(tensor, "mul_") and hasattr(tensor, "clone")

    def validate_shapes(self, data, contributor_name, contribution_round):
        """Check exposed shapes under the helper lock without accumulating the contribution."""
        with self.lock:
            self._validate_shapes(data, contributor_name, contribution_round)

    def _validate_shapes(self, data, contributor_name, contribution_round):
        """Check exposed shapes without materializing lazy values or changing round state."""
        # Materializing mappings can expose get_shape(key) to avoid reading tensor data here.
        get_shape_fn = getattr(data, "get_shape", None)
        if callable(get_shape_fn):
            items = ((k, None) for k in data.keys())
        else:
            items = data.items()

        for k, v in items:
            if self.exclude_vars is not None:
                if not isinstance(k, str):
                    raise AggregationValidationError(
                        f"Parameter name must be a string when using exclude_vars, got {type(k).__name__}"
                    )
                if self.exclude_vars.search(k):
                    continue
            if k not in self.total:
                continue

            expected_shape = getattr(self.total[k], "shape", None)
            if expected_shape is None:
                continue
            received_shape = get_shape_fn(k) if callable(get_shape_fn) else getattr(v, "shape", None)
            if received_shape is None and callable(getattr(v, "materialize", None)):
                # Disk offload can deliver a plain dict of refs with per-tensor shape metadata.
                get_metadata = getattr(v, "get_metadata", None)
                if callable(get_metadata):
                    received_shape = getattr(get_metadata(), "shape", None)
            if received_shape is None:
                continue

            expected_shape = tuple(expected_shape)
            received_shape = tuple(received_shape)
            if received_shape != expected_shape:
                raise AggregationShapeError(
                    f"Shape mismatch for parameter {k!r} from contributor {contributor_name!r} "
                    f"at round {contribution_round}: expected {expected_shape}, got {received_shape}"
                )

    def add(self, data, weight, contributor_name, contribution_round, *, warn_skipped=None):
        """Add a weighted contribution after validating it in full."""
        with self.prepare_add(data, weight, contributor_name, contribution_round, warn_skipped=warn_skipped) as commit:
            commit()

    @contextmanager
    def prepare_add(self, data, weight, contributor_name, contribution_round, *, allow_zero=False, warn_skipped=None):
        """Validate and stage a contribution, keeping the accumulator locked through commit.

        The yielded function is called once after all members of the contribution are ready.
        An allowed zero weight checks shapes and already loaded values without
        materializing tensors or accumulating the contribution.

        Integral PyTorch tensors accumulate in at least FP32 so weighted sums
        and averaging do not use integral in-place arithmetic.
        """
        with self.lock:
            weight = validate_aggregation_weight(weight, "Effective aggregation weight", allow_zero=allow_zero)
            self._validate_shapes(data, contributor_name, contribution_round)
            totals = {}
            counts = {}
            result_dtypes = {}
            skipped = set()
            # A shape-aware lazy mapping can materialize values as items() is iterated.
            items = () if weight == 0 and callable(getattr(data, "get_shape", None)) else data.items()
            with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
                for key, value in items:
                    if self.exclude_vars is not None and self.exclude_vars.search(key):
                        skipped.add(key)
                        continue

                    materialize = getattr(value, "materialize", None)
                    if callable(materialize):
                        if weight == 0:
                            continue
                        value = materialize()

                    try:
                        if type(value) in (type(None), str, bytes, bytearray, list, tuple, dict, set, frozenset):
                            raise AggregationValidationError(f"unsupported value type {type(value).__name__}")
                        if _is_finite(value) is False:
                            raise AggregationValidationError(
                                "input contains nonfinite values or exceeds the float range"
                            )
                        if weight == 0:
                            continue
                        count = self.counts.get(key, 0.0) + weight
                        if not math.isfinite(count) or not math.isfinite(1.0 / count):
                            raise AggregationValidationError("sum of weights cannot normalize the aggregate")
                        result_dtype = self._parameter_result_dtypes.get(key)
                        fp16_parameter = self.widen_fp16_params and _is_fp16(value)
                        if fp16_parameter and key not in self.total:
                            result_dtype = value.dtype
                        widen = self.aggregate_metrics or fp16_parameter
                        value = _widen_low_precision_value(value) if widen else value
                        current = self.total.get(key)
                        if self.aggregate_metrics and current is not None:
                            current, value = _align_one_element_metric(current, value)
                        total = self._accumulate(key, value, weight, current)
                        finite = _is_finite(total)
                        if finite is False or (
                            finite and _is_finite(self._normalize(total, count, result_dtype=result_dtype)) is False
                        ):
                            raise AggregationValidationError("weighted sum or normalized value is nonfinite")
                    except AggregationValidationError as e:
                        if self.aggregate_metrics:
                            if warn_skipped is not None:
                                warn_skipped(key, type(value).__name__)
                            continue
                        raise AggregationValidationError(
                            f"Invalid parameter {key!r} from contributor {contributor_name!r} "
                            f"at round {contribution_round}: {e}"
                        ) from e
                    totals[key] = total
                    counts[key] = count
                    if result_dtype is not None:
                        result_dtypes[key] = result_dtype

            def commit():
                if weight == 0:
                    return
                self.total.update(totals)
                self.counts.update(counts)
                self._parameter_result_dtypes.update(result_dtypes)
                self.skipped_keys.update(skipped)
                for key in totals:
                    self.key_contribution_counts[key] = self.key_contribution_counts.get(key, 0) + 1
                self.history.append(
                    {"contributor_name": contributor_name, "round": contribution_round, "weight": weight}
                )

            yield commit

    def _accumulate(self, key, value, weight, current=None):
        current = self.total.get(key) if current is None else current
        if self._is_pytorch_tensor(value):
            if current is None:
                if not value.is_floating_point() and not value.is_complex():
                    torch = _torch_module_for(value)
                    value = value.to(dtype=torch.promote_types(torch.float32, torch.get_default_dtype()))
                return value.mul(weight) if self.weigh_by_local_iter else value.clone()
            if self._is_pytorch_tensor(current):
                if self.weigh_by_local_iter:
                    torch = _torch_module_for(current)
                    if torch is not None and (current.is_floating_point() or current.is_complex()):
                        limits = torch.finfo(torch.result_type(current, value))
                        if weight < limits.tiny or weight > limits.max:
                            # The in-place alpha cast can overflow or lose a small weight.
                            # Use the same product as for the first contribution.
                            return current.clone().add_(value.mul(weight))
                    # Preserve PyTorch's existing accumulation dtype without changing the live total.
                    return current.clone().add_(value, alpha=weight)
                return current.clone().add_(value)

        if self.weigh_by_local_iter:
            weighted = value * weight
            return weighted if current is None else current + weighted
        if current is not None:
            return current + value

        # Opaque arithmetic values such as ciphertext may be immutable and lack a usable copy().
        try:
            return value.copy() if hasattr(value, "copy") else value
        except (ValueError, RuntimeError):
            return value

    def _normalize(self, value, count, *, in_place=False, result_dtype=None):
        if self._is_pytorch_tensor(value):
            torch = _torch_module_for(value)
            # PyTorch divides narrow dtypes in single precision. An overflowing
            # divisor can silently turn a finite tensor into an all-zero update.
            if torch is not None and value.dtype not in (torch.float64, torch.complex128):
                limits = np.finfo(np.float32)
                if count > float(limits.max) or count <= float(limits.smallest_subnormal) / 2:
                    raise AggregationValidationError("sum of weights is outside the division dtype range")
            if in_place and torch is not None and (value.is_floating_point() or value.is_complex()):
                value = value.div_(count)
            else:
                value = value.div(count)
            return value.to(dtype=result_dtype) if result_dtype is not None else value

        scale = 1.0 / count
        normalized = value * scale
        if isinstance(normalized, (np.ndarray, np.generic)) and normalized.dtype.kind in "fc":
            # NumPy can promote the multiplication. Check the scalar in the result dtype,
            # including when the array is empty or the scalar cast would silently become zero.
            applied_scale = normalized.dtype.type(scale)
            if not np.isfinite(applied_scale) or applied_scale == 0:
                raise AggregationValidationError("reciprocal of the sum of weights is outside the NumPy dtype range")
        return normalized.astype(result_dtype) if result_dtype is not None else normalized

    def get_result(self):
        """Divide weighted sums by their validated sums of weights and reset the round.

        An np.longdouble or complex NumPy scalar result, which FOBS cannot send, is returned as a 0-d array
        of the same type.
        """
        with self.lock:
            aggregated_dict = {}
            for key, value in self.total.items():
                result = self._normalize(
                    value, self.counts[key], in_place=True, result_dtype=self._parameter_result_dtypes.get(key)
                )
                is_unsendable_scalar = isinstance(result, (np.longdouble, np.complexfloating))
                aggregated_dict[key] = np.asarray(result) if is_unsendable_scalar else result
            self.last_aggregation_stats = self._compute_aggregation_stats()
            self.reset_stats()
            return aggregated_dict

    def _compute_aggregation_stats(self) -> dict:
        num_contributions = len(self.history)
        keys_aggregated = len(self.total)
        fully_matched = 0
        if num_contributions > 0:
            fully_matched = sum(1 for c in self.key_contribution_counts.values() if c == num_contributions)
        return {
            AggregationStatsKey.ACCEPTED_CONTRIBUTIONS: num_contributions,
            AggregationStatsKey.CONTRIBUTORS: sorted({item["contributor_name"] for item in self.history}),
            AggregationStatsKey.KEYS_AGGREGATED: keys_aggregated,
            AggregationStatsKey.KEYS_SEEN: keys_aggregated + len(self.skipped_keys),
            AggregationStatsKey.FULLY_MATCHED_KEYS: fully_matched,
            AggregationStatsKey.PARTIALLY_MATCHED_KEYS: keys_aggregated - fully_matched,
            AggregationStatsKey.SKIPPED_KEYS: len(self.skipped_keys),
        }

    def get_aggregation_stats(self) -> dict:
        """Return key-matching stats of the contributions accumulated so far in this round.

        A key is "fully matched" when every accepted contribution included it, "partially matched" when
        only some contributions included it, and "skipped" when it was excluded by exclude_vars.
        """
        with self.lock:
            return self._compute_aggregation_stats()

    def get_history(self):
        return self.history

    def get_len(self):
        return len(self.get_history())
