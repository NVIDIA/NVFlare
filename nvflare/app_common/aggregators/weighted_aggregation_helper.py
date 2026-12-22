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

import math
import numbers
import re
import threading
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
    """Return the number held by a one-element tensor or array as a NumPy scalar, or v unchanged.

    The value goes through .item(), so low-precision floats (float16, bfloat16, float8) and bools widen to
    float64, integers to int64 (uint64 when too large) and complex to complex128, while np.longdouble keeps
    its precision. As a NumPy scalar it has shape (), so the weighted aggregation shape check lets one-element
    values of any shape and dtype mix while still rejecting a multi-element value of the same key, and a
    plain Python number, which has no shape, stays unchecked. Weighted, bool, int and float values
    aggregate to float64, which FOBS can send; np.longdouble and complex results are returned as 0-d
    arrays for FOBS (see WeightedAggregationHelper.get_result). Values that _one_element_item returns
    unchanged are returned unchanged.
    """
    item = _one_element_item(v)
    if item is v:
        return v
    # A bool becomes float64 (True=1.0): np.bool_ + np.bool_ is a logical or, so unweighted sums would be wrong.
    return np.float64(item) if type(item) is bool else np.asarray(item)[()]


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
    (`True=1.0`, `False=0.0`) when averaged. Non-finite scalars (NaN, +inf, -inf), including NumPy
    scalars and single-element NumPy arrays or PyTorch tensors, are not aggregatable. Tensors that
    cannot extract a scalar (see is_non_finite_number) are not treated as scalars and are left to
    the existing arithmetic check, as before this change.
    """
    if v is None:
        return False
    if isinstance(v, (dict, list, set, tuple, str)):
        return False
    if is_non_finite_number(v):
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
    """Return metric entries that support weighted aggregation.

    Note:
        Boolean metric values are included and aggregate as binary rates.
        Non-finite scalars (NaN, +inf, -inf; see is_non_finite_number) are skipped without calling
        warn_skipped only when non_finite_keys is given; otherwise they are kept and aggregate as before
        non-finite values were skipped (for example, NaN averages to NaN).
        One-element tensors and arrays of any shape and numeric dtype, in memory or as disk-backed refs,
        are converted to NumPy scalars first (see _one_element_scalar and _resolve_single_element_ref),
        so shapes such as () and (1,) of the same metric can be combined and weights are applied in at
        least float64 precision. Model weights are never passed here; disk-backed weights stay on disk.
        Multi-element values and other refs are unchanged.

    Args:
        metrics: Dict of metric name -> value.
        warn_skipped: Optional callback invoked as warn_skipped(key, type_name) for metrics skipped
            because their type does not support weighted aggregation.
        warned_metric_keys: Optional set of keys already warned about. If provided, warnings are emitted
            at most once per key and newly warned keys are added to this set.
        non_finite_keys: Optional set. When given, non-finite values are skipped and their keys added to it.
    """
    if not metrics:
        return {}

    filtered = {}
    for key, value in metrics.items():
        value = _one_element_scalar(_resolve_single_element_ref(value))
        if _is_aggregatable_metric_value(value):
            filtered[key] = value
            continue
        if is_non_finite_number(value):
            if non_finite_keys is None:
                filtered[key] = value  # callers that do not collect non-finite keys keep NaN/inf, as before
            else:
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
    component,
    client_name: str,
    keys: Set[str],
    weight: float,
    round_keys: Set[str],
    warned: Set[Tuple[str, str]],
):
    """Record a client's skipped non-finite metric keys for the round.

    Warns through component.warning once per (client_name, key) pair not yet in warned, whatever the weight.
    Adds keys to round_keys only when weight, the client's effective metric aggregation weight, is positive:
    a client without positive weight cannot change the aggregated metrics, so it cannot mark a key non-finite.
    """
    for key in sorted(keys):
        if (client_name, key) not in warned:
            warned.add((client_name, key))
            component.warning(f"Skipping non-finite value of metric '{key}' from client '{client_name}'.")
    if weight > 0:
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


class AggregationShapeError(ValueError):
    """A contribution's exposed shape is incompatible, detected before accumulation changes state."""


class WeightedAggregationHelper(object):
    def __init__(self, exclude_vars: Optional[str] = None, weigh_by_local_iter: bool = True, metrics: bool = False):
        """Perform weighted aggregation.

        Args:
            exclude_vars (str, optional): regex string to match excluded vars during aggregation. Defaults to None.
            weigh_by_local_iter (bool, optional): Whether to weight the contributions by the number of iterations
                performed in local training in the current round. Defaults to `True`.
                Setting it to `False` can be useful in applications such as homomorphic encryption to reduce
                the number of computations on encrypted ciphertext.
                The aggregated sum will still be divided by the provided weights and `aggregation_weights` for the
                resulting weighted sum to be valid.
            metrics (bool, optional): aggregate metrics filtered by filter_aggregatable_metrics. get_result()
                leaves out keys whose sum of weights is not positive, such as a metric whose only finite values
                come from zero-weight contributions, instead of dividing by zero. Defaults to `False`, for
                parameters.
        """
        super().__init__()
        self.lock = threading.Lock()
        self.exclude_vars = re.compile(exclude_vars) if exclude_vars else None
        self.weigh_by_local_iter = weigh_by_local_iter
        self.metrics = metrics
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
            if self.exclude_vars is not None and self.exclude_vars.search(k):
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

    def add(self, data, weight, contributor_name, contribution_round):
        """Compute weighted sum and sum of weights.

        Raises:
            AggregationShapeError: A non-excluded key has a different exposed shape from its running total.
                These checks use available shape metadata, including lazy tensor headers, before
                any round state changes. Values without shape metadata retain their existing behavior.
                Failures during arithmetic or materialization are not rolled back.

        Note:
            Contributions accumulate in call (result-arrival) order: each weighted contribution is
            added into a running per-key total (in place on backends that support it). Floating-point
            rounding is therefore order dependent (non-associative), so identical inputs can yield
            ulp-level differences between runs; bitwise reproducibility is not guaranteed for >=2 clients.
        """
        with self.lock:
            self._validate_shapes(data, contributor_name, contribution_round)
            for k, v in data.items():
                if self.exclude_vars is not None and self.exclude_vars.search(k):
                    self.skipped_keys.add(k)
                    continue

                self.key_contribution_counts[k] = self.key_contribution_counts.get(k, 0) + 1

                # Disk-streamed payloads may pass lazy refs
                # instead of in-memory tensors. If present, materialize() loads
                # the tensor from disk before weighted aggregation math.
                materialize_fn = getattr(v, "materialize", None)
                if callable(materialize_fn):
                    v = materialize_fn()

                current_total = self.total.get(k, None)

                if current_total is None:
                    # First contribution: initialize accumulator
                    # We must create a copy to avoid mutating caller's input tensors
                    if self._is_pytorch_tensor(v):
                        if self.weigh_by_local_iter:
                            # Weigh by local iter: create weighted copy (multiply by weight)
                            self.total[k] = v.mul(weight)
                        else:
                            self.total[k] = v.clone()
                    else:
                        # Fallback for non-PyTorch tensors
                        if self.weigh_by_local_iter:
                            # Multiply creates a new array/tensor, no aliasing issue
                            self.total[k] = v * weight
                        else:
                            # For HE mode: try to copy to avoid aliasing
                            # But encrypted tensors can't be copied (requires secret key)
                            try:
                                self.total[k] = v.copy() if hasattr(v, "copy") else v
                            except (ValueError, RuntimeError):
                                # Encrypted tensor copy failed, use reference (safe, immutable)
                                self.total[k] = v
                    self.counts[k] = weight
                else:
                    # Subsequent contributions: use in-place operations
                    if self._is_pytorch_tensor(v) and self._is_pytorch_tensor(current_total):
                        if self.weigh_by_local_iter:
                            # Weigh by local iter: weighted accumulation
                            self.total[k].add_(v, alpha=weight)
                        else:
                            self.total[k].add_(v)
                    else:
                        # Fallback for non-PyTorch tensors
                        if self.weigh_by_local_iter:
                            self.total[k] = current_total + v * weight
                        else:
                            self.total[k] = current_total + v
                    self.counts[k] = self.counts[k] + weight

            self.history.append(
                {
                    "contributor_name": contributor_name,
                    "round": contribution_round,
                    "weight": weight,
                }
            )

    def get_result(self):
        """Divide weighted sum by sum of weights; with metrics=True, keys without positive weight are omitted.

        An np.longdouble or complex NumPy scalar result, which FOBS cannot send, is returned as a 0-d array
        of the same type.
        """
        with self.lock:
            aggregated_dict = {}
            for k, v in self.total.items():
                if self.metrics and not self.counts[k] > 0:
                    continue
                if self._is_pytorch_tensor(v):
                    # For PyTorch tensors, use in-place division to avoid creating a copy
                    aggregated_dict[k] = v.div_(self.counts[k])
                else:
                    # Fallback for non-PyTorch tensors (including encrypted tensors)
                    result = v * (1.0 / self.counts[k])
                    is_unsendable_scalar = isinstance(result, (np.longdouble, np.complexfloating))
                    aggregated_dict[k] = np.asarray(result) if is_unsendable_scalar else result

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
