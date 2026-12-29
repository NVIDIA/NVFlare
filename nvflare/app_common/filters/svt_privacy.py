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
from threading import Lock
from typing import List, Tuple, Union

import numpy as np

from nvflare.apis.dxo import DXO, DataKind, MetaKey
from nvflare.apis.dxo_filter import ModelParameterFilter
from nvflare.apis.event_type import EventType
from nvflare.apis.filter import ContentBlockedException
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable

# Keep temporary SVT arrays bounded for large models.
_SVT_CHUNK_SIZE = 1_000_000
_SVT_PRIVACY_BUDGET = "svt_privacy_budget"
_SVT_PRIVACY_ACCOUNTANT = "svt_privacy_accountant"


def _finite_real(value):
    if not isinstance(value, Real) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _validate_finite_positive(name, value):
    message = f"{name} must be finite and > 0."
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(message)
    try:
        converted = float(value)
    except OverflowError:
        raise ValueError(message) from None
    if not math.isfinite(converted) or converted <= 0:
        raise ValueError(message)
    return converted


def _validate_derived_finite_positive(name, value):
    # Finite inputs can still overflow to inf or underflow to 0.0 when a
    # budget or noise scale is derived from them. Either outcome silently
    # removes the noise, so refuse before sampling instead.
    message = (
        f"derived {name} must be finite and > 0. "
        "Check the privacy parameters for overflow."
    )
    if not isinstance(value, Real) or isinstance(value, bool):
        raise ValueError(message)
    try:
        converted = float(value)
    except OverflowError:
        raise ValueError(message) from None
    if not math.isfinite(converted) or converted <= 0:
        raise ValueError(message)
    return converted


def _parameter_array(name, parameter):
    torch = sys.modules.get("torch")
    try:
        if torch is not None and isinstance(parameter, torch.Tensor):
            if (
                type(parameter) not in (torch.Tensor, torch.nn.Parameter)
                or parameter.layout != torch.strided
                or parameter.is_nested
                or parameter.is_quantized
                or parameter.is_meta
                or parameter.is_complex()
            ):
                raise TypeError("expected a dense, real tensor with storage")
            tensor = parameter.detach().cpu()
            # NumPy has no bfloat16 dtype. Every bfloat16 value is exact in float32.
            value = (tensor.float() if tensor.dtype == torch.bfloat16 else tensor).numpy()
        else:
            if np.ma.isMaskedArray(parameter):
                raise TypeError("masked arrays are unsupported")
            value = np.asarray(parameter)
        if value.dtype.kind not in "biuf":
            raise TypeError("expected real numeric data")
    except (TypeError, ValueError, RuntimeError) as e:
        raise ContentBlockedException(f"SVTPrivacy cannot filter parameter {name!r}: {e}") from e
    return value


def _restore_tensor_parameters(original, filtered, *, preserve_scalars=True):
    torch = sys.modules.get("torch")
    if torch is None:
        return filtered
    for name, value in filtered.items():
        parameter = original[name]
        if isinstance(parameter, torch.Tensor):
            if preserve_scalars and value.ndim == 0:
                filtered[name] = parameter  # SVT already passes scalar buffers through unchanged.
            else:
                tensor = torch.as_tensor(value, dtype=parameter.dtype, device=parameter.device)
                if isinstance(parameter, torch.nn.Parameter):
                    tensor = torch.nn.Parameter(tensor, requires_grad=parameter.requires_grad)
                filtered[name] = tensor
    return filtered


def _sample_partition_counts(group_counts: List[int], total_to_sample: int, replace: bool) -> List[int]:
    """Partition ``total_to_sample`` across groups while preserving the total.

    The last group absorbs any remaining samples after the sequential draws so the
    returned counts always sum to ``total_to_sample``. When ``replace`` is ``True``,
    a group can receive more selected samples than accepted entries because the
    downstream selection step samples from that group's accepted entries with
    replacement.
    """
    sampled_counts = []
    remaining_groups = int(sum(group_counts))
    remaining_to_sample = int(total_to_sample)

    for idx, group_count in enumerate(group_counts):
        group_count = int(group_count)

        if idx == len(group_counts) - 1:
            sampled = remaining_to_sample
        elif remaining_to_sample == 0 or group_count == 0:
            sampled = 0
        elif replace:
            sampled = int(np.random.binomial(remaining_to_sample, float(group_count) / float(remaining_groups)))
        else:
            sampled = int(
                np.random.hypergeometric(
                    ngood=group_count,
                    nbad=remaining_groups - group_count,
                    nsample=remaining_to_sample,
                )
            )

        sampled_counts.append(sampled)
        remaining_groups -= group_count
        remaining_to_sample -= sampled

    return sampled_counts


def _compute_epsilon_split(
    epsilon: float, n_upload: int, epsilon_threshold: float = None, epsilon_query: float = None
) -> Tuple[float, float]:
    epsilon = _validate_finite_positive("epsilon", epsilon)
    if n_upload <= 0:
        raise ValueError("n_upload must be > 0.")

    if epsilon_threshold is not None:
        epsilon_threshold = _validate_finite_positive("epsilon_threshold", epsilon_threshold)

    if epsilon_query is not None:
        epsilon_query = _validate_finite_positive("epsilon_query", epsilon_query)

    if epsilon_threshold is None and epsilon_query is None:
        # Standard SVT budget allocation for non-monotonic queries:
        # epsilon_threshold : epsilon_query = 1 : (2c)^(2/3).
        query_ratio = float((2.0 * n_upload) ** (2.0 / 3.0))
        epsilon_threshold = float(epsilon) / (1.0 + query_ratio)
        epsilon_query = float(epsilon) - epsilon_threshold
    elif epsilon_threshold is None:
        epsilon_threshold = float(epsilon) - epsilon_query
    elif epsilon_query is None:
        epsilon_query = float(epsilon) - epsilon_threshold

    epsilon_threshold = _validate_derived_finite_positive("epsilon_threshold", epsilon_threshold)
    epsilon_query = _validate_derived_finite_positive("epsilon_query", epsilon_query)
    epsilon_total = _validate_derived_finite_positive(
        "epsilon_threshold + epsilon_query", epsilon_threshold + epsilon_query
    )

    if not np.isclose(epsilon_total, float(epsilon)):
        raise ValueError("epsilon_threshold + epsilon_query must equal epsilon.")

    return epsilon_threshold, epsilon_query


def _compute_release_epsilon(n_upload: int, noise_var: float, epsilon_release: float = None) -> float:
    if n_upload <= 0:
        raise ValueError("n_upload must be > 0.")

    if epsilon_release is not None:
        return _validate_finite_positive("epsilon_release", epsilon_release)

    noise_var = _validate_finite_positive("noise_var", noise_var)

    # Preserve the previous release noise scale:
    # scale = 2 * gamma / noise_var = (2 * gamma * c) / (c * noise_var)
    # which corresponds to a total release budget epsilon_release = c * noise_var.
    # A finite but huge noise_var can overflow that product to inf, which
    # would make the release noise scale zero.
    return _validate_derived_finite_positive("epsilon_release", float(n_upload) * noise_var)


class SVTPrivacy(ModelParameterFilter):
    def __init__(
        self,
        fraction=0.1,
        epsilon=0.1,
        noise_var=0.1,
        gamma=1e-5,
        tau=1e-6,
        data_kinds: [str] = None,
        replace=True,
        epsilon_threshold: float = None,
        epsilon_query: float = None,
        epsilon_release: float = None,
    ):
        """Implementation of the standard Sparse Vector Technique (SVT) differential privacy algorithm.

        lambda_rho = gamma / epsilon_threshold
        threshold = tau + np.random.laplace(scale=lambda_rho)

        Args:
            fraction (float, optional): finite fraction of parameters to upload, in [0, 1]. Defaults to 0.1.
            epsilon (float, optional): finite positive total privacy budget used for the threshold/query
                selection phase. Defaults to 0.1.
            noise_var (float, optional): finite positive legacy release-noise control retained for backward
                compatibility. When epsilon_release is not specified, this implies a total release budget of
                ``n_upload * noise_var`` and preserves the previous release noise scale. Defaults to 0.1.
            gamma (float, optional): finite positive clipping bound. Defaults to 1e-5.
            tau (float, optional): finite threshold. Defaults to 1e-6.
            data_kinds (str, optional): Defaults to None.
            replace (bool): whether to sample with replacement. Defaults to True.
            epsilon_threshold (float, optional): finite positive privacy budget used for threshold noise.
                When omitted, the standard SVT non-monotonic split is used.
            epsilon_query (float, optional): finite positive privacy budget used for query noise. When omitted,
                the remainder of epsilon is assigned after applying the selected split.
            epsilon_release (float, optional): finite positive total privacy budget used for the release-noise
                phase. When omitted, the budget is derived from noise_var to preserve existing behavior.
        """
        if not data_kinds:
            data_kinds = [DataKind.WEIGHT_DIFF, DataKind.WEIGHTS]

        super().__init__(supported_data_kinds=[DataKind.WEIGHTS, DataKind.WEIGHT_DIFF], data_kinds_to_filter=data_kinds)

        self.fraction = fraction  # fraction of the model to upload
        self.epsilon = epsilon
        self.noise_var = noise_var
        self.gamma = gamma
        self.tau = tau
        self.replace = replace
        self.epsilon_threshold = epsilon_threshold
        self.epsilon_query = epsilon_query
        self.epsilon_release = epsilon_release
        self._validate_parameters()
        self._accountant_lock = Lock()
        self._reset_accountant()

    def _validate_parameters(self):
        if not _finite_real(self.fraction) or not 0 <= self.fraction <= 1:
            raise ValueError("fraction must be finite and in [0, 1].")
        _validate_finite_positive("epsilon", self.epsilon)
        _validate_finite_positive("noise_var", self.noise_var)
        _validate_finite_positive("gamma", self.gamma)
        if not _finite_real(self.tau):
            raise ValueError("tau must be finite.")
        for name in ("epsilon_threshold", "epsilon_query", "epsilon_release"):
            value = getattr(self, name)
            if value is not None:
                _validate_finite_positive(name, value)

    def _reset_accountant(self):
        with self._accountant_lock:
            self._privacy_spent = 0.0
            self._privacy_ledger = []

    def get_privacy_spent(self) -> float:
        with self._accountant_lock:
            return self._privacy_spent

    def get_privacy_ledger(self) -> List[dict]:
        with self._accountant_lock:
            return list(self._privacy_ledger)

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        super().handle_event(event_type, fl_ctx)
        if event_type == EventType.START_RUN:
            self._reset_accountant()

    def _record_privacy_accounting(
        self,
        dxo: DXO,
        shareable: Shareable,
        has_scalar_passthrough: bool,
        n_upload: int,
        acceptance_passes: int,
        epsilon_threshold: float,
        epsilon_query: float,
        epsilon_release: float,
        fl_ctx: FLContext,
    ):
        current_round = shareable.get_header(MetaKey.CURRENT_ROUND, dxo.get_meta_prop(MetaKey.CURRENT_ROUND, None))
        epsilon_total = epsilon_threshold + epsilon_query + epsilon_release

        per_call = {
            "accountant": "pure_dp_sum",
            "scope": "filter-level",
            "delta": 0.0,
            "round": current_round,
            "epsilon_total": epsilon_total,
            "epsilon_threshold": epsilon_threshold,
            "epsilon_query": epsilon_query,
            "epsilon_release": epsilon_release,
            "n_upload": n_upload,
            "acceptance_passes": acceptance_passes,
            "has_scalar_passthrough": has_scalar_passthrough,
        }
        if has_scalar_passthrough:
            per_call["note"] = "scalar passthrough is not noise-protected by the SVT accountant."

        with self._accountant_lock:
            self._privacy_spent += epsilon_total
            self._privacy_ledger.append(dict(per_call))
            cumulative_epsilon = self._privacy_spent
            cumulative_calls = len(self._privacy_ledger)

        cumulative = {
            "accountant": "pure_dp_sum",
            "scope": "filter-level",
            "delta": 0.0,
            "epsilon_total": cumulative_epsilon,
            "calls": cumulative_calls,
        }
        if current_round is not None:
            cumulative["latest_round"] = current_round
        if has_scalar_passthrough:
            cumulative["note"] = "scalar passthrough is not included in the SVT accountant guarantee."

        dxo.set_meta_prop(_SVT_PRIVACY_BUDGET, per_call)
        dxo.set_meta_prop(_SVT_PRIVACY_ACCOUNTANT, cumulative)

        self.log_info(
            fl_ctx,
            "SVT privacy accountant: call epsilon %.6g, cumulative epsilon %.6g (delta=0, pure composition)."
            % (epsilon_total, cumulative_epsilon),
        )

    def process_dxo(self, dxo: DXO, shareable: Shareable, fl_ctx: FLContext) -> Union[None, DXO]:
        """Compute the differentially private SVT.

        Args:
            dxo: information from client
            shareable: that the dxo belongs to
            fl_ctx: context provided by workflow

        Returns: filtered result.
        """
        # The policy can be changed after construction, matching PercentilePrivacy.
        self._validate_parameters()
        self.log_debug(fl_ctx, "inside filter")
        model_diff = dxo.data
        steps = dxo.get_meta_prop(MetaKey.NUM_STEPS_CURRENT_ROUND)
        try:
            total_steps = 1.0 if steps is None else float(steps)
        except (TypeError, ValueError, OverflowError) as e:
            raise ContentBlockedException("SVTPrivacy requires a finite nonnegative step count") from e
        if not np.isfinite(total_steps) or total_steps < 0:
            raise ContentBlockedException("SVTPrivacy requires a finite nonnegative step count")

        param_items: List[Tuple[str, np.ndarray, bool]] = []
        total_params = 0
        max_abs = 0.0
        min_abs = None
        has_scalar_passthrough = False

        for name in sorted(model_diff):
            value = _parameter_array(name, model_diff[name])
            is_scalar = np.ndim(value) == 0
            has_scalar_passthrough = has_scalar_passthrough or is_scalar
            flat_value = value.reshape(-1)
            total_params += flat_value.size
            param_items.append((name, value, is_scalar))

            for start in range(0, flat_value.size, _SVT_CHUNK_SIZE):
                end = min(start + _SVT_CHUNK_SIZE, flat_value.size)
                with np.errstate(over="ignore", invalid="ignore"):
                    chunk = flat_value[start:end].astype(np.float64, copy=False)
                    abs_chunk = np.abs(chunk / total_steps if total_steps else chunk)
                if not np.isfinite(abs_chunk).all():
                    raise ContentBlockedException(f"SVTPrivacy requires finite values in parameter {name!r}")
                max_abs = max(max_abs, float(np.max(abs_chunk)))
                chunk_min = float(np.min(abs_chunk))
                min_abs = chunk_min if min_abs is None else min(min_abs, chunk_min)

        if total_params == 0:
            return dxo

        if total_steps == 0:
            # Keep the zero-step envelope so aggregation can skip it, but release no parameter values.
            zeros = {name: np.zeros_like(value) for name, value, _ in param_items}
            dxo.data = _restore_tensor_parameters(model_diff, zeros, preserve_scalars=False)
            return dxo

        self.log_info(fl_ctx, f"Delta_w: Max abs: {max_abs}, Min abs: {min_abs}, total params: {total_params}.")

        n_upload = int(min(np.ceil(float(total_params) * self.fraction), float(total_params)))
        if n_upload <= 0:
            dp_w = {}
            for name, value, is_scalar in param_items:
                dp_w[name] = value if is_scalar else np.zeros(value.shape, dtype=value.dtype)
            dxo.data = _restore_tensor_parameters(model_diff, dp_w)
            return dxo

        epsilon_threshold, epsilon_query = _compute_epsilon_split(
            self.epsilon,
            n_upload,
            epsilon_threshold=self.epsilon_threshold,
            epsilon_query=self.epsilon_query,
        )
        epsilon_release = _compute_release_epsilon(
            n_upload,
            self.noise_var,
            epsilon_release=self.epsilon_release,
        )

        # Derived budgets and noise scales must stay finite and positive
        # before any sampling. Finite parameters can still overflow a scale
        # to inf or underflow it to 0.0, and a zero scale releases values
        # with no noise at all.
        _validate_derived_finite_positive(
            "epsilon_threshold + epsilon_query + epsilon_release",
            epsilon_threshold + epsilon_query + epsilon_release,
        )
        # eps_1: threshold noise scale
        lambda_rho = _validate_derived_finite_positive("threshold noise scale", self.gamma / epsilon_threshold)
        # eps_2: query noise scale
        lambda_nu = _validate_derived_finite_positive("query noise scale", self.gamma * 2.0 * n_upload / epsilon_query)
        noise_scale = _validate_derived_finite_positive(
            "release noise scale", self.gamma * 2.0 * n_upload / epsilon_release
        )
        threshold = self.tau + np.random.laplace(scale=lambda_rho)
        self.logger.info(
            "total params: %s, epsilon: %s, "
            "threshold epsilon: %s, query epsilon: %s, release epsilon: %s, "
            "threshold tau: %s + f(eps_1) = %s, "
            "clip gamma: %s",
            total_params,
            self.epsilon,
            epsilon_threshold,
            epsilon_query,
            epsilon_release,
            self.tau,
            threshold,
            self.gamma,
        )

        accepted_masks = [np.zeros(value.size, dtype=np.bool_) for _, value, _ in param_items]
        accepted_counts = [0] * len(param_items)
        total_accepted = 0
        acceptance_passes = 0

        while total_accepted < n_upload:
            acceptance_passes += 1
            accepted_before_pass = total_accepted

            for idx, (_, value, _) in enumerate(param_items):
                flat_value = value.reshape(-1)
                accepted_mask = accepted_masks[idx]

                for start in range(0, flat_value.size, _SVT_CHUNK_SIZE):
                    end = min(start + _SVT_CHUNK_SIZE, flat_value.size)
                    mask_chunk = accepted_mask[start:end]
                    remaining_chunk = ~mask_chunk
                    if not np.any(remaining_chunk):
                        continue

                    candidate_values = (
                        flat_value[start:end][remaining_chunk].astype(np.float64, copy=False) / total_steps
                    )
                    noisy_response = np.abs(np.clip(candidate_values, a_min=-self.gamma, a_max=self.gamma))
                    noisy_response += np.random.laplace(scale=lambda_nu, size=candidate_values.size)
                    above_threshold = noisy_response >= threshold
                    if not np.any(above_threshold):
                        continue

                    accepted_idx = np.flatnonzero(remaining_chunk)[above_threshold]
                    mask_chunk[accepted_idx] = True
                    n_new = int(accepted_idx.size)
                    accepted_counts[idx] += n_new
                    total_accepted += n_new

            self.log_debug(
                fl_ctx,
                "SVT acceptance pass {}: +{} responses (total {}/{})".format(
                    acceptance_passes,
                    total_accepted - accepted_before_pass,
                    total_accepted,
                    n_upload,
                ),
            )

        self.log_info(
            fl_ctx,
            "SVT acceptance completed in {} passes to reach {}/{} accepted responses.".format(
                acceptance_passes, total_accepted, n_upload
            ),
        )

        selected_counts = _sample_partition_counts(accepted_counts, n_upload, self.replace)

        noise_max = 0.0
        noise_medians = []
        dp_w = {}

        for idx, (name, value, is_scalar) in enumerate(param_items):
            flat_value = value.reshape(-1)
            accepted_mask = accepted_masks[idx]
            remaining_accepted = accepted_counts[idx]
            remaining_selected = selected_counts[idx]

            if is_scalar:
                dp_w[name] = value
                output_flat = None
            else:
                dp_w[name] = np.zeros(value.shape, dtype=value.dtype)
                output_flat = dp_w[name].reshape(-1)

            for start in range(0, flat_value.size, _SVT_CHUNK_SIZE):
                end = min(start + _SVT_CHUNK_SIZE, flat_value.size)
                mask_chunk = accepted_mask[start:end]
                chunk_accepted = int(np.sum(mask_chunk))

                if end == flat_value.size:
                    chunk_selected = remaining_selected
                elif remaining_selected == 0 or chunk_accepted == 0:
                    chunk_selected = 0
                elif self.replace:
                    chunk_selected = int(
                        np.random.binomial(
                            remaining_selected,
                            float(chunk_accepted) / float(remaining_accepted),
                        )
                    )
                else:
                    chunk_selected = int(
                        np.random.hypergeometric(
                            ngood=chunk_accepted,
                            nbad=remaining_accepted - chunk_accepted,
                            nsample=remaining_selected,
                        )
                    )

                if is_scalar:
                    remaining_accepted -= chunk_accepted
                    remaining_selected -= chunk_selected
                    continue
                elif chunk_selected > 0:
                    accepted_idx = np.flatnonzero(mask_chunk)
                    selected_idx = np.random.choice(accepted_idx, size=chunk_selected, replace=self.replace)
                    noise = np.random.laplace(scale=noise_scale, size=chunk_selected)
                    noise_max = max(noise_max, float(np.max(np.abs(noise))))
                    noise_medians.append(np.median(np.abs(noise)))

                    chunk = flat_value[start:end]
                    selected_values = chunk[selected_idx].astype(np.float64, copy=False) / total_steps
                    selected_values = np.clip(selected_values, a_min=-self.gamma, a_max=self.gamma)
                    selected_values = (selected_values + noise) * total_steps
                    output_flat[start:end][selected_idx] = selected_values

                remaining_accepted -= chunk_accepted
                remaining_selected -= chunk_selected

        median_noise = float(np.median(noise_medians)) if noise_medians else 0.0
        self.log_info(fl_ctx, "noise max: {}, median approx {}".format(noise_max, median_noise))

        dxo.data = _restore_tensor_parameters(model_diff, dp_w)
        self._record_privacy_accounting(
            dxo,
            shareable,
            has_scalar_passthrough,
            n_upload,
            acceptance_passes,
            epsilon_threshold,
            epsilon_query,
            epsilon_release,
            fl_ctx,
        )
        return dxo
