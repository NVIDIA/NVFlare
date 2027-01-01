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

"""PyTorch components for FedCE contribution-aware aggregation."""

import copy
import json
import math
from typing import Dict, List, Optional, Sequence

import torch

from nvflare.app_common.abstract.fl_model import FLModel, ParamsType
from nvflare.app_common.aggregators.model_aggregator import ModelAggregator
from nvflare.app_common.aggregators.weighted_aggregation_helper import (
    WeightedAggregationHelper,
    filter_aggregatable_metrics,
    record_non_finite_metrics,
    set_non_finite_metric_keys,
)
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.workflows.base_fedavg import (
    _get_num_steps_weight,
    _is_zero_step_result,
    _make_unchanged_model_result,
    _release_params,
    accumulate_fedavg_result,
    make_fedavg_metrics_aggregation_info,
)


class FedCEConstants:
    """Metadata keys shared by the FedCE server and client training script."""

    MINUS_MODEL_SCORE = "fedce_minus_val"
    CONTRIBUTION_WEIGHTS = "fedce_coef"
    AGGREGATION_WEIGHTS = "fedce_aggregation_weights"


def _get_unseen_client_weight(weights: Dict[str, float]) -> float:
    return 1.0 / (len(weights) + 1) if weights else 0.0


class PTFedCEHelper:
    """Client-side utilities for the FedCE-specific training contract."""

    @staticmethod
    def get_contribution_weight(global_model: FLModel, client_name: str, default: Optional[float] = None) -> float:
        """Read a stored contribution estimate, falling back to a default or a uniform prior.

        Only report this as a new estimate when ``0 < get_aggregation_weight(...) < 1``.
        A skipped round can retain an earlier estimate.
        """
        weights = (global_model.meta or {}).get(FedCEConstants.CONTRIBUTION_WEIGHTS, {})
        if client_name in weights:
            return float(weights[client_name])
        if default is not None:
            return float(default)
        return _get_unseen_client_weight(weights)

    @staticmethod
    def get_aggregation_weight(global_model: FLModel, client_name: str) -> float:
        """Return the client's share of the preceding update, or zero if it did not contribute.

        Older FedCE models only contain the estimate, which was also the applied weight.
        Skip minus-model validation for a zero share or a sole contributor (share one).
        """
        meta = global_model.meta or {}
        # FedAvg keeps the global model, including its old metadata, after an all-zero-step round.
        last_round = meta.get(AppConstants.CURRENT_ROUND)
        current_round = global_model.current_round
        if last_round is not None and current_round is not None and last_round < current_round - 1:
            return 0.0
        weights = meta.get(FedCEConstants.AGGREGATION_WEIGHTS)
        if weights is None:
            return PTFedCEHelper.get_contribution_weight(global_model, client_name, default=0.0)
        return float(weights.get(client_name, 0.0))

    @staticmethod
    def make_minus_model(global_model, previous_local_state: Dict, contribution_weight: float):
        """Construct the FedCE leave-one-out model for local validation.

        ``previous_local_state`` is the client's trained model state from the
        preceding round. Pass its actual aggregation weight as ``contribution_weight``.
        Non-floating buffers are copied from the global model.
        """
        if not 0.0 <= contribution_weight < 1.0:
            raise ValueError(f"contribution_weight must be in [0, 1), got {contribution_weight}")
        minus_model = copy.deepcopy(global_model)
        denominator = 1.0 - contribution_weight
        global_state = global_model.state_dict()
        minus_state = minus_model.state_dict()
        for name, global_value in global_state.items():
            if name not in previous_local_state:
                continue
            if not (global_value.is_floating_point() or global_value.is_complex()):
                minus_state[name].copy_(global_value)
                continue
            previous_value = torch.as_tensor(
                previous_local_state[name],
                device=global_value.device,
                dtype=global_value.dtype,
            )
            minus_state[name].copy_((global_value - contribution_weight * previous_value) / denominator)
        return minus_model

    @staticmethod
    def set_minus_model_score(result: FLModel, score: Optional[float]) -> FLModel:
        """Attach a score where larger values mean greater contribution.

        Pass ``None`` if no validation score is available. The server then assigns
        this client a uniform share of the validation signal.
        """
        result.meta[FedCEConstants.MINUS_MODEL_SCORE] = None if score is None else float(score)
        return result


def _normalize(values: Sequence[Optional[float]], epsilon: float) -> List[float]:
    if not values:
        raise ValueError("cannot normalize an empty value list")
    if any(value is not None and not math.isfinite(float(value)) for value in values):
        raise ValueError(f"FedCE contribution values must be finite, got {values}")
    clipped = [max(float(value), epsilon) if value is not None else None for value in values]
    if None in clipped:
        # The mean gives each missing score 1/N of the signal and preserves the observed ratios.
        observed = [value for value in clipped if value is not None]
        neutral = sum(observed) / len(observed) if observed else 1.0
        clipped = [neutral if value is None else value for value in clipped]
    total = sum(clipped)
    return [value / total for value in clipped]


# Limit FP64 scoring scratch space across all clients, independent of the model size.
_SCORE_BUFFER_BYTES = 4 * 1024 * 1024


def _tensor_blocks(tensors, limit):
    """Split matching tensors into views, including when flattening would require a copy."""
    if tensors[0].numel() <= limit:
        yield tensors
        return
    dim = next(i for i, size in enumerate(tensors[0].shape) if size > 1)
    for half in zip(*(tensor.chunk(2, dim=dim) for tensor in tensors)):
        yield from _tensor_blocks(half, limit)


def _as_tensor(value):
    materialize = getattr(value, "materialize", None)
    if callable(materialize):
        value = materialize()
    return torch.as_tensor(value).detach()


class FedCEModelAggregator(ModelAggregator):
    """Aggregate client weight differences using FedCE contribution estimates.

    FedCE combines two signals: gradient-direction novelty and a client-provided
    score obtained by validating a leave-one-out ("minus") model. By default,
    contribution weights determine the aggregate. With ``estimate_only=True``,
    FedAvg weights determine the gradient consensus, model update and metrics.
    Both estimates and applied weights are returned in the global model metadata.
    Estimate-only mode rejects incompatible shapes during FedAvg accumulation
    and scores accepted updates in FP64 blocks on the server CPU. The original
    tensor precision is preserved for model transfer and aggregation.

    Client results must use ``ParamsType.DIFF`` and include
    ``FLModel.meta[FedCEConstants.MINUS_MODEL_SCORE]``. A value of ``None`` gives
    the client a uniform share of the validation signal. Gradient novelty is
    still measured from its update.

    All clients in a round must return the same parameter names and matching
    shapes. Contribution scores are computed from the configured trainable
    parameter subset, while the aggregation weights are applied to
    every returned parameter, including non-trainable buffers.

    FedCE assumes full client participation. If the participating client set
    changes, the aggregator logs a warning. In the default mode it uses a uniform
    prior for new clients and retains absent clients' last contribution estimates.
    """

    MODES = ("plus", "times")

    def __init__(
        self,
        mode: str = "plus",
        trainable_param_names: Optional[List[str]] = None,
        epsilon: float = 1e-6,
        estimate_only: bool = False,
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        if epsilon <= 0.0:
            raise ValueError(f"epsilon must be greater than 0, got {epsilon}")
        if not isinstance(estimate_only, bool):
            raise TypeError("estimate_only must be a bool")

        self.mode = mode
        self.estimate_only = estimate_only
        self.trainable_param_names = list(trainable_param_names or [])
        self.epsilon = epsilon
        self._warned_metric_keys = set()
        self._contribution_weights: Dict[str, float] = {}
        self._cosine_means: Dict[str, float] = {}
        self._cosine_counts: Dict[str, int] = {}
        self._warned_non_finite = set()
        self.reset_stats()

    def reset_stats(self):
        self._results: Dict[str, FLModel] = {}
        self._zero_step_result = None
        self._fedavg_params = None
        self._fedavg_metrics = None
        self._fedavg_non_finite = set()

    def accept_model(self, model: FLModel):
        # The FedAvg controller filters these before calling us. Match it for direct callers too.
        if self.estimate_only and _is_zero_step_result(model):
            _release_params(model)
            self._zero_step_result = _make_unchanged_model_result(model.current_round)
            return False

        client_name = (model.meta or {}).get("client_name")
        if not client_name:
            raise ValueError("FedCE client result is missing FLModel.meta['client_name']")
        if model.params_type != ParamsType.DIFF:
            raise ValueError(
                f"FedCE requires ParamsType.DIFF results, got {model.params_type} from client {client_name!r}"
            )
        if not model.params:
            raise ValueError(f"FedCE received empty parameters from client {client_name!r}")
        if FedCEConstants.MINUS_MODEL_SCORE not in model.meta:
            raise ValueError(
                f"FedCE client {client_name!r} did not return required metadata "
                f"{FedCEConstants.MINUS_MODEL_SCORE!r}"
            )
        if client_name in self._results:
            raise ValueError(f"FedCE received more than one result from client {client_name!r} in the same round")
        if self.estimate_only:
            if not self._results:
                self._fedavg_params = WeightedAggregationHelper()
                self._fedavg_metrics = WeightedAggregationHelper(aggregate_metrics=True)
            if not accumulate_fedavg_result(
                model,
                self._fedavg_params,
                self._fedavg_metrics,
                weight=_get_num_steps_weight(model),
                current_round=model.current_round,
                warning=self.warning,
                warned_metric_keys=self._warned_metric_keys,
                non_finite_metric_keys=self._fedavg_non_finite,
                warned_non_finite=self._warned_non_finite,
            ):
                return False
            if model.metrics is None:
                self._fedavg_metrics = None

        # BaseModelController copies the outgoing model metadata into the
        # returned model's ``props`` entry before invoking this aggregator.
        task_meta = model.meta.get("props", {})
        prior_weights = task_meta.get(FedCEConstants.CONTRIBUTION_WEIGHTS) if isinstance(task_meta, dict) else None
        if not self._contribution_weights and isinstance(prior_weights, dict):
            self._contribution_weights = {name: float(weight) for name, weight in prior_weights.items()}
        self._results[client_name] = model

    def aggregate_model(self) -> FLModel:
        if not self._results:
            if self._zero_step_result is not None:
                return self._zero_step_result
            raise ValueError("FedCE cannot aggregate an empty result set")

        clients = sorted(self._results)
        known_clients = set(self._contribution_weights)
        if known_clients and set(clients) != known_clients:
            self.warning(
                "FedCE detected partial participation or a changing client set. "
                f"Current clients: {clients}; clients with prior contribution weights: {sorted(known_clients)}."
            )
        cosine_updates = {}
        if self.estimate_only:
            steps = {name: _get_num_steps_weight(model) for name, model in self._results.items()}
            total = sum(steps.values())
            applied = {name: value / total for name, value in steps.items()}
            # A sole contributor has no peers against which to measure novelty.
            estimates = {}
            if len(clients) > 1:
                estimates, cosine_updates = self._estimate_contributions(clients, applied)
            metrics = self._fedavg_metrics.get_result() if self._fedavg_metrics is not None else None
            meta = {
                "nr_aggregated": len(clients),
                AppConstants.CURRENT_ROUND: next(iter(self._results.values())).current_round,
                AppConstants.METRICS_AGGREGATION_INFO: make_fedavg_metrics_aggregation_info(),
            }
            if self._fedavg_metrics is not None:
                set_non_finite_metric_keys(meta, self._fedavg_non_finite, metrics)
            result = FLModel(
                params=self._fedavg_params.get_result(),
                params_type=ParamsType.DIFF,
                metrics=metrics or None,
                meta=meta,
            )
            self._contribution_weights = estimates
        else:
            estimates, cosine_updates = self._estimate_contributions(clients, self._get_prior_weights(clients))
            result = self._aggregate_with_contributions(clients, estimates)
            self._contribution_weights.update(estimates)
            applied = estimates

        for client, (count, mean) in cosine_updates.items():
            self._cosine_counts[client] = count
            self._cosine_means[client] = mean
        result.meta[FedCEConstants.CONTRIBUTION_WEIGHTS] = dict(self._contribution_weights)
        result.meta[FedCEConstants.AGGREGATION_WEIGHTS] = dict(applied)
        current_round = self.fl_ctx.get_prop(AppConstants.CURRENT_ROUND) if self.fl_ctx else None
        result.current_round = current_round if current_round is not None else self._results[clients[0]].current_round
        record = {
            "round": result.current_round,
            FedCEConstants.CONTRIBUTION_WEIGHTS: estimates,
            FedCEConstants.AGGREGATION_WEIGHTS: applied,
        }
        self.info(f"FEDCE_AGGREGATION {json.dumps(record, sort_keys=True)}")
        return result

    def _estimate_contributions(
        self, clients: List[str], weights: Dict[str, float]
    ) -> tuple[Dict[str, float], Dict[str, tuple[int, float]]]:
        param_names = self._get_cosine_param_names(clients)
        if self.estimate_only:
            similarities = self._peer_cosines(clients, weights, param_names)
        else:
            similarities = self._fedce_cosines(clients, weights, param_names)

        cosine_scores = []
        minus_scores = []
        cosine_updates = {}
        for client, similarity in zip(clients, similarities):
            count = self._cosine_counts.get(client, 0) + 1
            previous_mean = self._cosine_means.get(client, 0.0)
            mean_similarity = previous_mean + (similarity - previous_mean) / count
            cosine_updates[client] = (count, mean_similarity)
            cosine_scores.append(max(0.0, 1.0 - mean_similarity))
            minus_scores.append(self._results[client].meta[FedCEConstants.MINUS_MODEL_SCORE])

        cosine_weights = _normalize(cosine_scores, self.epsilon)
        minus_weights = _normalize(minus_scores, self.epsilon)
        if self.mode == "plus":
            combined = [cosine + minus for cosine, minus in zip(cosine_weights, minus_weights)]
        else:
            combined = [cosine * minus for cosine, minus in zip(cosine_weights, minus_weights)]
        return dict(zip(clients, _normalize(combined, self.epsilon))), cosine_updates

    def _aggregate_with_contributions(self, clients: List[str], weights: Dict[str, float]) -> FLModel:
        params_helper = WeightedAggregationHelper()
        metrics_helper = WeightedAggregationHelper(aggregate_metrics=True)
        all_metrics = True
        non_finite_keys = set()
        current_round = None
        for client in clients:
            result = self._results[client]
            current_round = result.current_round
            weight = weights[client]
            params_helper.add(
                data=result.params,
                weight=weight,
                contributor_name=client,
                contribution_round=current_round,
            )
            if result.metrics is None:
                all_metrics = False
            elif all_metrics:
                client_non_finite = set()
                aggregatable_metrics = filter_aggregatable_metrics(result.metrics, non_finite_keys=client_non_finite)
                record_non_finite_metrics(
                    self.warning, client, client_non_finite, non_finite_keys, self._warned_non_finite
                )
                if aggregatable_metrics:
                    metrics_helper.add(
                        data=aggregatable_metrics,
                        weight=weight,
                        contributor_name=client,
                        contribution_round=current_round,
                    )

        metrics = metrics_helper.get_result() if all_metrics and metrics_helper.total else None
        meta = {"nr_aggregated": len(clients)}
        if all_metrics:
            set_non_finite_metric_keys(meta, non_finite_keys, metrics)
        return FLModel(
            params=params_helper.get_result(),
            params_type=ParamsType.DIFF,
            metrics=metrics or None,
            current_round=current_round,
            meta=meta,
        )

    def _get_cosine_param_names(self, clients: List[str]) -> List[str]:
        reference_client = clients[0]
        common = set(self._results[reference_client].params)
        for client in clients[1:]:
            client_params = set(self._results[client].params)
            if client_params != common:
                missing = sorted(common - client_params)
                unexpected = sorted(client_params - common)
                raise ValueError(
                    f"FedCE client {client!r} parameters do not match client {reference_client!r}: "
                    f"missing={missing}, unexpected={unexpected}"
                )

        param_names = sorted(common)
        reference_shapes = {
            name: self._get_param_shape(self._results[reference_client].params[name]) for name in param_names
        }
        for client in clients[1:]:
            for name in param_names:
                client_shape = self._get_param_shape(self._results[client].params[name])
                if client_shape != reference_shapes[name]:
                    raise ValueError(
                        f"FedCE client {client!r} parameter {name!r} shape does not match "
                        f"client {reference_client!r}: expected={reference_shapes[name]}, got={client_shape}"
                    )
        if self.trainable_param_names:
            common.intersection_update(self.trainable_param_names)
        if not common:
            raise ValueError("FedCE client updates have no common trainable parameters")
        return sorted(common)

    def _get_prior_weights(self, clients: List[str]) -> Dict[str, float]:
        if not self._contribution_weights:
            uniform_weight = 1.0 / len(clients)
            return dict.fromkeys(clients, uniform_weight)

        # Preserve the original FedCE prior for new clients. Only the cosine
        # direction matters here, so the prior need not sum to one.
        unseen_client_weight = _get_unseen_client_weight(self._contribution_weights)
        return {client: self._contribution_weights.get(client, unseen_client_weight) for client in clients}

    def _peer_cosines(self, clients: List[str], weights: Dict[str, float], param_names: List[str]) -> List[float]:
        """Compute estimate-only cosines without subtracting a client's own update from a rounded sum."""
        n = len(clients)
        # One row per update and prefix, plus one running suffix. Only this CPU workspace uses FP64.
        rows = 2 * n + 1
        width = max(1, _SCORE_BUFFER_BYTES // (rows * torch.float64.itemsize))
        buffer = torch.empty((rows, width), dtype=torch.float64, device="cpu")
        products = [0.0] * n
        norms_sq = [0.0] * n
        peer_norms_sq = [0.0] * n
        shares = [weights[client] for client in clients]
        for name in param_names:
            tensors = [_as_tensor(self._results[client].params[name]) for client in clients]
            for parts in _tensor_blocks(tensors, width):
                block = buffer[:, : parts[0].numel()]
                values, prefixes, suffix = block[:n], block[n : 2 * n], block[-1]
                for value, part in zip(values, parts):
                    value.view_as(part).copy_(part)

                # Each peer sum joins clients before and after i. Neither side includes i.
                prefixes[0].zero_()
                for i in range(1, n):
                    torch.add(prefixes[i - 1], values[i - 1], alpha=shares[i - 1], out=prefixes[i])
                suffix.zero_()
                for i in reversed(range(n)):
                    peers = prefixes[i].add_(suffix)
                    value = values[i]
                    products[i] += torch.dot(value, peers).item()
                    norms_sq[i] += torch.dot(value, value).item()
                    peer_norms_sq[i] += torch.dot(peers, peers).item()
                    suffix.add_(value, alpha=shares[i])

        # Normalize once across the whole trainable model, including every tensor block.
        similarities = []
        for product, norm_sq, peer_norm_sq in zip(products, norms_sq, peer_norms_sq):
            denominator = math.sqrt(norm_sq) * math.sqrt(peer_norm_sq)
            similarities.append(product / denominator if denominator else 0.0)
        return similarities

    def _fedce_cosines(self, clients: List[str], weights: Dict[str, float], param_names: List[str]):
        """Preserve the original FedCE calculation when estimates determine the aggregate."""
        consensus = self._weighted_vector(clients, weights, param_names)
        for client in clients:
            client_vector = self._flatten_params(self._results[client].params, param_names)
            without_client = consensus - weights[client] * client_vector
            if torch.linalg.vector_norm(client_vector) == 0 or torch.linalg.vector_norm(without_client) == 0:
                yield 0.0
            else:
                yield float(torch.cosine_similarity(client_vector, without_client, dim=0).item())

    def _weighted_vector(self, clients: List[str], weights: Dict[str, float], param_names: List[str]):
        result = None
        for client in clients:
            vector = self._flatten_params(self._results[client].params, param_names)
            weighted = weights[client] * vector
            result = weighted if result is None else result + weighted
        return result

    @staticmethod
    def _get_param_shape(value) -> tuple:
        return tuple(_as_tensor(value).shape)

    @staticmethod
    def _flatten_params(params: Dict, param_names: List[str]) -> torch.Tensor:
        tensors = []
        for name in param_names:
            tensors.append(_as_tensor(params[name]).reshape(-1).to(device="cpu", dtype=torch.float32))
        return torch.cat(tensors)
