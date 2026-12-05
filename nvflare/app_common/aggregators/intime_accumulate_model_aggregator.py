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

from threading import Lock
from typing import Any, Dict, Union

from nvflare.apis.dxo import DXO, DataKind, MetaKey, from_shareable
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import ReservedKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.abstract.aggregator import Aggregator
from nvflare.app_common.aggregators.dxo_aggregator import DXOAggregator, _AcceptStatus
from nvflare.app_common.aggregators.weighted_aggregation_helper import AggregationStatsKey, is_zero_step_count
from nvflare.app_common.app_constant import AlgorithmConstants, AppConstants


def _is_nested_aggregation_weights(aggregation_weights):
    if not aggregation_weights:
        return False
    if not isinstance(aggregation_weights, dict):
        return False
    first_value = next(iter(aggregation_weights.items()))[1]
    if not isinstance(first_value, dict):
        return False
    return True


def _get_missing_keys(ref_dict: dict, dict_to_check: dict):
    result = []
    for k in ref_dict:
        if k not in dict_to_check:
            result.append(k)
    return result


class InTimeAccumulateWeightedAggregator(Aggregator):
    def __init__(
        self,
        exclude_vars: Union[str, Dict[str, str], None] = None,
        aggregation_weights: Union[Dict[str, Any], Dict[str, Dict[str, Any]], None] = None,
        expected_data_kind: Union[DataKind, Dict[str, DataKind]] = DataKind.WEIGHT_DIFF,
        weigh_by_local_iter: bool = True,
    ):
        """Perform accumulated weighted aggregation.

        This is often used as the default aggregation method and can be used for FedAvg. It parses the shareable and
        aggregates the contained DXO(s).

        Args:
            exclude_vars (Union[str, Dict[str, str]], optional):
                Regular expression string to match excluded vars during aggregation. Defaults to None.
                Can be one string or a dict of {dxo_name: regex strings} corresponding to each aggregated DXO
                when processing a DXO of `DataKind.COLLECTION`.
            aggregation_weights (Union[Dict[str, Any], Dict[str, Dict[str, Any]]], optional):
                Aggregation weight for each contributor. Defaults to None.
                Can be one dict of {contrib_name: aggr_weight} or a dict of dicts corresponding to each aggregated DXO
                when processing a DXO of `DataKind.COLLECTION`.
            expected_data_kind (Union[DataKind, Dict[str, DataKind]]):
                DataKind for DXO. Defaults to DataKind.WEIGHT_DIFF
                Can be one DataKind or a dict of {dxo_name: DataKind} corresponding to each aggregated DXO
                when processing a DXO of `DataKind.COLLECTION`. Only the keys in this dict will be processed.
            weigh_by_local_iter (bool, optional): Whether to weight the contributions by the number of iterations
                performed in local training in the current round. Defaults to `True`.
                Setting it to `False` can be useful in applications such as homomorphic encryption to reduce
                the number of computations on encrypted ciphertext.
                The aggregated sum will still be divided by the provided weights and `aggregation_weights` for the
                resulting weighted sum to be valid.
        """
        super().__init__()
        self.logger.debug(f"exclude vars: {exclude_vars}")
        self.logger.debug(f"aggregation weights control: {aggregation_weights}")
        self.logger.debug(f"expected data kind: {expected_data_kind}")

        self._single_dxo_key = ""
        self._weigh_by_local_iter = weigh_by_local_iter
        self._lock = Lock()
        self._zero_step_skipped = False
        self._rejected_nonzero = False

        self.aggregation_weights = aggregation_weights
        self.exclude_vars = exclude_vars
        self.expected_data_kind = expected_data_kind

    def reset(self, fl_ctx: FLContext):
        with self._lock:
            self._zero_step_skipped = False
            self._rejected_nonzero = False

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        # _initialize() can not be called from the constructor. Because it changes the data, even the data format
        # of the aggregation_weights and exclude_vars parameters. Inspect could not figure out the passed in
        # parameters when re-construct the object creation configuration.
        if event_type == EventType.START_RUN:
            self._initialize(self.aggregation_weights, self.exclude_vars, self.expected_data_kind)

    def _initialize(self, aggregation_weights, exclude_vars, expected_data_kind):
        # Check expected data kind
        if isinstance(expected_data_kind, dict):
            for k, v in expected_data_kind.items():
                if v not in [DataKind.WEIGHT_DIFF, DataKind.WEIGHTS, DataKind.METRICS]:
                    raise ValueError(
                        f"expected_data_kind[{k}] = {v} is not {DataKind.WEIGHT_DIFF} or {DataKind.WEIGHTS} or {DataKind.METRICS}"
                    )
            self.expected_data_kind = expected_data_kind
        else:
            if expected_data_kind not in [DataKind.WEIGHT_DIFF, DataKind.WEIGHTS, DataKind.METRICS]:
                raise ValueError(
                    f"expected_data_kind = {expected_data_kind} is not {DataKind.WEIGHT_DIFF} or {DataKind.WEIGHTS} or {DataKind.METRICS}"
                )
            self.expected_data_kind = {self._single_dxo_key: expected_data_kind}
        # Check exclude_vars
        if exclude_vars:
            if not isinstance(exclude_vars, dict) and not isinstance(exclude_vars, str):
                raise ValueError(
                    f"exclude_vars = {exclude_vars} should be a regex string but got {type(exclude_vars)}."
                )
            if isinstance(exclude_vars, dict):
                missing_keys = _get_missing_keys(expected_data_kind, exclude_vars)
                if len(missing_keys) != 0:
                    raise ValueError(
                        "A dict exclude_vars should specify exclude_vars for every key in expected_data_kind. "
                        f"But missed these keys: {missing_keys}"
                    )
        exclude_vars_dict = dict()
        for k in self.expected_data_kind.keys():
            if isinstance(exclude_vars, dict):
                if k in exclude_vars:
                    if not isinstance(exclude_vars[k], str):
                        raise ValueError(
                            f"exclude_vars[{k}] = {exclude_vars[k]} should be a regex string but got {type(exclude_vars[k])}."
                        )
                    exclude_vars_dict[k] = exclude_vars[k]
            else:
                # assume same exclude vars for each entry of DXO collection.
                exclude_vars_dict[k] = exclude_vars
        if self._single_dxo_key in self.expected_data_kind:
            exclude_vars_dict[self._single_dxo_key] = exclude_vars
        self.exclude_vars = exclude_vars_dict
        # Check aggregation weights
        if _is_nested_aggregation_weights(aggregation_weights):
            missing_keys = _get_missing_keys(expected_data_kind, aggregation_weights)
            if len(missing_keys) != 0:
                raise ValueError(
                    "A dict of dict aggregation_weights should specify aggregation_weights "
                    f"for every key in expected_data_kind. But missed these keys: {missing_keys}"
                )
        aggregation_weights = aggregation_weights or {}
        aggregation_weights_dict = dict()
        for k in self.expected_data_kind.keys():
            if k in aggregation_weights:
                aggregation_weights_dict[k] = aggregation_weights[k]
            else:
                # assume same aggregation weights for each entry of DXO collection.
                aggregation_weights_dict[k] = aggregation_weights
        self.aggregation_weights = aggregation_weights_dict
        # Set up DXO aggregators
        self.dxo_aggregators = dict()
        for k in self.expected_data_kind.keys():
            self.dxo_aggregators.update(
                {
                    k: DXOAggregator(
                        exclude_vars=self.exclude_vars[k],
                        aggregation_weights=self.aggregation_weights[k],
                        expected_data_kind=self.expected_data_kind[k],
                        name_postfix=k,
                        weigh_by_local_iter=self._weigh_by_local_iter,
                    )
                }
            )

    def accept(self, shareable: Shareable, fl_ctx: FLContext) -> bool:
        """Store shareable and update aggregator's internal state

        Args:
            shareable: information from contributor
            fl_ctx: context provided by workflow

        Returns:
            Whether this shareable is accepted. Collection eligibility and exposed shapes are
            checked for all present expected DXOs before any member is accumulated.
        """
        is_unknown_task = bool(fl_ctx.get_prop(AppConstants.IS_UNKNOWN_TASK, False))
        try:
            dxo = from_shareable(shareable)
        except Exception:
            self.log_exception(fl_ctx, "shareable data is not a valid DXO")
            if not is_unknown_task:
                with self._lock:
                    self._rejected_nonzero = True
            return False

        if dxo.data_kind not in (DataKind.WEIGHT_DIFF, DataKind.WEIGHTS, DataKind.METRICS, DataKind.COLLECTION):
            self.log_error(
                fl_ctx,
                f"cannot handle data kind {dxo.data_kind}, "
                f"expecting DataKind.WEIGHT_DIFF, DataKind.WEIGHTS, or DataKind.COLLECTION.",
            )
            if not is_unknown_task:
                with self._lock:
                    self._rejected_nonzero = True
            return False

        contributor_name = shareable.get_peer_prop(key=ReservedKey.IDENTITY_NAME, default="?")
        contribution_round = shareable.get_cookie(AppConstants.CONTRIBUTION_ROUND)

        rc = shareable.get_return_code()
        if rc and rc != ReturnCode.OK:
            self.log_warning(fl_ctx, f"Contributor {contributor_name} returned rc: {rc}. Disregarding contribution.")
            if not is_unknown_task:
                with self._lock:
                    self._rejected_nonzero = True
            return False

        # Preserve partial collections: only present expected keys are considered.
        # A present non-DXO value stays in dxos so preflight rejects the whole collection atomically.
        dxos = {}
        for key in self.expected_data_kind.keys():
            if key == self._single_dxo_key:  # expecting a single DXO
                sub_dxo = dxo
            else:  # expecting a collection of DXOs
                if not isinstance(dxo.data, dict) or key not in dxo.data:
                    self.log_warning(fl_ctx, f"Collection does not contain DXO for key {key}.")
                    continue
                sub_dxo = dxo.data[key]
            if not isinstance(sub_dxo, DXO):
                self.log_warning(fl_ctx, f"Collection does not contain DXO for key {key} but {type(sub_dxo)}.")
            dxos[key] = sub_dxo

        if not dxos:
            self.log_warning(fl_ctx, f"Did not accept any DXOs from {contributor_name} in round {contribution_round}!")
            if not is_unknown_task:
                with self._lock:
                    self._rejected_nonzero = True
            return False

        model_dxo = dxos.get(AppConstants.MODEL_WEIGHTS)
        ctrl_dxo = dxos.get(AlgorithmConstants.SCAFFOLD_CTRL_DIFF)
        if isinstance(model_dxo, DXO) and isinstance(ctrl_dxo, DXO):
            model_steps = model_dxo.get_meta_prop(MetaKey.NUM_STEPS_CURRENT_ROUND)
            if is_zero_step_count(model_steps) and ctrl_dxo.get_meta_prop(MetaKey.NUM_STEPS_CURRENT_ROUND) is None:
                dxos[AlgorithmConstants.SCAFFOLD_CTRL_DIFF] = DXO(
                    data_kind=ctrl_dxo.data_kind,
                    data=ctrl_dxo.data,
                    meta={**(ctrl_dxo.meta or {}), MetaKey.NUM_STEPS_CURRENT_ROUND: model_steps},
                )

        # Keep the collection preflight and accumulation atomic with respect to other accepts and aggregation.
        with self._lock:
            has_zero_steps = False
            has_rejected = False
            ok_keys = []
            for key, sub_dxo in dxos.items():
                status = self.dxo_aggregators[key]._check_accept(sub_dxo, contributor_name, contribution_round, fl_ctx)
                if status == _AcceptStatus.REJECTED:
                    has_rejected = True
                elif status == _AcceptStatus.ZERO_STEPS:
                    has_zero_steps = True
                else:
                    ok_keys.append(key)
            if has_rejected:
                if not is_unknown_task:
                    self._rejected_nonzero = True
                    if has_zero_steps:
                        self._zero_step_skipped = True
                return False
            if has_zero_steps and not is_unknown_task:
                self._zero_step_skipped = True
            if not ok_keys:
                return False
            for key in ok_keys:
                sub_dxo = dxos[key]
                try:
                    accepted = self.dxo_aggregators[key].accept(sub_dxo, contributor_name, contribution_round, fl_ctx)
                except Exception:
                    if not is_unknown_task:
                        self._rejected_nonzero = True
                    raise
                if not accepted:
                    if not is_unknown_task:
                        self._rejected_nonzero = True
                    return False
            return True

    def aggregate(self, fl_ctx: FLContext) -> Shareable:
        """Called when workflow determines to generate shareable to send back to contributors

        Args:
            fl_ctx (FLContext): context provided by workflow

        Returns:
            Shareable: the weighted mean of accepted shareables from contributors
        """

        with self._lock:
            return self._aggregate(fl_ctx)

    def _aggregate(self, fl_ctx: FLContext) -> Shareable:
        try:
            self.log_debug(fl_ctx, "Start aggregation")
            total_accepted = sum(
                self.dxo_aggregators[key].aggregation_helper.get_len() for key in self.expected_data_kind
            )
            all_zero_steps = False
            if total_accepted == 0 and self._zero_step_skipped:
                if self._rejected_nonzero or fl_ctx.get_prop(AppConstants.NUM_REJECTED_RESULTS, 0):
                    raise RuntimeError("no accepted contributions to aggregate")
                self.log_warning(fl_ctx, "All results reported 0 steps, keeping the global model.")
                all_zero_steps = True

            result_dxo_dict = dict()
            # Aggregate the expected DXO(s)
            for key in self.expected_data_kind.keys():
                aggregated_dxo = self.dxo_aggregators[key].aggregate(fl_ctx)
                if key == self._single_dxo_key:  # return single DXO with aggregation results
                    self._publish_aggregation_stats(fl_ctx)
                    shareable = aggregated_dxo.to_shareable()
                    if all_zero_steps:
                        shareable.set_header(AppConstants.ALL_ZERO_STEPS, True)
                    return shareable
                self.log_info(fl_ctx, f"Aggregated contributions matching key '{key}'.")
                result_dxo_dict.update({key: aggregated_dxo})
            # return collection of DXOs with aggregation results
            self._publish_aggregation_stats(fl_ctx)
            collection_dxo = DXO(data_kind=DataKind.COLLECTION, data=result_dxo_dict)
            shareable = collection_dxo.to_shareable()
            if all_zero_steps:
                shareable.set_header(AppConstants.ALL_ZERO_STEPS, True)
            return shareable
        finally:
            self._zero_step_skipped = False
            self._rejected_nonzero = False

    def _publish_aggregation_stats(self, fl_ctx: FLContext):
        """Combine the per-DXO aggregation stats of this round and post them to the FLContext.

        The stats are picked up by components (e.g. JobStatsReporter) handling the AFTER_AGGREGATION event,
        which the workflow fires with this same FLContext right after aggregate() returns.
        """
        combined = None
        for key, dxo_aggregator in self.dxo_aggregators.items():
            stats = dxo_aggregator.last_aggregation_stats
            if not stats:
                continue
            if combined is None:
                combined = dict(stats)
            else:
                # Multiple DXOs in a collection: key stats add up; contributors are the union.
                for count_key in (
                    AggregationStatsKey.KEYS_AGGREGATED,
                    AggregationStatsKey.KEYS_SEEN,
                    AggregationStatsKey.FULLY_MATCHED_KEYS,
                    AggregationStatsKey.PARTIALLY_MATCHED_KEYS,
                    AggregationStatsKey.SKIPPED_KEYS,
                ):
                    combined[count_key] += stats[count_key]
                contributors = set(combined[AggregationStatsKey.CONTRIBUTORS])
                contributors.update(stats[AggregationStatsKey.CONTRIBUTORS])
                combined[AggregationStatsKey.CONTRIBUTORS] = sorted(contributors)
                # A collection may contain disjoint contributor sets (for example, one
                # client supplying weights and another supplying metrics). Report the
                # number of distinct accepted clients represented by the collection.
                combined[AggregationStatsKey.ACCEPTED_CONTRIBUTIONS] = len(contributors)
        if combined:
            fl_ctx.set_prop(AppConstants.AGGREGATION_STATS, combined, private=True, sticky=False)
