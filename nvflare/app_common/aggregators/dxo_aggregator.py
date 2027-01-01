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

from contextlib import ExitStack
from threading import Lock
from typing import Any, Dict, Optional, Set

from nvflare.apis.dxo import DXO, DataKind, MetaKey
from nvflare.apis.fl_component import FLComponent
from nvflare.apis.fl_context import FLContext
from nvflare.app_common.aggregators.weighted_aggregation_helper import (
    AggregationStatsKey,
    AggregationValidationError,
    WeightedAggregationHelper,
    validate_aggregation_weight,
)
from nvflare.app_common.app_constant import AppConstants
from nvflare.fuel.utils.log_utils import get_module_logger


class DXOAggregator(FLComponent):
    def __init__(
        self,
        exclude_vars: Optional[str] = None,
        aggregation_weights: Optional[Dict[str, Any]] = None,
        expected_data_kind: DataKind = DataKind.WEIGHT_DIFF,
        name_postfix: str = "",
        weigh_by_local_iter: bool = True,
    ):
        """Perform accumulated weighted aggregation for one kind of corresponding DXO from contributors.

        Args:
            exclude_vars (str, optional): Regex to match excluded vars during aggregation. Defaults to None.
            aggregation_weights (Dict[str, Any], optional): Aggregation weight for each contributor.
                                Defaults to None.
            expected_data_kind (DataKind): Expected DataKind for this DXO.
            name_postfix: optional postfix to give to class name and show in logger output.
            weigh_by_local_iter (bool, optional): Whether to weight the contributions by the number of iterations
                performed in local training in the current round. Defaults to `True`.
                Setting it to `False` can be useful in applications such as homomorphic encryption to reduce
                the number of computations on encrypted ciphertext.
                The aggregated sum will still be divided by the provided weights and `aggregation_weights` for the
                resulting weighted sum to be valid.
        """
        super().__init__()
        self.expected_data_kind = expected_data_kind
        self.aggregation_weights = aggregation_weights or {}
        self.logger.debug(f"aggregation weights control: {aggregation_weights}")

        self.aggregation_helper = WeightedAggregationHelper(
            exclude_vars=exclude_vars,
            weigh_by_local_iter=weigh_by_local_iter,
            widen_fp16_params=expected_data_kind in (DataKind.WEIGHTS, DataKind.WEIGHT_DIFF),
        )

        self.warning_count = {}
        self.warning_limit = 10
        self.processed_algorithm = None
        self.last_aggregation_stats = None
        self._zero_weight_contributors: Set[str] = set()
        self._lock = Lock()

        if name_postfix:
            self._name += name_postfix
            self.logger = get_module_logger(self.__module__, f"{self.__class__.__qualname__}{name_postfix}")

    def reset_aggregation_helper(self):
        with self._lock:
            if self.aggregation_helper:
                self.aggregation_helper.reset_stats()
            self._zero_weight_contributors.clear()

    def _is_eligible(
        self, notifications: ExitStack, dxo: DXO, contributor_name, contribution_round, fl_ctx: FLContext
    ) -> bool:
        if not isinstance(dxo, DXO):
            notifications.callback(self.log_error, fl_ctx, f"Expected DXO but got {type(dxo)}")
            return False

        if dxo.data_kind not in (DataKind.WEIGHT_DIFF, DataKind.WEIGHTS, DataKind.METRICS):
            notifications.callback(self.log_error, fl_ctx, "cannot handle data kind {}".format(dxo.data_kind))
            return False

        if dxo.data_kind != self.expected_data_kind:
            notifications.callback(
                self.log_error, fl_ctx, "expected {} but got {}".format(self.expected_data_kind, dxo.data_kind)
            )
            return False

        processed_algorithm = dxo.get_meta_prop(MetaKey.PROCESSED_ALGORITHM)
        if (
            processed_algorithm is not None
            and self.processed_algorithm is not None
            and self.processed_algorithm != processed_algorithm
        ):
            notifications.callback(
                self.log_error,
                fl_ctx,
                f"Only supports aggregation of data processed with the same algorithm ({self.processed_algorithm}) "
                f"but got algorithm: {processed_algorithm}",
            )
            return False

        current_round = fl_ctx.get_prop(AppConstants.CURRENT_ROUND)
        if contribution_round != current_round:
            notifications.callback(
                self.log_warning,
                fl_ctx,
                f"discarding DXO from {contributor_name} at round: "
                f"{contribution_round}. Current round is: {current_round}",
            )
            return False
        self.log_debug(fl_ctx, f"current_round: {current_round}")

        data = dxo.data
        if data is None:
            notifications.callback(self.log_error, fl_ctx, "no data to aggregate")
            return False

        if contributor_name in self._zero_weight_contributors:
            notifications.callback(
                self.log_warning,
                fl_ctx,
                f"discarding DXO from {contributor_name} at round: "
                f"{contribution_round} as {current_round} accepted already",
            )
            return False

        for item in self.aggregation_helper.get_history():
            if contributor_name == item["contributor_name"]:
                prev_round = item["round"]
                notifications.callback(
                    self.log_warning,
                    fl_ctx,
                    f"discarding DXO from {contributor_name} at round: "
                    f"{contribution_round} as {prev_round} accepted already",
                )
                return False

        return True

    def can_accept(self, dxo: DXO, contributor_name, contribution_round, fl_ctx: FLContext) -> bool:
        """Check eligibility, weights, and exposed shapes without loading lazy tensors."""
        with ExitStack() as notifications, ExitStack() as stack:
            return (
                self._preflight_accept(stack, notifications, dxo, contributor_name, contribution_round, fl_ctx)
                is not None
            )

    def accept(self, dxo: DXO, contributor_name, contribution_round, fl_ctx: FLContext) -> bool:
        """Accumulate a valid DXO and return whether it was accepted."""
        with ExitStack() as notifications, ExitStack() as stack:
            weight = self._preflight_accept(stack, notifications, dxo, contributor_name, contribution_round, fl_ctx)
            if weight is None:
                return False
            commit = self._stage_accept(stack, notifications, dxo, weight, contributor_name, contribution_round, fl_ctx)
            if commit is None:
                return False
            commit()
            return True

    def _preflight_accept(
        self,
        stack: ExitStack,
        notifications: ExitStack,
        dxo: DXO,
        contributor_name,
        contribution_round,
        fl_ctx: FLContext,
    ) -> Optional[float]:
        """Hold the DXO lock and check metadata before any collection member is staged."""
        stack.enter_context(self._lock)
        if not self._is_eligible(notifications, dxo, contributor_name, contribution_round, fl_ctx):
            return None

        n_iter = dxo.get_meta_prop(MetaKey.NUM_STEPS_CURRENT_ROUND)
        aggregation_weight = self.aggregation_weights.get(contributor_name)
        try:
            steps = 1.0 if n_iter is None else validate_aggregation_weight(n_iter, "Step count", allow_zero=True)
            site_weight = (
                1.0
                if aggregation_weight is None
                else validate_aggregation_weight(aggregation_weight, "Configured aggregation weight", allow_zero=True)
            )
            weight = steps * site_weight
            if weight == 0 and steps > 0 and site_weight > 0:
                raise AggregationValidationError("Effective aggregation weight underflowed to zero")
            weight = validate_aggregation_weight(weight, "Effective aggregation weight", allow_zero=True)
            self.aggregation_helper.validate_shapes(dxo.data, contributor_name, contribution_round)
        except AggregationValidationError as e:
            notifications.callback(
                self.log_warning, fl_ctx, f"Discarding DXO from {contributor_name} at round {contribution_round}: {e}"
            )
            return None
        return weight

    def _stage_accept(
        self,
        stack: ExitStack,
        notifications: ExitStack,
        dxo: DXO,
        weight: float,
        contributor_name,
        contribution_round,
        fl_ctx: FLContext,
    ):
        """Prepare candidate totals while holding the DXO and helper locks through commit."""
        try:
            commit_update = stack.enter_context(
                self.aggregation_helper.prepare_add(
                    dxo.data, weight, contributor_name, contribution_round, allow_zero=True
                )
            )
        except AggregationValidationError as e:
            notifications.callback(
                self.log_warning, fl_ctx, f"Discarding DXO from {contributor_name} at round {contribution_round}: {e}"
            )
            return None

        processed_algorithm = dxo.get_meta_prop(MetaKey.PROCESSED_ALGORITHM)

        def commit():
            if dxo.get_meta_prop(MetaKey.NUM_STEPS_CURRENT_ROUND) is None:
                self._warn_default(notifications, fl_ctx, contributor_name, "NUM_STEPS_CURRENT_ROUND")
            if self.aggregation_weights.get(contributor_name) is None:
                self._warn_default(notifications, fl_ctx, contributor_name, "Aggregation weight")
            commit_update()
            if weight == 0:
                self._zero_weight_contributors.add(contributor_name)
            if processed_algorithm is not None:
                self.processed_algorithm = processed_algorithm
            self.log_debug(fl_ctx, "End accept")

        return commit

    def _warn_default(self, notifications: ExitStack, fl_ctx: FLContext, contributor_name, name):
        count = self.warning_count.get(contributor_name, 0)
        if count < self.warning_limit:
            notifications.callback(
                self.log_warning, fl_ctx, f"{name} missing for {contributor_name}. Using the default of 1.0."
            )
            self.warning_count[contributor_name] = count + 1

    def aggregate(self, fl_ctx: FLContext) -> DXO:
        """Called when workflow determines to generate DXO to send back to contributors
        Args:
            fl_ctx (FLContext): context provided by workflow
        Returns:
            DXO: the weighted mean of accepted DXOs from contributors
        """

        with self._lock:
            return self._aggregate(fl_ctx)

    def _aggregate(self, fl_ctx: FLContext) -> DXO:
        self.log_debug(fl_ctx, f"Start aggregation with weights {self.aggregation_weights}")
        current_round = fl_ctx.get_prop(AppConstants.CURRENT_ROUND)
        self.log_info(fl_ctx, f"aggregating {self.aggregation_helper.get_len()} update(s) at round {current_round}")
        self.log_debug(fl_ctx, f"complete history {self.aggregation_helper.get_len()}")
        has_zero_weight_contributors = bool(self._zero_weight_contributors)
        accepted_nonzero = self.aggregation_helper.get_len() > 0
        aggregated_dict = self.aggregation_helper.get_result()
        self._zero_weight_contributors.clear()
        # get_result() snapshots the stats atomically with its reset (under the helper lock), so a
        # concurrent accept() cannot be included in the model but omitted from the stats; reading
        # the stats separately before get_result() would leave exactly that race window.
        stats = dict(self.aggregation_helper.last_aggregation_stats or {})
        stats[AggregationStatsKey.ROUND] = current_round
        self.last_aggregation_stats = stats
        self.log_debug(fl_ctx, "End aggregation")

        dxo = DXO(data_kind=self.expected_data_kind, data=aggregated_dict)
        if self.processed_algorithm is not None:
            dxo.set_meta_prop(MetaKey.PROCESSED_ALGORITHM, self.processed_algorithm)
            self.processed_algorithm = None
        if has_zero_weight_contributors and not accepted_nonzero:
            dxo.set_meta_prop(AppConstants.ALL_ZERO_STEPS, True)

        return dxo
