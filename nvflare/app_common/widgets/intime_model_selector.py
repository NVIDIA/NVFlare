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

import math
import re

import numpy as np

from nvflare.apis.dxo import DataKind, MetaKey, from_shareable
from nvflare.apis.event_type import EventType
from nvflare.apis.fl_constant import FLContextKey, ReturnCode
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.app_common.app_constant import AppConstants
from nvflare.app_common.app_event_type import AppEventType
from nvflare.security.logging import secure_format_exception
from nvflare.widgets.widget import Widget

# Best-effort heuristic for lower-is-better metric names; not exhaustive.
# Substring hints catch compound names like "val_loss" or "error_rate"; token hints
# catch short names such as "mse" that are unsafe to match as substrings ("dice" contains "ce").
_LOWER_IS_BETTER_SUBSTRING_HINTS = ("loss", "err")
_LOWER_IS_BETTER_TOKEN_HINTS = {"bce", "ce", "cer", "mae", "mse", "nll", "perplexity", "ppl", "rmse", "wer"}
# A "neg" token marks a metric the client already negated, which is the remedy this
# module's own warning recommends ("neg_<key_metric>"). Such a name is higher-is-better
# even though it still carries the original lower-is-better hint, so exempt it before
# applying the hints. Matched as a token, not a substring, so "negative_class_loss" and
# similar genuinely lower-is-better names are still caught.
_ALREADY_NEGATED_TOKEN = "neg"


def _looks_lower_is_better(metric_name: str) -> bool:
    name = metric_name.lower()
    tokens = re.split(r"[^a-z0-9]+", name)
    if _ALREADY_NEGATED_TOKEN in tokens:
        return False
    if any(hint in name for hint in _LOWER_IS_BETTER_SUBSTRING_HINTS):
        return True
    return any(token in _LOWER_IS_BETTER_TOKEN_HINTS for token in tokens)


class IntimeModelSelector(Widget):
    def __init__(
        self,
        weigh_by_local_iter=False,
        aggregation_weights=None,
        validation_metric_name=MetaKey.INITIAL_METRICS,
        key_metric: str = "val_accuracy",
        negate_key_metric: bool = False,
        validation_clients=None,
    ):
        """Handler to determine if the model is globally best.

        Args:
            weigh_by_local_iter: Deprecated, ignored. Each validation client always has weight 1.
            aggregation_weights: Deprecated, ignored. Model aggregation weights do not affect model selection.
            validation_metric_name (str, optional): key used to save initial validation metric in the
                DXO meta properties (defaults to MetaKey.INITIAL_METRICS).
            key_metric: if metrics are a `dict`, `key_metric` can select the metric used for global model selection.
                Defaults to "val_accuracy". Higher values are treated as better unless `negate_key_metric` is set.
            negate_key_metric: Whether to invert the key metric. Must be `True` if the key metric is
                lower-is-better (e.g., a loss); otherwise the model with the worst metric would be selected
                as the global best. Defaults to `False`.
            validation_clients: Non-empty list of client names forming the fixed validation cohort.
                Defaults to all job clients registered at START_RUN. Each site must evaluate the incoming
                global model on the same local validation dataset throughout the run. Selection requires
                a valid key metric from every cohort member; incomplete rounds keep the incumbent.
        """
        super().__init__()

        if validation_clients is not None:
            if not isinstance(validation_clients, list):
                raise TypeError("validation_clients must be a non-empty list of client names")
            if not validation_clients or any(
                not isinstance(name, str) or not name.strip() for name in validation_clients
            ):
                raise ValueError("validation_clients must be a non-empty list of client names")
            if len(set(validation_clients)) != len(validation_clients):
                raise ValueError("validation_clients must not contain duplicate names")
        self.validation_clients = list(validation_clients) if validation_clients is not None else None
        self._validation_clients = set(validation_clients) if validation_clients is not None else None
        self.val_metric = self.best_val_metric = -np.inf
        self.raw_val_metric = self.best_raw_val_metric = None
        self.weigh_by_local_iter = weigh_by_local_iter
        self.validation_metric_name = validation_metric_name
        self.aggregation_weights = aggregation_weights or {}
        self.key_metric = key_metric
        self.negate_key_metric = negate_key_metric

        if not self.negate_key_metric and _looks_lower_is_better(self.key_metric):
            self.logger.warning(
                f"key_metric '{self.key_metric}' looks like a lower-is-better metric, but model selection "
                f"treats higher values as better. If lower values indicate a better model, set "
                f"key_metric_mode='min' when using the Recipe API, or set negate_key_metric=True when "
                f"configuring IntimeModelSelector directly. Alternatively, report a negated metric from "
                f"the client (e.g., 'neg_{self.key_metric}'); otherwise the worst global model will be "
                f"selected as the best."
            )

        if weigh_by_local_iter or aggregation_weights:
            self.logger.warning(
                "weigh_by_local_iter and aggregation_weights are ignored by IntimeModelSelector; "
                "best-model selection always uses equal validation client weights"
            )
        self._reset_stats()

    def handle_event(self, event_type: str, fl_ctx: FLContext):
        if event_type == EventType.START_RUN:
            self._startup(fl_ctx)
        elif event_type == AppEventType.ROUND_STARTED:
            self._reset_stats()
        elif event_type == AppEventType.BEFORE_CONTRIBUTION_ACCEPT:
            self._before_accept(fl_ctx)
        elif event_type == AppEventType.BEFORE_AGGREGATION:
            self._before_aggregate(fl_ctx)
        elif event_type == AppEventType.FINAL_MODEL_EVALUATION_COMPLETED:
            self._consider_final_model(fl_ctx)

    def _startup(self, fl_ctx):
        self._validation_clients = set(self.validation_clients) if self.validation_clients is not None else None
        self._reset_stats()
        self._ensure_validation_clients(fl_ctx)

    def _ensure_validation_clients(self, fl_ctx):
        if self._validation_clients is None:
            engine = fl_ctx.get_engine()
            self._validation_clients = {client.name for client in engine.get_clients()} if engine else set()
        return self._validation_clients

    def _reset_stats(self):
        self._received_clients = set()
        self.validation_metric_weighted_sum = 0
        self.raw_validation_metric_weighted_sum = 0
        self.validation_metric_sum_of_weights = 0

    def _before_accept(self, fl_ctx: FLContext):
        peer_ctx = fl_ctx.get_peer_context()
        shareable: Shareable = peer_ctx.get_prop(FLContextKey.SHAREABLE)
        try:
            # BEFORE_CONTRIBUTION_ACCEPT can fire before the controller checks the return code.
            if shareable.get_return_code() != ReturnCode.OK:
                return False
            dxo = from_shareable(shareable)
        except Exception as e:
            self.log_exception(
                fl_ctx, f"shareable data is not a valid DXO. Received Exception: {secure_format_exception(e)}"
            )
            return False

        if dxo.data_kind not in (DataKind.WEIGHT_DIFF, DataKind.WEIGHTS, DataKind.COLLECTION):
            self.log_debug(fl_ctx, "cannot handle {}".format(dxo.data_kind))
            return False

        if dxo.data is None:
            self.log_debug(fl_ctx, "no data to filter")
            return False

        contribution_round = shareable.get_cookie(AppConstants.CONTRIBUTION_ROUND)
        client_name = peer_ctx.get_identity_name(default="?")

        current_round = fl_ctx.get_prop(AppConstants.CURRENT_ROUND)

        if current_round == 0:
            self.log_debug(fl_ctx, "skipping round 0")
            return False  # There is no aggregated model at round 0

        if contribution_round != current_round:
            self.log_warning(
                fl_ctx,
                f"discarding shareable from {client_name} for round: {contribution_round}. Current round is: {current_round}",
            )
            return False

        validation_metric = dxo.get_meta_prop(self.validation_metric_name)
        if validation_metric is None:
            self.log_warning(fl_ctx, f"validation metric not existing in {client_name}")
            return False

        return self._accumulate_metric(validation_metric, client_name, fl_ctx)

    def _accumulate_metric(self, validation_metric, client_name, fl_ctx):
        if client_name not in self._ensure_validation_clients(fl_ctx) or client_name in self._received_clients:
            return False
        # select key metric if dictionary of metrics is provided
        if isinstance(validation_metric, dict):
            if self.key_metric in validation_metric:
                validation_metric = validation_metric[self.key_metric]
            else:
                self.log_warning(
                    fl_ctx,
                    f"validation metric `{self.key_metric}` not in metrics from {client_name}: {list(validation_metric.keys())}",
                )
                return False

        try:
            validation_metric = float(validation_metric)
        except (TypeError, ValueError):
            self.log_warning(
                fl_ctx, f"validation metric {validation_metric!r} from {client_name} is not a number; skipping"
            )
            return False
        if not math.isfinite(validation_metric):
            self.log_warning(
                fl_ctx, f"validation metric {validation_metric!r} from {client_name} is not finite; skipping"
            )
            return False

        raw_validation_metric = validation_metric
        if self.negate_key_metric:
            validation_metric = -1.0 * validation_metric

        self.log_info(fl_ctx, f"validation metric {validation_metric} from client {client_name}")

        self._received_clients.add(client_name)
        self.validation_metric_weighted_sum += validation_metric
        self.raw_validation_metric_weighted_sum += raw_validation_metric
        self.validation_metric_sum_of_weights += 1
        return True

    def _consider_final_model(self, fl_ctx):
        evaluation = fl_ctx.get_prop(AppConstants.FINAL_MODEL_EVALUATION)
        if not isinstance(evaluation, dict) or not evaluation.get("sites"):
            return False
        self._reset_stats()
        for site in evaluation["sites"]:
            self._accumulate_metric(site.get("metrics"), site["name"], fl_ctx)
        return self._before_aggregate(
            fl_ctx, model_round=evaluation["model_round"], metric_source="final_model_evaluation"
        )

    def _before_aggregate(self, fl_ctx, model_round=None, metric_source=None):
        required = self._ensure_validation_clients(fl_ctx)
        if not required or self._received_clients != required:
            self.log_warning(
                fl_ctx,
                "Best-model selection skipped: valid metrics are required from every fixed validation client; "
                f"missing clients: {sorted(required - self._received_clients) if required else 'validation cohort is empty'}. "
                "Training continues and the incumbent best model is retained.",
            )
            self._reset_stats()
            return False
        if self.validation_metric_sum_of_weights == 0:
            self.log_debug(fl_ctx, "nothing accumulated")
            return False
        val_metric = self.validation_metric_weighted_sum / self.validation_metric_sum_of_weights
        # Finite client metrics can still overflow when summed.
        totals = (self.validation_metric_weighted_sum, self.validation_metric_sum_of_weights, val_metric)
        if not all(math.isfinite(value) for value in totals):
            self.log_warning(fl_ctx, "Model selection skipped because the weighted validation metric is not finite")
            self._reset_stats()
            return False
        self.val_metric = val_metric
        self.raw_val_metric = self.raw_validation_metric_weighted_sum / self.validation_metric_sum_of_weights
        self.logger.debug(f"weighted validation metric {self.val_metric}")
        if self.val_metric > self.best_val_metric:
            self.best_val_metric = self.val_metric
            self.best_raw_val_metric = self.raw_val_metric
            if model_round is None:
                model_round = fl_ctx.get_prop(AppConstants.CURRENT_ROUND)
            self.log_info(fl_ctx, f"new best validation metric at round {model_round}: {self.best_val_metric}")

            # Fire event to notify that the current global model is a new best
            fl_ctx.set_prop(AppConstants.VALIDATION_RESULT, self.best_val_metric, private=True, sticky=False)
            fl_ctx.set_prop(
                AppConstants.METRICS_SELECTION_INFO,
                self._make_metrics_selection_info(model_round, metric_source),
                private=True,
                sticky=False,
            )
            self.fire_event(AppEventType.GLOBAL_BEST_MODEL_AVAILABLE, fl_ctx)

        self._reset_stats()
        return True

    def _make_metrics_selection_info(self, current_round, metric_source=None):
        mode = "min" if self.negate_key_metric else "max"
        return {
            "source": self.__class__.__name__,
            "metric_source": metric_source or self.validation_metric_name,
            "key_metric": {
                "name": self.key_metric,
                "mode": mode,
                "mode_source": f"{self.__class__.__name__}.negate_key_metric",
            },
            "best_round": current_round,
            "best_metrics": {
                self.key_metric: self.best_raw_val_metric,
            },
        }


class IntimeModelSelectionHandler(IntimeModelSelector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger.warning("'IntimeModelSelectionHandler' was renamed to 'IntimeModelSelector'")
