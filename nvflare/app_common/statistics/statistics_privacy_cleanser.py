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
from abc import ABC, abstractmethod
from numbers import Real
from typing import Dict, List, Tuple

from nvflare.apis.filter import ContentBlockedException
from nvflare.app_common.app_constant import StatisticsConstants as StC


class StatisticsPrivacyCleanser(ABC):
    @staticmethod
    def validate_count(value):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ContentBlockedException("Expected a finite nonnegative count or failure_count")

    @staticmethod
    def _effective_count(statistics: dict, dataset: str, feature: str) -> float:
        """Never assume that a missing failure count means all records succeeded."""
        try:
            count = statistics[StC.STATS_COUNT][dataset][feature]
            failures = statistics[StC.STATS_FAILURE_COUNT][dataset][feature]
        except (KeyError, TypeError):
            raise ContentBlockedException("Missing count or failure_count for statistics privacy check") from None

        StatisticsPrivacyCleanser.validate_count(count)
        StatisticsPrivacyCleanser.validate_count(failures)
        if failures > count:
            raise ContentBlockedException("Expected 0 <= failure_count <= count")
        return count - failures

    @abstractmethod
    def apply(self, statistics: dict, client_name: str) -> Tuple[dict, bool]:
        pass

    def withheld_features(self, statistics: dict, client_name: str) -> Dict[str, List[str]]:
        """Report the features whose statistics this cleanser withholds entirely (except the count).

        The server uses this to leave those sites out of the global aggregates of the features. A cleanser that
        only modifies or removes individual statistics, such as a noise or histogram cleanser, reports none.

        Args:
            statistics: the client's statistics, before ``apply`` is called
            client_name: the client name

        Returns:
            ``{dataset: [feature, ...]}`` of the features that will be withheld
        """
        return {}

    def cleanse(
        self, statistics: dict, statistic_keys: List[str], validation_result: Dict[str, Dict[str, bool]]
    ) -> (dict, bool):
        """
        Args:
            statistics: original client local metrics
            statistic_keys: statistic keys need to be cleansed
            validation_result: local metrics privacy validation result
        Returns:
            filtered metrics with feature metrics that violating the privacy policy be removed from the original metrics

        """
        statistics_modified = False
        for key in statistic_keys:
            if key != StC.STATS_COUNT:
                for ds_name in list(statistics[key].keys()):
                    for feature in list(statistics[key][ds_name].keys()):
                        if feature not in validation_result.get(ds_name, {}):
                            raise ContentBlockedException("Missing count for statistics privacy check")
                        if not validation_result[ds_name][feature]:
                            statistics[key][ds_name].pop(feature, None)
                            statistics_modified = True

        return statistics, statistics_modified
