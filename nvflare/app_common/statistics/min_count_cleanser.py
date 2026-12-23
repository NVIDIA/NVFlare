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
from typing import Dict, List, Tuple

from nvflare.apis.fl_component import FLComponent
from nvflare.app_common.app_constant import StatisticsConstants as StC
from nvflare.app_common.statistics.statistics_privacy_cleanser import StatisticsPrivacyCleanser


class MinCountCleanser(FLComponent, StatisticsPrivacyCleanser):
    def __init__(self, min_count: float):
        """
        min_count:  minimum of data records (or tabular data rows) that required in order to perform statistics
                    calculation this is part the data privacy policy.
        """
        super().__init__()
        self.min_count = min_count
        self.validate_inputs()

    def validate_inputs(self):
        if not math.isfinite(self.min_count) or self.min_count < 0:
            raise ValueError("min_count must be finite and nonnegative")

    def _validate(self, statistics: Dict) -> Dict[str, Dict[str, bool]]:
        result = {}
        for dataset, counts in statistics.get(StC.STATS_COUNT, {}).items():
            result[dataset] = {}
            for feature, count in counts.items():
                # An earlier minimum-count check removes every statistic except the count.
                # Keep such features withheld, even if this policy has a lower threshold.
                if not any(
                    feature in data.get(dataset, {}) for key, data in statistics.items() if key != StC.STATS_COUNT
                ):
                    self.validate_count(count)
                    result[dataset][feature] = False
                else:
                    result[dataset][feature] = self._effective_count(statistics, dataset, feature) >= self.min_count
        return result

    def min_count_validate(self, client_name: str, statistics: Dict) -> Dict[str, Dict[str, bool]]:
        feature_statistics_valid = self._validate(statistics)
        for ds_name, features in feature_statistics_valid.items():
            for feature, valid in features.items():
                if not valid:
                    self.logger.info(
                        f"withholding dataset {ds_name} feature '{feature}' under the minimum count policy "
                        f"for client {client_name}"
                    )
        return feature_statistics_valid

    def withheld_features(self, statistics: dict, client_name: str) -> Dict[str, List[str]]:
        withheld = {}
        for ds_name, features in self._validate(statistics).items():
            names = [feature for feature, valid in features.items() if not valid]
            if names:
                withheld[ds_name] = names
        return withheld

    def apply(self, statistics: dict, client_name) -> Tuple[dict, bool]:
        self.logger.info(f"apply MinCountCheck for client {client_name}")
        validation_result = self.min_count_validate(client_name, statistics)
        statistics_keys = list(statistics.keys())
        return super().cleanse(statistics, statistics_keys, validation_result)
