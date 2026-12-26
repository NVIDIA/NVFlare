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

import re
from typing import List, Union

from nvflare.apis.dxo import DataKind
from nvflare.apis.dxo_filter import DXO, ModelParameterFilter
from nvflare.apis.fl_context import FLContext
from nvflare.apis.shareable import Shareable
from nvflare.fuel.utils.validation_utils import check_str


class ExcludeVars(ModelParameterFilter):
    def __init__(self, exclude_vars: Union[List[str], str, None] = None, data_kinds: List[str] = None):
        """Exclude variables from a Shareable.

        Args:
            exclude_vars: A list of exact variable names or a nonempty regular
                expression string matched against each name. None and an empty
                list request no exclusions.
            data_kinds: Kinds of DXO to filter.

        Raises:
            TypeError: The specification has an unsupported type or a list entry is not a string.
            ValueError: The regular expression is empty or invalid.
        """
        if not data_kinds:
            data_kinds = [DataKind.WEIGHT_DIFF, DataKind.WEIGHTS]

        super().__init__(supported_data_kinds=[DataKind.WEIGHTS, DataKind.WEIGHT_DIFF], data_kinds_to_filter=data_kinds)
        self.exclude_vars = exclude_vars
        self._pattern = None
        self.skip = exclude_vars is None

        if isinstance(exclude_vars, list):
            self.exclude_vars = list(exclude_vars)
            for index, name in enumerate(self.exclude_vars):
                check_str(f"exclude_vars[{index}]", name)
        elif isinstance(exclude_vars, str):
            if not exclude_vars:
                raise ValueError("exclude_vars must be a nonempty regular expression")
            try:
                # Keep the original string in exclude_vars for job export.
                self._pattern = re.compile(exclude_vars)
            except (re.error, OverflowError, RecursionError) as e:
                raise ValueError(f"Invalid regular expression for exclude_vars ({e})") from e
        elif exclude_vars is not None:
            raise TypeError(
                f"exclude_vars must be a list of strings, a regular expression string, or None (got {type(exclude_vars).__name__})"
            )

    def process_dxo(self, dxo: DXO, shareable: Shareable, fl_ctx: FLContext) -> Union[None, DXO]:
        """Called by upper layer to remove variables in weights/weight_diff dictionary.

        When the return code of shareable is not ReturnCode.OK, this
        function will not perform any process and returns the shareable back.

        Args:
            dxo (DXO): DXO to be filtered.
            shareable: that the dxo belongs to
            fl_ctx (FLContext): only used for logging.

        Returns: filtered dxo
        """
        if self.skip:
            return None

        weights = dxo.data
        # remove variables
        n_excluded = 0
        var_names = list(weights.keys())  # make a copy of keys
        n_vars = len(var_names)

        for var_name in var_names:
            match = self._pattern.search(var_name) if self._pattern is not None else var_name in self.exclude_vars
            if match:
                self.log_debug(fl_ctx, f"Excluding {var_name}")
                weights.pop(var_name, None)
                n_excluded += 1

        if self._pattern is not None and n_excluded == 0:
            self.log_warning(fl_ctx, f"No matching layers found with regex {self._pattern.pattern}")

        self.log_debug(fl_ctx, f"Excluded {n_excluded} of {n_vars} variables. {len(weights.keys())} remaining.")

        dxo.data = weights
        return dxo
