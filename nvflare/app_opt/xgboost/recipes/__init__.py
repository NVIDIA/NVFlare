# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from .bagging import XGBBaggingRecipe

__all__ = ["XGBBaggingRecipe", "XGBHorizontalRecipe", "XGBVerticalRecipe"]


def __getattr__(name):
    # Keep standard-XGBoost tree recipes independent of the custom federated integration.
    if name == "XGBHorizontalRecipe":
        from .histogram import XGBHorizontalRecipe

        return XGBHorizontalRecipe
    if name == "XGBVerticalRecipe":
        from .vertical import XGBVerticalRecipe

        return XGBVerticalRecipe
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
