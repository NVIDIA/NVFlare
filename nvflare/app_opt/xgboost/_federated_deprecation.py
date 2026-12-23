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

from nvflare.fuel.utils.deprecated import warn_deprecated


def warn_federated_deprecated():
    warn_deprecated(
        "NVFlare's custom federated XGBoost integration is deprecated as of NVFlare 2.10. "
        "Existing APIs remain available in 2.10. "
        "Tree-based bagging/cyclic with standard XGBoost remains supported.",
        stacklevel=3,
    )
