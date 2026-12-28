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

import os
from pathlib import Path

import tenseal as ts

from nvflare.collab import collab


class PoolCounts:
    def __init__(self, encrypted):
        self.encrypted = encrypted

    @collab.main
    def run(self):
        results = collab.clients.histogram(self.encrypted)
        if results.failures or len(results) != 2:
            raise RuntimeError("Both sites must contribute a histogram")
        first, second = dict(results).values()
        if self.encrypted:
            path = Path(os.environ["SURVIVAL_CONTEXT_DIR"]) / "server.tenseal"
            public = ts.context_from(path.read_bytes())
            total = ts.ckks_vector_from(public, first) + ts.ckks_vector_from(public, second)
            total = total.serialize()
        else:
            total = [x + y for x, y in zip(first, second)]
        acknowledgements = collab.clients.estimate(total, self.encrypted)
        if acknowledgements.failures or len(acknowledgements) != 2:
            raise RuntimeError("Both sites must compute the curve")
