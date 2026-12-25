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

import json
import os
from pathlib import Path

import tenseal as ts

from nvflare.collab import collab


def survival(counts):
    # Events precede censoring within each time bin.
    at_risk = sum(counts)
    probability = 1.0
    curve = []
    for events, censored in zip(counts[::2], counts[1::2]):
        if at_risk:
            probability *= 1 - events / at_risk
        at_risk -= events + censored
        curve.append(round(probability, 4))
    return curve


class SurvivalSite:
    @collab.publish
    def histogram(self, encrypted):
        # Three weekly bins. Each pair holds event and censoring counts.
        counts = [1, 0, 1, 1, 0, 1] if collab.site_name == "site-1" else [0, 1, 1, 0, 1, 1]
        if not encrypted:
            return counts
        path = Path(os.environ["SURVIVAL_CONTEXT_DIR"]) / "client.tenseal"
        self.context = ts.context_from(path.read_bytes())
        return ts.ckks_vector(self.context, counts).serialize()

    @collab.publish
    def estimate(self, total, encrypted):
        if encrypted:
            values = ts.ckks_vector_from(self.context, total).decrypt()
            total = [round(value) for value in values]
        curve = survival(total)
        result = Path(collab.workspace.get_run_dir(collab.fl_ctx.get_job_id())) / "curve.json"
        result.write_text(json.dumps(curve))
        print(f"Weekly survival at {collab.site_name}: {curve}")
        return True
