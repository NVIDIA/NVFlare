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

"""Components of the reproducible NumPy FedBuff example."""

from pathlib import Path

import numpy as np
from numpy_async_reproducible.seed_policy import SeedPolicy

from nvflare.collab import collab


class NumpyModelLoader:
    def load_model(self):
        return {"weights": np.zeros(3, dtype=np.float32)}


class FinalWeightsObserver:
    def on_finish(self, model, version):
        run_dir = Path(collab.workspace.get_run_dir(collab.fl_ctx.get_job_id()))
        np.save(run_dir / "final_weights.npy", model["weights"])


class SeededNumpyClient:
    @collab.publish
    def train(self, assignment_ids, model_version, global_model, logical_assignments, train_seeds=None):
        site = collab.site_name
        identity = assignment_ids[site]
        logical_name = logical_assignments[site]
        # A plan supplies its explicit seed. Live runs use the same independent
        # seed stream without needing a simulator-specific client protocol.
        seed = (
            train_seeds[site]
            if train_seeds is not None
            else SeedPolicy(collab.get_app_prop("run_seed")).seed(
                "train", assignment_id=identity, logical_name=logical_name
            )
        )
        rng = SeedPolicy(seed).numpy_rng("local_update")
        updated = {key: value + rng.normal(size=value.shape).astype(value.dtype) for key, value in global_model.items()}
        return (
            updated,
            {},
            {
                "assignment_id": identity,
                "model_version": model_version,
                "logical_name": logical_name,
                "train_seed": seed,
            },
        )
