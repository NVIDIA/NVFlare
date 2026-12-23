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

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import tenseal as ts
from client import SurvivalSite
from server import PoolCounts

from nvflare.collab import CollabRecipe
from nvflare.recipe import SimEnv, is_export_requested


def prepare_contexts(directory):
    # Simulator only. Provision separate contexts in the startup kits for deployment.
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_modulus_degree=8192, coeff_mod_bit_sizes=[60, 40, 40])
    ctx.global_scale = 2**40
    (directory / "server.tenseal").write_bytes(ctx.serialize(save_secret_key=False))
    (directory / "client.tenseal").write_bytes(ctx.serialize(save_secret_key=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encrypted", action="store_true")
    args = parser.parse_args()
    recipe = CollabRecipe(
        job_name="survival-he" if args.encrypted else "survival-plain",
        server=PoolCounts(encrypted=args.encrypted),
        client=SurvivalSite(),
        min_clients=2,
        sync_task_timeout=60,
    )
    with TemporaryDirectory() as directory:
        if args.encrypted and not is_export_requested():
            prepare_contexts(Path(directory))
            os.environ["SURVIVAL_CONTEXT_DIR"] = directory
        run = recipe.execute(
            SimEnv(
                num_clients=2,
                log_config="progress",
                workspace_root=os.environ.get("NVFLARE_SIMULATOR_WORKSPACE_ROOT", "/tmp/nvflare/simulation"),
            )
        )
        result = run.get_result()
        if not result:
            raise RuntimeError(f"Simulation returned no result (status {run.get_status()})")
        print("Results:", result)


if __name__ == "__main__":
    main()
