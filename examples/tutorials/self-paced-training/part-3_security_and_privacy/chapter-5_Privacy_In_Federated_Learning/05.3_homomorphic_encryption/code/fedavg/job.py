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

from model import Classifier

from nvflare.apis.dxo import DataKind
from nvflare.apis.job_def import RunStatus
from nvflare.app_opt.pt.recipes.fedavg_he import FedAvgRecipeWithHE
from nvflare.client.config import TransferType
from nvflare.recipe import PocEnv


def main():
    recipe = FedAvgRecipeWithHE(
        name="privacy-fedavg-he",
        model=Classifier(),
        min_clients=2,
        num_rounds=2,
        train_script="client.py",
        params_transfer_type=TransferType.DIFF,
        aggregator_data_kind=DataKind.WEIGHT_DIFF,
    )
    env = PocEnv(project_conf_path="project.yml")
    run = recipe.execute(env)
    try:
        run.get_result()
    except KeyboardInterrupt:
        env.stop(clean_up=True)
        raise
    print("Job status:", run.get_status())
    if run.get_status() != RunStatus.FINISHED_COMPLETED:
        raise RuntimeError(f"Encrypted training did not complete: {run.get_status()}")


if __name__ == "__main__":
    main()
