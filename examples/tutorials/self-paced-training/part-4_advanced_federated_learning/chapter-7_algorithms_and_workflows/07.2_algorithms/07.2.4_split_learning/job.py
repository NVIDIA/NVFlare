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

"""Train the image and label halves of SplitNN on the records matched by PSI."""

import argparse
from pathlib import Path

from src.splitnn.cifar10_learner_splitnn import CIFAR10LearnerSplitNN
from src.splitnn.split_nn import ModerateCNN, SplitNN

from nvflare import FedJob
from nvflare.app_common.executors.splitnn_learner_executor import SplitNNLearnerExecutor
from nvflare.app_common.shareablegenerators.full_model_shareable_generator import FullModelShareableGenerator
from nvflare.app_common.widgets.validation_json_generator import ValidationJsonGenerator
from nvflare.app_common.workflows.splitnn_workflow import SplitNNConstants, SplitNNController
from nvflare.app_opt.pt.file_model_persistor import PTFileModelPersistor
from nvflare.recipe import SimEnv, is_export_requested
from nvflare.recipe.spec import Recipe


class SplitNNRecipe(Recipe):
    """Use the two site-specific intersection files produced by psi_job.py."""

    def __init__(self, workspace, num_rounds, batch_size):
        job = FedJob(name="cifar10_splitnn", min_clients=2)
        job.to_server(
            SplitNNController(
                num_rounds=num_rounds,
                batch_size=batch_size,
                start_round=0,
                persistor_id=job.as_id(PTFileModelPersistor(model=ModerateCNN())),
                task_timeout=0,
                shareable_generator_id=job.as_id(FullModelShareableGenerator()),
            )
        )
        job.to_server(ValidationJsonGenerator(), id="json_generator")
        for split_id, site in enumerate(("site-1", "site-2")):
            intersection = Path(workspace) / "cifar10_psi" / site / "simulate_job" / site / "psi/intersection.txt"
            if not is_export_requested() and not intersection.is_file():
                raise FileNotFoundError(f"Missing {intersection}. Run psi_job.py first.")
            learner = CIFAR10LearnerSplitNN(
                dataset_root="/tmp/nvflare/data/cifar10",
                intersection_file=str(intersection),
                lr=0.01,
                model=SplitNN(split_id=split_id),
            )
            job.to(
                SplitNNLearnerExecutor(learner_id=job.as_id(learner)),
                site,
                tasks=[SplitNNConstants.TASK_INIT_MODEL, SplitNNConstants.TASK_TRAIN],
            )
        super().__init__(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num_rounds", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--workspace", default="/tmp/nvflare")
    args = parser.parse_args()

    env = SimEnv(clients=["site-1", "site-2"], workspace_root=args.workspace)
    recipe = SplitNNRecipe(env.workspace_root, args.num_rounds, args.batch_size)
    run = recipe.execute(env)
    print("Results:", run.get_result())


if __name__ == "__main__":
    main()
