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

import numpy as np

import nvflare.client as flare
from nvflare.apis.fl_constant import FLMetaKey
from nvflare.app_common.np.constants import NPConstants


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.02)
    args = parser.parse_args()
    flare.init()

    # Fixed, disjoint synthetic splits. Optimize the update without changing the validation data.
    site = int(flare.get_site_name().rsplit("-", 1)[-1])
    rng = np.random.default_rng(site)
    train_x = rng.normal(size=(48, 2))
    valid_x = rng.normal(size=(32, 2))
    train_y = (train_x[:, 0] + 0.7 * train_x[:, 1] > 0.7).astype(float)
    valid_y = valid_x[:, 0] + 0.7 * valid_x[:, 1] > 0.7

    while flare.is_running():
        model = flare.receive()
        weights = np.asarray(model.params[NPConstants.NUMPY_KEY])
        probabilities = 1 / (1 + np.exp(-np.clip(train_x @ weights, -30, 30)))
        updated = weights - args.lr * (train_x.T @ (probabilities - train_y)) / len(train_x)
        accuracy = float(np.mean((valid_x @ updated > 0) == valid_y))
        flare.send(
            flare.FLModel(
                params={NPConstants.NUMPY_KEY: updated},
                metrics={"accuracy": accuracy},
                meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
            )
        )


if __name__ == "__main__":
    main()
