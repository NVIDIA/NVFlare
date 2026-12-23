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

from pathlib import Path

import numpy as np
import xgboost as xgb

from nvflare.app_opt.xgboost.data_loader import XGBDataLoader

SITES = {"site-1": 1, "site-2": 2, "site-3": 3}


def payments(seed, size):
    """Generate synthetic payments. Label the highest-risk fifth for review."""
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(4, 1, size)
    distance = rng.exponential(20, size)
    new_device = rng.binomial(1, 0.3, size)
    risk = np.log(amount) + distance / 30 + 1.5 * new_device + rng.normal(0, 0.5, size)
    features = np.column_stack((amount, distance, new_device))
    return features, risk >= np.quantile(risk, 0.8)


def load_csv(path):
    records = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
    return xgb.DMatrix(records[:, 1:], label=records[:, 0])


class PaymentLoader(XGBDataLoader):
    def __init__(self, folder=None):
        self.folder = folder

    def load_data(self):
        if self.folder:
            site = Path(self.folder) / self.client_id
            return load_csv(site / "train.csv"), load_csv(site / "valid.csv")

        seed = SITES[self.client_id]
        train = xgb.DMatrix(*payments(seed, 300))
        valid = xgb.DMatrix(*payments(seed + 10, 100))
        return train, valid
