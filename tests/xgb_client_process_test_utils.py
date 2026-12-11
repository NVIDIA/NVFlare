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

import numpy as np
import xgboost

from nvflare.app_opt.xgboost.data_loader import XGBDataLoader
from nvflare.app_opt.xgboost.histogram_based_v2.defs import Constant
from nvflare.app_opt.xgboost.histogram_based_v2.runners.xgb_client_runner import XGBClientRunner


class LocalDataLoader(XGBDataLoader):
    def load_data(self):
        train = xgboost.DMatrix(np.arange(16).reshape(8, 2), label=np.arange(8) % 2, nthread=1)
        return train, train


class LocalTrainingRunner(XGBClientRunner):
    """Run the stock training and model-save code without the federated XGBoost wheel."""

    def run(self, ctx):
        self._rank = ctx[Constant.RUNNER_CTX_RANK]
        self._model_dir = ctx[Constant.RUNNER_CTX_MODEL_DIR]
        train, valid = self._data_loader.load_data()
        model = self._xgb_train(
            ctx[Constant.RUNNER_CTX_NUM_ROUNDS],
            ctx[Constant.RUNNER_CTX_XGB_PARAMS],
            ctx[Constant.RUNNER_CTX_XGB_OPTIONS],
            train,
            valid,
        )
        model.save_model(self._get_model_path())
