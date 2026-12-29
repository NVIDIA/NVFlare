# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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
import os.path

import numpy as np

from nvflare.app_common.psi.psi_spec import PSI


class Cifar10LocalPSI(PSI):
    def __init__(self, split_dir: str):
        super().__init__(psi_writer_id="psi_writer")
        self.split_dir = split_dir

    def load_items(self) -> list[str]:
        site = self.fl_ctx.get_identity_name()
        items = np.load(os.path.join(self.split_dir, f"{site}.npy"))
        return [str(i) for i in items]
