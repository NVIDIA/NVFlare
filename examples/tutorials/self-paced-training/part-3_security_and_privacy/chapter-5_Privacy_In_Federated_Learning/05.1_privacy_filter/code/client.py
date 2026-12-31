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

import nvflare.client as flare
from nvflare.app_common.np.constants import NPConstants


def main():
    flare.init()
    try:
        while flare.is_running():
            incoming = flare.receive()
            if incoming is None:
                break
            updated = incoming.params[NPConstants.NUMPY_KEY] + 1.0
            # A synthetic marker makes the filter's effect visible. Never add real secrets.
            flare.send(flare.FLModel(params={NPConstants.NUMPY_KEY: updated, "local_only": np.array([42.0])}))
    finally:
        flare.shutdown()


if __name__ == "__main__":
    main()
