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

"""Generate three sites of synthetic measurements without a column schema."""

from pathlib import Path

import numpy as np

if __name__ == "__main__":
    rng = np.random.default_rng(17)
    root = Path("measurements")
    root.mkdir()
    for site in ("site-1", "site-2", "site-3"):
        directory = root / site
        directory.mkdir()
        np.savetxt(directory / "data.csv", rng.normal(size=(240, 3)), delimiter=",", fmt="%.4f")
