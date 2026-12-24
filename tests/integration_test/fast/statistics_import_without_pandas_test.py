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

"""The statistics module the server imports must load without the pandas extra."""

import subprocess
import sys

# pandas ships only with the sklearn extra, and the server imports this module for a
# job that reports counts alone; a subprocess keeps the pandas installed for the rest
# of the suite out of the import path of the module under test, which makes this a real
# interpreter start and an integration test
CODE = (
    "import sys; sys.modules['pandas'] = None; sys.modules['pandas.api'] = None; "
    "import nvflare.app_common.statistics.numeric_stats as m; print(m.__name__)"
)
IMPORT_TIMEOUT = 120


def test_the_numeric_stats_module_imports_without_pandas():
    result = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, timeout=IMPORT_TIMEOUT)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "nvflare.app_common.statistics.numeric_stats"
