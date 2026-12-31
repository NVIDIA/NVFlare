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

"""Create local settings for the Holoscan visualization demo."""

import os
import secrets
from pathlib import Path

if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "app" / ".env"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        print(f"Keeping existing settings in {path}")
    else:
        with os.fdopen(fd, "w") as f:
            f.write(f"SECRET_KEY={secrets.token_hex(32)}\n")
            f.write("ALGORITHM=HS256\nTEST_USER=demo\nKEY_EXPIRY_DAYS=1\nDATA_ROOT=/tmp/output-server\n")
        print(f"Created local settings in {path}")
