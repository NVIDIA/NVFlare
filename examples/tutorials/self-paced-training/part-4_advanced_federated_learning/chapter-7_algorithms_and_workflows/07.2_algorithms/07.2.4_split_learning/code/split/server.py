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

import json
from pathlib import Path

from nvflare.collab import collab


class SplitServer:
    @collab.main
    def run(self):
        feature_site = collab.get_clients(["site-1"])[0]
        losses = feature_site(timeout=180.0).train()
        folder = Path(collab.workspace.get_run_dir(collab.fl_ctx.get_job_id()))
        (folder / "training_loss.json").write_text(json.dumps(losses))
        return losses
