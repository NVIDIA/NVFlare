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

from nvflare.apis.dxo import from_shareable
from nvflare.app_opt.p2p.executors import SyncAlgorithmExecutor


class AverageExecutor(SyncAlgorithmExecutor):
    def __init__(self, initial_value):
        super().__init__()
        self.initial_value = initial_value

    def run_algorithm(self, fl_ctx, shareable, abort_signal):
        iterations = from_shareable(shareable).data["iterations"]
        history = [self.initial_value]
        for step in range(iterations):
            if abort_signal.triggered:
                return
            current = history[-1]
            self._exchange_values(fl_ctx, value=current, iteration=step)
            if abort_signal.triggered:
                return
            values = self.neighbors_values.pop(step)
            update = sum(peer.weight * values[peer.id] for peer in self.neighbors)
            history.append(self._weight * current + update)

        workspace = fl_ctx.get_engine().get_workspace()
        path = Path(workspace.get_app_dir(fl_ctx.get_job_id())) / "history.json"
        path.write_text(json.dumps(history))
