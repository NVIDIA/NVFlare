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

"""Optional Jupyter controls. Widget dependencies are loaded only when a control is displayed."""

from nvflare.tool.agent.coding_agent_auth import use_api_key
from nvflare.tool.agent.coding_agent_harness import CLAUDE, CODEX, DEVIN, AgentHarness, pi_sandbox
from nvflare.tool.agent.pi_auth import sign_in_to_pi

from .agent_prompt_panel import agent_panel, available_harnesses
from .progress import Progress

__all__ = [
    "AgentHarness",
    "CLAUDE",
    "CODEX",
    "DEVIN",
    "Progress",
    "agent_panel",
    "available_harnesses",
    "pi_sandbox",
    "sign_in_to_pi",
    "use_api_key",
]
