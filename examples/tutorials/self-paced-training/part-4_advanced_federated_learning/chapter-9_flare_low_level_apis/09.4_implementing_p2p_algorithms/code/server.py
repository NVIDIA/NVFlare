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

from nvflare.app_opt.p2p.controllers import DistOptController
from nvflare.app_opt.p2p.types import Config, Neighbor, Network, Node


class NetworkController(DistOptController):
    def __init__(self, sites, iterations):
        self.sites = sites
        self.iterations = iterations
        nodes = []
        for site in sites:
            neighbors = [Neighbor(id=other, weight=0.25) for other in sites if other != site]
            nodes.append(Node(id=site, neighbors=neighbors))
        config = Config(network=Network(nodes=nodes), extra={"iterations": iterations})
        super().__init__(config=config)
