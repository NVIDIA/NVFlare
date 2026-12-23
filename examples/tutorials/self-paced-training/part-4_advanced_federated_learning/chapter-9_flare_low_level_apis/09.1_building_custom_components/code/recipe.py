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

from client import LoggingExecutor, PlaceholderExecutor, ReadyExecutor
from server import LoggingController, PlaceholderController, ReadyController

from nvflare import FedJob
from nvflare.recipe.spec import Recipe


class ComponentRecipe(Recipe):
    def __init__(self, logging=False):
        job = FedJob(name="components", min_clients=3)
        job.to_server(LoggingController() if logging else PlaceholderController())
        job.to_clients(LoggingExecutor() if logging else PlaceholderExecutor())
        super().__init__(job)


class ReadyRecipe(Recipe):
    def __init__(self):
        job = FedJob(name="check-sites", min_clients=3)
        job.to_server(ReadyController())
        job.to_clients(ReadyExecutor(), tasks=["ready"])
        super().__init__(job)
