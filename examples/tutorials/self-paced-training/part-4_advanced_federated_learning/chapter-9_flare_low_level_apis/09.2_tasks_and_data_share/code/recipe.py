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

from client import CountExecutor, HelloExecutor
from server import CountController, HelloController

from nvflare import FedJob
from nvflare.recipe.spec import Recipe


class HelloRecipe(Recipe):
    def __init__(self):
        job = FedJob(name="greetings", min_clients=3)
        job.to_server(HelloController())
        job.to_clients(HelloExecutor(), tasks=["hello", "say_hello", "reply"])
        super().__init__(job)


class CountRecipe(Recipe):
    def __init__(self, threshold):
        job = FedJob(name="count-payments", min_clients=3)
        job.to_server(CountController(threshold))
        job.to_clients(CountExecutor(), tasks=["count"])
        super().__init__(job)
